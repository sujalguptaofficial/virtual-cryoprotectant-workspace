# Copyright 2026 Sujal Gupta
# SPDX-License-Identifier: AGPL-3.0-only (see LICENSE)

"""Stage 1 chemistry script: RDKit vendor catalog curation, reactive-group quarantine, and 2D depictions."""

from __future__ import annotations

import csv
import io
import math
import re
from pathlib import Path
from typing import Any, Sequence

import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, FilterCatalog, rdDepictor, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem.MolStandardize import rdMolStandardize

from vcw.schemas import (
    CuratedCandidate,
    DataOrigin,
    QuarantinedCompound,
    is_valid_cas_number,
    sha256_text,
)
from vcw.system_preflight import resolve_data_dir

# Keep RDKit parser warnings quiet when screening malformed vendor SMILES strings
RDLogger.DisableLog("rdApp.*")

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = resolve_data_dir(PACKAGE_ROOT)

# Precompiled reactive substructure alerts (leaves benign amides like NC=O and cyclic sugars untouched)
_PEROXIDE_SMARTS = Chem.MolFromSmarts("[OX2][OX2]")
_EPOXIDE_SMARTS = Chem.MolFromSmarts("C1OC1")
_AZIRIDINE_SMARTS = Chem.MolFromSmarts("[NX3]1[CX4][CX4]1")
_THIIRANE_SMARTS = Chem.MolFromSmarts("[SX2]1[CX4][CX4]1")
_ACYL_HALIDE_SMARTS = Chem.MolFromSmarts("[CX3](=O)[F,Cl,Br,I]")
_ALDEHYDE_SMARTS = Chem.MolFromSmarts("[CX3;$([CX3]=[OX1]);!$([CX3](=[OX1])([#6])[#6]);!$([CX3](=[OX1])[!#6;!#1])]")
_TERMINAL_ENOL_SMARTS = Chem.MolFromSmarts("[CX3;!a]=[CX3;!a;H1,H2][OX2H1]")
_MICHAEL_ACCEPTOR_SMARTS = Chem.MolFromSmarts("[CX3]=[CX3][CX3]=[OX1]")
_PRIMARY_ALKYL_HALIDE_SMARTS = Chem.MolFromSmarts("[CH2X4,CH3X4][Cl,Br,I]")
_ANHYDRIDE_SMARTS = Chem.MolFromSmarts("[CX3](=O)[OX2][CX3](=O)")
_ISOCYANATE_SMARTS = Chem.MolFromSmarts("[NX2]=[CX2]=[OX1,SX1]")
_ALLOWED_ATOMIC_NUMS = frozenset({1, 6, 7, 8, 9, 15, 16, 17, 35, 53})
_DIPOLAR_SULFOXIDE_RXN = AllChem.ReactionFromSmarts("[#16+1;X3:1]([#8-1;X1:2])>>[#16+0:1]=[#8+0:2]")
_DIPOLAR_SULFOXIDE_QUERY = Chem.MolFromSmarts("[#16+1;X3]([#8-1;X1])")
_SMILES_COLUMN_NAMES = frozenset({"smiles", "canonical_smiles", "raw_smiles"})
_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")

_PAINS_CATALOG: FilterCatalog.FilterCatalog | None = None
_TAUTOMER_ENUMERATOR: rdMolStandardize.TautomerEnumerator | None = None


def _get_tautomer_enumerator() -> rdMolStandardize.TautomerEnumerator:
    """Build and cache a stereo-preserving RDKit tautomer canonicalizer once per process."""
    global _TAUTOMER_ENUMERATOR
    if _TAUTOMER_ENUMERATOR is None:
        te = rdMolStandardize.TautomerEnumerator()
        te.SetRemoveSp3Stereo(False)
        te.SetRemoveBondStereo(False)
        te.SetMaxTautomers(64)
        te.SetMaxTransforms(64)
        _TAUTOMER_ENUMERATOR = te
    return _TAUTOMER_ENUMERATOR


def normalize_dipolar_sulfoxides(mol: Chem.Mol) -> Chem.Mol:
    """Convert dipolar [S+][O-] sulfoxide representations to neutral S=O across all groups."""
    if _DIPOLAR_SULFOXIDE_RXN is None or _DIPOLAR_SULFOXIDE_QUERY is None:
        return mol
    cur = mol
    max_iters = max(1, int(cur.GetNumHeavyAtoms()))
    for _ in range(max_iters):
        if not cur.HasSubstructMatch(_DIPOLAR_SULFOXIDE_QUERY):
            break
        try:
            prods = _DIPOLAR_SULFOXIDE_RXN.RunReactants((cur,))
            if not prods or not prods[0]:
                break
            nxt = prods[0][0]
            Chem.SanitizeMol(nxt)
            cur = nxt
        except Exception:
            break
    return cur


def validate_neutral_organic_mol(
    mol: Chem.Mol,
    label: str,
    *,
    allowed_atomic_nums: frozenset[int] = _ALLOWED_ATOMIC_NUMS,
) -> Chem.Mol:
    """Normalize dipolar sulfoxides and enforce single-fragment, neutral, closed-shell, heavy-atom, and element bounds."""
    heavy_atoms = int(mol.GetNumHeavyAtoms())
    if heavy_atoms < 1:
        raise ValueError(f"Molecule {label} contains no heavy atoms.")
    if heavy_atoms > 100:
        raise ValueError(f"Molecule {label} has {heavy_atoms} heavy atoms (limit is 100).")
    mol = normalize_dipolar_sulfoxides(mol)
    if len(Chem.GetMolFrags(mol)) > 1:
        raise ValueError(f"Molecule {label} is a disconnected salt or mixture; submit single neutral solutes.")
    if Chem.GetFormalCharge(mol) != 0 or any(a.GetNumRadicalElectrons() > 0 for a in mol.GetAtoms()):
        raise ValueError(
            f"Molecule {label} carries a net ionic charge or radical electron; submit neutral closed-shell solutes."
        )
    bad_el = sorted({a.GetSymbol() for a in mol.GetAtoms() if int(a.GetAtomicNum()) not in allowed_atomic_nums})
    if bad_el:
        raise ValueError(
            f"Molecule {label} contains disallowed inorganic/metal elements: {', '.join(bad_el)}."
        )
    return mol


def _sanitize_csv_cell(val: Any) -> Any:
    """Neutralize spreadsheet formula/DDE prefixes on string cells while preserving numbers."""
    if val is None:
        return ""
    if isinstance(val, (int, float)):
        return val
    s = str(val)
    if s.lstrip(" \n").startswith(_CSV_FORMULA_PREFIXES):
        return "'" + s
    return s


def _get_pains_catalog() -> FilterCatalog.FilterCatalog:
    """Build and cache the RDKit PAINS A/B/C filter catalog once per process."""
    global _PAINS_CATALOG
    if _PAINS_CATALOG is None:
        params = FilterCatalog.FilterCatalogParams()
        params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
        _PAINS_CATALOG = FilterCatalog.FilterCatalog(params)
    return _PAINS_CATALOG


def _pick_column(row: dict[str, Any], candidates: Sequence[str], default: str = "") -> str:
    """Read the first matching non-empty column value (case-insensitive) from a streamed CSV row."""
    lowered = {str(k).strip().lower(): ("" if v is None else str(v).strip()) for k, v in row.items() if k is not None}
    for key in candidates:
        if key in lowered and lowered[key] != "":
            return lowered[key]
    return default


def _render_molecule_svg(mol: Chem.Mol, width: int = 240, height: int = 165) -> str:
    """Draw a 2D structure SVG with an explicit #ffffff white background."""
    mol_2d = Chem.RemoveHs(Chem.Mol(mol))
    rdDepictor.Compute2DCoords(mol_2d)
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.setBackgroundColour((1.0, 1.0, 1.0, 1.0))
    opts.bondLineWidth = 1.8
    opts.padding = 0.10
    drawer.DrawMolecule(mol_2d)
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    svg = svg.replace("fill:#FFFFFF", "fill:#ffffff")
    return svg


def curate_catalog_csv(
    csv_text: str,
    max_penetrating_mw: float = 180.0,
    max_penetrating_logp: float = 0.5,
    min_h_bonds: int = 1,
    max_extracellular_mw: float = 600.0,
) -> dict[str, Any]:
    """Stream and curate a chemical catalog CSV into penetrating and extracellular protectants."""
    if not isinstance(csv_text, str) or not csv_text.strip():
        raise ValueError("Catalog CSV text is empty.")
    if (
        not math.isfinite(float(max_penetrating_mw))
        or not math.isfinite(float(max_penetrating_logp))
        or not math.isfinite(float(max_extracellular_mw))
        or float(max_penetrating_mw) <= 0.0
        or int(min_h_bonds) < 0
    ):
        raise ValueError("Stage 1 physicochemical bounds must be finite positive numbers.")
    if float(max_penetrating_mw) > float(max_extracellular_mw):
        raise ValueError(
            f"max_penetrating_mw ({max_penetrating_mw}) must not exceed max_extracellular_mw ({max_extracellular_mw})."
        )

    input_sha256 = sha256_text(csv_text)
    normalized_text = csv_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    delimiter = ","
    sample = normalized_text[:4096]
    if sample.strip():
        try:
            sniffed = csv.Sniffer().sniff(sample, delimiters=",;\t")
            if sniffed.delimiter in {",", ";", "\t"}:
                delimiter = sniffed.delimiter
        except csv.Error:
            first_line = normalized_text.splitlines()[0] if normalized_text.splitlines() else ""
            if "," not in first_line and ";" in first_line:
                delimiter = ";"
            elif "," not in first_line and "\t" in first_line:
                delimiter = "\t"
    try:
        reader = csv.DictReader(io.StringIO(normalized_text), delimiter=delimiter)
        fieldnames = reader.fieldnames
    except csv.Error as exc:
        raise ValueError(f"Malformed CSV input: {exc}") from exc
    if not fieldnames:
        raise ValueError("Catalog CSV header row is missing.")
    normalized_headers = {str(h).strip().lower() for h in fieldnames if h is not None}
    if not (normalized_headers & _SMILES_COLUMN_NAMES):
        raise ValueError("CSV needs a 'smiles' column.")

    pains_catalog = _get_pains_catalog()
    tautomer_enum = _get_tautomer_enumerator()
    seen_smiles: dict[str, str] = {}
    seen_inchikeys: dict[str, str] = {}
    quarantined_by_smiles: dict[str, str] = {}
    quarantined_by_ik: dict[str, str] = {}
    used_catalog_ids: set[str] = set()

    candidates: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    reason_counts: dict[str, int] = {}
    penetrating_count = 0
    extracellular_count = 0
    total_rows = 0
    rdkit_ver = getattr(rdkit, "__version__", "installed")
    console_lines: list[str] = [
        f"=== Stage 1: RDKit catalog curation (RDKit {rdkit_ver}) ===",
        f"Input catalog SHA-256: {input_sha256}",
        (
            f"Bounds: penetrating MW < {max_penetrating_mw:.1f} g/mol, LogP < {max_penetrating_logp:.2f}, "
            f"HBD+HBA >= {min_h_bonds} | extracellular MW <= {max_extracellular_mw:.1f} g/mol, "
            "LogP <= -1.00, TPSA >= 90.0 A^2"
        ),
    ]

    cur_inchikey: str | None = None

    def record_quarantine(
        row_num: int,
        cat_id: str,
        chem_name: str,
        raw_smi: str,
        can_smi: str | None,
        code: str,
        detail: str,
        rule: str,
    ) -> None:
        item = QuarantinedCompound(
            row_number=row_num,
            catalog_id=cat_id,
            chemical_name=chem_name,
            raw_smiles=raw_smi,
            canonical_smiles=can_smi,
            reason_code=code,
            reason_detail=detail,
            matched_rule=rule,
        )
        quarantined.append(item.model_dump(mode="json"))
        if can_smi:
            quarantined_by_smiles.setdefault(can_smi, code)
        if cur_inchikey:
            quarantined_by_ik.setdefault(cur_inchikey, code)
        reason_counts[code] = reason_counts.get(code, 0) + 1
        console_lines.append(
            f"[QUARANTINED] row {row_num:03d} | {cat_id} ({chem_name}) -> {code} [{rule}] | {detail}"
        )

    try:
        rows_list = list(reader)
    except csv.Error as exc:
        raise ValueError(f"Malformed or oversized CSV field: {exc}") from exc

    for idx, row in enumerate(rows_list, start=1):
        cur_inchikey = None
        if not any(v is not None and str(v).strip() for v in row.values()):
            continue
        total_rows += 1

        raw_cat_id = _pick_column(row, ("catalog_id", "compound_id", "id"), default=f"ROW_{idx:04d}")
        cat_id = raw_cat_id
        if cat_id in used_catalog_ids:
            cat_id = f"{raw_cat_id}_R{idx:03d}"
        used_catalog_ids.add(cat_id)
        chem_name = re.sub(r"[\r\n]+", " ", _pick_column(row, ("chemical_name", "name", "compound_name"), default=f"Compound {idx}")).strip()
        raw_smiles = _pick_column(row, ("smiles", "canonical_smiles", "raw_smiles"), default="")
        raw_cas = _pick_column(row, ("cas_number", "cas", "cas_rn"), default="")
        cas_val = raw_cas if (raw_cas and is_valid_cas_number(raw_cas)) else None
        raw_price = _pick_column(row, ("price_usd_per_100g", "price_usd", "price"), default="")

        price_val: float | None = None
        if raw_price:
            try:
                parsed_price = float(raw_price)
                if math.isfinite(parsed_price) and parsed_price >= 0.0:
                    price_val = round(parsed_price, 2)
            except ValueError:
                price_val = None

        if not raw_smiles:
            record_quarantine(
                idx,
                cat_id,
                chem_name,
                raw_smiles,
                None,
                "INVALID_SMILES",
                "Missing SMILES string in row.",
                "RDKit:MolFromSmiles",
            )
            continue

        if len(raw_smiles) > 500:
            record_quarantine(
                idx,
                cat_id,
                chem_name,
                raw_smiles[:120] + "...",
                None,
                "TOO_LARGE",
                f"SMILES length ({len(raw_smiles)} chars) exceeds 500-character safety cap.",
                "VCW:MaxSmilesLength",
            )
            continue

        if any(ch.isspace() for ch in raw_smiles):
            record_quarantine(
                idx,
                cat_id,
                chem_name,
                raw_smiles,
                None,
                "INVALID_SMILES",
                "SMILES contains internal whitespace or multiple space-separated tokens.",
                "VCW:SingleTokenSmiles",
            )
            continue

        mol = Chem.MolFromSmiles(raw_smiles)
        if mol is None or mol.GetNumAtoms() == 0:
            record_quarantine(
                idx,
                cat_id,
                chem_name,
                raw_smiles,
                None,
                "INVALID_SMILES",
                "Unparseable or valence-corrupted SMILES token.",
                "RDKit:MolFromSmiles",
            )
            continue

        heavy_count = int(mol.GetNumHeavyAtoms())
        if heavy_count < 1:
            record_quarantine(
                idx,
                cat_id,
                chem_name,
                raw_smiles,
                None,
                "INVALID_SMILES",
                "Contains no heavy atoms; submit organic solutes with at least 1 heavy atom.",
                "VCW:MinHeavyAtoms",
            )
            continue
        if heavy_count > 100:
            record_quarantine(
                idx,
                cat_id,
                chem_name,
                raw_smiles,
                None,
                "TOO_LARGE",
                f"Heavy atom count ({heavy_count}) exceeds the 100 heavy-atom safety limit.",
                "VCW:MaxHeavyAtoms",
            )
            continue

        mol = normalize_dipolar_sulfoxides(mol)
        input_has_aldehyde_or_enol = bool(
            (_ALDEHYDE_SMARTS is not None and mol.HasSubstructMatch(_ALDEHYDE_SMARTS))
            or (_TERMINAL_ENOL_SMARTS is not None and mol.HasSubstructMatch(_TERMINAL_ENOL_SMARTS))
        )
        if (
            not input_has_aldehyde_or_enol
            and len(Chem.GetMolFrags(mol)) == 1
            and Chem.GetFormalCharge(mol) == 0
            and not any(a.GetNumRadicalElectrons() > 0 for a in mol.GetAtoms())
            and all(int(a.GetAtomicNum()) in _ALLOWED_ATOMIC_NUMS for a in mol.GetAtoms())
        ):
            try:
                mol = tautomer_enum.Canonicalize(mol)
            except Exception:
                pass

        canonical_smiles = Chem.MolToSmiles(mol, canonical=True)
        try:
            inchikey = Chem.MolToInchiKey(mol) or f"SMI-{sha256_text(canonical_smiles)[:20]}"
        except Exception:
            inchikey = f"SMI-{sha256_text(canonical_smiles)[:20]}"
        cur_inchikey = inchikey

        # Step 1: Deduplicate identical molecular graphs across vendor synonyms
        if canonical_smiles in seen_smiles or inchikey in seen_inchikeys:
            first_id = seen_smiles.get(canonical_smiles) or seen_inchikeys.get(inchikey, "earlier_row")
            prior_quarantine = quarantined_by_smiles.get(canonical_smiles) or quarantined_by_ik.get(inchikey)
            dup_detail = (
                f"Identical canonical structure already quarantined under {first_id} ({prior_quarantine})."
                if prior_quarantine
                else f"Identical canonical structure already retained under {first_id}."
            )
            record_quarantine(
                idx,
                cat_id,
                chem_name,
                raw_smiles,
                canonical_smiles,
                "DUPLICATE_STRUCTURE",
                dup_detail,
                "CanonicalSMILES+InChIKey",
            )
            quarantined_by_ik.setdefault(inchikey, "DUPLICATE_STRUCTURE")
            continue

        seen_smiles[canonical_smiles] = cat_id
        seen_inchikeys[inchikey] = cat_id

        # Step 1b: Quarantine multi-component salts/mixtures and open-shell or net-charged ions
        if "." in canonical_smiles or len(Chem.GetMolFrags(mol)) > 1:
            record_quarantine(
                idx,
                cat_id,
                chem_name,
                raw_smiles,
                canonical_smiles,
                "SALT_OR_MIXTURE",
                "Contains disconnected counterions or multi-fragment mixture; submit single neutral solutes.",
                "RDKit:GetMolFrags",
            )
            continue

        if Chem.GetFormalCharge(mol) != 0 or any(a.GetNumRadicalElectrons() > 0 for a in mol.GetAtoms()):
            record_quarantine(
                idx,
                cat_id,
                chem_name,
                raw_smiles,
                canonical_smiles,
                "CHARGED_OR_RADICAL_SPECIES",
                "Contains net formal charge or unpaired radical electrons outside neutral solute scope.",
                "RDKit:FormalCharge+Radicals",
            )
            continue

        bad_elements = sorted({a.GetSymbol() for a in mol.GetAtoms() if a.GetAtomicNum() not in _ALLOWED_ATOMIC_NUMS})
        if bad_elements:
            record_quarantine(
                idx,
                cat_id,
                chem_name,
                raw_smiles,
                canonical_smiles,
                "DISALLOWED_ELEMENT",
                f"Contains element(s) outside organic solute allow-list (C,H,N,O,S,P,F,Cl,Br,I): {', '.join(bad_elements)}.",
                "ElementAllowList",
            )
            continue

        # Step 2: Screen reactive hazards and PAINS alerts before descriptor gating
        if _PEROXIDE_SMARTS is not None and mol.HasSubstructMatch(_PEROXIDE_SMARTS):
            record_quarantine(
                idx,
                cat_id,
                chem_name,
                raw_smiles,
                canonical_smiles,
                "REACTIVE_PEROXIDE",
                "Contains O-O peroxide bond prone to radical oxidation in cells.",
                "SMARTS:OO",
            )
            continue

        if _EPOXIDE_SMARTS is not None and mol.HasSubstructMatch(_EPOXIDE_SMARTS):
            record_quarantine(
                idx,
                cat_id,
                chem_name,
                raw_smiles,
                canonical_smiles,
                "REACTIVE_EPOXIDE",
                "Contains strained three-membered epoxide ring (alkylating hazard).",
                "SMARTS:C1OC1",
            )
            continue

        if _AZIRIDINE_SMARTS is not None and mol.HasSubstructMatch(_AZIRIDINE_SMARTS):
            record_quarantine(
                idx,
                cat_id,
                chem_name,
                raw_smiles,
                canonical_smiles,
                "REACTIVE_AZIRIDINE",
                "Contains strained three-membered aziridine ring (alkylating hazard).",
                "SMARTS:[NX3]1[CX4][CX4]1",
            )
            continue

        if _THIIRANE_SMARTS is not None and mol.HasSubstructMatch(_THIIRANE_SMARTS):
            record_quarantine(
                idx,
                cat_id,
                chem_name,
                raw_smiles,
                canonical_smiles,
                "REACTIVE_THIIRANE",
                "Contains strained three-membered thiirane ring (alkylating hazard).",
                "SMARTS:[SX2]1[CX4][CX4]1",
            )
            continue

        if _ACYL_HALIDE_SMARTS is not None and mol.HasSubstructMatch(_ACYL_HALIDE_SMARTS):
            record_quarantine(
                idx,
                cat_id,
                chem_name,
                raw_smiles,
                canonical_smiles,
                "REACTIVE_ACYL_HALIDE",
                "Contains reactive acyl halide group that hydrolyzes exothermically.",
                "SMARTS:[CX3](=O)[F,Cl,Br,I]",
            )
            continue

        if (
            input_has_aldehyde_or_enol
            or (_ALDEHYDE_SMARTS is not None and mol.HasSubstructMatch(_ALDEHYDE_SMARTS))
            or (_TERMINAL_ENOL_SMARTS is not None and mol.HasSubstructMatch(_TERMINAL_ENOL_SMARTS))
        ):
            record_quarantine(
                idx,
                cat_id,
                chem_name,
                raw_smiles,
                canonical_smiles,
                "REACTIVE_ALDEHYDE",
                "Contains free aldehyde group prone to Schiff-base protein cross-linking in cells.",
                "SMARTS:[CX3]=[OX1] aldehyde",
            )
            quarantined_by_ik.setdefault(inchikey, "REACTIVE_ALDEHYDE")
            continue

        if _MICHAEL_ACCEPTOR_SMARTS is not None and mol.HasSubstructMatch(_MICHAEL_ACCEPTOR_SMARTS):
            record_quarantine(
                idx,
                cat_id,
                chem_name,
                raw_smiles,
                canonical_smiles,
                "REACTIVE_MICHAEL_ACCEPTOR",
                "Contains conjugated alpha,beta-unsaturated carbonyl Michael acceptor electrophile.",
                "SMARTS:[CX3]=[CX3][CX3]=[OX1]",
            )
            continue

        if _PRIMARY_ALKYL_HALIDE_SMARTS is not None and mol.HasSubstructMatch(_PRIMARY_ALKYL_HALIDE_SMARTS):
            record_quarantine(
                idx,
                cat_id,
                chem_name,
                raw_smiles,
                canonical_smiles,
                "REACTIVE_ALKYL_HALIDE",
                "Contains primary alkyl halide leaving group (SN2 alkylating hazard).",
                "SMARTS:[CH2X4,CH3X4][Cl,Br,I]",
            )
            continue

        if _ANHYDRIDE_SMARTS is not None and mol.HasSubstructMatch(_ANHYDRIDE_SMARTS):
            record_quarantine(
                idx,
                cat_id,
                chem_name,
                raw_smiles,
                canonical_smiles,
                "REACTIVE_ANHYDRIDE",
                "Contains reactive acid anhydride acylating group.",
                "SMARTS:[CX3](=O)[OX2][CX3](=O)",
            )
            continue

        if _ISOCYANATE_SMARTS is not None and mol.HasSubstructMatch(_ISOCYANATE_SMARTS):
            record_quarantine(
                idx,
                cat_id,
                chem_name,
                raw_smiles,
                canonical_smiles,
                "REACTIVE_ISOCYANATE",
                "Contains reactive isocyanate or isothiocyanate electrophile.",
                "SMARTS:[NX2]=[CX2]=[OX1,SX1]",
            )
            continue

        pains_match = pains_catalog.GetFirstMatch(mol)
        if pains_match is not None:
            alert_name = pains_match.GetDescription() or "PAINS substructure"
            record_quarantine(
                idx,
                cat_id,
                chem_name,
                raw_smiles,
                canonical_smiles,
                "PAINS_ALERT",
                f"Matched pan-assay interference motif ({alert_name}).",
                f"PAINS:{alert_name}",
            )
            continue

        # Step 3: Compute physicochemical descriptors and classify cryoprotectant role
        mw = float(Descriptors.MolWt(mol))
        logp = float(Descriptors.MolLogP(mol))
        tpsa = float(Descriptors.TPSA(mol))
        hbd = int(rdMolDescriptors.CalcNumHBD(mol))
        hba = int(rdMolDescriptors.CalcNumHBA(mol))
        rot_bonds = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
        heavy_atoms = int(mol.GetNumHeavyAtoms())

        is_penetrating = (
            mw < max_penetrating_mw
            and logp < max_penetrating_logp
            and (hbd + hba) >= min_h_bonds
        )
        is_extracellular = (
            max_penetrating_mw <= mw <= max_extracellular_mw
            and logp <= -1.0
            and tpsa >= 90.0
        )

        if is_penetrating:
            role = "penetrating_solute"
            penetrating_count += 1
        elif is_extracellular:
            role = "extracellular_protectant"
            extracellular_count += 1
        else:
            record_quarantine(
                idx,
                cat_id,
                chem_name,
                raw_smiles,
                canonical_smiles,
                "OUTSIDE_CPA_WINDOW",
                (
                    f"Outside penetrating and extracellular bounds "
                    f"(MW={mw:.1f}, LogP={logp:.2f}, TPSA={tpsa:.1f}, HBD+HBA={hbd + hba})."
                ),
                "CPA_Property_Window",
            )
            continue

        candidate = CuratedCandidate(
            catalog_id=cat_id,
            chemical_name=chem_name,
            cas_number=cas_val,
            input_smiles=raw_smiles,
            canonical_smiles=canonical_smiles,
            inchikey=inchikey,
            cryo_role=role,
            mw=round(mw, 2),
            logp=round(logp, 3),
            tpsa=round(tpsa, 2),
            hbd=hbd,
            hba=hba,
            rotatable_bonds=rot_bonds,
            heavy_atoms=heavy_atoms,
            price_usd_per_100g=price_val,
            svg_2d=_render_molecule_svg(mol),
            data_origin=DataOrigin.computed_rdkit,
        )
        candidates.append(candidate.model_dump(mode="json"))
        console_lines.append(
            f"[RETAINED]    row {idx:03d} | {cat_id} ({chem_name}) -> {role} | "
            f"SMILES={canonical_smiles} | InChIKey={inchikey} | "
            f"MW={mw:.2f} LogP={logp:.3f} HBD/HBA={hbd}/{hba} TPSA={tpsa:.1f}"
        )

    clean_buf = io.StringIO()
    clean_fields = [
        "catalog_id",
        "chemical_name",
        "cas_number",
        "canonical_smiles",
        "inchikey",
        "cryo_role",
        "mw",
        "logp",
        "tpsa",
        "hbd",
        "hba",
        "rotatable_bonds",
        "heavy_atoms",
        "price_usd_per_100g",
        "data_origin",
    ]
    clean_writer = csv.DictWriter(clean_buf, fieldnames=clean_fields, lineterminator="\n")
    clean_writer.writeheader()
    for cand in candidates:
        clean_writer.writerow(
            {k: ("" if cand.get(k) is None else _sanitize_csv_cell(cand.get(k, ""))) for k in clean_fields}
        )

    quar_buf = io.StringIO()
    quar_fields = [
        "row_number",
        "catalog_id",
        "chemical_name",
        "raw_smiles",
        "canonical_smiles",
        "reason_code",
        "reason_detail",
        "matched_rule",
    ]
    quar_writer = csv.DictWriter(quar_buf, fieldnames=quar_fields, lineterminator="\n")
    quar_writer.writeheader()
    for qrow in quarantined:
        quar_writer.writerow({k: _sanitize_csv_cell(qrow.get(k, "")) for k in quar_fields})

    console_lines.append(
        f"=== Summary: {len(candidates)}/{total_rows} retained "
        f"({penetrating_count} penetrating, {extracellular_count} extracellular), "
        f"{len(quarantined)} quarantined ==="
    )

    return {
        "input_sha256": input_sha256,
        "total_rows": total_rows,
        "candidates": candidates,
        "quarantined": quarantined,
        "clean_csv": clean_buf.getvalue(),
        "quarantined_csv": quar_buf.getvalue(),
        "console_log": "\n".join(console_lines),
        "summary": {
            "total_rows": total_rows,
            "retained_count": len(candidates),
            "penetrating_count": penetrating_count,
            "extracellular_count": extracellular_count,
            "quarantined_count": len(quarantined),
            "quarantine_breakdown": reason_counts,
            "data_origin": DataOrigin.computed_rdkit.value,
        },
    }


def _main(argv: Sequence[str] | None = None) -> int:
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Run Stage 1 RDKit catalog curation on a vendor CSV.")
    parser.add_argument(
        "csv_path",
        nargs="?",
        default=str(DATA_DIR / "pubchem_cryo_benchmark.csv"),
        help="Path to input catalog CSV.",
    )
    parser.add_argument("--json", action="store_true", help="Print full JSON summary.")
    args = parser.parse_args(argv)

    out = curate_catalog_csv(Path(args.csv_path).read_text(encoding="utf-8"))
    if args.json:
        slim = {
            "total_rows": out["total_rows"],
            "summary": out["summary"],
            "candidates": [{k: v for k, v in c.items() if k != "svg_2d"} for c in out["candidates"]],
            "quarantined": out["quarantined"],
        }
        print(json.dumps(slim, indent=2))
    else:
        s = out["summary"]
        print(
            f"Stage 1 complete: {s['retained_count']}/{s['total_rows']} retained "
            f"({s['penetrating_count']} penetrating, {s['extracellular_count']} extracellular), "
            f"{s['quarantined_count']} quarantined."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
