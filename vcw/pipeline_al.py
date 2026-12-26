# Copyright 2026 Sujal Gupta
# SPDX-License-Identifier: AGPL-3.0-only (see LICENSE)

"""Stage 4 recipe and plate script: multi-component 100 wt% formulation generator and assay feedback model.

The literature seed in data/literature_vitrification.csv holds only values read in the cited papers.
Rows given in % w/w calibrate the baseline pre-lab prior. Rows published in molar or w/v units are kept
separate because converting them to wt% would need solution densities the sources do not give.
"""

from __future__ import annotations

import contextlib
import csv
from functools import lru_cache
import io
import json
import math
import os
import re
import tempfile
import warnings
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import lightgbm as lgb
import numpy as np
from pydantic import ValidationError as PydanticValidationError
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from scipy.interpolate import PchipInterpolator
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from vcw import cosmo_sac
from vcw.schemas import (
    DataOrigin,
    ExtraSoluteSlot,
    FormulationRecord,
    PlateWellRecommendation,
    VitrificationState,
    validate_mass_balance_wt_pct,
)
from vcw.stage3_gromacs import compute_mixture_rheology_and_tg
from vcw.system_preflight import resolve_data_dir

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = resolve_data_dir(PACKAGE_ROOT)
LITERATURE_CSV_PATH = DATA_DIR / "literature_vitrification.csv"
DEMO_CATALOG_CSV_PATH = DATA_DIR / "demo_vendor_catalog.csv"
SAMPLE_UPLOAD_CSV_PATH = DATA_DIR / "sample_96well_upload.csv"
HOPKINS_CWR_CSV_PATH = DATA_DIR / "hopkins2012_cwr_benchmark.csv"
MAX_UPLOADED_PLATE_ROWS = 2000

# Canonical solute SMILES lookup used when uploaded wet-lab CSVs supply names without SMILES
KNOWN_SOLUTE_SMILES: dict[str, str] = {
    "dmso": "CS(C)=O",
    "dimethyl sulfoxide": "CS(C)=O",
    "ethylene glycol": "OCCO",
    "1,2-ethanediol": "OCCO",
    "1-2-ethanediol": "OCCO",
    "propylene glycol": "CC(O)CO",
    "glycerol": "OCC(O)CO",
    "3-methoxy-1-2-propanediol": "COCC(O)CO",
    "3-methoxy-1,2-propanediol": "COCC(O)CO",
    "1-3-propanediol": "OCCCO",
    "1,3-propanediol": "OCCCO",
    "2,3-butanediol": "CC(O)C(C)O",
    "1,2-butanediol": "CCC(O)CO",
    "diethylene glycol": "OCCOCCO",
    "triethylene glycol": "OCCOCCOCCO",
    "tetraethylene glycol": "OCCOCCOCCOCCO",
    "peg 200": "OCCOCCOCCOCCO",
    "peg-200": "OCCOCCOCCOCCO",
    "2-methoxyethanol": "COCCO",
    "formamide": "NC=O",
    "n-methylformamide": "CNC=O",
    "n,n-dimethylformamide": "CN(C)C=O",
    "acetamide": "CC(N)=O",
    "n,n-dimethylacetamide": "CC(=O)N(C)C",
    "2-pyrrolidone": "O=C1CCCN1",
    "n-methyl-2-pyrrolidone": "CN1CCCC1=O",
    "sulfolane": "O=S1(=O)CCCC1",
    "ethanol": "CCO",
    "methanol": "CO",
    "urea": "NC(N)=O",
    "trehalose": "OC[C@H]1O[C@H](O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O",
    "d-(+)-trehalose": "OC[C@H]1O[C@H](O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O",
    "sucrose": "OC[C@H]1O[C@@](CO)(O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@@H](O)[C@@H]1O",
    "d-sorbitol": "OC[C@@H](O)[C@@H](O)[C@H](O)[C@@H](O)CO",
    "sorbitol": "OC[C@@H](O)[C@@H](O)[C@H](O)[C@@H](O)CO",
    "d-raffinose": "OC[C@H]1O[C@H](OC[C@H]2O[C@H](O[C@]3(CO)O[C@H](CO)[C@@H](O)[C@@H]3O)[C@H](O)[C@@H](O)[C@@H]2O)[C@H](O)[C@@H](O)[C@H]1O",
    "raffinose": "OC[C@H]1O[C@H](OC[C@H]2O[C@H](O[C@]3(CO)O[C@H](CO)[C@@H](O)[C@@H]3O)[C@H](O)[C@@H](O)[C@@H]2O)[C@H](O)[C@@H](O)[C@H]1O",
    "none": "",
    "": "",
}

_AMIDE_SMARTS = Chem.MolFromSmarts("[CX3](=O)[NX3]")
_EXTRA_WT_COL_RE = re.compile(
    r"^(penetrating_cpa|amide_modulator|extracellular_sugar)_(?:[2-9]|1[0-2])_wt_pct$"
)
_ANY_INDEXED_PCT_COL_RE = re.compile(
    r"^(penetrating_cpa|amide_modulator|extracellular_sugar)_(\d+)_(?:wt_)?pct$"
)
_EXTRA_SLOT_PREFIX_MAP: tuple[tuple[str, str], ...] = (
    ("penetrating_cpa", "penetrating"),
    ("amide_modulator", "amide"),
    ("extracellular_sugar", "sugar"),
)

# Cross-validation is only reported when the training set can support it
MIN_CV_ROWS = 20
MIN_CV_ROWS_PER_CLASS = 2
# The viability model needs at least this many rows that carry a measured viability_pct
MIN_VIABILITY_ROWS = 4

# Canonical physical state probability cutoffs shared by backend, plate CSV, and frontend preview
GLASS_PROB_MIN = 0.65
HAZE_PROB_MIN = 0.38


def classify_predicted_state(prob: float) -> str:
    """Map predicted vitrification probability onto discrete physical states (glass, haze, ice)."""
    val = float(prob)
    if val >= GLASS_PROB_MIN:
        return "glass"
    if val >= HAZE_PROB_MIN:
        return "haze"
    return "ice"

# Unit labels accepted as weight percent in uploaded plates and in the literature file
_WT_PCT_UNIT_LABELS = {"", "% w/w", "%w/w", "w/w", "wt%", "wt %", "weight %"}

# Literature columns copied onto each record so the UI can show provenance next to every number
_PASSTHROUGH_TEXT_FIELDS = (
    "formulation_name",
    "units",
    "composition_as_published",
    "cooling_rate_as_published",
    "properties_as_published",
    "cell_type",
    "assay",
    "source_url",
    "source_note",
    "note",
)
_PASSTHROUGH_FLOAT_FIELDS = ("critical_cooling_rate_c_min", "critical_warming_rate_c_min")


def load_demo_vendor_catalog_csv() -> str:
    """Return the built-in 22-compound vendor catalog CSV text."""
    return DEMO_CATALOG_CSV_PATH.read_text(encoding="utf-8")


def load_sample_96well_upload_csv() -> str:
    """Return the example plate CSV. Its values are illustrative and show the input format only."""
    return SAMPLE_UPLOAD_CSV_PATH.read_text(encoding="utf-8")


@lru_cache(maxsize=2048)
def _solute_descriptors(smiles: str) -> tuple[float, float, float, int]:
    """Compute and cache (MW, LogP, TPSA, HBD+HBA) for a solute SMILES string."""
    clean = smiles.strip()
    if not clean:
        return (18.015, -0.8, 0.0, 0)
    mol = Chem.MolFromSmiles(clean)
    if mol is None:
        return (90.0, -0.5, 40.0, 2)
    mw = float(Descriptors.MolWt(mol))
    logp = float(Descriptors.MolLogP(mol))
    tpsa = float(Descriptors.TPSA(mol))
    hb = int(rdMolDescriptors.CalcNumHBD(mol) + rdMolDescriptors.CalcNumHBA(mol))
    return (mw, logp, tpsa, hb)


def _infer_solute_role(smiles: str) -> str:
    """Classify an active solute as penetrating, amide, or sugar from its canonical structure."""
    clean = str(smiles or "").strip()
    if not clean:
        return "penetrating"
    mol = Chem.MolFromSmiles(clean)
    if mol is None or mol.GetNumAtoms() == 0:
        return "penetrating"
    mw, _, tpsa, _ = _solute_descriptors(clean)
    if mw > 180.0 or tpsa >= 95.0:
        return "sugar"
    if _AMIDE_SMARTS is not None and mol.HasSubstructMatch(_AMIDE_SMARTS):
        return "amide"
    return "penetrating"


def _normalize_extra_role(raw_role: Any, smiles: str) -> str:
    role_s = str(raw_role or "").strip().lower()
    if role_s in {"penetrating", "penetrating_cpa", "cpa", "diol"}:
        return "penetrating"
    if role_s in {"amide", "amide_modulator"}:
        return "amide"
    if role_s in {"sugar", "extracellular", "extracellular_sugar", "extracellular_protectant"}:
        return "sugar"
    return _infer_solute_role(smiles)


def _iter_row_solutes(row: Mapping[str, Any]) -> list[tuple[str, str, str, float]]:
    """Yield active (role, name, smiles, wt_pct) across the 3 primary slots and optional extra_solutes."""
    out: list[tuple[str, str, str, float]] = []
    primary = (
        ("penetrating", "penetrating_cpa_name", "penetrating_cpa_smiles", "penetrating_cpa_pct"),
        ("amide", "amide_modulator_name", "amide_modulator_smiles", "amide_modulator_pct"),
        ("sugar", "extracellular_sugar_name", "extracellular_sugar_smiles", "extracellular_sugar_pct"),
    )
    for role, nm_col, sm_col, pct_col in primary:
        pct = float(row.get(pct_col) or 0.0)
        if pct <= 1e-6:
            continue
        nm = str(row.get(nm_col) or "").strip()
        sm = str(row.get(sm_col) or "").strip()
        out.append((role, nm, sm, pct))

    raw_extras = row.get("extra_solutes") or ()
    for item in raw_extras:
        if hasattr(item, "model_dump"):
            d = item.model_dump()
        elif isinstance(item, Mapping):
            d = item
        else:
            continue
        pct = float(d.get("pct") or 0.0)
        if pct <= 1e-6:
            continue
        nm = str(d.get("name") or "").strip()
        sm = str(d.get("smiles") or "").strip()
        role = _normalize_extra_role(d.get("role"), sm)
        out.append((role, nm, sm, pct))
    return out


def _resolve_smiles(name: str, explicit_smiles: str = "", *, strict: bool = False) -> str:
    """Resolve canonical SMILES from explicit input or known cryoprotectant names."""
    from vcw.stage1_curation import normalize_dipolar_sulfoxides

    if explicit_smiles.strip():
        clean_exp = explicit_smiles.strip()
        if len(clean_exp) > 500:
            raise ValueError(f"SMILES length exceeds 500 characters for solute {name!r}.")
        if any(ch.isspace() for ch in clean_exp):
            if strict:
                raise ValueError(f"SMILES for solute {name!r} contains internal whitespace or multiple tokens.")
            return KNOWN_SOLUTE_SMILES.get(name.strip().lower(), "")
        mol = Chem.MolFromSmiles(clean_exp)
        if mol is not None and mol.GetNumAtoms() > 0:
            if int(mol.GetNumHeavyAtoms()) > 100:
                raise ValueError(f"Solute {name!r} has {mol.GetNumHeavyAtoms()} heavy atoms (limit is 100).")
            mol = normalize_dipolar_sulfoxides(mol)
            return Chem.MolToSmiles(mol, canonical=True)
        if strict:
            raise ValueError(f"Invalid SMILES {explicit_smiles!r} for solute {name!r}.")
    return KNOWN_SOLUTE_SMILES.get(name.strip().lower(), "")


def _format_pydantic_validation_error(exc: PydanticValidationError) -> str:
    msgs: list[str] = []
    for err in exc.errors():
        loc_txt = ".".join(str(x) for x in err.get("loc", ()) if x is not None)
        msg_txt = str(err.get("msg") or "Invalid formulation value.")
        msgs.append(f"{loc_txt}: {msg_txt}" if loc_txt else msg_txt)
    return "; ".join(msgs) if msgs else "Formulation validation failed."


def _pick_val(row: dict[str, str], keys: Sequence[str], default: str = "") -> str:
    for key in keys:
        if key in row and row[key] != "":
            return row[key]
    for key in keys:
        if key in row:
            return row[key]
    return default


def _parse_float(raw: str, field_name: str, row_id: str, allow_blank: bool = False) -> float | None:
    text = raw.strip()
    if text == "":
        if allow_blank:
            return None
        raise ValueError(f"Row '{row_id}' is missing required numeric field '{field_name}'.")
    try:
        val = float(text)
    except ValueError as exc:
        raise ValueError(f"Row '{row_id}' has non-numeric '{field_name}': {raw!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"Row '{row_id}' has non-finite '{field_name}': {raw!r}")
    return val


def _is_false_flag(raw: str) -> bool:
    return raw.strip().lower() in {"false", "no", "0", "n"}


def parse_formulation_csv(csv_text: str, origin: DataOrigin) -> tuple[list[dict[str, Any]], int]:
    """Parse and validate a literature or wet-lab formulation CSV, returning active wt% rows and masked empty count.

    Rows flagged in_wt_pct_model=false (published in molar or w/v units) are skipped here; they are
    loaded for display by load_literature_table().
    """
    if not isinstance(csv_text, str) or not csv_text.strip():
        raise ValueError("Formulation CSV text is empty.")

    reader = csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff")))
    if not reader.fieldnames:
        raise ValueError("Formulation CSV header row is missing.")

    known_wt_cols = {
        "penetrating_cpa_wt_pct",
        "amide_modulator_wt_pct",
        "extracellular_sugar_wt_pct",
        "water_wt_pct",
        "total_wt_pct",
        "total_cpa_wt_pct",
        "total_solute_wt_pct",
    }
    unknown_wt_cols = [
        str(fn).strip()
        for fn in reader.fieldnames
        if fn is not None
        and (
            (
                str(fn).strip().lower().endswith("_wt_pct")
                and str(fn).strip().lower() not in known_wt_cols
                and not _EXTRA_WT_COL_RE.match(str(fn).strip().lower())
            )
            or (
                (m_idx := _ANY_INDEXED_PCT_COL_RE.match(str(fn).strip().lower())) is not None
                and not (2 <= int(m_idx.group(2)) <= 12)
            )
        )
    ]
    if unknown_wt_cols:
        raise ValueError(
            f"Unsupported weight-percent column(s): {', '.join(unknown_wt_cols)}. "
            "Map solutes into penetrating_cpa_pct, amide_modulator_pct, extracellular_sugar_pct, "
            "indexed multi-solute columns (slots 2..12, e.g. penetrating_cpa_2_pct), extra_solutes, and water_pct."
        )

    known_name_examples = ", ".join(
        sorted({k for k in KNOWN_SOLUTE_SMILES if k and k != "none"})[:10]
    )
    active_records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    empty_masked = 0
    row_count = 0

    for idx, raw_row in enumerate(reader, start=1):
        if not any(v is not None and str(v).strip() for v in raw_row.values()):
            continue
        row_count += 1
        if row_count > MAX_UPLOADED_PLATE_ROWS:
            raise ValueError(
                f"Uploaded plate CSV exceeds the maximum of {MAX_UPLOADED_PLATE_ROWS} rows."
            )
        row = {str(k).strip().lower(): ("" if v is None else str(v).strip()) for k, v in raw_row.items() if k is not None}

        rec_id = _pick_val(row, ("well_id", "record_id", "recipe_id", "id"), default=f"ROW_{idx:03d}")
        if rec_id in seen_ids:
            raise ValueError(f"Duplicate well/record ID {rec_id!r} in formulation CSV.")
        seen_ids.add(rec_id)

        # Rows published in molar or w/v units stay out of the wt% mass-balance model
        if _is_false_flag(row.get("in_wt_pct_model", "")):
            continue
        units_raw = row.get("units", "")
        if units_raw.strip().lower() not in _WT_PCT_UNIT_LABELS:
            raise ValueError(
                f"Row '{rec_id}' has units {units_raw!r}; the model accepts weight percent (% w/w) only."
            )

        raw_state = _pick_val(row, ("state", "vitrification_state", "outcome"), default="").lower()
        if not raw_state:
            raise ValueError(
                f"Row '{rec_id}' is missing a measured 'state' column value; expected one of glass, haze, ice, empty."
            )
        if raw_state not in {"glass", "haze", "ice", "empty"}:
            raise ValueError(
                f"Row '{rec_id}' has invalid state {raw_state!r}; expected one of glass, haze, ice, empty."
            )

        pen_name_raw = _pick_val(row, ("penetrating_cpa_name", "penetrating_name", "cpa_name"), default="")
        amide_name_raw = _pick_val(row, ("amide_modulator_name", "amide_name"), default="")
        sugar_name_raw = _pick_val(row, ("extracellular_sugar_name", "sugar_name"), default="")
        pen_smi_raw = _pick_val(row, ("penetrating_cpa_smiles",), "")
        amide_smi_raw = _pick_val(row, ("amide_modulator_smiles",), "")
        sugar_smi_raw = _pick_val(row, ("extracellular_sugar_smiles",), "")

        is_empty = raw_state == "empty"
        pen_pct = _parse_float(
            _pick_val(row, ("penetrating_cpa_pct", "penetrating_pct", "diol_pct", "cpa_pct"), default="0.0"),
            "penetrating_cpa_pct",
            rec_id,
            allow_blank=is_empty,
        ) or 0.0
        amide_pct = _parse_float(
            _pick_val(row, ("amide_modulator_pct", "amide_pct", "amide_detox_pct"), default="0.0"),
            "amide_modulator_pct",
            rec_id,
            allow_blank=is_empty,
        ) or 0.0
        sugar_pct = _parse_float(
            _pick_val(row, ("extracellular_sugar_pct", "sugar_pct", "trehalose_sugar_pct"), default="0.0"),
            "extracellular_sugar_pct",
            rec_id,
            allow_blank=is_empty,
        ) or 0.0
        water_pct = _parse_float(
            _pick_val(row, ("water_pct", "water_wt_pct"), default="0.0" if is_empty else ""),
            "water_pct",
            rec_id,
            allow_blank=is_empty,
        )
        if water_pct is None:
            water_pct = 0.0

        def _validate_csv_slot(
            slot_label: str, raw_nm: str, raw_sm: str, pct_v: float
        ) -> tuple[str, str]:
            clean_nm = raw_nm.strip()
            clean_sm = raw_sm.strip()
            if pct_v < 0.0 or pct_v > 100.0:
                raise ValueError(
                    f"Row '{rec_id}': {slot_label}_pct ({pct_v}) must lie between 0.0 and 100.0."
                )
            if pct_v <= 1e-6:
                if clean_sm:
                    _resolve_smiles(clean_nm or "None", clean_sm, strict=True)
                return (clean_nm if clean_nm else "None"), (
                    _resolve_smiles(clean_nm or "None", clean_sm, strict=True) if clean_sm else ""
                )
            if not is_empty and (not clean_nm or clean_nm.lower() == "none") and not clean_sm:
                raise ValueError(
                    f"Row '{rec_id}': {slot_label}_pct ({pct_v}%) > 0 requires a solute name or SMILES column."
                )
            resolved_sm = _resolve_smiles(clean_nm, clean_sm, strict=True)
            if not is_empty and not resolved_sm:
                raise ValueError(
                    f"Row '{rec_id}': unknown solute {clean_nm!r} in {slot_label} without valid SMILES. "
                    f"Provide a SMILES column or use a known name (e.g. {known_name_examples})."
                )
            return (clean_nm if clean_nm and clean_nm.lower() != "none" else resolved_sm), resolved_sm

        def _build_extra_slot(ex_nm: str, ex_sm: str, ex_pct: float, ex_role: str) -> ExtraSoluteSlot:
            try:
                return ExtraSoluteSlot(name=ex_nm, smiles=ex_sm, pct=ex_pct, role=ex_role)  # type: ignore[arg-type]
            except PydanticValidationError as exc:
                raise ValueError(f"Row '{rec_id}': {_format_pydantic_validation_error(exc)}") from exc

        pen_name, pen_smi = _validate_csv_slot("penetrating_cpa", pen_name_raw, pen_smi_raw, pen_pct)
        amide_name, amide_smi = _validate_csv_slot("amide_modulator", amide_name_raw, amide_smi_raw, amide_pct)
        sugar_name, sugar_smi = _validate_csv_slot("extracellular_sugar", sugar_name_raw, sugar_smi_raw, sugar_pct)

        # Optional additional solutes beyond the 3 primary slots (e.g., clinical cocktails DP6, VS55, VMP, M22)
        extra_slots: list[ExtraSoluteSlot] = []
        for col_prefix, role_tag in _EXTRA_SLOT_PREFIX_MAP:
            for slot_num in range(2, 13):
                pct_key_a = f"{col_prefix}_{slot_num}_pct"
                pct_key_b = f"{col_prefix}_{slot_num}_wt_pct"
                if pct_key_a not in row and pct_key_b not in row:
                    continue
                ex_pct_val = _parse_float(
                    _pick_val(row, (pct_key_a, pct_key_b), default="0.0"),
                    pct_key_a,
                    rec_id,
                    allow_blank=True,
                )
                ex_pct_val = 0.0 if ex_pct_val is None else ex_pct_val
                ex_nm_raw = row.get(f"{col_prefix}_{slot_num}_name", "")
                ex_sm_raw = row.get(f"{col_prefix}_{slot_num}_smiles", "")
                ex_nm, ex_sm = _validate_csv_slot(f"{col_prefix}_{slot_num}", ex_nm_raw, ex_sm_raw, ex_pct_val)
                if ex_pct_val > 1e-6:
                    extra_slots.append(_build_extra_slot(ex_nm, ex_sm, ex_pct_val, role_tag))

        raw_extra_col = row.get("extra_solutes", "").strip()
        if raw_extra_col and raw_extra_col.lower() != "none":
            if raw_extra_col.startswith("["):
                try:
                    parsed_json = json.loads(raw_extra_col)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Row '{rec_id}': invalid JSON in extra_solutes column ({exc}).") from exc
                if not isinstance(parsed_json, list):
                    raise ValueError(f"Row '{rec_id}': extra_solutes JSON must be a list of solute objects.")
                for ex_idx, entry in enumerate(parsed_json, start=1):
                    if not isinstance(entry, Mapping):
                        raise ValueError(f"Row '{rec_id}': extra_solutes[{ex_idx - 1}] must be an object.")
                    ex_pct_val = _parse_float(
                        str(entry.get("pct", "0.0")),
                        f"extra_solutes[{ex_idx - 1}].pct",
                        rec_id,
                        allow_blank=False,
                    )
                    ex_pct_val = 0.0 if ex_pct_val is None else ex_pct_val
                    ex_nm_raw = str(entry.get("name") or "")
                    ex_sm_raw = str(entry.get("smiles") or "")
                    ex_nm, ex_sm = _validate_csv_slot(f"extra_solutes[{ex_idx - 1}]", ex_nm_raw, ex_sm_raw, ex_pct_val)
                    if ex_pct_val > 1e-6:
                        ex_role = _normalize_extra_role(entry.get("role"), ex_sm)
                        extra_slots.append(_build_extra_slot(ex_nm, ex_sm, ex_pct_val, ex_role))
            else:
                for ex_idx, token in enumerate(raw_extra_col.split(";"), start=1):
                    tok_s = token.strip()
                    if not tok_s:
                        continue
                    parts = [p.strip() for p in tok_s.split(":")]
                    if len(parts) < 2 or len(parts) > 4:
                        raise ValueError(
                            f"Row '{rec_id}': extra_solutes token {tok_s!r} must use 'Name:pct[:smiles[:role]]' or JSON array syntax."
                        )
                    ex_nm_raw = parts[0]
                    ex_pct_val = _parse_float(parts[1], f"extra_solutes[{ex_idx - 1}].pct", rec_id, allow_blank=False)
                    ex_pct_val = 0.0 if ex_pct_val is None else ex_pct_val
                    ex_sm_raw = parts[2] if len(parts) >= 3 else ""
                    ex_role_raw = parts[3] if len(parts) >= 4 else ""
                    ex_nm, ex_sm = _validate_csv_slot(f"extra_solutes[{ex_idx - 1}]", ex_nm_raw, ex_sm_raw, ex_pct_val)
                    if ex_pct_val > 1e-6:
                        ex_role = _normalize_extra_role(ex_role_raw, ex_sm)
                        extra_slots.append(_build_extra_slot(ex_nm, ex_sm, ex_pct_val, ex_role))

        if len(extra_slots) > 12:
            raise ValueError(f"Row '{rec_id}': at most 12 extra_solutes are supported per formulation.")

        if not is_empty:
            from vcw.stage1_curation import validate_neutral_organic_mol

            seen_row_smiles: dict[str, str] = {}
            all_active_check: list[tuple[str, str, str, float]] = [
                ("penetrating_cpa", pen_name, pen_smi, pen_pct),
                ("amide_modulator", amide_name, amide_smi, amide_pct),
                ("extracellular_sugar", sugar_name, sugar_smi, sugar_pct),
                *((f"extra_solutes[{i}]", ex.name, ex.smiles, ex.pct) for i, ex in enumerate(extra_slots)),
            ]
            for slot_lbl, s_nm, s_sm, s_pct in all_active_check:
                if s_pct <= 1e-6:
                    continue
                m_chk = Chem.MolFromSmiles(s_sm)
                if m_chk is None or m_chk.GetNumAtoms() == 0:
                    raise ValueError(f"Row '{rec_id}': invalid SMILES {s_sm!r} in {slot_lbl}.")
                m_chk = validate_neutral_organic_mol(m_chk, f"Row '{rec_id}' {slot_lbl} ({s_nm})")
                can_s = Chem.MolToSmiles(m_chk, canonical=True)
                if can_s in seen_row_smiles:
                    raise ValueError(
                        f"Row '{rec_id}': duplicate active solute {s_nm!r} ({can_s}) across "
                        f"{seen_row_smiles[can_s]} and {slot_lbl}; combine duplicate wt% into one slot."
                    )
                seen_row_smiles[can_s] = slot_lbl

        # Viability is optional. A blank cell means not measured, never zero.
        viability_val = _parse_float(
            _pick_val(row, ("viability_pct", "cell_viability_pct"), default=""),
            "viability_pct",
            rec_id,
            allow_blank=True,
        )
        cell_type = row.get("cell_type", "").strip()
        assay = row.get("assay", "").strip()
        if (
            origin == DataOrigin.literature_measured
            and viability_val is not None
            and not (cell_type and assay)
        ):
            raise ValueError(
                f"Literature row '{rec_id}' reports viability without the cell type and assay it was measured with."
            )
        tg_val = _parse_float(
            _pick_val(row, ("tg_celsius", "tg_c"), default=""),
            "tg_celsius",
            rec_id,
            allow_blank=True,
        )
        cool_val = _parse_float(
            _pick_val(row, ("cooling_rate_c_min", "cooling_rate"), default=""),
            "cooling_rate_c_min",
            rec_id,
            allow_blank=True,
        )
        if cool_val is not None and cool_val <= 0.0:
            raise ValueError(
                f"Row '{rec_id}' has non-positive cooling_rate_c_min ({cool_val}); cooling rate must be > 0."
            )

        try:
            record = FormulationRecord(
                record_id=rec_id,
                penetrating_cpa_name=pen_name,
                penetrating_cpa_smiles=pen_smi,
                penetrating_cpa_pct=pen_pct,
                amide_modulator_name=amide_name,
                amide_modulator_smiles=amide_smi,
                amide_modulator_pct=amide_pct,
                extracellular_sugar_name=sugar_name,
                extracellular_sugar_smiles=sugar_smi,
                extracellular_sugar_pct=sugar_pct,
                extra_solutes=extra_slots,
                water_pct=water_pct,
                state=VitrificationState(raw_state),
                tg_celsius=tg_val,
                viability_pct=viability_val,
                cooling_rate_c_min=cool_val,
                citation=_pick_val(row, ("citation", "reference"), default="") or None,
                doi=_pick_val(row, ("doi",), default="") or None,
                data_origin=origin,
                **_passthrough_fields(row, rec_id),
            )
        except PydanticValidationError as exc:
            raise ValueError(f"Row '{rec_id}': {_format_pydantic_validation_error(exc)}") from exc

        if record.state == VitrificationState.empty:
            empty_masked += 1
            continue

        active_records.append(record.model_dump(mode="json"))

    if not active_records:
        raise ValueError("No non-empty training rows remain after masking empty control wells.")

    return active_records, empty_masked


def _passthrough_fields(row: dict[str, str], rec_id: str) -> dict[str, Any]:
    """Copy provenance columns that exist in the CSV onto the record (blank text becomes None)."""
    extra: dict[str, Any] = {}
    for key in _PASSTHROUGH_TEXT_FIELDS:
        if key in row:
            extra[key] = row[key].strip() or None
    for key in _PASSTHROUGH_FLOAT_FIELDS:
        if key in row:
            extra[key] = _parse_float(row[key], key, rec_id, allow_blank=True)
    return extra


def load_literature_vitrification_records() -> list[dict[str, Any]]:
    """Load the cited % w/w rows of data/literature_vitrification.csv that the model trains on."""
    if not LITERATURE_CSV_PATH.is_file():
        raise FileNotFoundError(f"Literature benchmark CSV missing at {LITERATURE_CSV_PATH}")
    records, _ = parse_formulation_csv(
        LITERATURE_CSV_PATH.read_text(encoding="utf-8"),
        origin=DataOrigin.literature_measured,
    )
    return records


def load_literature_table() -> list[dict[str, Any]]:
    """Load every literature row for display, including rows published in molar or w/v units.

    Numbers are parsed to float or None. Nothing is converted or filled in.
    """
    if not LITERATURE_CSV_PATH.is_file():
        raise FileNotFoundError(f"Literature benchmark CSV missing at {LITERATURE_CSV_PATH}")
    numeric_cols = (
        "penetrating_cpa_pct",
        "amide_modulator_pct",
        "extracellular_sugar_pct",
        "water_pct",
        "cooling_rate_c_min",
        "critical_cooling_rate_c_min",
        "critical_warming_rate_c_min",
        "tg_celsius",
        "viability_pct",
    )
    reader = csv.DictReader(io.StringIO(LITERATURE_CSV_PATH.read_text(encoding="utf-8").lstrip("\ufeff")))
    table: list[dict[str, Any]] = []
    for raw_row in reader:
        row = {str(k).strip(): ("" if v is None else str(v).strip()) for k, v in raw_row.items() if k}
        rec_id = row.get("record_id", "")
        out: dict[str, Any] = {}
        for key, val in row.items():
            if key in numeric_cols:
                out[key] = _parse_float(val, key, rec_id, allow_blank=True)
            else:
                out[key] = val or None
        out["in_wt_pct_model"] = not _is_false_flag(row.get("in_wt_pct_model", ""))
        out["data_origin"] = DataOrigin.literature_measured.value
        if out.get("viability_pct") is not None and not (out.get("cell_type") and out.get("assay")):
            raise ValueError(
                f"Literature row '{rec_id}' reports viability without the cell type and assay it was measured with."
            )
        table.append(out)
    return table


def _featurize_rows(rows: Sequence[dict[str, Any]]) -> np.ndarray:
    """Convert 1-to-N component formulation records into a 10-column physical and composition feature matrix."""
    feats = np.zeros((len(rows), 10), dtype=float)
    for i, r in enumerate(rows):
        water_pct = float(r["water_pct"])
        total_solute = 100.0 - water_pct
        active_solutes = _iter_row_solutes(r)

        pen_pct = 0.0
        amide_pct = 0.0
        sugar_pct = 0.0
        polar_density = 0.0
        hbond_molality_proxy = 0.0
        pen_logp_num = 0.0

        for role, _nm, smi, pct in active_solutes:
            mw, logp, tpsa, hb = _solute_descriptors(smi)
            polar_density += pct * (tpsa / max(mw, 1.0))
            hbond_molality_proxy += (pct / max(mw, 1.0)) * hb
            if role == "penetrating":
                pen_pct += pct
                pen_logp_num += pct * logp
            elif role == "amide":
                amide_pct += pct
            else:
                sugar_pct += pct

        pen_logp = (pen_logp_num / pen_pct) if pen_pct > 1e-6 else _solute_descriptors("")[1]
        amide_ratio = amide_pct / max(pen_pct, 1.0)
        sugar_ratio = sugar_pct / max(total_solute, 1.0)

        feats[i] = [
            pen_pct,
            amide_pct,
            sugar_pct,
            water_pct,
            total_solute,
            amide_ratio,
            sugar_ratio,
            polar_density,
            hbond_molality_proxy,
            pen_logp,
        ]
    return feats


def _extract_solute_palettes(
    candidates: list[dict[str, Any]] | None,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]]]:
    """Split Stage 1 candidates (or standard defaults) into penetrating diols/sulfoxides, amides, and sugars."""
    default_penetrating = [
        ("Dimethyl sulfoxide", "CS(C)=O"),
        ("Ethylene glycol", "OCCO"),
        ("Propylene glycol", "CC(O)CO"),
        ("Glycerol", "OCC(O)CO"),
        ("3-Methoxy-1,2-propanediol", "COCC(O)CO"),
        ("1,3-Propanediol", "OCCCO"),
    ]
    default_amides = [
        ("Formamide", "NC=O"),
        ("Acetamide", "CC(N)=O"),
        ("N-Methylformamide", "CNC=O"),
    ]
    default_sugars = [
        ("D-(+)-Trehalose", KNOWN_SOLUTE_SMILES["trehalose"]),
        ("Sucrose", KNOWN_SOLUTE_SMILES["sucrose"]),
    ]

    if candidates is None:
        return default_penetrating, default_amides, default_sugars
    if len(candidates) == 0:
        raise ValueError("No curated Stage 1 candidates were provided to Stage 4.")

    from vcw.stage1_curation import validate_neutral_organic_mol

    pen_list: list[tuple[str, str]] = []
    amide_list: list[tuple[str, str]] = []
    sugar_list: list[tuple[str, str]] = []
    seen_palette_smiles: set[str] = set()

    for cand in candidates:
        name = str(cand.get("chemical_name") or cand.get("catalog_id") or "").strip()
        smi = str(cand.get("canonical_smiles") or cand.get("smiles") or "").strip()
        role = str(cand.get("cryo_role") or "penetrating_solute")
        if not name or not smi:
            continue
        if len(smi) > 500:
            raise ValueError(f"Candidate {name!r} SMILES exceeds 500 characters.")
        if any(ch.isspace() for ch in smi):
            raise ValueError(f"Candidate {name!r} SMILES contains internal whitespace.")
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumAtoms() == 0:
            continue
        mol = validate_neutral_organic_mol(mol, name)
        can_smi = Chem.MolToSmiles(mol, canonical=True)
        if can_smi in seen_palette_smiles:
            continue
        seen_palette_smiles.add(can_smi)
        if role == "extracellular_protectant":
            sugar_list.append((name, can_smi))
        elif _AMIDE_SMARTS is not None and mol.HasSubstructMatch(_AMIDE_SMARTS):
            amide_list.append((name, can_smi))
        else:
            pen_list.append((name, can_smi))

    if not pen_list and not amide_list and not sugar_list:
        raise ValueError("Stage 1 candidates contain no valid chemical structures for Stage 4.")

    # Never backfill unrequested chemicals when Stage 1 candidates were explicitly provided
    if not pen_list and amide_list:
        return amide_list, [], sugar_list
    if not pen_list and sugar_list:
        return [("None", "")], [], sugar_list
    return pen_list, amide_list, sugar_list


def _build_candidate_pool(
    penetrating_list: list[tuple[str, str]],
    amide_list: list[tuple[str, str]],
    sugar_list: list[tuple[str, str]],
) -> list[dict[str, Any]]:
    """Generate a deterministic multi-component formulation grid summing to 100.0 wt% per recipe."""
    pool: list[dict[str, Any]] = []
    binary_pool: list[dict[str, Any]] = []
    rng = np.random.default_rng(202604)

    recipe_idx = 0
    seen_compositions: set[tuple[str, str, str, float, float, float]] = set()
    if penetrating_list == [("None", "")] and sugar_list:
        for sug_name, sug_smi in sugar_list:
            for step_k in range(105):
                s_val = round(5.0 + 0.5 * step_k, 1)
                comp_key = ("", "", sug_smi or sug_name, 0.0, 0.0, s_val)
                if comp_key in seen_compositions:
                    continue
                seen_compositions.add(comp_key)
                w_val = round(100.0 - s_val, 1)
                recipe_idx += 1
                binary_pool.append(
                    {
                        "recipe_id": f"VCW_MIX_{recipe_idx:04d}",
                        "penetrating_cpa_name": "None",
                        "penetrating_cpa_smiles": "",
                        "penetrating_cpa_pct": 0.0,
                        "amide_modulator_name": "None",
                        "amide_modulator_smiles": "",
                        "amide_modulator_pct": 0.0,
                        "extracellular_sugar_name": sug_name,
                        "extracellular_sugar_smiles": sug_smi,
                        "extracellular_sugar_pct": s_val,
                        "water_pct": w_val,
                    }
                )
        return binary_pool

    pen_grid = [16.0, 19.0, 21.5, 23.0, 24.5, 26.0, 28.0, 31.0, 34.0]
    # Single-solute controls span measured Hopkins 2012 ice dilutions (25..29 wt%) and glass benchmarks (39..48 wt%)
    binary_pen_grid = [20.0, 25.0, 27.0, 29.0, 31.0, 35.0, 38.0, 39.0, 42.0, 44.0, 48.0]
    amide_grid = [0.0, 8.0, 11.0, 13.0, 15.0, 17.5]
    sugar_grid = [0.0, 4.0, 6.0, 7.5, 9.0]

    amide_options = [*amide_list, ("None", "")]
    sugar_options = [*sugar_list, ("None", "")]

    for pen_name, pen_smi in penetrating_list:
        for am_name, am_smi in amide_options:
            for sug_name, sug_smi in sugar_options:
                is_binary_only = am_name == "None" and sug_name == "None"
                active_pen_grid = binary_pen_grid if is_binary_only else pen_grid
                for pen_pct in active_pen_grid:
                    for am_pct in ([0.0] if am_name == "None" else amide_grid[1:]):
                        for sug_pct in ([0.0] if sug_name == "None" else sugar_grid[1:]):
                            # Keep single-solute controls at exact reference wt%; jitter multi-solute candidates only
                            jitter = 0.0 if is_binary_only else round(float(rng.choice([-0.5, 0.0, 0.5])), 1)
                            p_val = round(max(12.0, pen_pct + jitter), 1)
                            a_val = round(am_pct, 1)
                            s_val = round(sug_pct, 1)
                            total_solute = round(p_val + a_val + s_val, 1)
                            if total_solute < 18.0 or total_solute > 58.0:
                                continue
                            w_val = round(100.0 - total_solute, 1)
                            comp_key = (
                                pen_smi or pen_name,
                                "" if am_name == "None" else (am_smi or am_name),
                                "" if sug_name == "None" else (sug_smi or sug_name),
                                p_val,
                                a_val,
                                s_val,
                            )
                            if comp_key in seen_compositions:
                                continue
                            seen_compositions.add(comp_key)
                            recipe_idx += 1
                            entry = {
                                "recipe_id": f"VCW_MIX_{recipe_idx:04d}",
                                "penetrating_cpa_name": pen_name,
                                "penetrating_cpa_smiles": pen_smi,
                                "penetrating_cpa_pct": p_val,
                                "amide_modulator_name": am_name,
                                "amide_modulator_smiles": am_smi,
                                "amide_modulator_pct": a_val,
                                "extracellular_sugar_name": sug_name,
                                "extracellular_sugar_smiles": sug_smi,
                                "extracellular_sugar_pct": s_val,
                                "water_pct": w_val,
                            }
                            if is_binary_only:
                                binary_pool.append(entry)
                            else:
                                pool.append(entry)

    # When a custom Stage 1 catalog has only 1-2 solutes and no amides/sugars, expand concentration steps to >= 96 wells
    if len(binary_pool) + len(pool) < 96:
        for pen_name, pen_smi in penetrating_list:
            for step_k in range(105):
                p_val = round(10.0 + 0.5 * step_k, 1)
                comp_key = (pen_smi or pen_name, "", "", p_val, 0.0, 0.0)
                if comp_key in seen_compositions:
                    continue
                seen_compositions.add(comp_key)
                recipe_idx += 1
                binary_pool.append(
                    {
                        "recipe_id": f"VCW_MIX_{recipe_idx:04d}",
                        "penetrating_cpa_name": pen_name,
                        "penetrating_cpa_smiles": pen_smi,
                        "penetrating_cpa_pct": p_val,
                        "amide_modulator_name": "None",
                        "amide_modulator_smiles": "",
                        "amide_modulator_pct": 0.0,
                        "extracellular_sugar_name": "None",
                        "extracellular_sugar_smiles": "",
                        "extracellular_sugar_pct": 0.0,
                        "water_pct": round(100.0 - p_val, 1),
                    }
                )

    # Downsample multi-solute recipes evenly per penetrating solute when Stage 1 supplies many solutes
    max_multi = max(200, 1350 - len(binary_pool))
    if len(pool) > max_multi:
        buckets: dict[str, list[dict[str, Any]]] = {}
        for item in pool:
            buckets.setdefault(str(item["penetrating_cpa_name"]), []).append(item)
        per_bucket = max(12, max_multi // max(len(buckets), 1))
        stratified: list[dict[str, Any]] = []
        for b_items in buckets.values():
            if len(b_items) <= per_bucket:
                stratified.extend(b_items)
            else:
                # Always retain sugar-free CPA+amide ternary combinations plus evenly spaced quaternary mixes
                no_sug = [x for x in b_items if x["extracellular_sugar_name"] == "None"]
                with_sug = [x for x in b_items if x["extracellular_sugar_name"] != "None"]
                n_no_sug = min(len(no_sug), max(4, per_bucket // 4))
                n_with_sug = max(0, per_bucket - n_no_sug)
                if n_no_sug > 0:
                    idx_ns = np.linspace(0, len(no_sug) - 1, n_no_sug, dtype=int)
                    stratified.extend(no_sug[i] for i in idx_ns)
                if n_with_sug > 0 and with_sug:
                    idx_ws = np.linspace(0, len(with_sug) - 1, min(len(with_sug), n_with_sug), dtype=int)
                    stratified.extend(with_sug[i] for i in idx_ws)
        pool = stratified[:max_multi]
    return [*binary_pool, *pool]


def _fit_lgbm_regressor(
    X: np.ndarray,
    y: np.ndarray,
    seed: int,
    monotone_constraints: Sequence[int] | None = None,
    n_estimators: int = 85,
) -> lgb.LGBMRegressor:
    min_leaf = max(2, min(5, len(X) // 5))
    num_leaves = max(4, min(15, (len(X) // min_leaf) + 1))
    kwargs: dict[str, Any] = {
        "n_estimators": n_estimators,
        "learning_rate": 0.05,
        "num_leaves": num_leaves,
        "min_child_samples": min_leaf,
        "subsample_for_bin": max(20, len(X)),
        "random_state": seed,
        "n_jobs": 1,
        "verbose": -1,
    }
    if monotone_constraints is not None:
        kwargs["monotone_constraints"] = list(monotone_constraints)
    model = lgb.LGBMRegressor(**kwargs)
    model.fit(X, y)
    return model


def _glass_monotone_vector(n_features: int, has_cooling_rate: bool) -> list[int]:
    """Enforce non-decreasing glass score in total solute wt% (idx 4) and log10 cooling rate (idx 10), and non-increasing in water wt% (idx 3)."""
    vec = [0] * n_features
    if n_features > 3:
        vec[3] = -1
    if n_features > 4:
        vec[4] = 1
    if has_cooling_rate and n_features > 10:
        vec[10] = 1
    return vec


@lru_cache(maxsize=1024)
def _solute_domain_key(name: str, smiles: str = "") -> str:
    """Return canonical SMILES (or lowercase name fallback) so synonyms map to one solute identity."""
    clean_name = name.strip()
    clean_smi = str(smiles or "").strip()
    if (not clean_name or clean_name.lower() == "none") and not clean_smi:
        return ""
    resolved = _resolve_smiles(clean_name, clean_smi)
    if resolved:
        mol = Chem.MolFromSmiles(resolved)
        if mol is not None:
            return f"smi:{Chem.MolToSmiles(mol, canonical=True)}"
        return f"smi:{resolved}"
    return f"name:{clean_name.lower()}"


def build_training_domain(training_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize observed solutes, per-solute wt% ranges, total solute wt% range, and max mixture size."""
    comp_ranges: dict[str, dict[str, Any]] = {}
    tot_min = float("inf")
    tot_max = float("-inf")
    max_active_solutes = 0

    for row in training_rows:
        active_count = 0
        row_solute_sum = 0.0
        for _role, raw_name, raw_smi, pct in _iter_row_solutes(row):
            key = _solute_domain_key(raw_name, raw_smi)
            if not key:
                continue
            active_count += 1
            row_solute_sum += pct
            if key not in comp_ranges:
                comp_ranges[key] = {"min_pct": pct, "max_pct": pct, "label": raw_name}
            else:
                comp_ranges[key]["min_pct"] = min(float(comp_ranges[key]["min_pct"]), pct)
                comp_ranges[key]["max_pct"] = max(float(comp_ranges[key]["max_pct"]), pct)
        if "water_pct" in row and row.get("water_pct") is not None:
            tot_solute = round(100.0 - float(row["water_pct"]), 4)
        else:
            tot_solute = round(row_solute_sum, 4)
        tot_min = min(tot_min, tot_solute)
        tot_max = max(tot_max, tot_solute)
        max_active_solutes = max(max_active_solutes, active_count)

    return {
        "component_ranges": comp_ranges,
        "total_solute_min_pct": round(tot_min, 4) if math.isfinite(tot_min) else 0.0,
        "total_solute_max_pct": round(tot_max, 4) if math.isfinite(tot_max) else 0.0,
        "max_active_solutes": max_active_solutes,
    }


def assess_well_domain(row: Mapping[str, Any], domain: Mapping[str, Any]) -> tuple[bool, str]:
    """Check whether a formulation uses only training solutes inside observed wt% and mixture bounds."""
    comp_ranges: Mapping[str, Mapping[str, Any]] = domain["component_ranges"]
    tot_min = float(domain["total_solute_min_pct"])
    tot_max = float(domain["total_solute_max_pct"])
    max_active = int(domain["max_active_solutes"])
    eps = 1e-6

    unseen_names: list[str] = []
    range_issues: list[str] = []
    total_solute = 0.0

    aggregated: dict[str, tuple[str, float]] = {}
    for _role, raw_name, raw_smi, raw_pct in _iter_row_solutes(row):
        pct = round(float(raw_pct), 4)
        if pct <= eps:
            continue
        key = _solute_domain_key(raw_name, raw_smi)
        if not key:
            continue
        total_solute += pct
        if key in aggregated:
            prev_name, prev_pct = aggregated[key]
            aggregated[key] = (prev_name, round(prev_pct + pct, 4))
        else:
            aggregated[key] = (raw_name, pct)

    active_count = len(aggregated)
    for key, (raw_name, pct) in aggregated.items():
        if key not in comp_ranges:
            unseen_names.append(raw_name)
        else:
            lo = float(comp_ranges[key]["min_pct"])
            hi = float(comp_ranges[key]["max_pct"])
            if pct < lo - eps or pct > hi + eps:
                range_issues.append(f"{raw_name} {pct:.1f} wt% is outside {lo:.1f} to {hi:.1f} wt%")

    total_solute = round(total_solute, 4)
    reasons: list[str] = []
    if unseen_names:
        noun = "unseen solute" if len(unseen_names) == 1 else "unseen solutes"
        reasons.append(f"{noun} ({', '.join(unseen_names)})")
    if range_issues:
        reasons.extend(range_issues)
    if total_solute < tot_min - eps or total_solute > tot_max + eps:
        reasons.append(f"total solute {total_solute:.1f} wt% is outside {tot_min:.1f} to {tot_max:.1f} wt%")
    if active_count > max_active:
        limit_phrase = (
            "single-solute rows only"
            if max_active == 1
            else f"at most {max_active} solutes per row"
        )
        reasons.append(f"combines {active_count} solutes while training data cover {limit_phrase}")

    if not reasons:
        return True, "Within training domain: all solutes and wt% values lie inside the measured training ranges."
    return False, f"Extrapolation outside training data: {'; '.join(reasons)}."


def _cooling_rate_feature(rows: Sequence[dict[str, Any]]) -> np.ndarray | None:
    """Return log10(cooling rate in deg C/min) per row, or None if any row lacks a positive rate."""
    rates: list[float] = []
    for r in rows:
        val = r.get("cooling_rate_c_min")
        if val is None or not math.isfinite(float(val)) or float(val) <= 0.0:
            return None
        rates.append(math.log10(float(val)))
    return np.array(rates, dtype=float).reshape(-1, 1)


@lru_cache(maxsize=1024)
def _canonical_solute_smiles(raw_smiles: str) -> str:
    """Return dipolar-normalized canonical RDKit SMILES for consistent cross-stage keying."""
    from vcw.stage1_curation import normalize_dipolar_sulfoxides

    clean = str(raw_smiles or "").strip()
    if not clean:
        return ""
    mol = Chem.MolFromSmiles(clean)
    if mol is None or mol.GetNumAtoms() == 0:
        return clean
    mol = normalize_dipolar_sulfoxides(mol)
    return Chem.MolToSmiles(mol, canonical=True)


def _verified_vt_profile(
    smiles: str,
    vt_dir: Path | None,
    cas_by_smiles: Mapping[str, str] | None = None,
) -> cosmo_sac.SigmaProfile | None:
    """Resolve a NIST VT-2005 (or sibling UD-2017 InChIKey) profile with Stage 2 stereo-safe and InChIKey-verified rules."""
    from vcw.stage1_curation import normalize_dipolar_sulfoxides
    from vcw.stage2_solvation import _ud_stereo_lookup_flags

    if vt_dir is None or not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    mol = normalize_dipolar_sulfoxides(mol)
    can_smi = Chem.MolToSmiles(mol, canonical=True)
    mol_ik = Chem.MolToInchiKey(mol) or ""
    cas_hint = (cas_by_smiles or {}).get(can_smi) or (cas_by_smiles or {}).get(smiles)

    # Resolution order matches Stage 2: (1) exact SMILES -> VT-2005, (2) structure-exact UD-2017 InChIKey,
    # (3) CAS hint ONLY when CAS_TO_SMILES[cas] resolves to an identical InChIKey (preventing isomer swaps).
    prof = cosmo_sac.profile_for_smiles(can_smi, vt_dir, cas_hint=None)
    if prof is None and mol_ik:
        enant_ik, allow_flat_ud = _ud_stereo_lookup_flags(mol)
        prof = cosmo_sac.ud_profile_for_inchikey(
            mol_ik,
            vt2005_dir=vt_dir,
            cas_hint=str(cas_hint or ""),
            formula_hint=rdMolDescriptors.CalcMolFormula(mol),
            enantiomer_inchikey=enant_ik,
            allow_flat_fallback=allow_flat_ud,
        )
    if prof is None and cas_hint and mol_ik:
        cleaned_cas = cosmo_sac.CAS_SYNONYM_TO_VT2005.get(str(cas_hint).strip(), str(cas_hint).strip())
        mapped_smi = cosmo_sac.CAS_TO_SMILES.get(cleaned_cas)
        mapped_mol = Chem.MolFromSmiles(mapped_smi) if mapped_smi else None
        if mapped_mol is not None:
            mapped_mol = normalize_dipolar_sulfoxides(mapped_mol)
        mapped_ik = (Chem.MolToInchiKey(mapped_mol) or "") if mapped_mol is not None else ""
        if mapped_ik and mapped_ik == mol_ik:
            prof = cosmo_sac.profile_for_smiles(can_smi, vt_dir, cas_hint=cleaned_cas)
    return prof


def _extract_orca_qc_level_from_record(rec: Mapping[str, Any]) -> str:
    """Read QC level (CPCM vs COSMO) from a Stage 2 solvation record when present."""
    ocrs_sub = rec.get("opencosmors")
    if isinstance(ocrs_sub, Mapping):
        raw_qc = str(ocrs_sub.get("qc_level") or "").strip().upper()
        if raw_qc in {"CPCM", "COSMO"}:
            return raw_qc
        raw_model = str(ocrs_sub.get("model") or "").upper()
        if "CPCM" in raw_model:
            return "CPCM"
        if "COSMO" in raw_model:
            return "COSMO"
    raw_eng = str(rec.get("ln_gamma_engine") or "").upper()
    if "CPCM" in raw_eng:
        return "CPCM"
    if "(COSMO)" in raw_eng:
        return "COSMO"
    return ""


def _build_solute_lngamma_map(
    solute_smiles_set: set[str],
    solvation_records: Sequence[Mapping[str, Any]] | None = None,
    cas_by_smiles: Mapping[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Map canonical SMILES to all verified Stage 2 ln(gamma, 253.15 K) engines without synthetic fallbacks.

    Preserves both COSMO-SAC (VT-2005 / UD-2017) and openCOSMO-RS (ORCA) values when available on the
    same solute so multi-solute recipes containing an ORCA-only solute (e.g. Trehalose, Sucrose, Raffinose,
    or 3-Methoxy-1,2-propanediol) can still evaluate a homogeneous QC-consistent openCOSMO-RS mixture.
    """
    verified: dict[str, dict[str, Any]] = {}
    stage2_seen_smiles: set[str] = set()
    if solvation_records:
        for rec in solvation_records:
            raw_smi = str(rec.get("canonical_smiles") or rec.get("smiles") or "").strip()
            if not raw_smi:
                continue
            can_smi = _canonical_solute_smiles(raw_smi)
            stage2_seen_smiles.add(can_smi)
            crs_val = rec.get("opencosmors_ln_gamma_253k")
            sac_val = rec.get("cosmo_sac_ln_gamma_253k")
            head_val = rec.get("ln_gamma_253k")
            prov = str(rec.get("provenance") or rec.get("status") or "")
            prof_src = str(rec.get("profile_source") or "").lower()
            sac_sub = rec.get("cosmo_sac")
            sac_sub_eng = str(sac_sub.get("engine") or "") if isinstance(sac_sub, Mapping) else ""
            sac_sub_src = str(sac_sub.get("profile_source") or "").lower() if isinstance(sac_sub, Mapping) else ""

            entry = verified.setdefault(can_smi, {})
            if sac_val is not None and math.isfinite(float(sac_val)):
                is_ud = (
                    sac_sub_eng == "cosmo_sac_ud2017"
                    or prov == "cosmo_sac_ud2017"
                    or "ud-2017" in prof_src
                    or "ud-2017" in sac_sub_src
                )
                sac_prov = "cosmo_sac_ud2017" if is_ud else "cosmo_sac_vt2005"
                entry["cosmo_sac"] = (float(sac_val), sac_prov)
            if crs_val is not None and math.isfinite(float(crs_val)):
                entry["opencosmors_orca"] = (float(crs_val), "opencosmors_orca")
                qc_lvl = _extract_orca_qc_level_from_record(rec)
                if qc_lvl:
                    entry["opencosmors_qc_level"] = qc_lvl
            if (
                "cosmo_sac" not in entry
                and "opencosmors_orca" not in entry
                and head_val is not None
                and math.isfinite(float(head_val))
                and prov in {"opencosmors_orca", "cosmo_sac_vt2005", "cosmo_sac_ud2017"}
            ):
                if prov == "opencosmors_orca":
                    entry["opencosmors_orca"] = (float(head_val), "opencosmors_orca")
                    qc_lvl = _extract_orca_qc_level_from_record(rec)
                    if qc_lvl:
                        entry["opencosmors_qc_level"] = qc_lvl
                else:
                    entry["cosmo_sac"] = (float(head_val), prov)
            if not entry:
                verified.pop(can_smi, None)

    # Supplement solutes absent from Stage 2 records with local VT-2005 / UD-2017 COSMO-SAC at 253.15 K (x = 0.20)
    vt_dir = cosmo_sac.resolve_vt2005_dir()
    water_prof = cosmo_sac.profile_for_smiles("O", vt_dir) if vt_dir is not None else None
    if vt_dir is not None and water_prof is not None:
        for raw_smi in sorted(solute_smiles_set):
            if not raw_smi:
                continue
            can_smi = _canonical_solute_smiles(raw_smi)
            if can_smi in stage2_seen_smiles or "cosmo_sac" in verified.get(can_smi, {}):
                continue
            prof = _verified_vt_profile(can_smi, vt_dir, cas_by_smiles)
            if prof is not None:
                lng_253 = float(cosmo_sac.ln_gamma(253.15, [0.20, 0.80], [prof, water_prof])[0])
                disk_prov = (
                    "cosmo_sac_ud2017"
                    if getattr(prof, "database", "vt2005") == "ud_2017"
                    else "cosmo_sac_vt2005"
                )
                verified.setdefault(can_smi, {})["cosmo_sac"] = (round(lng_253, 6), disk_prov)
    return verified


def _normalize_lngamma_entry(raw_entry: Any) -> dict[str, Any]:
    """Normalize either a multi-engine dict or a legacy (val, provenance) tuple into a uniform engine map."""
    if isinstance(raw_entry, Mapping):
        return dict(raw_entry)
    val, src = raw_entry
    src_str = str(src)
    if src_str.startswith("cosmo_sac"):
        return {"cosmo_sac": (float(val), src_str)}
    if src_str == "opencosmors_orca":
        return {"opencosmors_orca": (float(val), "opencosmors_orca")}
    return {src_str: (float(val), src_str)}


def _select_plate_preferred_engine(
    palette_smiles: set[str],
    lngamma_map: Mapping[str, Any],
) -> str | None:
    """Lock a 96-well plate to one uniform-QC openCOSMO-RS engine when COSMO-SAC is incomplete.

    When COSMO-SAC misses >= 1 active candidate in the palette (for example, ORCA-only disaccharides
    or trisaccharides) AND a single uniform-QC openCOSMO-RS level (CPCM or COSMO, already verified
    with matching water in Stage 2) covers 100% of the active candidate palette, using
    opencosmors_orca across all 96 wells eliminates cross-engine b_solv jumps between sugar-free and
    sugar-containing wells. Otherwise return None to keep standard per-well fallback.
    """
    active_canon = sorted({_canonical_solute_smiles(s) for s in palette_smiles if s})
    if not active_canon:
        return None
    entries: list[dict[str, Any]] = []
    for smi in active_canon:
        raw_ent = lngamma_map.get(smi)
        if raw_ent is None:
            return None
        entries.append(_normalize_lngamma_entry(raw_ent))
    if all("cosmo_sac" in ent for ent in entries):
        return None
    if all("opencosmors_orca" in ent for ent in entries):
        raw_qcs = [str(ent.get("opencosmors_qc_level") or "").strip().upper() for ent in entries]
        known_qcs = {q for q in raw_qcs if q in {"CPCM", "COSMO"}}
        has_unknown_qc = any(q not in {"CPCM", "COSMO"} for q in raw_qcs)
        if len(known_qcs) == 1 and not has_unknown_qc:
            return "opencosmors_orca"
    return None


def _mixture_solute_ln_gamma_253k(
    row: Mapping[str, Any],
    lngamma_map: Mapping[str, Any],
    preferred_engine: str | None = None,
) -> tuple[float | None, str | None]:
    """Compute solute-mole-weighted ln(gamma, 253.15 K) using one homogeneous thermodynamic engine.

    By default prefers COSMO-SAC (VT-2005 / UD-2017) when every active solute has a COSMO-SAC profile,
    otherwise falls back to openCOSMO-RS (ORCA) when every active solute shares a QC-consistent
    (CPCM or COSMO) profile. When preferred_engine == 'opencosmors_orca' (plate-wide uniform ORCA
    coverage on a mixed palette), evaluates QC-consistent openCOSMO-RS first so every well on the
    plate shares one thermodynamic scale.
    """
    active_entries: list[tuple[float, dict[str, Any]]] = []
    moles_sum = 0.0
    for _role, _nm, smi, pct in _iter_row_solutes(row):
        if not smi:
            return None, None
        raw_entry = lngamma_map.get(smi)
        if raw_entry is None:
            can_smi = _canonical_solute_smiles(smi)
            raw_entry = lngamma_map.get(can_smi)
        if raw_entry is None:
            return None, None
        mw = max(_solute_descriptors(smi)[0], 1.0)
        mol_proxy = pct / mw
        moles_sum += mol_proxy
        active_entries.append((mol_proxy, _normalize_lngamma_entry(raw_entry)))

    if not active_entries or moles_sum <= 1e-12:
        return None, None

    def _eval_cosmo_sac() -> tuple[float | None, str | None]:
        if all("cosmo_sac" in ent for _, ent in active_entries):
            weighted_lng = sum(m * float(ent["cosmo_sac"][0]) for m, ent in active_entries)
            sources = {str(ent["cosmo_sac"][1]) for _, ent in active_entries}
            source_tag = "cosmo_sac_ud2017" if "cosmo_sac_ud2017" in sources else "cosmo_sac_vt2005"
            return round(weighted_lng / moles_sum, 4), source_tag
        return None, None

    def _eval_opencosmors() -> tuple[float | None, str | None]:
        if all("opencosmors_orca" in ent for _, ent in active_entries):
            raw_qcs = [str(ent.get("opencosmors_qc_level") or "").strip().upper() for _, ent in active_entries]
            known_qcs = {q for q in raw_qcs if q in {"CPCM", "COSMO"}}
            has_unknown_qc = any(q not in {"CPCM", "COSMO"} for q in raw_qcs)
            if len(known_qcs) > 1 or (known_qcs and has_unknown_qc):
                return None, None
            weighted_lng = sum(m * float(ent["opencosmors_orca"][0]) for m, ent in active_entries)
            return round(weighted_lng / moles_sum, 4), "opencosmors_orca"
        return None, None

    if preferred_engine == "opencosmors_orca":
        orca_res = _eval_opencosmors()
        if orca_res[0] is not None:
            return orca_res
        return _eval_cosmo_sac()

    sac_res = _eval_cosmo_sac()
    if sac_res[0] is not None:
        return sac_res
    return _eval_opencosmors()


# Log-linear ordinary least-squares fits to the 28 published CWR rows across all 5 solutes of Hopkins,
# Badeau, Warkentin, and Thorne (Cryobiology 2012, 65:169-178, Table 1, PMC3500404):
# ln(q_CWR_K_per_s) = ln_q0 - alpha_cwr * c, where c in [0, 1] is total solute mass fraction (R^2 = 0.876..0.993).
_HOPKINS_2012_CWR_PARAMS: dict[str, tuple[float, float]] = {
    "CS(C)=O": (51.3459, 104.51),
    "OCCO": (33.1745, 59.83),
    "OCC(O)CO": (25.5527, 38.39),
    "OCCOCCOCCOCCO": (24.7779, 38.54),
    "OC[C@H]1O[C@H](O[C@]2(CO)O[C@H](CO)[C@@H](O)[C@@H]2O)[C@H](O)[C@@H](O)[C@@H]1O": (54.8618, 77.26),
}
# Observed Table 1 wt% fitting domains per solute in data/hopkins2012_cwr_benchmark.csv
_HOPKINS_FIT_RANGE_WT: dict[str, tuple[float, float]] = {
    "CS(C)=O": (40.0, 46.0),
    "OCCO": (40.0, 50.0),
    "OCC(O)CO": (40.0, 54.0),
    "OCCOCCOCCOCCO": (42.0, 52.0),
    "OC[C@H]1O[C@H](O[C@]2(CO)O[C@H](CO)[C@@H](O)[C@@H]2O)[C@H](O)[C@@H](O)[C@@H]1O": (58.0, 64.0),
}
# Canonical-SMILES lookup mirrors so both raw CSV SMILES and RDKit canonical SMILES (e.g. Sucrose) resolve identically
_HOPKINS_CWR_PARAMS_CANON: dict[str, tuple[float, float]] = {}
_HOPKINS_FIT_RANGE_CANON: dict[str, tuple[float, float]] = {}
for _hk_raw, _hk_val in _HOPKINS_2012_CWR_PARAMS.items():
    _HOPKINS_CWR_PARAMS_CANON[_hk_raw] = _hk_val
    _HOPKINS_FIT_RANGE_CANON[_hk_raw] = _HOPKINS_FIT_RANGE_WT[_hk_raw]
    _hk_can = _canonical_solute_smiles(_hk_raw)
    if _hk_can:
        _HOPKINS_CWR_PARAMS_CANON[_hk_can] = _hk_val
        _HOPKINS_FIT_RANGE_CANON[_hk_can] = _HOPKINS_FIT_RANGE_WT[_hk_raw]

# Calibrated multi-solute clinical CWR series grounded in primary peer-reviewed calorimetry tables:
# (1) VMP (DMSO/EG/Formamide, Han et al., Cryobiology 2024, 117:104977, PMC11611618, Table 2; 6-pt OLS, R^2 = 0.981)
# (2) VS55 (DMSO/PG/Formamide, Han et al., Cryobiology 2024, 117:104977, PMC11611618, Table 1; 3-pt monotone log-PCHIP)
# (3) DP6 / DP6 + Sucrose (DMSO/PG + optional Sucrose, Wowk et al., Cryobiology 2018, 82:70-77, Table 1; 3-pt OLS, R^2 = 0.981)
_SUCROSE_CANON_SMILES = _canonical_solute_smiles(
    "OC[C@H]1O[C@H](O[C@]2(CO)O[C@H](CO)[C@@H](O)[C@@H]2O)[C@H](O)[C@@H](O)[C@@H]1O"
)
_VS55_CWR_PCHIP = PchipInterpolator(
    np.array([0.398, 0.476, 0.527], dtype=float),
    np.log(np.array([150000.0, 92.0, 50.0], dtype=float) / 60.0),
)


def _match_calibrated_multisolute_cwr(
    active_by_smiles: Mapping[str, float],
    tot_wt: float,
) -> tuple[float, str] | None:
    """Evaluate ratio-checked, concentration-gated clinical multi-solute CWR when an exact family matches."""
    keys = set(active_by_smiles.keys())
    if len(keys) < 2 or tot_wt <= 1e-6:
        return None
    shares = {k: v / tot_wt for k, v in active_by_smiles.items()}

    # 1. VMP free-solution series (Han et al. 2024 Table 2: 90..100% VMP = 45.25..49.90 wt%)
    if keys == {"CS(C)=O", "OCCO", "NC=O"}:
        if (
            abs(shares["CS(C)=O"] - 0.429) <= 0.06
            and abs(shares["OCCO"] - 0.325) <= 0.06
            and abs(shares["NC=O"] - 0.246) <= 0.06
            and 43.25 <= tot_wt <= 51.90
        ):
            ln_q = 65.8048 - 129.18 * (tot_wt / 100.0)
            return (
                round(60.0 * math.exp(ln_q), 1),
                "Calibrated VMP multi-solute CWR OLS fit (Han et al., Cryobiology 2024, 117:104977, Table 2; R^2 = 0.981); model estimate",
            )

    # 2. VS55 free-solution series (Han et al. 2024 Table 1: 75, 90, 100% VS55 = 39.8, 47.6, 52.7 wt%)
    if keys == {"CS(C)=O", "CC(O)CO", "NC=O"}:
        if (
            abs(shares["CS(C)=O"] - 0.441) <= 0.06
            and abs(shares["CC(O)CO"] - 0.305) <= 0.06
            and abs(shares["NC=O"] - 0.254) <= 0.06
            and 39.75 <= tot_wt <= 52.75
        ):
            c_eval = min(max(tot_wt / 100.0, 0.398), 0.527)
            ln_q = float(_VS55_CWR_PCHIP(c_eval))
            return (
                round(60.0 * math.exp(ln_q), 1),
                "Calibrated VS55 multi-solute CWR monotone log-PCHIP (Han et al., Cryobiology 2024, 117:104977, Table 1); model estimate",
            )

    # 3. DP6 / DP6 + Sucrose series (Wowk et al. 2018 Table 1: 44.9, 50.6, 60.7 wt%)
    if keys in ({"CS(C)=O", "CC(O)CO"}, {"CS(C)=O", "CC(O)CO", _SUCROSE_CANON_SMILES}):
        dmso_pg_ratio = active_by_smiles["CS(C)=O"] / max(active_by_smiles["CC(O)CO"], 1e-6)
        suc_share = shares.get(_SUCROSE_CANON_SMILES, 0.0)
        if 0.80 <= dmso_pg_ratio <= 1.30 and suc_share <= 0.35 and 43.0 <= tot_wt <= 62.7:
            ln_q = 15.4457 - 32.44 * (tot_wt / 100.0)
            return (
                round(60.0 * math.exp(ln_q), 1),
                "Calibrated DP6 / DP6+Sucrose multi-solute CWR OLS fit (Wowk et al., Cryobiology 2018, 82:70-77, Table 1; R^2 = 0.981); model estimate",
            )

    return None


# Unreferenced empirical/illustrative generic mammalian reference-cell solute permeabilities Ps (cm/min at
# 22-25 C; illustrative default set, not fitted to a specific cell line) and pure-component densities (kg/L)
# for the Kleinhans (Cryobiology 1998, 37:271-289) Two-Parameter (2P) coupled water + CPA transport ODEs.
# Membrane permeability is determined from molecular structure (independent of recipe slot).
_RAW_MEMBRANE_PS_AND_DENSITY: dict[str, tuple[float, float]] = {
    "NC=O": (5.2e-3, 1.133),
    "CNC=O": (4.8e-3, 1.003),
    "CN(C)C=O": (4.6e-3, 0.944),
    "CC(N)=O": (3.6e-3, 1.159),
    "CC(=O)N(C)C": (3.8e-3, 0.937),
    "CO": (6.5e-3, 0.792),
    "CCO": (5.8e-3, 0.789),
    "CC(O)CO": (2.3e-3, 1.036),
    "OCCO": (2.1e-3, 1.113),
    "CS(C)=O": (1.7e-3, 1.100),
    "OCCCO": (1.5e-3, 1.053),
    "CC(O)C(C)O": (1.8e-3, 1.002),
    "CCC(O)CO": (1.9e-3, 1.006),
    "COCC(O)CO": (1.4e-3, 1.068),
    "OCCOCCO": (1.1e-3, 1.118),
    "OCCOCCOCCO": (0.75e-3, 1.125),
    "OCCOCCOCCOCCO": (0.0, 1.124),
    "COCCO": (3.4e-3, 0.965),
    "NC(N)=O": (1.3e-3, 1.320),
    "O=C1CCCN1": (2.4e-3, 1.120),
    "CN1CCCC1=O": (3.1e-3, 1.028),
    "O=S1(=O)CCCC1": (1.6e-3, 1.261),
    "OCC(O)CO": (0.32e-3, 1.261),
}
_MEMBRANE_PS_AND_DENSITY: dict[str, tuple[float, float]] = {}
for _ps_k, _ps_v in _RAW_MEMBRANE_PS_AND_DENSITY.items():
    _m_ps = Chem.MolFromSmiles(_ps_k)
    if _m_ps is not None:
        _MEMBRANE_PS_AND_DENSITY[Chem.MolToSmiles(_m_ps, canonical=True)] = _ps_v
    _MEMBRANE_PS_AND_DENSITY[_ps_k] = _ps_v


def _solute_ps_and_density(smiles: str, is_penetrating_slot: bool = True) -> tuple[float, float]:
    """Return (Ps in cm/min, pure density in kg/L) from molecular structure (independent of recipe slot)."""
    from vcw.stage1_curation import normalize_dipolar_sulfoxides

    _ = is_penetrating_slot
    clean = str(smiles or "").strip()
    if not clean:
        return (0.0, 1.000)
    mol = Chem.MolFromSmiles(clean)
    if mol is None or mol.GetNumAtoms() == 0:
        return (0.0, 1.250)
    mol = normalize_dipolar_sulfoxides(mol)
    can = Chem.MolToSmiles(mol, canonical=True)
    mw, logp, tpsa, _ = _solute_descriptors(can)
    has_formal_charge = Chem.GetFormalCharge(mol) != 0 or any(
        int(a.GetFormalCharge()) != 0 for a in mol.GetAtoms()
    )
    if has_formal_charge or mw > 180.0 or tpsa >= 95.0:
        if can in _MEMBRANE_PS_AND_DENSITY:
            return (0.0, float(_MEMBRANE_PS_AND_DENSITY[can][1]))
        return (0.0, 1.540 if mw >= 180.0 else 1.250)
    if can in _MEMBRANE_PS_AND_DENSITY:
        return _MEMBRANE_PS_AND_DENSITY[can]
    # Overton size/polarity scaling for novel small neutral penetrating solutes
    ps_est = 4.2e-3 * math.exp(-0.018 * max(mw - 45.0, 0.0)) * math.exp(
        -0.012 * max(tpsa - 20.0, 0.0) + 0.18 * min(max(logp, -2.5), 1.5)
    )
    return (float(np.clip(ps_est, 0.18e-3, 6.5e-3)), 1.080)


def _step_kleinhans_2p_stage(
    w_init: float,
    ns_init: list[float],
    m_ext_pen: Sequence[float],
    m_ext_nonpen_total: float,
    ks_per_s: Sequence[float],
    vbar_l_mol: Sequence[float],
    duration_s: float = 180.0,
    dt_s: float = 0.02,
    fw_ext: float | None = None,
) -> tuple[float, list[float], float, float]:
    """Integrate nondilute Kleinhans (Cryobiology 1998, 37:271-289) 2P water + multi-solute molar-flux ODEs via an implicit backward-Euler/exponential split scheme (dt=0.02 s).

    Water flux uses molal osmotic driving force (Eq. 12: dw/dt = kw * ((M_iso + sum(n_j))/w - M_ext)), while
    solute permeation uses strict molar concentration difference matching molar Ps (Eq. 11: dn_j/dt = ks_j * (C_ext_j - n_j / v_liq)
    where C_ext_j = fw_ext * m_ext_j and v_liq = w + sum(vbar_l * n_l)).
    Uses unreferenced empirical/illustrative generic mammalian reference-cell defaults (not cell-line specific;
    substitute measured parameters before wet-lab protocol design): V0 = 1800 um^3, Vb = 0.30*V0, Vw0 = 1260 um^3,
    A = 715.75 um^2, Lp = 0.65 um/(min*atm), R*T = 24.465 L*atm/mol, M_iso = 0.290 Osm/kg H2O.
    Verified within 0.0003 V0 of scipy.integrate.solve_ivp(method='Radau') on 40 wt% DMSO and quaternary cocktails.
    """
    kw_per_s = (0.65 * 715.75 * 24.465 / 1260.0) / 60.0
    m_iso = 0.290
    m_ext = float(m_ext_nonpen_total) + float(sum(m_ext_pen))
    w = float(w_init)
    ns = list(ns_init)
    n_sol = len(ns)
    if fw_ext is None:
        fw_use = 1.0 / (1.0 + sum(float(vbar_l_mol[j]) * float(m_ext_pen[j]) for j in range(n_sol)))
    else:
        fw_use = max(min(float(fw_ext), 1.0), 0.10)
    c_ext_pen = [fw_use * float(m_ext_pen[j]) for j in range(n_sol)]

    v_init = 0.30 + 0.70 * (w + sum(float(vbar_l_mol[j]) * float(ns[j]) for j in range(n_sol)))
    vmin = v_init
    vmax = v_init
    sqrt = math.sqrt
    exp = math.exp
    dt_kw = dt_s * kw_per_s
    dt_kw_mext = dt_kw * m_ext
    four_dt_kw = 4.0 * dt_kw
    n_steps = max(1, int(round(duration_s / dt_s)))
    if n_sol == 1:
        n0 = ns[0]
        ks0 = ks_per_s[0]
        ce0 = c_ext_pen[0]
        vb0 = vbar_l_mol[0]
        for _ in range(n_steps):
            b_coef = dt_kw_mext - w
            w = 0.5 * (-b_coef + sqrt(b_coef * b_coef + four_dt_kw * (m_iso + n0)))
            v_liq = w + vb0 * n0
            if v_liq < 1e-6:
                v_liq = 1e-6
            if ks0 > 0.0:
                alpha = exp(-(ks0 * dt_s) / v_liq)
                n0 = alpha * n0 + (1.0 - alpha) * v_liq * ce0
            v_ratio = 0.30 + 0.70 * (w + vb0 * n0)
            if v_ratio < vmin:
                vmin = v_ratio
            if v_ratio > vmax:
                vmax = v_ratio
        ns[0] = n0
    elif n_sol == 2:
        n0, n1 = ns[0], ns[1]
        ks0, ks1 = ks_per_s[0], ks_per_s[1]
        ce0, ce1 = c_ext_pen[0], c_ext_pen[1]
        vb0, vb1 = vbar_l_mol[0], vbar_l_mol[1]
        for _ in range(n_steps):
            b_coef = dt_kw_mext - w
            w = 0.5 * (-b_coef + sqrt(b_coef * b_coef + four_dt_kw * (m_iso + n0 + n1)))
            v_liq = w + vb0 * n0 + vb1 * n1
            if v_liq < 1e-6:
                v_liq = 1e-6
            inv_v = dt_s / v_liq
            if ks0 > 0.0:
                a0 = exp(-ks0 * inv_v)
                n0 = a0 * n0 + (1.0 - a0) * v_liq * ce0
            if ks1 > 0.0:
                a1 = exp(-ks1 * inv_v)
                n1 = a1 * n1 + (1.0 - a1) * v_liq * ce1
            v_ratio = 0.30 + 0.70 * (w + vb0 * n0 + vb1 * n1)
            if v_ratio < vmin:
                vmin = v_ratio
            if v_ratio > vmax:
                vmax = v_ratio
        ns[0], ns[1] = n0, n1
    else:
        for _ in range(n_steps):
            m_in_moles = m_iso + sum(ns)
            b_coef = dt_kw_mext - w
            w = 0.5 * (-b_coef + sqrt(b_coef * b_coef + four_dt_kw * m_in_moles))
            cpa_vol_pre = 0.0
            for j in range(n_sol):
                cpa_vol_pre += vbar_l_mol[j] * ns[j]
            v_liq = w + cpa_vol_pre
            if v_liq < 1e-6:
                v_liq = 1e-6
            inv_v = dt_s / v_liq
            cpa_vol = 0.0
            for j in range(n_sol):
                ks_j = ks_per_s[j]
                if ks_j > 0.0:
                    alpha = exp(-ks_j * inv_v)
                    ns[j] = alpha * ns[j] + (1.0 - alpha) * v_liq * c_ext_pen[j]
                cpa_vol += vbar_l_mol[j] * ns[j]
            v_ratio = 0.30 + 0.70 * (w + cpa_vol)
            if v_ratio < vmin:
                vmin = v_ratio
            if v_ratio > vmax:
                vmax = v_ratio
    return w, ns, vmin, vmax


def simulate_cell_osmotic_excursion(row: Mapping[str, Any]) -> dict[str, Any]:
    """Simulate 1-step, 2-step, and 3-step CPA loading plus sucrose-buffered washout via nondilute molar Kleinhans (Cryobiology 1998, 37:271-289) 2P ODEs.

    Uses unreferenced empirical/illustrative generic mammalian reference-cell defaults (Lp=0.65 um/(min*atm),
    empirical Ps default table, 0.58/0.55/1.35 V0 shrink/swell bounds, 4.0/7.5 mol/kg molality tiers; not fitted
    to a specific cell line); membrane permeability is determined from molecular structure (neutral, MW <= 180 Da, TPSA < 95 A^2).
    """
    water_pct = max(float(row.get("water_pct") or 0.0), 1.0)
    w_vol_l_100g = water_pct / 1000.0
    sol_vol_l_100g = w_vol_l_100g
    raw_items: list[tuple[float, float, float, float]] = []  # (moles_100g, ps_cm_min, rho, mw)
    total_osmolality = 0.0
    pen_molality = 0.0

    for _role, _nm, smi, pct in _iter_row_solutes(row):
        mw = max(_solute_descriptors(smi)[0], 18.0)
        ps_cm_min, rho = _solute_ps_and_density(smi)
        moles_100g = pct / mw
        molality = moles_100g / w_vol_l_100g
        total_osmolality += molality
        if ps_cm_min > 0.0:
            pen_molality += molality
        sol_vol_l_100g += (pct / max(rho, 0.6)) / 1000.0
        raw_items.append((moles_100g, ps_cm_min, rho, mw))

    if not raw_items:
        return {
            "osmolality_osm_kg": 0.0,
            "penetrating_molality_mol_kg": 0.0,
            "cell_vmin_1step_ratio": 1.0,
            "cell_vmin_2step_ratio": 1.0,
            "cell_vmin_3step_ratio": 1.0,
            "cell_vmin_protocol_ratio": 1.0,
            "cell_vmax_washout_ratio": 1.0,
            "recommended_protocol": "1-step",
            "osmotic_safety_verdict": "safe",
        }

    # Surface-to-water-volume ratio A / Vw0 = 7.1575e-6 cm^2 / 1.260e-9 cm^3 = 5680.56 cm^-1.
    # Extracellular water volume fraction fw_full = V_water / V_solution scales both 1x isotonic carrier salts
    # (M_salt_ext = M_iso / fw_step) and molar bath CPA concentrations (C_ext_j = fw_eff * m_ext_j).
    a_over_vw0_cm = 5680.56
    m_iso = 0.290
    vbar_sucrose_l_mol = 0.2155
    fw_full = max(w_vol_l_100g / max(sol_vol_l_100g, 1e-6), 0.15)
    m_pen_full: list[float] = []
    ks_molar_list: list[float] = []
    vb_list: list[float] = []
    m_nonpen_full = 0.0

    for moles_100g, ps_cm_min, rho, mw in raw_items:
        m_mol_kg = moles_100g / w_vol_l_100g
        if ps_cm_min > 0.0:
            ks_s = (ps_cm_min * a_over_vw0_cm) / 60.0
            vbar = mw / (1000.0 * max(rho, 0.6))
            m_pen_full.append(m_mol_kg)
            ks_molar_list.append(ks_s)
            vb_list.append(vbar)
        else:
            m_nonpen_full += m_mol_kg

    def _run_fraction_step(
        w_start: float,
        ns_start: list[float],
        frac: float,
        extra_sucrose_molal: float,
        duration_s: float,
    ) -> tuple[float, list[float], float, float]:
        fw_step = max(1.0 - frac * (1.0 - fw_full), 0.15)
        fw_eff = fw_step / (1.0 + fw_step * max(extra_sucrose_molal, 0.0) * vbar_sucrose_l_mol)
        scale_molal = frac * (fw_full / fw_step)
        mp_step = [m_val * scale_molal for m_val in m_pen_full]
        m_nonpen_tot = (m_iso / fw_step) + m_nonpen_full * scale_molal + extra_sucrose_molal
        return _step_kleinhans_2p_stage(
            w_start,
            ns_start,
            mp_step,
            m_nonpen_tot,
            ks_molar_list,
            vb_list,
            duration_s,
            fw_ext=fw_eff,
        )

    zeros = [0.0] * len(m_pen_full)

    # 1. Direct 1-step exposure
    w1, c1, vmin1, _ = _run_fraction_step(1.0, list(zeros), 1.0, 0.0, 180.0)
    # 2. 2-step exposure (45% -> 100% by volume in isotonic carrier)
    w2, c2 = 1.0, list(zeros)
    vmin2 = 1.0
    for frac in (0.45, 1.0):
        w2, c2, vm, _ = _run_fraction_step(w2, c2, frac, 0.0, 150.0)
        vmin2 = min(vmin2, vm)
    # 3. 3-step ramp exposure (25% -> 55% -> 100% by volume in isotonic carrier)
    w3, c3 = 1.0, list(zeros)
    vmin3 = 1.0
    for frac in (0.25, 0.55, 1.0):
        w3, c3, vm, _ = _run_fraction_step(w3, c3, frac, 0.0, 150.0)
        vmin3 = min(vmin3, vm)

    # Illustrative generic mammalian reference-cell tolerance bounds (not cell-line specific):
    # 4.0 / 7.5 mol/kg penetrating molality tiers and 0.58 / 0.55 / 1.35 V0 shrink/swell bounds.
    if vmin1 >= 0.58 and pen_molality <= 4.0:
        rec_prot = "1-step"
        w_end, c_end, vmin_prot = w1, c1, vmin1
        wash_schedule: tuple[tuple[float, float], ...] = ((0.40, 0.0), (0.0, 0.0))
    elif vmin2 >= 0.55 and pen_molality <= 7.5:
        rec_prot = "2-step"
        w_end, c_end, vmin_prot = w2, c2, vmin2
        wash_schedule = ((0.35, 0.35), (0.0, 0.0))
    else:
        rec_prot = "3-step ramp"
        w_end, c_end, vmin_prot = w3, c3, vmin3
        wash_schedule = ((0.50, 0.50), (0.20, 0.35), (0.0, 0.0))

    # Simulate post-thaw washout swelling transient (with sucrose osmotic counter-buffer on multi-step protocols)
    vmax_wash = 1.0
    w_cur, c_cur = w_end, list(c_end)
    for frac, suc_buf_molal in wash_schedule:
        w_cur, c_cur, _, vx = _run_fraction_step(w_cur, c_cur, frac, suc_buf_molal, 150.0)
        vmax_wash = max(vmax_wash, vx)

    if rec_prot == "1-step" and vmin1 >= 0.58 and vmax_wash <= 1.35:
        verdict = "safe"
    elif vmin_prot >= 0.55 and vmax_wash <= 1.35:
        verdict = "ramp_protects"
    else:
        verdict = "osmotic_stress_risk"

    return {
        "osmolality_osm_kg": round(total_osmolality, 2),
        "penetrating_molality_mol_kg": round(pen_molality, 2),
        "cell_vmin_1step_ratio": round(min(vmin1, 1.0), 3),
        "cell_vmin_2step_ratio": round(min(vmin2, 1.0), 3),
        "cell_vmin_3step_ratio": round(min(vmin3, 1.0), 3),
        "cell_vmin_protocol_ratio": round(min(vmin_prot, 1.0), 3),
        "cell_vmax_washout_ratio": round(max(vmax_wash, 1.0), 3),
        "recommended_protocol": rec_prot,
        "osmotic_safety_verdict": verdict,
    }


def compute_recipe_osmotic_metrics(row: Mapping[str, Any]) -> tuple[float, float, str]:
    """Compute ideal solute osmolality (Osm/kg H2O, excluding 0.29 Osm/kg carrier), penetrating molality, and 2P loading tier."""
    excursion = simulate_cell_osmotic_excursion(row)
    return (
        float(excursion["osmolality_osm_kg"]),
        float(excursion["penetrating_molality_mol_kg"]),
        str(excursion["recommended_protocol"]),
    )


def estimate_critical_warming_rate(row: Mapping[str, Any]) -> tuple[float | None, str, str]:
    """Estimate critical warming rate (deg C/min) within fitted Hopkins 2012 Table 1 or calibrated clinical CWR ranges."""
    tot_wt = 0.0
    weighted_ln_q0 = 0.0
    weighted_alpha = 0.0
    weighted_lo = 0.0
    weighted_hi = 0.0
    active_moles: list[float] = []
    active_by_canon: dict[str, float] = {}
    rheo_slots: list[tuple[str, float]] = []
    unfitted = False

    for _role, _nm, smi_raw, pct in _iter_row_solutes(row):
        can_smi = _canonical_solute_smiles(smi_raw) if smi_raw else ""
        tot_wt += pct
        if can_smi:
            active_by_canon[can_smi] = active_by_canon.get(can_smi, 0.0) + pct
        lookup_smi = smi_raw if smi_raw in _HOPKINS_CWR_PARAMS_CANON else can_smi
        if lookup_smi not in _HOPKINS_CWR_PARAMS_CANON:
            unfitted = True
            continue
        ln_q0, alpha = _HOPKINS_CWR_PARAMS_CANON[lookup_smi]
        lo_i, hi_i = _HOPKINS_FIT_RANGE_CANON[lookup_smi]
        weighted_ln_q0 += pct * ln_q0
        weighted_alpha += pct * alpha
        weighted_lo += pct * lo_i
        weighted_hi += pct * hi_i
        mw = max(_solute_descriptors(lookup_smi)[0], 18.0)
        active_moles.append(pct / mw)
        rheo_slots.append((lookup_smi, pct))

    if tot_wt <= 1e-6:
        return None, "unknown", "No solute; CWR not defined"

    # 1. Check calibrated clinical multi-solute CWR families first (VMP, VS55, DP6 / DP6+Sucrose)
    cal_multi = _match_calibrated_multisolute_cwr(active_by_canon, tot_wt)
    if cal_multi is not None:
        cwr_c_min, note = cal_multi
        risk = "low" if cwr_c_min <= 1000.0 else ("moderate" if cwr_c_min <= 60000.0 else "high")
        return cwr_c_min, risk, note

    if unfitted or not active_moles:
        return (
            None,
            "unknown",
            "Outside fitted Hopkins 2012 Table 1 / calibrated clinical CWR range (or solute has no fit); no CWR estimate",
        )

    # Mass-fraction-weighted calibration window equals exact single-solute [lo, hi] for binary mixtures and avoids
    # empty intersections when combining fitted solutes with offset windows (e.g., DMSO + Sucrose).
    lo_mix = weighted_lo / tot_wt
    hi_mix = weighted_hi / tot_wt
    if tot_wt < lo_mix - 2.0 - 1e-9 or tot_wt > hi_mix + 2.0 + 1e-9:
        return (
            None,
            "unknown",
            "Outside fitted Hopkins 2012 Table 1 / calibrated clinical CWR range (or solute has no fit); no CWR estimate",
        )

    c_mass_frac = tot_wt / 100.0
    mean_ln_q0 = weighted_ln_q0 / tot_wt
    mean_alpha = weighted_alpha / tot_wt

    # Binary single-solute rows (len(active_moles) == 1) retain exact Hopkins et al. 2012 Table 1 OLS parity.
    # Multi-solute combinations of fitted solutes apply an uncalibrated heuristic shift.
    synergy_shift = 0.0
    if len(active_moles) >= 2:
        m_tot = sum(active_moles)
        s_mix = -sum((m_i / m_tot) * math.log(max(m_i / m_tot, 1e-9)) for m_i in active_moles if m_i > 0.0)
        wat_pct = float(row.get("water_pct") if row.get("water_pct") is not None else max(100.0 - tot_wt, 0.0))
        tg_mix_c = float(compute_mixture_rheology_and_tg(rheo_slots, wat_pct)["est_tg_c"])
        tg_boost = max(0.0, (tg_mix_c - (-128.5)) * 0.10)
        synergy_shift = min(1.85, 0.72 * s_mix + tg_boost) * c_mass_frac

    ln_q_k_s = mean_ln_q0 - mean_alpha * c_mass_frac - synergy_shift
    cwr_c_min = round(60.0 * math.exp(ln_q_k_s), 1)

    if cwr_c_min <= 1000.0:
        risk = "low"
    elif cwr_c_min <= 60000.0:
        risk = "moderate"
    else:
        risk = "high"
    if len(active_moles) >= 2:
        note = (
            "Hopkins et al., Cryobiology 2012 Table 1 OLS combined with uncalibrated multi-solute heuristic "
            "(mass-weighted window, mixing entropy, and Gordon-Taylor Tg shift); model estimate"
        )
    else:
        note = "Log-linear OLS fit to Hopkins et al., Cryobiology 2012 Table 1 (PMC3500404); model estimate"
    return cwr_c_min, risk, note


def _load_stage4_orca_context(
    solvation_records: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[tuple[Any, Any] | None, dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Load openCOSMO-RS engine and disk .orcacosmo entries (including local ORCA cache when Stage 2 solved ORCA)."""
    from vcw import stage2_solvation as s2

    engine = s2._load_opencosmors_engine()
    if engine is None:
        return None, {}, []

    orca_profiles: dict[str, list[dict[str, Any]]] = {}
    env_dir = s2.resolve_orcacosmo_dir()
    if env_dir is not None:
        orca_profiles = s2._scan_orcacosmo_dir_entries(env_dir)

    has_stage2_orca = bool(
        solvation_records
        and any(
            rec.get("opencosmors_ln_gamma_253k") is not None
            or str(rec.get("provenance") or rec.get("status") or "") == "opencosmors_orca"
            for rec in solvation_records
        )
    )
    use_gen_cache = bool(
        has_stage2_orca
        and s2._should_include_generated_orca_cache()
        and (env_dir is None or env_dir.resolve() != s2.DEFAULT_USER_ORCA_GENERATED_CACHE_DIR.resolve())
    )
    if use_gen_cache:
        for gen_smi, gen_entries in s2._scan_orcacosmo_dir_entries(s2.DEFAULT_USER_ORCA_GENERATED_CACHE_DIR).items():
            if gen_smi not in orca_profiles:
                orca_profiles[gen_smi] = list(gen_entries)
            else:
                orca_profiles[gen_smi].extend(gen_entries)
                orca_profiles[gen_smi].sort(key=s2._orca_entry_sort_key)

    return engine, orca_profiles, list(orca_profiles.get("O", []))


def _select_homogeneous_orca_paths(
    solute_smiles: Sequence[str],
    orca_profiles: Mapping[str, Sequence[Mapping[str, Any]]],
    water_orca_entries: Sequence[Mapping[str, Any]],
    preferred_qc_level: str | None = None,
) -> tuple[str | None, list[Path], Path | None]:
    """Select one QC-consistent (CPCM or COSMO) .orcacosmo path for every active solute and water."""
    if not solute_smiles or not water_orca_entries:
        return None, [], None
    from vcw import stage2_solvation as s2

    pref = str(preferred_qc_level or "").strip().upper()
    candidate_levels = (pref,) if pref in {"CPCM", "COSMO"} else ("CPCM", "COSMO")
    for qc_lvl in candidate_levels:
        wat_match = next((e for e in water_orca_entries if str(e.get("qc_level") or "").upper() == qc_lvl), None)
        if wat_match is None:
            continue
        sol_paths: list[Path] = []
        all_ok = True
        for smi in solute_smiles:
            can_s = _canonical_solute_smiles(smi) or smi
            entries = orca_profiles.get(smi) or orca_profiles.get(can_s)
            if not entries:
                entries = s2._lookup_orca_entries(orca_profiles, can_s, Chem.MolFromSmiles(can_s))
            hit = next((e for e in (entries or ()) if str(e.get("qc_level") or "").upper() == qc_lvl), None)
            if hit is None:
                all_ok = False
                break
            sol_paths.append(Path(hit["path"]))
        if all_ok:
            return qc_lvl, sol_paths, Path(wat_match["path"])
    return None, [], None


def _active_mixture_solutes_and_x(row: Mapping[str, Any]) -> tuple[list[str], np.ndarray] | None:
    """Return canonical active solute SMILES and full [solutes..., water] mole fraction vector."""
    active_smiles: list[str] = []
    moles_by_smi: dict[str, float] = {}
    for _role, _nm, smi_raw, pct in _iter_row_solutes(row):
        smi = _canonical_solute_smiles(smi_raw)
        if not smi:
            return None
        mw = max(_solute_descriptors(smi)[0], 18.0)
        if smi not in moles_by_smi:
            active_smiles.append(smi)
            moles_by_smi[smi] = pct / mw
        else:
            moles_by_smi[smi] += pct / mw
    if not active_smiles:
        return None
    moles = [moles_by_smi[s] for s in active_smiles]
    water_pct = max(float(row.get("water_pct") or 0.0), 0.1)
    moles.append(water_pct / 18.01528)
    x_arr = np.array(moles, dtype=float)
    x_arr /= float(x_arr.sum())
    return active_smiles, x_arr


@contextlib.contextmanager
def _stage4_uploaded_profile_context(
    solvation_records: Sequence[Mapping[str, Any]] | None = None,
    uploaded_orcacosmo: Mapping[str, str] | None = None,
    vt_dir: Path | None = None,
    *,
    need_orca: bool = False,
) -> Iterator[
    tuple[
        tuple[Any, Any] | None,
        dict[str, list[dict[str, Any]]],
        list[dict[str, Any]],
        dict[str, cosmo_sac.SigmaProfile],
    ]
]:
    """Load Stage 4 ORCA and uploaded .orcacosmo/.sigma profiles with deterministic temp-dir cleanup."""
    from vcw import stage2_solvation as s2
    from vcw.stage1_curation import normalize_dipolar_sulfoxides

    vt_uploaded: dict[str, cosmo_sac.SigmaProfile] = {}
    orca_engine: tuple[Any, Any] | None = None
    orca_profiles: dict[str, list[dict[str, Any]]] = {}

    if need_orca:
        orca_engine, orca_profiles, _ = _load_stage4_orca_context(solvation_records)

    if not uploaded_orcacosmo:
        yield orca_engine, orca_profiles, list(orca_profiles.get("O", [])), vt_uploaded
        return

    tmp_ctx = tempfile.TemporaryDirectory(prefix="vcw_s4_profiles_") if (need_orca and orca_engine is not None) else None
    try:
        work_dir = Path(tmp_ctx.name) if tmp_ctx is not None else None
        uploaded_orca_smiles: set[str] = set()
        dummy_warns: list[str] = []
        for idx, (key_smiles, file_text) in enumerate(uploaded_orcacosmo.items()):
            raw_key = str(key_smiles or "").strip()
            key_mol = None if (not raw_key or any(ch.isspace() for ch in raw_key)) else Chem.MolFromSmiles(raw_key)
            if key_mol is None or key_mol.GetNumAtoms() == 0:
                continue
            key_mol = normalize_dipolar_sulfoxides(key_mol)
            key_can = Chem.MolToSmiles(key_mol, canonical=True)
            text_str = str(file_text or "")
            if "#XYZ_FILE" not in text_str and "SURFACE POINTS" not in text_str:
                try:
                    extra_vt = s2._parse_uploaded_vt2005_map({key_can: text_str}, vt_dir, dummy_warns)
                    if key_can in extra_vt:
                        vt_uploaded[key_can] = extra_vt[key_can]
                except Exception:
                    pass
                continue
            if work_dir is None:
                continue
            try:
                parsed_up = s2._parse_orcacosmo_text(text_str)
            except (ValueError, IndexError):
                continue
            geom_smiles = s2._smiles_from_orcacosmo_atoms(parsed_up["atoms"])
            if geom_smiles is not None and not s2._orca_geometry_matches_key(geom_smiles, key_mol):
                continue
            up_qc = s2._extract_qc_level(parsed_up.get("method", ""), parsed_up.get("body_qc_level", ""))
            target = work_dir / f"s4_upload_{idx:02d}.orcacosmo"
            norm_text = s2._normalize_orcacosmo_header_for_opencosmors(text_str, f"solute_{idx:02d}", up_qc)
            target.write_text(norm_text, encoding="utf-8")
            up_entry = {
                "path": target,
                "label": "uploaded",
                "qc_level": up_qc,
                "method": parsed_up.get("method", ""),
                "charge_set": parsed_up.get("charge_set", "uncorrected"),
                "depth": 0,
                "uploaded": True,
            }
            if key_can not in uploaded_orca_smiles:
                orca_profiles[key_can] = [up_entry]
                uploaded_orca_smiles.add(key_can)
            else:
                orca_profiles[key_can].append(up_entry)
                orca_profiles[key_can].sort(key=s2._orca_entry_sort_key)

        yield orca_engine, orca_profiles, list(orca_profiles.get("O", [])), vt_uploaded
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def _preferred_orca_qc_for_row(
    row: Mapping[str, Any],
    lngamma_map: Mapping[str, Any] | None,
) -> str | None:
    """Infer a consistent openCOSMO-RS QC level (CPCM vs COSMO) when every active solute agrees."""
    if not lngamma_map:
        return None
    qcs: list[str] = []
    for _role, _nm, smi, _pct in _iter_row_solutes(row):
        raw = lngamma_map.get(smi) or lngamma_map.get(_canonical_solute_smiles(smi))
        ql = str(raw.get("opencosmors_qc_level") or "").strip().upper() if isinstance(raw, Mapping) else ""
        qcs.append(ql)
    if not qcs or any(q not in {"CPCM", "COSMO"} for q in qcs):
        return None
    unique_qcs = set(qcs)
    return next(iter(unique_qcs)) if len(unique_qcs) == 1 else None


def _mixture_excess_gibbs_253k(
    row: Mapping[str, Any],
    vt_dir: Path | None,
    water_prof: cosmo_sac.SigmaProfile | None,
    cas_by_smiles: Mapping[str, str] | None = None,
    *,
    uploaded_vt_profiles: Mapping[str, cosmo_sac.SigmaProfile] | None = None,
    orca_engine: tuple[Any, Any] | None = None,
    orca_profiles: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    water_orca_entries: Sequence[Mapping[str, Any]] | None = None,
    preferred_orca_qc_level: str | None = None,
) -> float | None:
    """Compute exact multi-component G^E/RT at 253.15 K via COSMO-SAC or QC-consistent openCOSMO-RS."""
    parsed_mix = _active_mixture_solutes_and_x(row)
    if parsed_mix is None:
        return None
    active_smiles, x_arr = parsed_mix

    # 1. Exact COSMO-SAC multi-component G^E/RT when all active solutes have VT-2005 / UD-2017 / uploaded profiles
    eff_water_prof = (uploaded_vt_profiles or {}).get("O") or water_prof
    if eff_water_prof is not None and (vt_dir is not None or uploaded_vt_profiles):
        profs: list[cosmo_sac.SigmaProfile] = []
        all_vt = True
        for smi in active_smiles:
            prof = (uploaded_vt_profiles or {}).get(smi) or _verified_vt_profile(smi, vt_dir, cas_by_smiles)
            if prof is None:
                all_vt = False
                break
            profs.append(prof)
        if all_vt and profs:
            profs.append(eff_water_prof)
            lng_arr = cosmo_sac.ln_gamma(253.15, x_arr, profs)
            return round(float(np.dot(x_arr, lng_arr)), 4)

    # 2. Exact openCOSMO-RS (openCOSMORS24a) multi-component G^E/RT when all active solutes + water share one QC level
    if orca_engine is not None and orca_profiles and water_orca_entries:
        from vcw.stage2_solvation import _opencosmors_multicomponent_ln_gamma

        _qc_lvl, sol_paths, wat_path = _select_homogeneous_orca_paths(
            active_smiles,
            orca_profiles,
            water_orca_entries,
            preferred_qc_level=preferred_orca_qc_level,
        )
        if sol_paths and wat_path is not None:
            try:
                lng_arr = _opencosmors_multicomponent_ln_gamma(
                    orca_engine, [*sol_paths, wat_path], x_arr, 253.15
                )
                val = float(np.dot(x_arr, lng_arr))
                if math.isfinite(val):
                    return round(val, 4)
            except Exception:
                return None

    return None


def _batch_opencosmors_excess_gibbs_253k(
    jobs: Sequence[tuple[int, Mapping[str, Any], str | None]],
    orca_engine: tuple[Any, Any] | None,
    orca_profiles: Mapping[str, Sequence[Mapping[str, Any]]],
    water_orca_entries: Sequence[Mapping[str, Any]],
) -> dict[int, float]:
    """Batch multi-component openCOSMORS24a G^E/RT calculations per QC level so each .orcacosmo file parses once."""
    if not jobs or orca_engine is None or not orca_profiles or not water_orca_entries:
        return {}

    grouped: dict[str, list[tuple[int, list[Path], Path, np.ndarray]]] = {}
    for pos_idx, row, pref_qc in jobs:
        parsed_mix = _active_mixture_solutes_and_x(row)
        if parsed_mix is None:
            continue
        active_smiles, x_arr = parsed_mix
        qc_lvl, sol_paths, wat_path = _select_homogeneous_orca_paths(
            active_smiles,
            orca_profiles,
            water_orca_entries,
            preferred_qc_level=pref_qc,
        )
        if qc_lvl is not None and sol_paths and wat_path is not None:
            grouped.setdefault(qc_lvl, []).append((pos_idx, sol_paths, wat_path, x_arr))

    from vcw import stage2_solvation as s2

    cosmors_cls, param_fn = orca_engine
    results: dict[int, float] = {}
    for _qc_lvl, items in grouped.items():
        uncached_items: list[tuple[int, list[Path], Path, np.ndarray]] = []
        for item in items:
            pos_idx, sol_paths, wat_path, x_arr = item
            all_paths = (*sol_paths, wat_path)
            sigs = tuple(s2._orca_file_sig(p) for p in all_paths)
            ck = (
                (id(cosmors_cls), id(param_fn), sigs, tuple(round(float(x), 8) for x in x_arr), 253.15)
                if all(s is not None for s in sigs)
                else None
            )
            cached_lng = s2._OPENCOSMORS_MULTI_CACHE.get(ck) if ck is not None else None
            if cached_lng is not None:
                ge_val = float(np.dot(x_arr, cached_lng))
                if math.isfinite(ge_val):
                    results[pos_idx] = round(ge_val, 4)
            else:
                uncached_items.append(item)

        if not uncached_items:
            continue

        unique_paths: list[Path] = []
        path_to_idx: dict[str, int] = {}
        for _, sol_paths, wat_path, _ in uncached_items:
            for p in (*sol_paths, wat_path):
                key = str(p)
                if key not in path_to_idx:
                    path_to_idx[key] = len(unique_paths)
                    unique_paths.append(p)
        n_mol = len(unique_paths)
        try:
            crs = cosmors_cls(param_fn())
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for p in unique_paths:
                    crs.add_molecule([str(p)])
                padded_xs: list[np.ndarray] = []
                for _, sol_paths, wat_path, x_arr in uncached_items:
                    x_pad = np.zeros(n_mol, dtype=float)
                    for comp_i, p in enumerate((*sol_paths, wat_path)):
                        x_pad[path_to_idx[str(p)]] += float(x_arr[comp_i])
                    padded_xs.append(x_pad)
                    crs.add_job(x_pad, 253.15, refst="pure_component")
                out = crs.calculate()
            lng_mat = np.asarray(out["tot"]["lng"], dtype=float)
            for job_i, (pos_idx, sol_paths, wat_path, x_arr) in enumerate(uncached_items):
                xp = padded_xs[job_i]
                nz = xp > 0.0
                if not np.any(nz):
                    continue
                comp_lng = np.array(
                    [float(lng_mat[job_i, path_to_idx[str(p)]]) for p in (*sol_paths, wat_path)],
                    dtype=float,
                )
                if not np.all(np.isfinite(comp_lng)):
                    continue
                ge_val = float(np.dot(x_arr, comp_lng))
                if math.isfinite(ge_val):
                    results[pos_idx] = round(ge_val, 4)
                    sigs = tuple(s2._orca_file_sig(p) for p in (*sol_paths, wat_path))
                    if all(s is not None for s in sigs):
                        ck = (id(cosmors_cls), id(param_fn), sigs, tuple(round(float(x), 8) for x in x_arr), 253.15)
                        if len(s2._OPENCOSMORS_MULTI_CACHE) >= s2._OPENCOSMORS_CACHE_MAX:
                            s2._OPENCOSMORS_MULTI_CACHE.pop(next(iter(s2._OPENCOSMORS_MULTI_CACHE)))
                        s2._OPENCOSMORS_MULTI_CACHE[ck] = comp_lng.copy()
        except Exception:
            # Fall back to single-well evaluation if a batch hits an unexpected profile issue
            for pos_idx, sol_paths, wat_path, x_arr in uncached_items:
                try:
                    lng_one = s2._opencosmors_multicomponent_ln_gamma(
                        orca_engine, [*sol_paths, wat_path], x_arr, 253.15
                    )
                    ge_val = float(np.dot(x_arr, lng_one))
                    if math.isfinite(ge_val):
                        results[pos_idx] = round(ge_val, 4)
                except Exception:
                    continue
    return results


def _detect_bundled_upload_kind(csv_text: str | None) -> str | None:
    """Identify whether uploaded_plate_csv matches a bundled benchmark or carries illustrative non-measured notes."""
    if not csv_text or not csv_text.strip():
        return None
    norm_in = csv_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").strip()
    for kind, path in (("hopkins", HOPKINS_CWR_CSV_PATH), ("sample", SAMPLE_UPLOAD_CSV_PATH)):
        if path.is_file():
            norm_ref = path.read_text(encoding="utf-8").lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").strip()
            if norm_in == norm_ref:
                return kind
    if "illustrative values, not measured data" in norm_in.lower():
        return "sample"
    return None


def _composition_group_key(row: Mapping[str, Any]) -> str:
    """Build a canonical recipe composition group key so duplicate wells never straddle CV folds."""
    parts: list[tuple[str, float]] = []
    for _role, nm, smi, raw_pct in _iter_row_solutes(row):
        pct = round(float(raw_pct), 2)
        if pct > 1e-6:
            ident = str(smi or nm or "").strip()
            parts.append((ident, pct))
    return str(tuple(sorted(parts)))


def _format_cwr_console(raw_cwr: Any) -> str:
    """Format CWR consistently across backend console logs and summaries."""
    if raw_cwr is None:
        return "out of range"
    val = float(raw_cwr)
    if val >= 1.0e4:
        exp = int(math.floor(math.log10(val)))
        mant = val / (10.0**exp)
        if mant >= 9.95:
            mant = 1.0
            exp += 1
        return f"{mant:.1f} x 10^{exp} C/min"
    if val >= 100.0:
        return f"{val:.0f} C/min"
    return f"{val:.1f} C/min"


def run_active_learning_plate(
    candidates: list[dict[str, Any]] | None = None,
    uploaded_plate_csv: str | None = None,
    exploration_beta: float = 1.2,
    viability_floor_pct: float = 70.0,
    solvation_records: Sequence[Mapping[str, Any]] | None = None,
    uploaded_orcacosmo: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Fit a monotone 5-seed bootstrap LightGBM ensemble and design a diverse 96-well plate.

    Cross-validation metrics evaluate the exact 5-bootstrap bagged ensemble alongside a 2-feature
    logistic-regression baseline on identical folds, reported only when n_train >= MIN_CV_ROWS
    with both glass and non-glass outcomes. The viability model and gate run only when the training
    rows carry measured viability_pct values; otherwise predicted viability is null.
    """
    has_upload = uploaded_plate_csv is not None and bool(uploaded_plate_csv.strip())
    if has_upload:
        try:
            literature_table = load_literature_table()
        except (FileNotFoundError, OSError):
            literature_table = []
    else:
        literature_table = load_literature_table()
    bundled_upload_kind = _detect_bundled_upload_kind(uploaded_plate_csv)
    warnings_out: list[str] = []

    if has_upload and uploaded_plate_csv is not None:
        training_rows, empty_wells_masked = parse_formulation_csv(
            uploaded_plate_csv,
            origin=DataOrigin.uploaded_assay,
        )
        data_source = DataOrigin.uploaded_assay.value
    else:
        training_rows = load_literature_vitrification_records()
        empty_wells_masked = 0
        data_source = DataOrigin.literature_measured.value

    is_illustrative = bundled_upload_kind == "sample"
    if bundled_upload_kind == "hopkins":
        calibration_source_label = "Hopkins 2012 benchmark plate (built-in)"
    elif is_illustrative:
        calibration_source_label = "Illustrative example plate (built-in)"
        warnings_out.append(
            "Calibration plate contains illustrative example values (not measured wet-lab data); CV metrics and viability scores are illustrative only."
        )
    elif data_source == DataOrigin.uploaded_assay.value:
        calibration_source_label = "Uploaded lab plate CSV"
    else:
        calibration_source_label = "Hopkins et al. (2012, % w/w)"

    n_train = len(training_rows)
    if n_train < 4:
        raise ValueError(f"Active learning requires at least 4 non-empty training formulations, got {n_train}.")

    # Composition features, plus log10 cooling rate when every training row reports one.
    # Literature rows span multiple cooling rates, so the same composition can be glass fast and ice slow.
    X_comp = _featurize_rows(training_rows)
    rate_col = _cooling_rate_feature(training_rows)
    n_with_rate = sum(
        1
        for r in training_rows
        if r.get("cooling_rate_c_min") is not None
        and math.isfinite(float(r["cooling_rate_c_min"]))
        and float(r["cooling_rate_c_min"]) > 0.0
    )
    if rate_col is None and 0 < n_with_rate < n_train:
        warnings_out.append(
            f"cooling_rate_c_min was present on {n_with_rate}/{n_train} rows and blank on {n_train - n_with_rate}; "
            "omitted cooling-rate feature across the dataset so all training rows share a consistent feature space."
        )
    cooling_rate_feature_used = rate_col is not None
    prediction_cooling_rate_c_min: float | None = None
    if cooling_rate_feature_used:
        X_train = np.hstack([X_comp, rate_col])
        # Score candidate wells at the 25th-percentile training cooling rate (1062 C/min = 17.7 K/s on the
        # Hopkins 2012 seed), where both vitrified glass and crystalline ice controls are measured side by side.
        prediction_cooling_rate_c_min = round(float(10.0 ** np.percentile(rate_col, 25)), 1)
    else:
        X_train = X_comp

    glass_monotone = _glass_monotone_vector(X_train.shape[1], cooling_rate_feature_used)
    state_map = {"glass": 1.0, "haze": 0.45, "ice": 0.0}
    y_glass_cont = np.array([state_map[str(r["state"])] for r in training_rows], dtype=float)
    y_glass_bin = np.array([1 if str(r["state"]) == "glass" else 0 for r in training_rows], dtype=int)

    # Viability is optional: train a viability model only when enough rows carry measured viability_pct
    viab_idx = np.array(
        [i for i, r in enumerate(training_rows) if r.get("viability_pct") is not None],
        dtype=int,
    )
    n_viab = int(len(viab_idx))
    viability_enabled = n_viab >= MIN_VIABILITY_ROWS
    viability_model_status = "trained" if viability_enabled else "no_viability_data"
    y_viab = np.array([float(training_rows[i]["viability_pct"]) for i in viab_idx], dtype=float)
    X_viab = X_train[viab_idx] if viability_enabled else X_train[:0]

    # Step 1: out-of-fold validation of the deployed 5-bootstrap bagged ensemble + simple LR baseline
    pos_count = int(np.sum(y_glass_bin == 1))
    neg_count = int(np.sum(y_glass_bin == 0))
    ensemble_size = 5
    baseline_feature_cols = [4, 10] if cooling_rate_feature_used else [4]
    baseline_feature_names = (
        ["total_solute_pct", "log10_cooling_rate_c_min"] if cooling_rate_feature_used else ["total_solute_pct"]
    )
    comp_groups = np.array([_composition_group_key(r) for r in training_rows])
    n_unique_compositions = int(len(set(comp_groups.tolist())))
    pos_groups = int(len(set(comp_groups[y_glass_bin == 1].tolist())))
    neg_groups = int(len(set(comp_groups[y_glass_bin == 0].tolist())))
    cv_metrics: dict[str, Any] = {
        "oof_roc_auc": None,
        "oof_brier": None,
        "baseline_auc": None,
        "baseline_brier": None,
        "baseline_features": baseline_feature_names,
        "oof_spearman_rho": None,
        "folds": None,
        "ensemble_size": ensemble_size,
        "n_training_rows": n_train,
        "n_unique_compositions": n_unique_compositions,
        "n_glass": pos_count,
        "n_not_glass": neg_count,
        "is_illustrative_sample": is_illustrative,
        "warning": warnings_out[0] if is_illustrative and warnings_out else None,
        "reason": None,
        "viability_reason": None,
    }
    if n_train < MIN_CV_ROWS:
        cv_metrics["reason"] = (
            f"Not computed: {n_train} training rows, fewer than the {MIN_CV_ROWS} needed for cross-validation."
        )
    elif min(pos_count, neg_count) < MIN_CV_ROWS_PER_CLASS:
        cv_metrics["reason"] = (
            f"Not computed: {pos_count} glass and {neg_count} non-glass rows; each class needs at least "
            f"{MIN_CV_ROWS_PER_CLASS} rows."
        )
    elif min(pos_groups, neg_groups) < MIN_CV_ROWS_PER_CLASS:
        cv_metrics["reason"] = (
            f"Not computed: {pos_groups} distinct glass and {neg_groups} distinct non-glass compositions; "
            f"each class needs at least {MIN_CV_ROWS_PER_CLASS} distinct compositions for grouped cross-validation."
        )
    else:
        n_folds = min(5, pos_groups, neg_groups)
        splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=42)
        oof_glass_pred = np.zeros(n_train, dtype=float)
        oof_base_pred = np.zeros(n_train, dtype=float)
        X_base = X_train[:, baseline_feature_cols]
        folds_valid = True
        for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(X_train, y_glass_bin, comp_groups)):
            if len(set(y_glass_bin[train_idx].tolist())) < 2:
                folds_valid = False
                break
            fold_rng = np.random.default_rng(1001 + fold_idx)
            fold_boot_preds = np.zeros((ensemble_size, len(val_idx)), dtype=float)
            y_fold_cont = y_glass_cont[train_idx]
            X_fold = X_train[train_idx]
            n_fold_tr = len(train_idx)
            for seed_idx in range(ensemble_size):
                b_idx = fold_rng.choice(n_fold_tr, size=n_fold_tr, replace=True)
                if np.std(y_fold_cont[b_idx]) < 1e-6:
                    b_idx = np.arange(n_fold_tr)
                fold_model = _fit_lgbm_regressor(
                    X_fold[b_idx],
                    y_fold_cont[b_idx],
                    seed=200 + seed_idx,
                    monotone_constraints=glass_monotone,
                )
                fold_boot_preds[seed_idx] = np.clip(fold_model.predict(X_train[val_idx]), 0.0, 1.0)
            oof_glass_pred[val_idx] = np.clip(np.mean(fold_boot_preds, axis=0), 0.0, 1.0)

            base_clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
            base_clf.fit(X_base[train_idx], y_glass_bin[train_idx])
            oof_base_pred[val_idx] = np.clip(base_clf.predict_proba(X_base[val_idx])[:, 1], 0.0, 1.0)

        if folds_valid:
            cv_metrics["oof_roc_auc"] = round(float(roc_auc_score(y_glass_bin, oof_glass_pred)), 4)
            cv_metrics["oof_brier"] = round(float(brier_score_loss(y_glass_bin, oof_glass_pred)), 4)
            cv_metrics["baseline_auc"] = round(float(roc_auc_score(y_glass_bin, oof_base_pred)), 4)
            cv_metrics["baseline_brier"] = round(float(brier_score_loss(y_glass_bin, oof_base_pred)), 4)
            cv_metrics["folds"] = n_folds
        else:
            cv_metrics["reason"] = (
                "Not computed: composition-grouped folds lacked both classes in one or more training splits."
            )

    if not viability_enabled:
        cv_metrics["viability_reason"] = (
            "Not computed: no measured viability values in the training set."
            if n_viab == 0
            else f"Not computed: only {n_viab} rows carry measured viability (need at least {MIN_VIABILITY_ROWS})."
        )
    elif n_viab < MIN_CV_ROWS:
        cv_metrics["viability_reason"] = (
            f"Not computed: {n_viab} viability rows, fewer than the {MIN_CV_ROWS} needed for cross-validation."
        )
    elif float(np.std(y_viab)) < 1e-9:
        cv_metrics["viability_reason"] = "Not computed: viability values have zero variance."
    else:
        viab_groups = comp_groups[viab_idx]
        n_viab_groups = int(len(set(viab_groups.tolist())))
        if n_viab_groups < 2:
            cv_metrics["viability_reason"] = (
                "Not computed: at least 2 distinct compositions are required for viability cross-validation."
            )
        else:
            viab_splitter = GroupKFold(n_splits=min(5, n_viab_groups))
            oof_viab_pred = np.zeros(n_viab, dtype=float)
            for fold_idx, (train_idx, val_idx) in enumerate(viab_splitter.split(X_viab, y_viab, viab_groups)):
                v_fold_rng = np.random.default_rng(2001 + fold_idx)
                v_fold_preds = np.zeros((ensemble_size, len(val_idx)), dtype=float)
                n_v_tr = len(train_idx)
                y_v_tr = y_viab[train_idx]
                X_v_tr = X_viab[train_idx]
                for seed_idx in range(ensemble_size):
                    vb_idx = v_fold_rng.choice(n_v_tr, size=n_v_tr, replace=True)
                    if np.std(y_v_tr[vb_idx]) < 1e-6:
                        vb_idx = np.arange(n_v_tr)
                    fold_viab_model = _fit_lgbm_regressor(X_v_tr[vb_idx], y_v_tr[vb_idx], seed=300 + seed_idx)
                    v_fold_preds[seed_idx] = np.clip(fold_viab_model.predict(X_viab[val_idx]), 0.0, 100.0)
                oof_viab_pred[val_idx] = np.clip(np.mean(v_fold_preds, axis=0), 0.0, 100.0)
            if float(np.std(oof_viab_pred)) < 1e-9:
                cv_metrics["viability_reason"] = "Not computed: out-of-fold viability predictions have zero variance."
            else:
                rho = float(spearmanr(y_viab, oof_viab_pred).statistic)
                if math.isnan(rho):
                    cv_metrics["viability_reason"] = "Not computed: viability values or predictions have zero variance."
                else:
                    cv_metrics["oof_spearman_rho"] = round(rho, 4)

    # Step 2: fit 5-seed bootstrap monotone LightGBM ensembles on the full active dataset
    pen_list, amide_list, sugar_list = _extract_solute_palettes(candidates)
    pool_rows = _build_candidate_pool(pen_list, amide_list, sugar_list)
    X_pool = _featurize_rows(pool_rows)
    if cooling_rate_feature_used and prediction_cooling_rate_c_min is not None:
        rate_val = math.log10(prediction_cooling_rate_c_min)
        X_pool = np.hstack([X_pool, np.full((len(pool_rows), 1), rate_val)])

    boot_rng = np.random.default_rng(1001)
    glass_boot_preds = np.zeros((ensemble_size, len(pool_rows)), dtype=float)
    viab_boot_preds = np.zeros((ensemble_size, len(pool_rows)), dtype=float)

    for seed_idx in range(ensemble_size):
        boot_indices = boot_rng.choice(n_train, size=n_train, replace=True)
        # Ensure bootstrap sample contains variance in outcome
        if np.std(y_glass_cont[boot_indices]) < 1e-6:
            boot_indices = np.arange(n_train)
        g_model = _fit_lgbm_regressor(
            X_train[boot_indices],
            y_glass_cont[boot_indices],
            seed=200 + seed_idx,
            monotone_constraints=glass_monotone,
        )
        glass_boot_preds[seed_idx] = np.clip(g_model.predict(X_pool), 0.0, 1.0)
        if viability_enabled:
            v_boot = boot_rng.choice(n_viab, size=n_viab, replace=True)
            if np.std(y_viab[v_boot]) < 1e-6:
                v_boot = np.arange(n_viab)
            v_model = _fit_lgbm_regressor(X_viab[v_boot], y_viab[v_boot], seed=300 + seed_idx)
            viab_boot_preds[seed_idx] = np.clip(v_model.predict(X_pool), 0.0, 100.0)

    mean_glass = np.clip(np.mean(glass_boot_preds, axis=0), 0.0, 1.0)
    std_glass = np.std(glass_boot_preds, axis=0)

    # Integrate verified Stage 2 sub-zero solvation affinity (ln(gamma, 253.15 K)) and warming CWR preference
    cas_by_smiles: dict[str, str] = {}
    if candidates:
        for cand in candidates:
            raw_smi = str(cand.get("canonical_smiles") or cand.get("smiles") or "").strip()
            raw_cas = str(cand.get("cas_number") or cand.get("cas") or "").strip()
            if raw_smi and raw_cas:
                can_c = _canonical_solute_smiles(raw_smi)
                cas_by_smiles.setdefault(can_c, raw_cas)

    palette_smiles = {
        smi
        for group in (pen_list, amide_list, sugar_list)
        for _nm, smi in group
        if smi
    }
    lngamma_map = _build_solute_lngamma_map(palette_smiles, solvation_records, cas_by_smiles=cas_by_smiles)
    plate_preferred_engine = _select_plate_preferred_engine(palette_smiles, lngamma_map)
    pool_lngamma_eval = [
        _mixture_solute_ln_gamma_253k(r, lngamma_map, preferred_engine=plate_preferred_engine) for r in pool_rows
    ]
    pool_lng253 = [val for val, _ in pool_lngamma_eval]
    pool_lng_src = [src for _, src in pool_lngamma_eval]
    solvation_bonus = np.array(
        [float(np.clip(-0.042 * val, -0.025, 0.068)) if val is not None else 0.0 for val in pool_lng253],
        dtype=float,
    )
    pool_cwr_eval = [estimate_critical_warming_rate(r) for r in pool_rows]
    cwr_bonus = np.array(
        [
            float(np.clip((4.5 - math.log10(max(cwr_v, 0.1))) * 0.012, -0.025, 0.025)) if cwr_v is not None else 0.0
            for cwr_v, _, _ in pool_cwr_eval
        ],
        dtype=float,
    )

    # Step 3: UCB acquisition + solvation & CWR tie-breakers, gated by viability floor when viability data exist
    raw_ucb = mean_glass + float(exploration_beta) * std_glass + solvation_bonus + cwr_bonus
    mean_viab: np.ndarray | None = None
    meets_floor: np.ndarray | None = None
    if viability_enabled:
        mean_viab = np.clip(np.mean(viab_boot_preds, axis=0), 0.0, 100.0)
        meets_floor = mean_viab >= float(viability_floor_pct)
        viab_ratio = np.clip(mean_viab / max(float(viability_floor_pct), 1.0), 0.05, 1.0)
        safety_multiplier = np.where(meets_floor, 1.0, 0.20 * viab_ratio)
        raw_ucb = raw_ucb * safety_multiplier

    # Step 4: applicability-domain check and structured 96-well plate synthesis (A1..H12)
    training_domain = build_training_domain(training_rows)
    pool_domain_eval = [assess_well_domain(r, training_domain) for r in pool_rows]
    pool_in_domain = np.array([flag for flag, _ in pool_domain_eval], dtype=bool)
    pool_domain_notes = [note for _, note in pool_domain_eval]
    in_domain_tiebreak = np.where(pool_in_domain, 1e-6, 0.0)

    def _primary_solute_key(r_item: Mapping[str, Any]) -> str:
        return str(
            r_item.get("penetrating_cpa_smiles")
            or r_item.get("extracellular_sugar_smiles")
            or r_item.get("amide_modulator_smiles")
            or r_item.get("penetrating_cpa_name")
            or "None"
        )

    comp_coords = X_pool[:, :3]  # (penetrating_pct, amide_pct, sugar_pct)
    triplet_keys = [
        (
            str(r["penetrating_cpa_smiles"] or r["penetrating_cpa_name"]),
            str(r["amide_modulator_smiles"] or r["amide_modulator_name"]),
            str(r["extracellular_sugar_smiles"] or r["extracellular_sugar_name"]),
        )
        for r in pool_rows
    ]
    is_binary_arr = np.array(
        [
            sum(
                1
                for col in ("penetrating_cpa_pct", "amide_modulator_pct", "extracellular_sugar_pct")
                if float(r.get(col) or 0.0) > 1e-6
            )
            == 1
            for r in pool_rows
        ],
        dtype=bool,
    )
    is_glass_arr = mean_glass >= GLASS_PROB_MIN
    is_haze_arr = (mean_glass >= HAZE_PROB_MIN) & (mean_glass < GLASS_PROB_MIN)
    is_ice_arr = mean_glass < HAZE_PROB_MIN

    selected_indices: list[int] = []
    selected_roles: list[str] = []
    available_mask = np.ones(len(pool_rows), dtype=bool)
    max_proximity_penalty = np.zeros(len(pool_rows), dtype=float)
    triplet_counts: dict[tuple[str, str, str], int] = {}

    def _record_pick(pick_idx: int) -> None:
        available_mask[pick_idx] = False
        tkey = triplet_keys[pick_idx]
        triplet_counts[tkey] = triplet_counts.get(tkey, 0) + 1
        dists = np.linalg.norm(comp_coords - comp_coords[pick_idx], axis=1)
        same_chem = np.array([1.0 if k == tkey else 0.35 for k in triplet_keys], dtype=float)
        prox = same_chem * np.exp(-dists / 5.5)
        np.maximum(max_proximity_penalty, prox, out=max_proximity_penalty)

    n_total = min(96, len(pool_rows))
    if n_total == 96:
        # 1. Reserve H1..H4 first: 4 single-solute positive glass benchmark controls
        control_pos_picks: list[int] = []
        pos_solute_counts: dict[str, int] = {}
        for _ in range(4):
            sol_pen = np.array(
                [0.45 * pos_solute_counts.get(_primary_solute_key(r), 0) for r in pool_rows],
                dtype=float,
            )
            pos_viab_bonus = np.where(meets_floor, 1.00, 0.0) if meets_floor is not None else 0.0
            pos_scores = np.where(
                available_mask,
                mean_glass
                + np.where(is_binary_arr, 1.50, 0.0)
                + np.where(is_glass_arr, 2.00, 0.0)
                + pos_viab_bonus
                + np.where(pool_in_domain, 0.55, 0.0)
                - sol_pen
                - 0.22 * max_proximity_penalty,
                -1e9,
            )
            p_idx = int(np.argmax(pos_scores))
            _record_pick(p_idx)
            p_sol = _primary_solute_key(pool_rows[p_idx])
            pos_solute_counts[p_sol] = pos_solute_counts.get(p_sol, 0) + 1
            control_pos_picks.append(p_idx)
        control_pos_picks.sort(key=lambda idx_val: float(mean_glass[idx_val]), reverse=True)

        # 2. Reserve H5..H12 second: 8 sub-critical single-solute crystalline ice dilution controls
        control_ice_picks: list[int] = []
        ice_solute_counts: dict[str, int] = {}
        for _ in range(8):
            ice_pen = np.array(
                [0.18 * ice_solute_counts.get(_primary_solute_key(r), 0) for r in pool_rows],
                dtype=float,
            )
            ice_scores = np.where(
                available_mask,
                (1.0 - mean_glass)
                + np.where(is_binary_arr, 1.50, 0.0)
                + np.where(is_ice_arr, 2.00, 0.0)
                + np.where(pool_in_domain, 0.25, 0.0)
                - ice_pen
                - 0.28 * max_proximity_penalty,
                -1e9,
            )
            c_idx = int(np.argmax(ice_scores))
            _record_pick(c_idx)
            c_sol = _primary_solute_key(pool_rows[c_idx])
            ice_solute_counts[c_sol] = ice_solute_counts.get(c_sol, 0) + 1
            control_ice_picks.append(c_idx)
        control_ice_picks.sort(key=lambda idx_val: float(mean_glass[idx_val]), reverse=True)

        # 3. Select Row G (12 wells): critical-concentration boundary titration zone (translucent haze)
        boundary_raw = (
            1.0
            - np.abs(mean_glass - 0.51)
            + 0.35 * std_glass
            + np.where(is_haze_arr, 2.00, 0.0)
            + np.where(~is_binary_arr, 0.15, 0.0)
        )
        if viability_enabled and meets_floor is not None:
            boundary_raw = np.where(meets_floor, boundary_raw, 0.25 * boundary_raw)
        boundary_picks: list[int] = []
        for _ in range(12):
            triplet_penalties = np.array(
                [0.04 * triplet_counts.get(tkey, 0) for tkey in triplet_keys],
                dtype=float,
            )
            b_scores = np.where(
                available_mask,
                boundary_raw - 0.28 * max_proximity_penalty - triplet_penalties,
                -1e9,
            )
            b_idx = int(np.argmax(b_scores))
            _record_pick(b_idx)
            boundary_picks.append(b_idx)
        boundary_picks.sort(key=lambda idx_val: float(mean_glass[idx_val]), reverse=True)

        # 4. Select Rows A-F (72 wells): primary multi-component vitrification candidates
        enforce_multi = int(np.sum(available_mask & (~is_binary_arr))) >= 72
        non_high_cwr_arr = np.array([rk in {"low", "moderate"} for _, rk, _ in pool_cwr_eval], dtype=bool)
        if viability_enabled and meets_floor is not None:
            viab_tier_bonus = np.where(meets_floor & (~is_ice_arr), 2.50, np.where(meets_floor, 0.80, 0.0))
            glass_tier_bonus = np.where(is_glass_arr & meets_floor, 1.50, np.where(is_glass_arr, 0.35, 0.0))
            warming_tier_bonus = np.where(is_glass_arr & meets_floor & non_high_cwr_arr, 0.14, 0.0)
        else:
            viab_tier_bonus = np.zeros(len(pool_rows), dtype=float)
            glass_tier_bonus = np.where(is_glass_arr, 1.50, 0.0)
            warming_tier_bonus = np.where(is_glass_arr & non_high_cwr_arr, 0.14, 0.0)

        primary_picks: list[int] = []
        primary_pen_counts: dict[str, int] = {}
        primary_pen_pass: dict[int, int] = {}
        for _ in range(72):
            primary_mask = available_mask & (~is_binary_arr) if enforce_multi else available_mask
            triplet_penalties = np.array(
                [0.035 * triplet_counts.get(tkey, 0) for tkey in triplet_keys],
                dtype=float,
            )
            pen_sol_penalties = np.array(
                [0.032 * primary_pen_counts.get(_primary_solute_key(r), 0) for r in pool_rows],
                dtype=float,
            )
            effective_scores = np.where(
                primary_mask,
                raw_ucb
                + viab_tier_bonus
                + np.where(~is_binary_arr, 0.60, 0.0)
                + glass_tier_bonus
                + warming_tier_bonus
                - 0.30 * max_proximity_penalty
                - triplet_penalties
                - pen_sol_penalties
                + in_domain_tiebreak,
                -1e9,
            )
            best_idx = int(np.argmax(effective_scores))
            _record_pick(best_idx)
            p_cname = _primary_solute_key(pool_rows[best_idx])
            cur_pass = primary_pen_counts.get(p_cname, 0)
            primary_pen_counts[p_cname] = cur_pass + 1
            primary_pen_pass[best_idx] = cur_pass
            primary_picks.append(best_idx)
        primary_picks.sort(
            key=lambda idx_val: (
                1 if (meets_floor is not None and bool(meets_floor[idx_val])) else 0,
                1 if bool(is_glass_arr[idx_val]) else 0,
                1 if pool_cwr_eval[idx_val][1] in {"low", "moderate"} else 0,
                -primary_pen_pass.get(idx_val, 0),
                round(float(raw_ucb[idx_val]), 4),
                1 if pool_lng253[idx_val] is not None else 0,
                1 if bool(pool_in_domain[idx_val]) else 0,
                float(raw_ucb[idx_val]),
            ),
            reverse=True,
        )

        selected_indices = [*primary_picks, *boundary_picks, *control_pos_picks, *control_ice_picks]
        selected_roles = [
            *(["primary_candidate"] * 72),
            *(["boundary_titration"] * 12),
            *(["positive_control"] * 4),
            *(["ice_control"] * 8),
        ]
    else:
        for _ in range(n_total):
            triplet_penalties = np.array(
                [0.035 * triplet_counts.get(tkey, 0) for tkey in triplet_keys],
                dtype=float,
            )
            effective_scores = np.where(
                available_mask,
                raw_ucb - 0.32 * max_proximity_penalty - triplet_penalties + in_domain_tiebreak,
                -1e9,
            )
            best_idx = int(np.argmax(effective_scores))
            _record_pick(best_idx)
            selected_indices.append(best_idx)
        selected_indices.sort(
            key=lambda idx_val: (
                round(float(raw_ucb[idx_val]), 4),
                1 if bool(pool_in_domain[idx_val]) else 0,
                float(raw_ucb[idx_val]),
            ),
            reverse=True,
        )
        selected_roles = ["primary_candidate"] * len(selected_indices)

    plate_rows_letters = "ABCDEFGH"
    vt_dir_for_plate = cosmo_sac.resolve_vt2005_dir()
    water_vt_for_plate = cosmo_sac.profile_for_smiles("O", vt_dir_for_plate) if vt_dir_for_plate is not None else None
    ge_rt_by_pos: dict[int, float | None] = {}
    orca_ge_jobs: list[tuple[int, Mapping[str, Any], str | None]] = []
    sac_ge_positions: list[tuple[int, Mapping[str, Any]]] = []
    for pos_idx, pool_i in enumerate(selected_indices):
        base = pool_rows[pool_i]
        well_lng_src = pool_lng_src[pool_i]
        if well_lng_src == "opencosmors_orca":
            ge_rt_by_pos[pos_idx] = None
            orca_ge_jobs.append((pos_idx, base, _preferred_orca_qc_for_row(base, lngamma_map)))
        elif well_lng_src in {"cosmo_sac_vt2005", "cosmo_sac_ud2017"}:
            ge_rt_by_pos[pos_idx] = None
            sac_ge_positions.append((pos_idx, base))
        else:
            ge_rt_by_pos[pos_idx] = None

    if orca_ge_jobs or sac_ge_positions:
        with _stage4_uploaded_profile_context(
            solvation_records,
            uploaded_orcacosmo,
            vt_dir_for_plate,
            need_orca=bool(orca_ge_jobs),
        ) as (orca_eng, orca_profs, water_orca_list, uploaded_vt_profs):
            for pos_idx, base in sac_ge_positions:
                ge_rt_by_pos[pos_idx] = _mixture_excess_gibbs_253k(
                    base,
                    vt_dir_for_plate,
                    water_vt_for_plate,
                    cas_by_smiles=cas_by_smiles,
                    uploaded_vt_profiles=uploaded_vt_profs,
                )
            if orca_ge_jobs:
                ge_rt_by_pos.update(
                    _batch_opencosmors_excess_gibbs_253k(orca_ge_jobs, orca_eng, orca_profs, water_orca_list)
                )

    wells: list[dict[str, Any]] = []
    for pos_idx, pool_i in enumerate(selected_indices):
        row_letter = plate_rows_letters[pos_idx // 12]
        col_num = (pos_idx % 12) + 1
        well_id = f"{row_letter}{col_num}"
        base = pool_rows[pool_i]
        w_role = selected_roles[pos_idx]
        glass_prob = round(float(mean_glass[pool_i]), 4)
        pred_state = classify_predicted_state(glass_prob)

        pen_pct = round(float(base["penetrating_cpa_pct"]), 1)
        am_pct = round(float(base["amide_modulator_pct"]), 1)
        sug_pct = round(float(base["extracellular_sugar_pct"]), 1)
        wat_pct = round(100.0 - (pen_pct + am_pct + sug_pct), 1)
        tot_solute = round(pen_pct + am_pct + sug_pct, 1)
        am_ratio = round(am_pct / max(pen_pct, 1.0), 3)
        score_val = round(float(raw_ucb[pool_i]), 4)
        viab_val = round(float(mean_viab[pool_i]), 1) if mean_viab is not None else None
        floor_val = bool(meets_floor[pool_i]) if meets_floor is not None else None
        in_dom = bool(pool_in_domain[pool_i])
        dom_note = pool_domain_notes[pool_i]
        lng_253_val = pool_lng253[pool_i]
        lng_253_src = pool_lng_src[pool_i]
        excursion_eval = simulate_cell_osmotic_excursion(base)
        osm_val = float(excursion_eval["osmolality_osm_kg"])
        pen_mol_val = float(excursion_eval["penetrating_molality_mol_kg"])
        load_prot = str(excursion_eval["recommended_protocol"])
        rheo_eval = compute_mixture_rheology_and_tg(
            [
                (str(base["penetrating_cpa_smiles"]), pen_pct),
                (str(base["amide_modulator_smiles"]), am_pct),
                (str(base["extracellular_sugar_smiles"]), sug_pct),
            ],
            wat_pct,
        )
        cwr_est, devit_risk, cwr_note = pool_cwr_eval[pool_i]
        ge_rt_val = ge_rt_by_pos.get(pos_idx)

        well_rec = PlateWellRecommendation(
            well_id=well_id,
            row=row_letter,
            col=col_num,
            recipe_id=str(base["recipe_id"]),
            well_role=w_role,  # type: ignore[arg-type]
            predicted_state=pred_state,  # type: ignore[arg-type]
            penetrating_cpa_name=str(base["penetrating_cpa_name"]),
            penetrating_cpa_smiles=str(base["penetrating_cpa_smiles"]),
            penetrating_cpa_pct=pen_pct,
            amide_modulator_name=str(base["amide_modulator_name"]),
            amide_modulator_smiles=str(base["amide_modulator_smiles"]),
            amide_modulator_pct=am_pct,
            extracellular_sugar_name=str(base["extracellular_sugar_name"]),
            extracellular_sugar_smiles=str(base["extracellular_sugar_smiles"]),
            extracellular_sugar_pct=sug_pct,
            water_pct=wat_pct,
            total_cpa_pct=tot_solute,
            total_solute_pct=tot_solute,
            amide_to_penetrating_ratio=am_ratio,
            pred_glass_prob=glass_prob,
            model_uncertainty=round(float(std_glass[pool_i]), 4),
            pred_viability_pct=viab_val,
            pred_cell_viability_pct=viab_val,
            meets_viability_floor=floor_val,
            solute_ln_gamma_253k=lng_253_val,
            solute_ln_gamma_source=lng_253_src,
            ternary_ge_rt_253k=ge_rt_val,
            osmolality_osm_kg=osm_val,
            penetrating_molality_mol_kg=pen_mol_val,
            loading_protocol=load_prot,  # type: ignore[arg-type]
            est_cwr_c_min=cwr_est,
            devitrification_risk=devit_risk,  # type: ignore[arg-type]
            cwr_method_note=cwr_note,
            est_tg_c=rheo_eval["est_tg_c"],
            est_viscosity_298k_mpas=rheo_eval["est_viscosity_298k_mpas"],
            est_viscosity_253k_mpas=rheo_eval["est_viscosity_253k_mpas"],
            viscosity_tier=rheo_eval["viscosity_tier"],
            cell_vmin_1step_ratio=excursion_eval["cell_vmin_1step_ratio"],
            cell_vmin_protocol_ratio=excursion_eval["cell_vmin_protocol_ratio"],
            cell_vmax_washout_ratio=excursion_eval["cell_vmax_washout_ratio"],
            osmotic_safety_verdict=excursion_eval["osmotic_safety_verdict"],
            acquisition_score=score_val,
            active_learning_score=score_val,
            data_origin=DataOrigin.model_prediction.value,
            prediction_cooling_rate_c_min=prediction_cooling_rate_c_min,
            in_training_domain=in_dom,
            domain_note=dom_note,
        )
        wells.append(well_rec.model_dump(mode="json"))

    csv_buf = io.StringIO()
    plate_fields = [
        "well_id",
        "recipe_id",
        "well_role",
        "predicted_state",
        "penetrating_cpa_name",
        "penetrating_cpa_pct",
        "amide_modulator_name",
        "amide_modulator_pct",
        "extracellular_sugar_name",
        "extracellular_sugar_pct",
        "water_pct",
        "total_solute_pct",
        "pred_glass_prob",
        "model_uncertainty",
        "solute_ln_gamma_253k",
        "ternary_ge_rt_253k",
        "osmolality_osm_kg",
        "loading_protocol",
        "cell_vmin_protocol_ratio",
        "cell_vmax_washout_ratio",
        "osmotic_safety_verdict",
        "est_tg_c",
        "est_viscosity_298k_mpas",
        "est_viscosity_253k_mpas",
        "viscosity_tier",
        "est_cwr_c_min",
        "devitrification_risk",
        "pred_viability_pct",
        "meets_viability_floor",
        "acquisition_score",
        "in_training_domain",
        "domain_note",
        "data_origin",
    ]
    from vcw.stage1_curation import _sanitize_csv_cell

    writer = csv.DictWriter(csv_buf, fieldnames=plate_fields, lineterminator="\n")
    writer.writeheader()
    for w in wells:
        writer.writerow({k: _sanitize_csv_cell(w[k]) for k in plate_fields})

    n_wells_in_domain = sum(1 for w in wells if w["in_training_domain"])
    n_wells_extrapolated = len(wells) - n_wells_in_domain
    if n_wells_extrapolated == 0:
        domain_summary = f"All {len(wells)} suggested wells lie inside the measured training domain."
    elif n_wells_in_domain == 0:
        domain_summary = (
            f"0 of {len(wells)} suggested wells lie inside the training domain; all {len(wells)} wells "
            "extrapolate to unseen solutes, untested concentrations, or multi-solute mixtures."
        )
    else:
        domain_summary = (
            f"{n_wells_in_domain} of {len(wells)} suggested wells lie inside the measured training domain; "
            f"{n_wells_extrapolated} wells extrapolate to unseen solutes, untested wt% ranges, or higher-order mixtures."
        )

    only_binary = int(training_domain["max_active_solutes"]) <= 1
    model_scope_note = (
        "Training rows are binary solute-in-water measurements, so multi-component candidate wells "
        "are model extrapolations."
        if only_binary
        else None
    )

    def _fmt_well_line(w: Mapping[str, Any]) -> str:
        cwr_txt = _format_cwr_console(w.get("est_cwr_c_min"))
        tg_val = w.get("est_tg_c")
        tg_txt = f"{float(tg_val):.1f} C" if tg_val is not None else "n/a"
        v298 = w.get("est_viscosity_298k_mpas")
        v253 = w.get("est_viscosity_253k_mpas")
        visc_txt = (
            f"{float(v298):.2f}/{float(v253):.1f} mPa.s"
            if (v298 is not None and v253 is not None)
            else "n/a"
        )
        return (
            f"  [{w['well_id']:<6}] ({w['well_role']}) "
            f"{w['penetrating_cpa_name']} {w['penetrating_cpa_pct']}% + "
            f"{w['amide_modulator_name']} {w['amide_modulator_pct']}% + "
            f"{w['extracellular_sugar_name']} {w['extracellular_sugar_pct']}% + "
            f"H2O {w['water_pct']}% | "
            f"glass_score={w['pred_glass_prob']:.3f}+/-{w['model_uncertainty']:.3f} | "
            f"eta(25/-20C)={visc_txt} | Tg={tg_txt} | "
            f"Osm={w['osmolality_osm_kg']} ({w['loading_protocol']}; "
            f"Vmin={w['cell_vmin_protocol_ratio']}, Vmax={w['cell_vmax_washout_ratio']}) | "
            f"CWR={cwr_txt}"
        )

    role_counts: dict[str, int] = {}
    for w in wells:
        r_key = str(w.get("well_role", "unknown"))
        role_counts[r_key] = role_counts.get(r_key, 0) + 1
    role_summary = ", ".join(f"{k}={v}" for k, v in role_counts.items())
    n_cv_folds = cv_metrics.get("folds") or 5
    if cv_metrics.get("oof_roc_auc") is not None:
        viab_rho = cv_metrics.get("oof_spearman_rho")
        rho_txt = f"{float(viab_rho):.4f}" if viab_rho is not None else "n/a (no measured viability column)"
        base_auc = cv_metrics.get("baseline_auc")
        base_brier = cv_metrics.get("baseline_brier")
        base_txt = (
            f", baseline_lr_auc={float(base_auc):.4f}, baseline_lr_brier={float(base_brier):.4f}"
            if (base_auc is not None and base_brier is not None)
            else ""
        )
        cv_summary = (
            f"folds={n_cv_folds}, oof_roc_auc={float(cv_metrics['oof_roc_auc']):.4f}, "
            f"oof_brier={float(cv_metrics['oof_brier']):.4f}{base_txt}, oof_spearman_rho={rho_txt}"
        )
    else:
        cv_summary = str(cv_metrics.get("reason") or "not computed")
    if pos_count == 0 or neg_count == 0:
        only_cls = "glass" if neg_count == 0 else "non-glass"
        warnings_out.append(
            f"Uploaded calibration dataset contains only {only_cls} outcomes ({n_train} rows); "
            "H1..H4 positive and H5..H12 ice control slots reflect concentration extremes rather than opposite-class calibration."
        )
    console_lines: list[str] = [
        f"[Stage 4] LightGBM {lgb.__version__} monotone 5-seed bootstrap ensemble & biophysics engine",
        f"[Stage 4] Calibration source: {calibration_source_label} ({data_source}, n_train={n_train}, unique_compositions={n_unique_compositions}, empty_wells_masked={empty_wells_masked}, beta={float(exploration_beta):.2f})",
        f"[Stage 4] Prediction cooling rate: {prediction_cooling_rate_c_min if prediction_cooling_rate_c_min is not None else 'not_modeled'} C/min | Stage 2 solvation solutes linked: {len(lngamma_map)}",
        f"[Stage 4] Out-of-fold {n_cv_folds}-fold composition-grouped bagged CV: {cv_summary}",
        f"[Stage 4] Viability head: {viability_model_status} (n_viability_rows={n_viab}, floor={float(viability_floor_pct):.1f}% if active)",
        f"[Stage 4] Domain check: {domain_summary}",
        f"[Stage 4] 96-well plate layout: {len(wells)} wells ({role_summary})",
        *[f"[Stage 4] [WARN] {w_txt}" for w_txt in warnings_out],
        "[Stage 4] Representative ranked primary, boundary, and control wells:",
    ]
    sample_ids = {"A1", "A2", "A3", "A4", "A5", "A6", "G1", "G2", "H1", "H5", "H9"}
    for w in wells:
        if w["well_id"] in sample_ids:
            console_lines.append(_fmt_well_line(w))

    return {
        "training_rows_used": n_train,
        "n_training_rows": n_train,
        "empty_wells_masked": empty_wells_masked,
        "data_source": data_source,
        "calibration_source_label": calibration_source_label,
        "is_illustrative_sample": is_illustrative,
        "warnings": warnings_out,
        "cv_metrics": cv_metrics,
        "cv_reason": cv_metrics["reason"],
        "cv_metrics_reason": cv_metrics["reason"],
        "viability_model_status": viability_model_status,
        "viability_gate_active": viability_enabled,
        "viability_floor_pct_applied": float(viability_floor_pct) if viability_enabled else None,
        "n_viability_rows": n_viab,
        "cooling_rate_feature_used": cooling_rate_feature_used,
        "prediction_cooling_rate_c_min": prediction_cooling_rate_c_min,
        "n_wells_in_domain": n_wells_in_domain,
        "n_wells_extrapolated": n_wells_extrapolated,
        "solvation_solutes_available": len(lngamma_map),
        "domain_summary": domain_summary,
        "model_scope_note": model_scope_note,
        "prediction_data_origin": DataOrigin.model_prediction.value,
        "wells": wells,
        "plate_csv": csv_buf.getvalue(),
        "training_records": training_rows,
        "literature_records": literature_table,
        "console_log": "\n".join(console_lines),
    }


def score_custom_formulation(
    penetrating_cpa_name: str = "None",
    penetrating_cpa_smiles: str = "",
    penetrating_cpa_pct: float = 0.0,
    amide_modulator_name: str = "None",
    amide_modulator_smiles: str = "",
    amide_modulator_pct: float = 0.0,
    extracellular_sugar_name: str = "None",
    extracellular_sugar_smiles: str = "",
    extracellular_sugar_pct: float = 0.0,
    water_pct: float | None = None,
    extra_solutes: Sequence[Mapping[str, Any]] | None = None,
    candidates: list[dict[str, Any]] | None = None,
    solvation_records: Sequence[Mapping[str, Any]] | None = None,
    uploaded_plate_csv: str | None = None,
    exploration_beta: float = 1.2,
    viability_floor_pct: float = 70.0,
    uploaded_orcacosmo: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Evaluate a single custom 100.0 wt% formulation with the Stage 4 ensemble, COSMO-SAC/openCOSMO-RS, osmolality, and CWR."""
    candidate_smiles_by_name: dict[str, str] = {}
    cas_by_smiles: dict[str, str] = {}
    if candidates:
        for cand in candidates:
            c_name = str(cand.get("chemical_name") or cand.get("catalog_id") or "").strip()
            raw_smi = str(cand.get("canonical_smiles") or cand.get("smiles") or "").strip()
            raw_cas = str(cand.get("cas_number") or cand.get("cas") or "").strip()
            if not raw_smi:
                continue
            mol_c = Chem.MolFromSmiles(raw_smi)
            if mol_c is None:
                continue
            can_c = _canonical_solute_smiles(raw_smi)
            if c_name:
                candidate_smiles_by_name.setdefault(c_name.lower(), can_c)
            if raw_cas:
                cas_by_smiles.setdefault(can_c, raw_cas)

    def _clean_slot(raw_name: str, raw_smi: str, raw_pct: float, label: str) -> tuple[str, str, float]:
        pct_val = round(float(raw_pct), 4)
        if not math.isfinite(pct_val) or pct_val < -1e-9 or pct_val > 100.1:
            raise ValueError(f"{label} wt% ({raw_pct!r}) must lie between 0.0 and 100.0.")
        pct_val = max(0.0, pct_val)
        name_clean = str(raw_name or "").strip()
        smi_clean = str(raw_smi or "").strip()
        if pct_val <= 1e-6 or not name_clean or name_clean.lower() == "none":
            if pct_val > 1e-6 and (not name_clean or name_clean.lower() == "none") and not smi_clean:
                raise ValueError(f"Select a solute name or SMILES for {label} when wt% > 0.")
            if pct_val <= 1e-6:
                return "None", "", 0.0
        if smi_clean:
            if len(smi_clean) > 500:
                raise ValueError(f"SMILES length exceeds 500 characters for {label}.")
            if any(ch.isspace() for ch in smi_clean):
                raise ValueError(f"SMILES for {label} contains internal whitespace or multiple tokens.")
            mol = Chem.MolFromSmiles(smi_clean)
            if mol is None or mol.GetNumAtoms() == 0:
                raise ValueError(f"Invalid SMILES {smi_clean!r} for {label}.")
            from vcw.stage1_curation import validate_neutral_organic_mol

            mol = validate_neutral_organic_mol(mol, label)
            can_smi = Chem.MolToSmiles(mol, canonical=True)
        else:
            can_smi = candidate_smiles_by_name.get(name_clean.lower()) or _resolve_smiles(name_clean, "")
            if not can_smi:
                raise ValueError(f"Unknown solute {name_clean!r} for {label}; supply a valid SMILES string.")
            mol_res = Chem.MolFromSmiles(can_smi)
            if mol_res is None or mol_res.GetNumAtoms() == 0:
                raise ValueError(f"Invalid SMILES {can_smi!r} for {label}.")
            from vcw.stage1_curation import validate_neutral_organic_mol

            mol_res = validate_neutral_organic_mol(mol_res, label)
            can_smi = Chem.MolToSmiles(mol_res, canonical=True)
        return (name_clean if name_clean and name_clean.lower() != "none" else can_smi), can_smi, round(pct_val, 4)

    pen_name, pen_smi, pen_pct_raw = _clean_slot(
        penetrating_cpa_name, penetrating_cpa_smiles, penetrating_cpa_pct, "penetrating_cpa"
    )
    am_name, am_smi, am_pct_raw = _clean_slot(
        amide_modulator_name, amide_modulator_smiles, amide_modulator_pct, "amide_modulator"
    )
    sug_name, sug_smi, sug_pct_raw = _clean_slot(
        extracellular_sugar_name, extracellular_sugar_smiles, extracellular_sugar_pct, "extracellular_sugar"
    )

    clean_extra_slots: list[dict[str, Any]] = []
    if extra_solutes:
        if len(extra_solutes) > 12:
            raise ValueError("Custom formulation supports at most 12 extra_solutes.")
        for ex_i, raw_ex in enumerate(extra_solutes):
            if hasattr(raw_ex, "model_dump"):
                ex_d = raw_ex.model_dump()
            elif isinstance(raw_ex, Mapping):
                ex_d = dict(raw_ex)
            else:
                raise ValueError(f"Invalid extra_solutes entry at index {ex_i}.")
            ex_nm, ex_smi, ex_pct_raw = _clean_slot(
                str(ex_d.get("name") or "None"),
                str(ex_d.get("smiles") or ""),
                float(ex_d.get("pct") or 0.0),
                f"extra_solutes[{ex_i}]",
            )
            if ex_pct_raw > 1e-6:
                ex_role = _normalize_extra_role(ex_d.get("role"), ex_smi)
                clean_extra_slots.append(
                    {"name": ex_nm, "smiles": ex_smi, "pct": ex_pct_raw, "role": ex_role}
                )

    seen_slot_smiles: dict[str, str] = {}
    all_slot_checks: list[tuple[str, str, str, float]] = [
        ("penetrating_cpa", pen_name, pen_smi, pen_pct_raw),
        ("amide_modulator", am_name, am_smi, am_pct_raw),
        ("extracellular_sugar", sug_name, sug_smi, sug_pct_raw),
        *((f"extra_solutes[{i}]", ex["name"], ex["smiles"], float(ex["pct"])) for i, ex in enumerate(clean_extra_slots)),
    ]
    for slot_label, slot_name, slot_smi, slot_pct in all_slot_checks:
        if slot_pct > 1e-6 and slot_smi:
            if slot_smi in seen_slot_smiles:
                raise ValueError(
                    f"Duplicate active solute {slot_name!r} across {seen_slot_smiles[slot_smi]} and {slot_label}; "
                    "combine duplicate wt% into a single slot."
                )
            seen_slot_smiles[slot_smi] = slot_label

    extra_pct_raw_sum = round(sum(float(ex["pct"]) for ex in clean_extra_slots), 4)
    raw_solute_sum = round(pen_pct_raw + am_pct_raw + sug_pct_raw + extra_pct_raw_sum, 4)
    raw_wat_pct = round(100.0 - raw_solute_sum, 4) if water_pct is None else round(float(water_pct), 4)
    mb_custom: dict[str, float] = {
        "penetrating_cpa_pct": pen_pct_raw,
        "amide_modulator_pct": am_pct_raw,
        "extracellular_sugar_pct": sug_pct_raw,
        "water_pct": raw_wat_pct,
    }
    for i_ex, ex in enumerate(clean_extra_slots, start=1):
        mb_custom[f"extra_solute_{i_ex}_pct"] = float(ex["pct"])
    validate_mass_balance_wt_pct(mb_custom)
    if raw_wat_pct < 5.0:
        raise ValueError("Keep at least 5.0 wt% water so total solute + water balances cleanly.")
    pen_pct = round(pen_pct_raw, 2)
    am_pct = round(am_pct_raw, 2)
    sug_pct = round(sug_pct_raw, 2)
    rounded_extras = [
        ExtraSoluteSlot(name=ex["name"], smiles=ex["smiles"], pct=round(float(ex["pct"]), 2), role=ex["role"])
        for ex in clean_extra_slots
    ]
    extra_pct_sum = round(sum(ex.pct for ex in rounded_extras), 2)
    solute_sum = round(pen_pct + am_pct + sug_pct + extra_pct_sum, 2)
    wat_pct = round(100.0 - solute_sum, 2)

    bundled_upload_kind = _detect_bundled_upload_kind(uploaded_plate_csv)
    is_illustrative = bundled_upload_kind == "sample"
    score_warnings: list[str] = []
    if uploaded_plate_csv is not None and uploaded_plate_csv.strip():
        training_rows, _ = parse_formulation_csv(uploaded_plate_csv, origin=DataOrigin.uploaded_assay)
        data_source = DataOrigin.uploaded_assay.value
    else:
        training_rows = load_literature_vitrification_records()
        data_source = DataOrigin.literature_measured.value
    if bundled_upload_kind == "hopkins":
        calibration_source_label = "Hopkins 2012 benchmark plate (built-in)"
    elif is_illustrative:
        calibration_source_label = "Illustrative example plate (built-in)"
        score_warnings.append(
            "Custom mix calibrated against illustrative example plate values (not measured wet-lab data)."
        )
    elif data_source == DataOrigin.uploaded_assay.value:
        calibration_source_label = "Uploaded lab plate CSV"
    else:
        calibration_source_label = "Hopkins et al. (2012, % w/w)"

    n_train = len(training_rows)
    if n_train < 4:
        raise ValueError(f"Active learning requires at least 4 non-empty training formulations, got {n_train}.")

    X_comp = _featurize_rows(training_rows)
    rate_col = _cooling_rate_feature(training_rows)
    cooling_rate_feature_used = rate_col is not None
    prediction_cooling_rate_c_min: float | None = None
    if cooling_rate_feature_used:
        X_train = np.hstack([X_comp, rate_col])
        prediction_cooling_rate_c_min = round(float(10.0 ** np.percentile(rate_col, 25)), 1)
    else:
        X_train = X_comp

    state_map = {"glass": 1.0, "haze": 0.45, "ice": 0.0}
    y_glass_cont = np.array([state_map[str(r["state"])] for r in training_rows], dtype=float)

    viab_idx = np.array(
        [i for i, r in enumerate(training_rows) if r.get("viability_pct") is not None],
        dtype=int,
    )
    n_viab = int(len(viab_idx))
    viability_enabled = n_viab >= MIN_VIABILITY_ROWS
    y_viab = np.array([float(training_rows[i]["viability_pct"]) for i in viab_idx], dtype=float)
    X_viab = X_train[viab_idx] if viability_enabled else X_train[:0]

    custom_row = {
        "recipe_id": "CUSTOM_MIX",
        "penetrating_cpa_name": pen_name,
        "penetrating_cpa_smiles": pen_smi,
        "penetrating_cpa_pct": pen_pct,
        "amide_modulator_name": am_name,
        "amide_modulator_smiles": am_smi,
        "amide_modulator_pct": am_pct,
        "extracellular_sugar_name": sug_name,
        "extracellular_sugar_smiles": sug_smi,
        "extracellular_sugar_pct": sug_pct,
        "extra_solutes": [ex.model_dump(mode="json") for ex in rounded_extras],
        "water_pct": wat_pct,
    }
    X_one = _featurize_rows([custom_row])
    if cooling_rate_feature_used and prediction_cooling_rate_c_min is not None:
        X_one = np.hstack([X_one, np.array([[math.log10(prediction_cooling_rate_c_min)]], dtype=float)])

    glass_monotone = _glass_monotone_vector(X_train.shape[1], cooling_rate_feature_used)
    ensemble_size = 5
    boot_rng = np.random.default_rng(1001)
    glass_preds = np.zeros(ensemble_size, dtype=float)
    viab_preds = np.zeros(ensemble_size, dtype=float)

    for seed_idx in range(ensemble_size):
        boot_indices = boot_rng.choice(n_train, size=n_train, replace=True)
        if np.std(y_glass_cont[boot_indices]) < 1e-6:
            boot_indices = np.arange(n_train)
        g_model = _fit_lgbm_regressor(
            X_train[boot_indices],
            y_glass_cont[boot_indices],
            seed=200 + seed_idx,
            monotone_constraints=glass_monotone,
        )
        glass_preds[seed_idx] = float(np.clip(g_model.predict(X_one)[0], 0.0, 1.0))
        if viability_enabled:
            v_boot = boot_rng.choice(n_viab, size=n_viab, replace=True)
            if np.std(y_viab[v_boot]) < 1e-6:
                v_boot = np.arange(n_viab)
            v_model = _fit_lgbm_regressor(X_viab[v_boot], y_viab[v_boot], seed=300 + seed_idx)
            viab_preds[seed_idx] = float(np.clip(v_model.predict(X_one)[0], 0.0, 100.0))

    if solute_sum < 1.0:
        mean_glass_val = 0.0
        std_glass_val = 0.0
    else:
        mean_glass_val = float(np.clip(np.mean(glass_preds), 0.0, 1.0))
        std_glass_val = float(np.std(glass_preds))

    active_smiles = {s for s in (pen_smi, am_smi, sug_smi, *(ex.smiles for ex in rounded_extras)) if s}
    plate_palette_smiles: set[str] = set()
    if candidates:
        c_pen, c_am, c_sug = _extract_solute_palettes(candidates)
        plate_palette_smiles = {
            smi
            for group in (c_pen, c_am, c_sug)
            for _nm, smi in group
            if smi
        }
    lngamma_map = _build_solute_lngamma_map(
        active_smiles | plate_palette_smiles,
        solvation_records,
        cas_by_smiles=cas_by_smiles,
    )
    plate_preferred_engine = (
        _select_plate_preferred_engine(plate_palette_smiles, lngamma_map) if plate_palette_smiles else None
    )
    lng_253_val, lng_253_src = _mixture_solute_ln_gamma_253k(
        custom_row,
        lngamma_map,
        preferred_engine=plate_preferred_engine,
    )
    solv_bonus = float(np.clip(-0.042 * lng_253_val, -0.025, 0.068)) if lng_253_val is not None else 0.0

    cwr_est, devit_risk, cwr_note = estimate_critical_warming_rate(custom_row)
    cwr_bonus = (
        float(np.clip((4.5 - math.log10(max(cwr_est, 0.1))) * 0.012, -0.025, 0.025))
        if cwr_est is not None
        else 0.0
    )
    raw_ucb = mean_glass_val + float(exploration_beta) * std_glass_val + solv_bonus + cwr_bonus

    viab_val: float | None = None
    floor_val: bool | None = None
    if viability_enabled:
        mean_viab_raw = float(np.clip(np.mean(viab_preds), 0.0, 100.0))
        viab_val = round(mean_viab_raw, 1)
        floor_val = bool(mean_viab_raw >= float(viability_floor_pct))
        viab_ratio = float(np.clip(mean_viab_raw / max(float(viability_floor_pct), 1.0), 0.05, 1.0))
        if not floor_val:
            raw_ucb = raw_ucb * (0.20 * viab_ratio)

    training_domain = build_training_domain(training_rows)
    in_dom, dom_note = assess_well_domain(custom_row, training_domain)
    excursion_eval = simulate_cell_osmotic_excursion(custom_row)
    osm_val = float(excursion_eval["osmolality_osm_kg"])
    pen_mol_val = float(excursion_eval["penetrating_molality_mol_kg"])
    load_prot = str(excursion_eval["recommended_protocol"])
    rheo_eval = compute_mixture_rheology_and_tg(
        [(pen_smi, pen_pct), (am_smi, am_pct), (sug_smi, sug_pct), *((ex.smiles, ex.pct) for ex in rounded_extras)],
        wat_pct,
    )

    if lng_253_src == "opencosmors_orca":
        with _stage4_uploaded_profile_context(
            solvation_records,
            uploaded_orcacosmo,
            None,
            need_orca=True,
        ) as (orca_eng, orca_profs, water_orca_list, _uploaded_vt):
            ge_rt_val = _mixture_excess_gibbs_253k(
                custom_row,
                None,
                None,
                cas_by_smiles=cas_by_smiles,
                orca_engine=orca_eng,
                orca_profiles=orca_profs,
                water_orca_entries=water_orca_list,
                preferred_orca_qc_level=_preferred_orca_qc_for_row(custom_row, lngamma_map),
            )
    elif lng_253_src in {"cosmo_sac_vt2005", "cosmo_sac_ud2017"}:
        vt_dir = cosmo_sac.resolve_vt2005_dir()
        water_vt = cosmo_sac.profile_for_smiles("O", vt_dir) if vt_dir is not None else None
        with _stage4_uploaded_profile_context(
            solvation_records,
            uploaded_orcacosmo,
            vt_dir,
            need_orca=False,
        ) as (_oe, _op, _wo, uploaded_vt_profs):
            ge_rt_val = _mixture_excess_gibbs_253k(
                custom_row,
                vt_dir,
                water_vt,
                cas_by_smiles=cas_by_smiles,
                uploaded_vt_profiles=uploaded_vt_profs,
            )
    else:
        ge_rt_val = None

    glass_prob = round(mean_glass_val, 4)
    try:
        well_rec = PlateWellRecommendation(
            well_id="CUSTOM",
            row="C",
            col=1,
            recipe_id="CUSTOM_MIX",
            well_role="primary_candidate",
            predicted_state=classify_predicted_state(glass_prob),  # type: ignore[arg-type]
            penetrating_cpa_name=pen_name,
            penetrating_cpa_smiles=pen_smi,
            penetrating_cpa_pct=pen_pct,
            amide_modulator_name=am_name,
            amide_modulator_smiles=am_smi,
            amide_modulator_pct=am_pct,
            extracellular_sugar_name=sug_name,
            extracellular_sugar_smiles=sug_smi,
            extracellular_sugar_pct=sug_pct,
            extra_solutes=rounded_extras,
            water_pct=wat_pct,
            total_cpa_pct=round(solute_sum, 1),
            total_solute_pct=round(solute_sum, 1),
            amide_to_penetrating_ratio=round(
                (am_pct + sum(ex.pct for ex in rounded_extras if ex.role == "amide"))
                / max(pen_pct + sum(ex.pct for ex in rounded_extras if ex.role == "penetrating"), 1.0),
                3,
            ),
            pred_glass_prob=glass_prob,
            model_uncertainty=round(std_glass_val, 4),
            pred_viability_pct=viab_val,
            pred_cell_viability_pct=viab_val,
            meets_viability_floor=floor_val,
            solute_ln_gamma_253k=lng_253_val,
            solute_ln_gamma_source=lng_253_src,
            ternary_ge_rt_253k=ge_rt_val,
            osmolality_osm_kg=osm_val,
            penetrating_molality_mol_kg=pen_mol_val,
            loading_protocol=load_prot,  # type: ignore[arg-type]
            est_cwr_c_min=cwr_est,
            devitrification_risk=devit_risk,  # type: ignore[arg-type]
            cwr_method_note=cwr_note,
            est_tg_c=rheo_eval["est_tg_c"],
            est_viscosity_298k_mpas=rheo_eval["est_viscosity_298k_mpas"],
            est_viscosity_253k_mpas=rheo_eval["est_viscosity_253k_mpas"],
            viscosity_tier=rheo_eval["viscosity_tier"],
            cell_vmin_1step_ratio=excursion_eval["cell_vmin_1step_ratio"],
            cell_vmin_protocol_ratio=excursion_eval["cell_vmin_protocol_ratio"],
            cell_vmax_washout_ratio=excursion_eval["cell_vmax_washout_ratio"],
            osmotic_safety_verdict=excursion_eval["osmotic_safety_verdict"],
            acquisition_score=round(float(raw_ucb), 4),
            active_learning_score=round(float(raw_ucb), 4),
            data_origin=DataOrigin.model_prediction.value,
            prediction_cooling_rate_c_min=prediction_cooling_rate_c_min,
            in_training_domain=in_dom,
            domain_note=dom_note,
        )
    except PydanticValidationError as exc:
        raise ValueError(_format_pydantic_validation_error(exc)) from exc
    well_dump = well_rec.model_dump(mode="json")
    custom_cwr_txt = _format_cwr_console(well_dump.get("est_cwr_c_min"))
    extra_log_part = (
        " + " + " + ".join(f"{ex.name} {ex.pct}%" for ex in rounded_extras)
        if rounded_extras
        else ""
    )
    custom_console_log = "\n".join(
        [
            f"[Stage 4 Custom Mix] {pen_name} {pen_pct}% + {am_name} {am_pct}% + {sug_name} {sug_pct}%{extra_log_part} + H2O {wat_pct}% = 100.0 wt%",
            (
                f"  glass_score={well_dump['pred_glass_prob']:.3f}+/-{well_dump['model_uncertainty']:.3f} ({well_dump['predicted_state']}) | "
                f"eta(25/-20C)={well_dump['est_viscosity_298k_mpas']}/{well_dump['est_viscosity_253k_mpas']} mPa.s ({well_dump['viscosity_tier']}) | "
                f"Tg={well_dump['est_tg_c']} C | "
                f"Osm={well_dump['osmolality_osm_kg']} Osm/kg ({well_dump['loading_protocol']}; "
                f"Vmin={well_dump['cell_vmin_protocol_ratio']}, Vmax={well_dump['cell_vmax_washout_ratio']}, {well_dump['osmotic_safety_verdict']}) | "
                f"CWR={custom_cwr_txt} ({well_dump['devitrification_risk']})"
            ),
            f"  Domain: {'in_training_domain' if in_dom else 'extrapolated'} ({dom_note})",
            *[f"  [WARN] {w_msg}" for w_msg in score_warnings],
        ]
    )
    return {
        "well": well_dump,
        "data_source": data_source,
        "calibration_source_label": calibration_source_label,
        "is_illustrative_sample": is_illustrative,
        "warnings": score_warnings,
        "viability_model_status": "trained" if viability_enabled else "no_viability_data",
        "console_log": custom_console_log,
    }


def _main(argv: Sequence[str] | None = None) -> int:
    import argparse
    import json
    from vcw.stage1_curation import curate_catalog_csv as _curate
    from vcw.stage2_solvation import evaluate_solvation_stage as _eval_s2

    parser = argparse.ArgumentParser(description="Run Stage 4 96-well recipe synthesis, osmolality, and CWR screening.")
    parser.add_argument("--catalog", default=str(DATA_DIR / "pubchem_cryo_benchmark.csv"), help="Stage 1 catalog CSV.")
    parser.add_argument("--plate", default="", help="Optional measured 96-well plate CSV for calibration.")
    parser.add_argument("--beta", type=float, default=1.2, help="UCB exploration weight.")
    parser.add_argument("--viability-floor", type=float, default=70.0, help="Minimum viability floor percent.")
    parser.add_argument("--json", action="store_true", help="Print JSON summary.")
    args = parser.parse_args(argv)

    cands = _curate(Path(args.catalog).read_text(encoding="utf-8"))["candidates"]
    s2 = _eval_s2(cands)
    plate_txt = Path(args.plate).read_text(encoding="utf-8") if args.plate else None
    out = run_active_learning_plate(
        candidates=cands,
        solvation_records=s2["records"],
        uploaded_plate_csv=plate_txt,
        exploration_beta=args.beta,
        viability_floor_pct=args.viability_floor,
    )
    if args.json:
        print(
            json.dumps(
                {
                    "training_rows_used": out["training_rows_used"],
                    "empty_wells_masked": out["empty_wells_masked"],
                    "cv_metrics": out["cv_metrics"],
                    "viability_model_status": out["viability_model_status"],
                    "n_wells_in_domain": out["n_wells_in_domain"],
                    "wells": out["wells"],
                },
                indent=2,
            )
        )
    else:
        w0 = out["wells"][0]
        w0_cwr = _format_cwr_console(w0.get("est_cwr_c_min"))
        print(
            f"Stage 4 complete: {len(out['wells'])} wells (training_rows={out['training_rows_used']}, "
            f"AUC={out['cv_metrics']['oof_roc_auc']}, Brier={out['cv_metrics']['oof_brier']}); "
            f"top well {w0['well_id']}: {w0['penetrating_cpa_name']} {w0['penetrating_cpa_pct']}% + "
            f"{w0['amide_modulator_name']} {w0['amide_modulator_pct']}% + "
            f"{w0['extracellular_sugar_name']} {w0['extracellular_sugar_pct']}% "
            f"(Osm={w0['osmolality_osm_kg']}, CWR={w0_cwr})."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
