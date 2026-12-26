# Copyright 2026 Sujal Gupta
# SPDX-License-Identifier: AGPL-3.0-only

"""Experiment 1: Stage 1 RDKit catalog curation determinism, scaling throughput, and chemical safety ablation."""

from __future__ import annotations

import csv
import io
import random
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, FilterCatalog, rdMolDescriptors

from common import (
    CATALOG_1000_PATH,
    GLOBAL_SEED,
    RESULTS_DIR,
    VCW_DATA_DIR,
    ensure_output_dirs,
    ensure_vcw_on_path,
    sha256_canonical_json,
    write_csv,
    write_json,
)

RDLogger.DisableLog("rdApp.*")


def _build_pains_catalog() -> FilterCatalog.FilterCatalog:
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    return FilterCatalog.FilterCatalog(params)


def _passes_bounds(mol: Chem.Mol) -> tuple[bool, str | None]:
    """Match vcw/stage1_curation.py exact descriptor inequalities (mw < 180, logp < 0.5; extracellular 180 <= mw <= 600)."""
    mw = float(Descriptors.MolWt(mol))
    logp = float(Descriptors.MolLogP(mol))
    tpsa = float(Descriptors.TPSA(mol))
    hb = int(rdMolDescriptors.CalcNumHBD(mol) + rdMolDescriptors.CalcNumHBA(mol))
    if mw < 180.0 and logp < 0.5 and hb >= 1:
        return True, "penetrating_solute"
    if 180.0 <= mw <= 600.0 and logp <= -1.0 and tpsa >= 90.0:
        return True, "extracellular_protectant"
    return False, None


def _run_ablation_baseline(csv_text: str, mode: str) -> dict[str, Any]:
    """Run simplified filtering baselines for controlled ablation against VCW curate_catalog_csv.

    Canonical SMILES deduplication is held constant across all baseline modes (before quarantine and
    property gating, mirroring VCW Step 1 without dipolar sulfoxide normalization) so PAINS and
    SMARTS ablations are never confounded by duplicate removal.
    """
    from vcw.stage1_curation import _ALLOWED_ATOMIC_NUMS

    pains = _build_pains_catalog()
    reader = csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff")))
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen_can: set[str] = set()

    for idx, row in enumerate(reader, start=1):
        lowered = {str(k).strip().lower(): ("" if v is None else str(v).strip()) for k, v in row.items() if k}
        cid = lowered.get("catalog_id") or f"ROW_{idx:04d}"
        name = lowered.get("chemical_name") or cid
        raw_smi = lowered.get("smiles") or ""
        mol = Chem.MolFromSmiles(raw_smi) if raw_smi else None
        if mol is None or mol.GetNumAtoms() == 0:
            rejected.append({"catalog_id": cid, "chemical_name": name, "reason": "INVALID_SMILES"})
            continue

        # Hold canonical SMILES deduplication constant across all ablation modes
        can_smi = Chem.MolToSmiles(mol, canonical=True)
        if can_smi in seen_can:
            rejected.append({"catalog_id": cid, "chemical_name": name, "reason": "DUPLICATE"})
            continue
        seen_can.add(can_smi)

        if mode in {"pains_and_salt_charge", "vcw_no_dipolar_norm"}:
            if len(Chem.GetMolFrags(mol)) > 1:
                rejected.append({"catalog_id": cid, "chemical_name": name, "reason": "SALT_OR_MIXTURE"})
                continue
            # Match VCW's exact net-charge + radical rule (allows neutral zwitterions such as L-Proline)
            has_charge = Chem.GetFormalCharge(mol) != 0 or any(
                a.GetNumRadicalElectrons() > 0 for a in mol.GetAtoms()
            )
            if has_charge:
                rejected.append({"catalog_id": cid, "chemical_name": name, "reason": "CHARGED_OR_RADICAL_SPECIES"})
                continue
            if any(int(a.GetAtomicNum()) not in _ALLOWED_ATOMIC_NUMS for a in mol.GetAtoms()):
                rejected.append({"catalog_id": cid, "chemical_name": name, "reason": "DISALLOWED_ELEMENT"})
                continue

        if mode in {"pains_only", "pains_and_salt_charge", "vcw_no_dipolar_norm"}:
            if pains.HasMatch(mol):
                rejected.append({"catalog_id": cid, "chemical_name": name, "reason": "PAINS_ALERT"})
                continue

        if mode == "vcw_no_dipolar_norm":
            from vcw.stage1_curation import (
                _ACYL_HALIDE_SMARTS,
                _ALDEHYDE_SMARTS,
                _ANHYDRIDE_SMARTS,
                _AZIRIDINE_SMARTS,
                _EPOXIDE_SMARTS,
                _ISOCYANATE_SMARTS,
                _MICHAEL_ACCEPTOR_SMARTS,
                _PEROXIDE_SMARTS,
                _PRIMARY_ALKYL_HALIDE_SMARTS,
                _TERMINAL_ENOL_SMARTS,
                _THIIRANE_SMARTS,
            )

            smarts_checks = (
                ("PEROXIDE", _PEROXIDE_SMARTS),
                ("EPOXIDE", _EPOXIDE_SMARTS),
                ("AZIRIDINE", _AZIRIDINE_SMARTS),
                ("THIIRANE", _THIIRANE_SMARTS),
                ("ACYL_HALIDE", _ACYL_HALIDE_SMARTS),
                ("ALDEHYDE", _ALDEHYDE_SMARTS),
                ("TERMINAL_ENOL", _TERMINAL_ENOL_SMARTS),
                ("MICHAEL_ACCEPTOR", _MICHAEL_ACCEPTOR_SMARTS),
                ("PRIMARY_ALKYL_HALIDE", _PRIMARY_ALKYL_HALIDE_SMARTS),
                ("ANHYDRIDE", _ANHYDRIDE_SMARTS),
                ("ISOCYANATE", _ISOCYANATE_SMARTS),
            )
            hit_code = None
            for code, patt in smarts_checks:
                if patt is not None and mol.HasSubstructMatch(patt):
                    hit_code = code
                    break
            if hit_code is not None:
                rejected.append({"catalog_id": cid, "chemical_name": name, "reason": hit_code})
                continue

        ok, role = _passes_bounds(mol)
        if not ok:
            rejected.append({"catalog_id": cid, "chemical_name": name, "reason": "OUT_OF_BOUNDS"})
            continue

        accepted.append(
            {
                "catalog_id": cid,
                "chemical_name": name,
                "raw_smiles": raw_smi,
                "canonical_smiles": can_smi,
                "cryo_role": role,
            }
        )

    return {"accepted": accepted, "rejected": rejected}


def _build_hazard_panel_csv() -> tuple[str, dict[str, dict[str, str]]]:
    """Build a curated 29-entry chemical hazard + benign-CPA panel covering every Stage 1 rule.

    Every single hazard probe lies strictly inside VCW's penetrating CPA property window
    (MW < 180 Da, LogP < 0.5, HBD + HBA >= 1) so no alert is accidentally masked by property bounds.
    """
    panel = [
        # 9 benign CPAs, amides, zwitterion, sugars, and diastereomers (must PASS) + 1 dipolar DMSO alias (must DEDUP)
        ("HAZ_01", "Dimethyl sulfoxide (neutral)", "CS(=O)C", "benign_cpa", "accept"),
        ("HAZ_02", "Dimethyl sulfoxide (dipolar alias)", "C[S+](C)[O-]", "dipolar_alias", "dedup"),
        ("HAZ_03", "Ethylene glycol", "OCCO", "benign_cpa", "accept"),
        ("HAZ_04", "Formamide (benign amide)", "NC=O", "benign_amide", "accept"),
        ("HAZ_05", "Acetamide (benign amide)", "CC(N)=O", "benign_amide", "accept"),
        ("HAZ_06", "D-(+)-Trehalose", "OC[C@H]1O[C@H](O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O", "benign_sugar", "accept"),
        ("HAZ_07", "Sucrose", "OC[C@H]1O[C@@](CO)(O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@@H](O)[C@@H]1O", "benign_sugar", "accept"),
        ("HAZ_08", "(2R,3R)-Butane-2,3-diol", "C[C@H](O)[C@H](C)O", "stereo_diastereomer", "accept"),
        ("HAZ_09", "meso-Butane-2,3-diol", "C[C@H](O)[C@@H](C)O", "stereo_diastereomer", "accept"),
        ("HAZ_09B", "L-Proline zwitterion (neutral osmolyte)", "O=C([O-])[C@@H]1CCC[NH2+]1", "benign_zwitterion", "accept"),
        # 15 in-window (MW < 180, LogP < 0.5, HB >= 1) reactive electrophiles & PAINS hazards (all 11 VCW SMARTS + catechol PAINS)
        ("HAZ_10", "Methyl hydroperoxide", "COO", "reactive_peroxide", "quarantine"),
        ("HAZ_11", "Ethylene oxide", "C1CO1", "reactive_epoxide", "quarantine"),
        ("HAZ_12", "Aziridine", "C1CN1", "reactive_aziridine", "quarantine"),
        ("HAZ_13", "2-(Hydroxymethyl)thiirane", "OCC1CS1", "reactive_thiirane", "quarantine"),
        ("HAZ_14", "Methyl oxalyl chloride (acyl halide)", "COC(=O)C(=O)Cl", "reactive_acyl_halide", "quarantine"),
        ("HAZ_15", "Formaldehyde", "C=O", "reactive_aldehyde", "quarantine"),
        ("HAZ_16", "Glycolaldehyde (aldehyde)", "OCC=O", "reactive_aldehyde", "quarantine"),
        ("HAZ_17", "Prop-1-ene-1,3-diol (terminal enol)", "OCC=CO", "reactive_enol_tautomer", "quarantine"),
        ("HAZ_18", "Acrolein (Michael acceptor + aldehyde)", "C=CC=O", "reactive_michael", "quarantine"),
        ("HAZ_19", "Acrylamide (Michael acceptor)", "O=C(N)C=C", "reactive_michael", "quarantine"),
        ("HAZ_20", "2-Chloroethanol (primary alkyl halide)", "OCCCl", "reactive_alkyl_halide", "quarantine"),
        ("HAZ_21", "Acetic anhydride", "CC(=O)OC(=O)C", "reactive_anhydride", "quarantine"),
        ("HAZ_22", "Methyl isocyanate", "CN=C=O", "reactive_isocyanate", "quarantine"),
        ("HAZ_23", "2-Hydroxyethyl isothiocyanate", "OCCN=C=S", "reactive_isothiocyanate", "quarantine"),
        ("HAZ_24", "Norepinephrine (in-window catechol PAINS)", "NCC(O)c1ccc(O)c(O)c1", "pains_alert", "quarantine"),
        # 4 in-window salt, net-charged ion, radical, and inorganic element hazards
        ("HAZ_25", "Choline chloride (salt)", "C[N+](C)(C)CCO.[Cl-]", "salt_mixture", "quarantine"),
        ("HAZ_26", "Choline cation (unpaired +1 ion)", "C[N+](C)(C)CCO", "net_charged_ion", "quarantine"),
        ("HAZ_27", "2-Hydroxyethyl radical", "OCC[CH2]", "radical", "quarantine"),
        ("HAZ_28", "Boric acid (disallowed element B)", "OB(O)O", "disallowed_metal", "quarantine"),
    ]
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["catalog_id", "chemical_name", "smiles"])
    meta: dict[str, dict[str, str]] = {}
    for cid, name, smi, category, expected in panel:
        writer.writerow([cid, name, smi])
        meta[cid] = {"chemical_name": name, "smiles": smi, "category": category, "expected": expected}
    return buf.getvalue(), meta


def _shuffled_catalog_slices(csv_text: str, sizes: list[int], seed: int = GLOBAL_SEED) -> list[tuple[str, str, int]]:
    """Create fixed-seed permuted subsets of catalog_1000 so scaling avoids block-order molecular size bias."""
    lines = csv_text.lstrip("\ufeff").splitlines()
    header = lines[0]
    body = list(lines[1:])
    rng = random.Random(seed)
    rng.shuffle(body)
    out: list[tuple[str, str, int]] = []
    for n in sizes:
        sub_text = "\n".join([header, *body[:n]]) + "\n"
        out.append((f"catalog_{n}", sub_text, n))
    return out


def run_experiment_1() -> dict[str, Any]:
    ensure_vcw_on_path()
    ensure_output_dirs()
    from vcw.stage1_curation import curate_catalog_csv

    demo_csv = (VCW_DATA_DIR / "demo_vendor_catalog.csv").read_text(encoding="utf-8")
    pubchem_csv = (VCW_DATA_DIR / "pubchem_cryo_benchmark.csv").read_text(encoding="utf-8")
    catalog1000_csv = CATALOG_1000_PATH.read_text(encoding="utf-8")
    hazard_csv, hazard_meta = _build_hazard_panel_csv()

    # 1. Determinism across 5 repeated executions on all 3 catalogs
    determinism_records: list[dict[str, Any]] = []
    catalog_results: dict[str, dict[str, Any]] = {}
    for name, text in (
        ("demo_vendor_catalog", demo_csv),
        ("pubchem_cryo_benchmark", pubchem_csv),
        ("catalog_1000", catalog1000_csv),
    ):
        hashes_struct: list[str] = []
        hashes_clean_csv: list[str] = []
        hashes_quar_csv: list[str] = []
        last_out: dict[str, Any] = {}
        for _ in range(5):
            out = curate_catalog_csv(text)
            last_out = out
            hashes_struct.append(
                sha256_canonical_json(
                    {
                        "candidates": out["candidates"],
                        "quarantined": out["quarantined"],
                        "summary": out["summary"],
                    }
                )
            )
            hashes_clean_csv.append(sha256_canonical_json(out["clean_csv"]))
            hashes_quar_csv.append(sha256_canonical_json(out["quarantined_csv"]))
        catalog_results[name] = last_out
        determinism_records.append(
            {
                "dataset": name,
                "total_rows": last_out["summary"]["total_rows"],
                "retained_candidates": last_out["summary"]["retained_count"],
                "penetrating_count": last_out["summary"]["penetrating_count"],
                "extracellular_count": last_out["summary"]["extracellular_count"],
                "quarantined_count": last_out["summary"]["quarantined_count"],
                "reason_counts": last_out["summary"]["quarantine_breakdown"],
                "replicates": 5,
                "unique_struct_hashes": len(set(hashes_struct)),
                "unique_clean_csv_hashes": len(set(hashes_clean_csv)),
                "unique_quarantined_csv_hashes": len(set(hashes_quar_csv)),
                "deterministic_exact": (
                    len(set(hashes_struct)) == 1
                    and len(set(hashes_clean_csv)) == 1
                    and len(set(hashes_quar_csv)) == 1
                ),
                "output_sha256": hashes_struct[0],
            }
        )

    # 2. Throughput scaling across dataset sizes (5 timed replicates each, after 1 warmup)
    # Fixed-seed permuted subsets of catalog_1000 ensure homogeneous molecular-size mix across N=100..1000
    scaling_specs = [
        ("demo_22", demo_csv, 22),
        ("pubchem_32", pubchem_csv, 32),
        *_shuffled_catalog_slices(catalog1000_csv, [100, 250, 500, 1000], seed=GLOBAL_SEED),
    ]
    # Warmup RDKit caches once before timing
    _ = curate_catalog_csv(demo_csv)
    throughput_rows: list[dict[str, Any]] = []
    for label, text, expected_n in scaling_specs:
        times_s: list[float] = []
        retained_n = 0
        quarantined_n = 0
        for _ in range(5):
            t0 = time.perf_counter()
            out = curate_catalog_csv(text)
            elapsed = time.perf_counter() - t0
            times_s.append(elapsed)
            retained_n = int(out["summary"]["retained_count"])
            quarantined_n = int(out["summary"]["quarantined_count"])
        mean_s = statistics.mean(times_s)
        std_s = statistics.stdev(times_s) if len(times_s) > 1 else 0.0
        med_s = statistics.median(times_s)
        throughput_rows.append(
            {
                "dataset": label,
                "n_rows": expected_n,
                "retained_candidates": retained_n,
                "quarantined_count": quarantined_n,
                "mean_time_s": round(mean_s, 5),
                "std_time_s": round(std_s, 5),
                "median_time_s": round(med_s, 5),
                "min_time_s": round(min(times_s), 5),
                "max_time_s": round(max(times_s), 5),
                "rows_per_sec_mean": round(expected_n / max(mean_s, 1e-9), 2),
                "rows_per_sec_median": round(expected_n / max(med_s, 1e-9), 2),
                "ms_per_row_mean": round(1000.0 * mean_s / expected_n, 3),
            }
        )

    # 3. Rule-by-rule safety ablation on the 29-entry hazard panel AND all 3 catalogs
    vcw_hazard_out = curate_catalog_csv(hazard_csv)
    vcw_hazard_accepted = {c["catalog_id"] for c in vcw_hazard_out["candidates"]}
    vcw_hazard_quar_reasons = {q["catalog_id"]: q["reason_code"] for q in vcw_hazard_out["quarantined"]}

    ablation_modes = [
        ("naive_mw_logp", "Naive MW/LogP/H-bond only"),
        ("pains_only", "MW/LogP + PAINS A/B/C only"),
        ("pains_and_salt_charge", "MW/LogP + PAINS + Salt/Net-Charge/Element"),
        ("vcw_no_dipolar_norm", "VCW 11 SMARTS without Dipolar Sulfoxide Norm"),
        ("vcw_full", "VCW Full Stage 1 (11 SMARTS + Dipolar + Tautomer)"),
    ]

    hazard_ablation_rows: list[dict[str, Any]] = []
    hazard_expected_accept = {cid for cid, m in hazard_meta.items() if m["expected"] == "accept"}
    hazard_expected_quar = {cid for cid, m in hazard_meta.items() if m["expected"] == "quarantine"}
    hazard_reactive_ids = {cid for cid, m in hazard_meta.items() if m["category"].startswith("reactive_") or m["category"] == "pains_alert"}
    hazard_salt_charge_ids = {cid for cid, m in hazard_meta.items() if m["category"] in {"salt_mixture", "net_charged_ion", "radical", "disallowed_metal"}}

    for mode_key, mode_label in ablation_modes:
        if mode_key == "vcw_full":
            acc_ids = vcw_hazard_accepted
            dipolar_dedup_ok = (
                "HAZ_02" not in acc_ids
                and vcw_hazard_quar_reasons.get("HAZ_02") == "DUPLICATE_STRUCTURE"
                and "HAZ_01" in acc_ids
            )
            dipolar_standalone_out = curate_catalog_csv("catalog_id,chemical_name,smiles\nDMSO_DIP,Dipolar DMSO,C[S+](C)[O-]\n")
            dipolar_canonical_dmso = (
                len(dipolar_standalone_out["candidates"]) == 1
                and dipolar_standalone_out["candidates"][0]["canonical_smiles"] == "CS(C)=O"
            )
        else:
            res = _run_ablation_baseline(hazard_csv, mode_key)
            acc_ids = {c["catalog_id"] for c in res["accepted"]}
            rej_map = {r["catalog_id"]: r["reason"] for r in res["rejected"]}
            dipolar_dedup_ok = ("HAZ_02" not in acc_ids and rej_map.get("HAZ_02") == "DUPLICATE")
            dip_single = _run_ablation_baseline("catalog_id,chemical_name,smiles\nDMSO_DIP,Dipolar DMSO,C[S+](C)[O-]\n", mode_key)
            dipolar_canonical_dmso = (
                len(dip_single["accepted"]) == 1
                and dip_single["accepted"][0]["canonical_smiles"] == "CS(C)=O"
            )

        benign_retained = len(acc_ids & hazard_expected_accept)
        reactive_leaked = sorted(acc_ids & hazard_reactive_ids)
        salt_charge_leaked = sorted(acc_ids & hazard_salt_charge_ids)
        total_hazards_leaked = len(acc_ids & hazard_expected_quar)
        hazard_recall = (len(hazard_expected_quar) - total_hazards_leaked) / len(hazard_expected_quar)
        benign_retention = benign_retained / len(hazard_expected_accept)

        hazard_ablation_rows.append(
            {
                "pipeline_key": mode_key,
                "pipeline_label": mode_label,
                "panel_total_entries": len(hazard_meta),
                "benign_cpa_retained": benign_retained,
                "benign_cpa_total": len(hazard_expected_accept),
                "benign_retention_rate": round(benign_retention, 4),
                "hazards_blocked": len(hazard_expected_quar) - total_hazards_leaked,
                "hazards_total": len(hazard_expected_quar),
                "hazard_block_rate": round(hazard_recall, 4),
                "reactive_electrophiles_leaked": len(reactive_leaked),
                "salt_charge_metal_leaked": len(salt_charge_leaked),
                "dipolar_dmso_dedup_matched": dipolar_dedup_ok,
                "dipolar_dmso_canonicalized_to_neutral": dipolar_canonical_dmso,
                "leaked_hazard_ids": reactive_leaked + salt_charge_leaked,
            }
        )

    # Also run ablation on the 3 real catalogs (demo 22, pubchem 32, catalog 1000)
    catalog_ablation_rows: list[dict[str, Any]] = []
    for ds_name, ds_text in (
        ("demo_vendor_catalog", demo_csv),
        ("pubchem_cryo_benchmark", pubchem_csv),
        ("catalog_1000", catalog1000_csv),
    ):
        vcw_out = catalog_results[ds_name]
        vcw_quar_by_id = {q["catalog_id"]: q["reason_code"] for q in vcw_out["quarantined"]}
        vcw_acc_ids = {c["catalog_id"] for c in vcw_out["candidates"]}
        reactive_codes = {
            "REACTIVE_PEROXIDE",
            "REACTIVE_EPOXIDE",
            "REACTIVE_AZIRIDINE",
            "REACTIVE_THIIRANE",
            "REACTIVE_ACYL_HALIDE",
            "REACTIVE_ALDEHYDE",
            "REACTIVE_TERMINAL_ENOL",
            "REACTIVE_MICHAEL_ACCEPTOR",
            "REACTIVE_ALKYL_HALIDE",
            "REACTIVE_ANHYDRIDE",
            "REACTIVE_ISOCYANATE",
            "PAINS_ALERT",
        }
        salt_codes = {"SALT_OR_MIXTURE", "CHARGED_OR_RADICAL_SPECIES", "DISALLOWED_ELEMENT"}

        for mode_key, mode_label in ablation_modes:
            if mode_key == "vcw_full":
                acc_ids = vcw_acc_ids
                n_rej = len(vcw_out["quarantined"])
            else:
                res = _run_ablation_baseline(ds_text, mode_key)
                acc_ids = {c["catalog_id"] for c in res["accepted"]}
                n_rej = len(res["rejected"])

            leaked_reactive = sum(1 for cid in acc_ids if vcw_quar_by_id.get(cid) in reactive_codes)
            leaked_salt = sum(1 for cid in acc_ids if vcw_quar_by_id.get(cid) in salt_codes)
            leaked_dup = sum(1 for cid in acc_ids if vcw_quar_by_id.get(cid) == "DUPLICATE_STRUCTURE")
            missed_valid_cpa = len(vcw_acc_ids - acc_ids)

            catalog_ablation_rows.append(
                {
                    "dataset": ds_name,
                    "pipeline_key": mode_key,
                    "pipeline_label": mode_label,
                    "accepted_count": len(acc_ids),
                    "rejected_count": n_rej,
                    "leaked_reactive_or_pains": leaked_reactive,
                    "leaked_salt_charge_metal": leaked_salt,
                    "leaked_duplicates": leaked_dup,
                    "missed_valid_cpas": missed_valid_cpa,
                }
            )

    # Detailed 1000-compound breakdown for reporting and visualization (explicitly disclosing synthetic stress entries)
    c1000_raw_rows = list(csv.DictReader(io.StringIO(catalog1000_csv.lstrip("\ufeff"))))
    c1000_polyether_oligomers = sum(
        1 for r in c1000_raw_rows if "polyether" in r.get("chemical_name", "").lower() or "oligomer" in r.get("chemical_name", "").lower()
    )
    c1000_screening_stress = sum(
        1 for r in c1000_raw_rows if "screening" in r.get("chemical_name", "").lower()
    )
    c1000_out = catalog_results["catalog_1000"]
    c1000_reason_counts = dict(sorted(c1000_out["summary"]["quarantine_breakdown"].items(), key=lambda kv: (-kv[1], kv[0])))
    c1000_role_counts = dict(Counter(c["cryo_role"] for c in c1000_out["candidates"]))
    pubchem_out = catalog_results["pubchem_cryo_benchmark"]
    # Verify exact InChIKey parity against PubChem reference InChIKeys in pubchem_cryo_benchmark.csv
    pubchem_ref_map: dict[str, dict[str, str]] = {}
    for row in csv.DictReader(io.StringIO(pubchem_csv)):
        pubchem_ref_map[row["catalog_id"]] = row
    ik_matches = 0
    ik_total = 0
    mw_abs_diffs: list[float] = []
    for cand in pubchem_out["candidates"]:
        ref = pubchem_ref_map.get(cand["catalog_id"])
        if ref and ref.get("pubchem_inchikey"):
            ik_total += 1
            if cand["inchikey"] == ref["pubchem_inchikey"]:
                ik_matches += 1
            mw_abs_diffs.append(abs(float(cand["mw"]) - float(ref["pubchem_mw"])))

    # Linear scaling fit R^2 over the homogeneous shuffled catalog slices (N=100..1000)
    shuf_rows = [r for r in throughput_rows if r["dataset"].startswith("catalog_")]
    nx = np.array([r["n_rows"] for r in shuf_rows], dtype=float)
    ty = np.array([r["mean_time_s"] for r in shuf_rows], dtype=float)
    slope, intercept = np.polyfit(nx, ty, 1)
    y_hat = slope * nx + intercept
    ss_res = float(np.sum((ty - y_hat) ** 2))
    ss_tot = float(np.sum((ty - np.mean(ty)) ** 2))
    linear_r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

    summary_payload = {
        "experiment": "exp1_stage1_curation",
        "hazard_panel_total_entries": len(hazard_meta),
        "determinism": determinism_records,
        "throughput_scaling": throughput_rows,
        "throughput_linear_scaling": {
            "slice_method": f"fixed_seed_permutation(seed={GLOBAL_SEED}) of 1000_compound_catalog.csv",
            "slope_ms_per_row": round(float(slope * 1000.0), 3),
            "intercept_ms": round(float(intercept * 1000.0), 2),
            "r2_linear": round(float(linear_r2), 5),
        },
        "pubchem_reference_parity": {
            "inchikey_exact_matches": ik_matches,
            "inchikey_total_retained": ik_total,
            "max_mw_abs_diff_da": round(max(mw_abs_diffs), 4) if mw_abs_diffs else None,
            "mean_mw_abs_diff_da": round(statistics.mean(mw_abs_diffs), 4) if mw_abs_diffs else None,
        },
        "hazard_panel_ablation": hazard_ablation_rows,
        "catalog_ablation": catalog_ablation_rows,
        "catalog_1000_breakdown": {
            "total_rows": c1000_out["summary"]["total_rows"],
            "retained_candidates": c1000_out["summary"]["retained_count"],
            "quarantined_count": c1000_out["summary"]["quarantined_count"],
            "synthetic_screening_stress_rows": c1000_screening_stress,
            "synthetic_polyether_oligomer_rows": c1000_polyether_oligomers,
            "synthetic_composition_note": (
                f"1000_compound_catalog.csv is a synthetic stress-testing catalog containing {c1000_screening_stress} "
                f"explicitly tagged screening entries ({c1000_polyether_oligomers} synthetic polyether oligomers "
                "PB_0832..PB_1000 plus 24 USP screening lot duplicates) alongside reactive, salt, and malformed SMILES stress rows."
            ),
            "role_counts": c1000_role_counts,
            "reason_counts": c1000_reason_counts,
        },
    }

    write_json(RESULTS_DIR / "exp1_stage1_curation.json", summary_payload)
    write_csv(
        RESULTS_DIR / "exp1_throughput_scaling.csv",
        list(throughput_rows[0].keys()),
        throughput_rows,
    )
    write_csv(
        RESULTS_DIR / "exp1_hazard_ablation.csv",
        [k for k in hazard_ablation_rows[0].keys() if k != "leaked_hazard_ids"],
        hazard_ablation_rows,
    )
    write_csv(
        RESULTS_DIR / "exp1_catalog_ablation.csv",
        list(catalog_ablation_rows[0].keys()),
        catalog_ablation_rows,
    )
    return summary_payload


if __name__ == "__main__":
    res = run_experiment_1()
    print(
        f"Exp 1 complete: determinism={all(r['deterministic_exact'] for r in res['determinism'])}, "
        f"1000-row throughput={res['throughput_scaling'][-1]['rows_per_sec_mean']} rows/s, "
        f"hazard block={res['hazard_panel_ablation'][-1]['hazards_blocked']}/{res['hazard_panel_ablation'][-1]['hazards_total']}"
    )
