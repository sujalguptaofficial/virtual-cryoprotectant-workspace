# Copyright 2026 Sujal Gupta
# SPDX-License-Identifier: AGPL-3.0-only

"""Experiment 2: Stage 2 continuum solvation parity, COSMO-SAC vs ORCA 6.1.1 CPCM openCOSMO-RS, stereo guards, and QC pairing."""

from __future__ import annotations

import json
import math
import os
import tempfile
import warnings
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr

from common import (
    ORCA_CPCM_ZIP_PATH,
    ORCA_LOCAL_CACHE_DIR,
    RESULTS_DIR,
    TUHH_ORCACOSMO_DIR,
    VCW_DATA_DIR,
    VT2005_DIR_DEFAULT,
    ensure_output_dirs,
    ensure_vcw_on_path,
    write_csv,
    write_json,
)


def _extract_orca_cpcm_archive(dest_dir: Path) -> dict[str, Path]:
    """Extract the 26 ORCA 6.1.1 CPCM profiles from the Zenodo archive (or local cache fallback) into dest_dir."""
    extracted: dict[str, Path] = {}
    if ORCA_CPCM_ZIP_PATH.is_file():
        with zipfile.ZipFile(ORCA_CPCM_ZIP_PATH, "r") as zf:
            for name in zf.namelist():
                if name.endswith(".orcacosmo"):
                    fname = Path(name).name
                    target = dest_dir / fname
                    target.write_bytes(zf.read(name))
                    extracted[fname] = target
        return extracted
    if ORCA_LOCAL_CACHE_DIR.is_dir():
        for src in sorted(ORCA_LOCAL_CACHE_DIR.glob("*.orcacosmo")):
            target = dest_dir / src.name
            target.write_bytes(src.read_bytes())
            extracted[src.name] = target
        if extracted:
            return extracted
    raise FileNotFoundError(
        f"ORCA 6.1.1 CPCM profile archive not found at {ORCA_CPCM_ZIP_PATH} or {ORCA_LOCAL_CACHE_DIR}"
    )


def _pair_stats(x: list[float], y: list[float]) -> dict[str, Any]:
    if len(x) < 2:
        return {"n": len(x)}
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    diff = ya - xa
    r_val, r_p = pearsonr(xa, ya)
    rho_val, rho_p = spearmanr(xa, ya)
    return {
        "n": int(len(x)),
        "pearson_r": round(float(r_val), 4),
        "pearson_p": float(f"{r_p:.3e}"),
        "spearman_rho": round(float(rho_val), 4),
        "spearman_p": float(f"{rho_p:.3e}"),
        "mae": round(float(np.mean(np.abs(diff))), 4),
        "rmse": round(float(np.sqrt(np.mean(diff**2))), 4),
        "mean_bias_y_minus_x": round(float(np.mean(diff)), 4),
        "max_abs_diff": round(float(np.max(np.abs(diff))), 4),
    }


def run_experiment_2() -> dict[str, Any]:
    ensure_vcw_on_path()
    ensure_output_dirs()

    from rdkit import Chem
    from vcw import cosmo_sac
    from vcw import stage2_solvation as s2
    from vcw.stage1_curation import curate_catalog_csv

    # 1. Exact numerical parity of VCW COSMO-SAC vs NIST Python and Fortran reference data
    ref_json = json.loads((VCW_DATA_DIR / "cosmo_sac_reference_lngamma.json").read_text(encoding="utf-8"))
    water_vt = cosmo_sac.profile_for_smiles("O", VT2005_DIR_DEFAULT)
    if water_vt is None:
        raise RuntimeError(f"VT-2005 water profile not found in {VT2005_DIR_DEFAULT}")

    parity_rows: list[dict[str, Any]] = []
    diffs_py_sol: list[float] = []
    diffs_py_wat: list[float] = []
    diffs_f_sol: list[float] = []
    diffs_f_wat: list[float] = []

    for case in ref_json["cases"]:
        prof = cosmo_sac.profile_for_smiles(case["canonical_smiles"], VT2005_DIR_DEFAULT, cas_hint=case["cas"])
        if prof is None:
            raise RuntimeError(f"Missing VT-2005 profile for reference case {case}")
        lng = cosmo_sac.ln_gamma(float(case["temperature_k"]), [float(case["x_solute"]), 1.0 - float(case["x_solute"])], [prof, water_vt])
        sol_val = float(lng[0])
        wat_val = float(lng[1])
        d_py_s = abs(sol_val - float(case["ln_gamma_solute"]))
        d_py_w = abs(wat_val - float(case["ln_gamma_water"]))
        d_f_s = abs(sol_val - float(case["vt2005_fortran_ln_gamma_solute"]))
        d_f_w = abs(wat_val - float(case["vt2005_fortran_ln_gamma_water"]))
        diffs_py_sol.append(d_py_s)
        diffs_py_wat.append(d_py_w)
        diffs_f_sol.append(d_f_s)
        diffs_f_wat.append(d_f_w)
        parity_rows.append(
            {
                "canonical_smiles": case["canonical_smiles"],
                "cas": case["cas"],
                "temperature_k": float(case["temperature_k"]),
                "x_solute": float(case["x_solute"]),
                "vcw_ln_gamma_solute": sol_val,
                "nist_py_ln_gamma_solute": float(case["ln_gamma_solute"]),
                "nist_fortran_ln_gamma_solute": float(case["vt2005_fortran_ln_gamma_solute"]),
                "abs_err_vs_nist_py_solute": d_py_s,
                "abs_err_vs_nist_fortran_solute": d_f_s,
                "abs_err_vs_nist_py_water": d_py_w,
                "abs_err_vs_nist_fortran_water": d_f_w,
            }
        )

    nist_parity = {
        "n_cases": len(parity_rows),
        "n_unique_solutes": len({r["canonical_smiles"] for r in parity_rows}),
        "tolerance_vs_nist_python": float(ref_json["tolerance_vs_notebook"]),
        "tolerance_vs_nist_fortran": float(ref_json["tolerance_vs_fortran"]),
        "max_abs_err_vs_nist_python": max(diffs_py_sol + diffs_py_wat),
        "mean_abs_err_vs_nist_python": float(np.mean(diffs_py_sol + diffs_py_wat)),
        "max_abs_err_vs_nist_fortran": max(diffs_f_sol + diffs_f_wat),
        "mean_abs_err_vs_nist_fortran": float(np.mean(diffs_f_sol + diffs_f_wat)),
        "all_within_nist_python_tol": max(diffs_py_sol + diffs_py_wat) <= float(ref_json["tolerance_vs_notebook"]),
        "all_within_nist_fortran_tol": max(diffs_f_sol + diffs_f_wat) <= float(ref_json["tolerance_vs_fortran"]),
        "cases": parity_rows,
    }

    # 2. Head-to-head COSMO-SAC (VT-2005 + UD-2017) vs ORCA 6.1.1 CPCM openCOSMORS24a
    pubchem_csv = (VCW_DATA_DIR / "pubchem_cryo_benchmark.csv").read_text(encoding="utf-8")
    curated = curate_catalog_csv(pubchem_csv)
    cands = curated["candidates"]

    old_vt_env = os.environ.get("VCW_VT2005_DIR")
    old_orca_env = os.environ.get("VCW_ORCACOSMO_DIR")
    old_dis_env = os.environ.get("VCW_DISABLE_ORCA_AUTODETECT")

    with tempfile.TemporaryDirectory(prefix="vcw_exp2_") as tmp_str:
        tmp_root = Path(tmp_str)
        orca_cpcm_dir = tmp_root / "orca_cpcm_26"
        orca_cpcm_dir.mkdir(parents=True, exist_ok=True)
        empty_vt_dir = tmp_root / "empty_vt"
        empty_vt_dir.mkdir(parents=True, exist_ok=True)
        _extract_orca_cpcm_archive(orca_cpcm_dir)

        try:
            # Run A: Both COSMO-SAC (VT-2005 + UD-2017) AND ORCA 6.1.1 CPCM openCOSMORS24a enabled
            os.environ["VCW_VT2005_DIR"] = str(VT2005_DIR_DEFAULT)
            os.environ["VCW_ORCACOSMO_DIR"] = str(orca_cpcm_dir)
            os.environ.pop("VCW_DISABLE_ORCA_AUTODETECT", None)
            s2._ORCACOSMO_DIR_CACHE.clear()
            stage2_both = s2.evaluate_solvation_stage(
                cands,
                temps_k=[298.15, 253.15],
                solute_mole_fraction=0.20,
                ternary_cpa_wt_pct=30.0,
                ternary_amide_wt_pct=20.0,
            )

            # Run B: ORCA 6.1.1 CPCM openCOSMORS24a ONLY (to obtain paired openCOSMORS24a ternary results for ALL pairs)
            os.environ["VCW_VT2005_DIR"] = str(empty_vt_dir)
            os.environ["VCW_ORCACOSMO_DIR"] = str(orca_cpcm_dir)
            s2._ORCACOSMO_DIR_CACHE.clear()
            stage2_orca_only = s2.evaluate_solvation_stage(
                cands,
                temps_k=[298.15, 253.15],
                solute_mole_fraction=0.20,
                ternary_cpa_wt_pct=30.0,
                ternary_amide_wt_pct=20.0,
            )

            # 3. End-to-end stereochemical diastereomer vs enantiomer guard verification via evaluate_solvation_stage()
            os.environ["VCW_VT2005_DIR"] = str(VT2005_DIR_DEFAULT)
            os.environ["VCW_ORCACOSMO_DIR"] = str(orca_cpcm_dir)
            s2._ORCACOSMO_DIR_CACHE.clear()
            stereo_test_cands = [
                {"catalog_id": "ST_FLAT", "chemical_name": "2,3-Butanediol (flat)", "canonical_smiles": "CC(O)C(C)O", "cas_number": "513-85-9"},
                {"catalog_id": "ST_MESO", "chemical_name": "meso-Butane-2,3-diol", "canonical_smiles": "C[C@H](O)[C@@H](C)O", "cas_number": "5341-95-7"},
                {"catalog_id": "ST_RR", "chemical_name": "(2R,3R)-Butane-2,3-diol", "canonical_smiles": "C[C@@H](O)[C@@H](C)O", "cas_number": "24347-58-8"},
                {"catalog_id": "ST_SS", "chemical_name": "(2S,3S)-Butane-2,3-diol", "canonical_smiles": "C[C@H](O)[C@H](C)O", "cas_number": "19132-06-0"},
                {"catalog_id": "ST_SS_SPOOF", "chemical_name": "(2S,3S) with meso CAS", "canonical_smiles": "C[C@H](O)[C@H](C)O", "cas_number": "6982-25-8"},
                {"catalog_id": "ST_E", "chemical_name": "(E)-But-2-ene-1,4-diol", "canonical_smiles": "OC/C=C/CO"},
                {"catalog_id": "ST_Z", "chemical_name": "(Z)-But-2-ene-1,4-diol", "canonical_smiles": "OC/C=C\\CO"},
            ]
            e2e_stereo_res = s2.evaluate_solvation_stage(stereo_test_cands, temps_k=[298.15, 253.15])
            e2e_by_id = {r["catalog_id"]: r for r in e2e_stereo_res["records"]}
            e2e_stereo_checks = [
                {
                    "catalog_id": sc["catalog_id"],
                    "chemical_name": sc["chemical_name"],
                    "smiles": sc["canonical_smiles"],
                    "status": e2e_by_id[sc["catalog_id"]]["status"],
                    "cosmo_sac_ln_gamma_253k": e2e_by_id[sc["catalog_id"]]["cosmo_sac_ln_gamma_253k"],
                    "opencosmors_ln_gamma_253k": e2e_by_id[sc["catalog_id"]]["opencosmors_ln_gamma_253k"],
                }
                for sc in stereo_test_cands
            ]

            # Test UD-2017 lookup directly for chiral enantiomer vs diastereomer (meso)
            ud_checks: list[dict[str, Any]] = []
            for sc in stereo_test_cands:
                m = Chem.MolFromSmiles(sc["canonical_smiles"])
                ik = Chem.MolToInchiKey(m)
                enant_ik, allow_flat = s2._ud_stereo_lookup_flags(m)
                ud_p = cosmo_sac.ud_profile_for_inchikey(
                    ik,
                    VT2005_DIR_DEFAULT,
                    enantiomer_inchikey=enant_ik,
                    allow_flat_fallback=allow_flat,
                )
                ud_checks.append(
                    {
                        "catalog_id": sc["catalog_id"],
                        "chemical_name": sc["chemical_name"],
                        "smiles": sc["canonical_smiles"],
                        "inchikey": ik,
                        "enantiomer_inchikey": enant_ik,
                        "allow_flat_fallback": allow_flat,
                        "ud2017_matched": ud_p is not None,
                        "ud2017_source": ud_p.profile_source if ud_p is not None else None,
                    }
                )

            # Test ORCA diastereomer rejection: the 2,3-butanediol profile in the 26-profile archive has geometry C[C@H](O)[C@@H](C)O (meso)
            orca_entries_map = s2._scan_orcacosmo_dir_entries(orca_cpcm_dir)
            m_meso = Chem.MolFromSmiles("C[C@H](O)[C@@H](C)O")
            m_rr = Chem.MolFromSmiles("C[C@@H](O)[C@@H](C)O")
            m_ss = Chem.MolFromSmiles("C[C@H](O)[C@H](C)O")
            orca_meso_hits = s2._lookup_orca_entries(orca_entries_map, Chem.MolToSmiles(m_meso, canonical=True), m_meso)
            orca_rr_hits = s2._lookup_orca_entries(orca_entries_map, Chem.MolToSmiles(m_rr, canonical=True), m_rr)
            orca_ss_hits = s2._lookup_orca_entries(orca_entries_map, Chem.MolToSmiles(m_ss, canonical=True), m_ss)

            # Also check E/Z diastereomer isolation with synthetic geometry matching
            ez_same = s2._orca_geometry_matches_key("OC/C=C/CO", Chem.MolFromSmiles("OC/C=C/CO"))
            ez_cross = s2._orca_geometry_matches_key("OC/C=C/CO", Chem.MolFromSmiles("OC/C=C\\CO"))
            enant_match = s2._orca_geometry_matches_key("C[C@H](O)[C@H](C)O", Chem.MolFromSmiles("C[C@@H](O)[C@@H](C)O"))
            diast_reject = not s2._orca_geometry_matches_key("C[C@H](O)[C@H](C)O", Chem.MolFromSmiles("C[C@H](O)[C@@H](C)O"))

            e2e_chiral_blocked = all(
                e2e_by_id[cid]["status"] == "pending_external_qc"
                and e2e_by_id[cid]["cosmo_sac_ln_gamma_253k"] is None
                and e2e_by_id[cid]["opencosmors_ln_gamma_253k"] is None
                for cid in ("ST_RR", "ST_SS", "ST_SS_SPOOF")
            )
            e2e_meso_matched = (
                e2e_by_id["ST_MESO"]["cosmo_sac_ln_gamma_253k"] is not None
                and e2e_by_id["ST_MESO"]["opencosmors_ln_gamma_253k"] is not None
                and e2e_by_id["ST_FLAT"]["cosmo_sac_ln_gamma_253k"] == e2e_by_id["ST_MESO"]["cosmo_sac_ln_gamma_253k"]
            )

            stereo_guard_audit = {
                "end_to_end_evaluate_solvation_stage": e2e_stereo_checks,
                "e2e_chiral_2R3R_2S3S_blocked_in_both_engines": bool(e2e_chiral_blocked),
                "e2e_meso_and_flat_pc004_matched_consistently": bool(e2e_meso_matched),
                "ud2017_lookups": ud_checks,
                "vt2005_569_and_orca_2_3_butanediol_geometry": "C[C@H](O)[C@@H](C)O (meso, OWBTYPJTUOEWEK-ZXZARUISSA-N)",
                "orca_meso_matched": len(orca_meso_hits) > 0,
                "orca_chiral_2R3R_rejected_against_meso": len(orca_rr_hits) == 0,
                "orca_chiral_2S3S_rejected_against_meso": len(orca_ss_hits) == 0,
                "enantiomer_mirror_allowed_in_achiral_water": bool(enant_match),
                "tetrahedral_diastereomer_cross_match_blocked": bool(diast_reject),
                "ez_same_isomer_allowed": bool(ez_same),
                "ez_diastereomer_cross_match_blocked": not bool(ez_cross),
                "all_stereo_invariants_passed": bool(
                    e2e_chiral_blocked
                    and e2e_meso_matched
                    and len(orca_meso_hits) > 0
                    and len(orca_rr_hits) == 0
                    and len(orca_ss_hits) == 0
                    and enant_match
                    and diast_reject
                    and ez_same
                    and (not ez_cross)
                ),
            }

            # 3b. Combinatorial vs residual ln(gamma, 253.15 K, x = 0.20) decomposition for all 25 solutes
            COSMORS_cls, Param_cls = s2._load_opencosmors_engine()
            cpcm_water_path_decomp = orca_cpcm_dir / "h2o_solvent_xlyofnoqvpjjnp-uhfffaoysa-n_orca6_cpcm.orcacosmo"
            decomp_by_id: dict[str, dict[str, float | None]] = {}
            for rec in stage2_both["records"]:
                cid = rec["catalog_id"]
                smi = rec["canonical_smiles"]
                mol_r = Chem.MolFromSmiles(smi)
                # COSMO-SAC comb / res
                vt_p = cosmo_sac.profile_for_smiles(smi, VT2005_DIR_DEFAULT)
                if vt_p is None and mol_r is not None:
                    ik = Chem.MolToInchiKey(mol_r)
                    enant_ik, allow_flat = s2._ud_stereo_lookup_flags(mol_r)
                    vt_p = cosmo_sac.ud_profile_for_inchikey(
                        ik, VT2005_DIR_DEFAULT, enantiomer_inchikey=enant_ik, allow_flat_fallback=allow_flat
                    )
                sac_comb, sac_res = None, None
                if vt_p is not None:
                    parts = cosmo_sac.ln_gamma_parts(253.15, [0.20, 0.80], [vt_p, water_vt])
                    sac_comb = round(float(parts["combinatorial"][0]), 6)
                    sac_res = round(float(parts["residual"][0]), 6)

                # openCOSMORS24a CPCM comb / res (enth)
                crs_comb, crs_res = None, None
                entries_r = s2._lookup_orca_entries(orca_entries_map, smi, mol_r)
                cpcm_hit = next((e for e in entries_r if e.get("qc_level") == "CPCM"), None)
                if cpcm_hit is not None and cpcm_water_path_decomp.is_file():
                    crs_obj = COSMORS_cls(Param_cls())
                    crs_obj.add_molecule([str(cpcm_hit["path"])])
                    crs_obj.add_molecule([str(cpcm_water_path_decomp)])
                    crs_obj.add_job(np.array([0.20, 0.80], dtype=float), 253.15, refst="pure_component")
                    res_c = crs_obj.calculate()
                    crs_comb = round(float(res_c["comb"]["lng"][0, 0]), 6)
                    crs_res = round(float(res_c["enth"]["lng"][0, 0]), 6)

                decomp_by_id[cid] = {
                    "cosmo_sac_comb_253k": sac_comb,
                    "cosmo_sac_res_253k": sac_res,
                    "opencosmors_comb_253k": crs_comb,
                    "opencosmors_res_253k": crs_res,
                }

            # 4. Quantify systematic error prevented by strict CPCM vs COSMO QC-level pairing
            tuhh_water_cosmo = TUHH_ORCACOSMO_DIR / "H2O" / "COSMO_TZVPD" / "H2O_c000.orcacosmo"
            tuhh_water_cpcm = TUHH_ORCACOSMO_DIR / "water.orcacosmo"
            tuhh_ethanol_cpcm = TUHH_ORCACOSMO_DIR / "ethanol.orcacosmo"
            cpcm_water_path = orca_cpcm_dir / "h2o_solvent_xlyofnoqvpjjnp-uhfffaoysa-n_orca6_cpcm.orcacosmo"
            cpcm_ethanol_path = next(orca_cpcm_dir.glob("*lfqscwfljhtthz*.orcacosmo"), None)
            engine = s2._load_opencosmors_engine()
            if engine is None or not tuhh_water_cosmo.is_file() or not cpcm_water_path.is_file():
                raise RuntimeError("Missing openCOSMO-RS engine or CPCM/COSMO water reference files.")

            # 4a. Persist MMFF94 single-point vs TUHH DFT-optimized CPCM comparison on ethanol (x = 0.20)
            ethanol_dft_opt_audit: dict[str, Any] = {"available": False}
            if tuhh_ethanol_cpcm.is_file() and tuhh_water_cpcm.is_file() and cpcm_ethanol_path is not None:
                et_sp = s2._opencosmors_ln_gamma(engine, cpcm_ethanol_path, cpcm_water_path, [298.15, 253.15], 0.20)
                et_dft = s2._opencosmors_ln_gamma(engine, tuhh_ethanol_cpcm, tuhh_water_cpcm, [298.15, 253.15], 0.20)
                ethanol_dft_opt_audit = {
                    "available": True,
                    "solute": "Ethanol",
                    "canonical_smiles": "CCO",
                    "x_solute": 0.20,
                    "vcw_mmff94_sp_cpcm_298k": round(float(et_sp["298.15"]), 6),
                    "tuhh_dft_opt_cpcm_298k": round(float(et_dft["298.15"]), 6),
                    "diff_dft_minus_sp_298k": round(float(et_dft["298.15"] - et_sp["298.15"]), 6),
                    "vcw_mmff94_sp_cpcm_253k": round(float(et_sp["253.15"]), 6),
                    "tuhh_dft_opt_cpcm_253k": round(float(et_dft["253.15"]), 6),
                    "diff_dft_minus_sp_253k": round(float(et_dft["253.15"] - et_sp["253.15"]), 6),
                }

            # First verify VCW's Stage 2 refuses a CPCM solute when ONLY COSMO water is present
            mismatch_dir = tmp_root / "qc_mismatch_check"
            mismatch_dir.mkdir(parents=True, exist_ok=True)
            (mismatch_dir / "H2O_cosmo.orcacosmo").write_bytes(tuhh_water_cosmo.read_bytes())
            dmso_cpcm_path = orca_cpcm_dir / "vcw_001_iazdpxiomuyvgz-uhfffaoysa-n_orca6_cpcm.orcacosmo"
            (mismatch_dir / dmso_cpcm_path.name).write_bytes(dmso_cpcm_path.read_bytes())
            os.environ["VCW_VT2005_DIR"] = str(empty_vt_dir)
            os.environ["VCW_ORCACOSMO_DIR"] = str(mismatch_dir)
            s2._ORCACOSMO_DIR_CACHE.clear()
            mismatch_stage2 = s2.evaluate_solvation_stage(
                [{"catalog_id": "PC_001", "chemical_name": "Dimethyl sulfoxide", "canonical_smiles": "CS(C)=O"}],
                temps_k=[298.15, 253.15],
            )
            vcw_blocked_mismatch = (
                mismatch_stage2["records"][0]["opencosmors"]["available"] is False
                and mismatch_stage2["records"][0]["opencosmors_ln_gamma_253k"] is None
            )
            vcw_block_reason = mismatch_stage2["records"][0]["opencosmors"].get("reason")

            # Now directly measure the error induced when bypassing VCW's QC-level guard
            # across all 25 CPCM solutes paired with CPCM water (valid) vs TUHH COSMO water (mismatched)
            qc_mismatch_rows: list[dict[str, Any]] = []
            for rec in stage2_orca_only["records"]:
                smi = rec["canonical_smiles"]
                mol_r = Chem.MolFromSmiles(smi)
                entries_r = s2._lookup_orca_entries(orca_entries_map, smi, mol_r)
                cpcm_hit = next((e for e in entries_r if e.get("qc_level") == "CPCM"), None)
                if cpcm_hit is None:
                    continue
                sol_path = Path(cpcm_hit["path"])
                paired = s2._opencosmors_ln_gamma(engine, sol_path, cpcm_water_path, [298.15, 253.15], 0.20)
                mismatched = s2._opencosmors_ln_gamma(engine, sol_path, tuhh_water_cosmo, [298.15, 253.15], 0.20)
                err_298 = float(mismatched["298.15"] - paired["298.15"])
                err_253 = float(mismatched["253.15"] - paired["253.15"])
                sign_flip_253 = (paired["253.15"] < 0.0) != (mismatched["253.15"] < 0.0)
                qc_mismatch_rows.append(
                    {
                        "catalog_id": rec["catalog_id"],
                        "chemical_name": rec["chemical_name"],
                        "canonical_smiles": smi,
                        "paired_cpcm_298k": round(float(paired["298.15"]), 6),
                        "mismatched_cosmo_water_298k": round(float(mismatched["298.15"]), 6),
                        "error_298k": round(err_298, 6),
                        "paired_cpcm_253k": round(float(paired["253.15"]), 6),
                        "mismatched_cosmo_water_253k": round(float(mismatched["253.15"]), 6),
                        "error_253k": round(err_253, 6),
                        "sign_inversion_253k": bool(sign_flip_253),
                    }
                )
        finally:
            if old_vt_env is None:
                os.environ.pop("VCW_VT2005_DIR", None)
            else:
                os.environ["VCW_VT2005_DIR"] = old_vt_env
            if old_orca_env is None:
                os.environ.pop("VCW_ORCACOSMO_DIR", None)
            else:
                os.environ["VCW_ORCACOSMO_DIR"] = old_orca_env
            if old_dis_env is None:
                os.environ.pop("VCW_DISABLE_ORCA_AUTODETECT", None)
            else:
                os.environ["VCW_DISABLE_ORCA_AUTODETECT"] = old_dis_env
            s2._ORCACOSMO_DIR_CACHE.clear()

    # Build binary solute head-to-head table across all 25 PubChem solutes
    binary_rows: list[dict[str, Any]] = []
    sac_298_ov, crs_298_ov = [], []
    sac_253_ov, crs_253_ov = [], []
    sac_dt_ov, crs_dt_ov = [], []
    sigma_curves: dict[str, Any] = {
        "sigma_grid": stage2_both["sigma_grid"],
        "water_vt2005": stage2_both["water_sigma_profile"],
        "water_orca_cpcm": stage2_orca_only["water_sigma_profile"],
        "solutes": {},
    }
    featured_sigma_names = {
        "Dimethyl sulfoxide",
        "Ethylene glycol",
        "Glycerol",
        "Formamide",
        "D-(+)-Trehalose",
        "Sucrose",
        "D-Raffinose",
    }

    orca_rec_by_id = {r["catalog_id"]: r for r in stage2_orca_only["records"]}
    for rec in stage2_both["records"]:
        sac_298 = rec["cosmo_sac_ln_gamma_298k"]
        sac_253 = rec["cosmo_sac_ln_gamma_253k"]
        crs_298 = rec["opencosmors_ln_gamma_298k"]
        crs_253 = rec["opencosmors_ln_gamma_253k"]
        sac_eng = rec["cosmo_sac"].get("engine") if rec["cosmo_sac"].get("available") else None
        if sac_298 is not None and crs_298 is not None:
            sac_298_ov.append(float(sac_298))
            crs_298_ov.append(float(crs_298))
        if sac_253 is not None and crs_253 is not None:
            sac_253_ov.append(float(sac_253))
            crs_253_ov.append(float(crs_253))
            sac_dt_ov.append(float(sac_253) - float(sac_298))
            crs_dt_ov.append(float(crs_253) - float(crs_298))

        dc = decomp_by_id.get(rec["catalog_id"], {})
        binary_rows.append(
            {
                "catalog_id": rec["catalog_id"],
                "chemical_name": rec["chemical_name"],
                "canonical_smiles": rec["canonical_smiles"],
                "cryo_role": rec["cryo_role"],
                "headline_engine": rec["headline_engine"],
                "cosmo_sac_source": sac_eng or "absent",
                "sigma_averaging_method": "Mullins (r_av=0.8176 A)" if sac_eng else "Klamt (r_av=0.50 A)",
                "cosmo_sac_ln_gamma_298k": sac_298,
                "cosmo_sac_ln_gamma_253k": sac_253,
                "cosmo_sac_comb_253k": dc.get("cosmo_sac_comb_253k"),
                "cosmo_sac_res_253k": dc.get("cosmo_sac_res_253k"),
                "opencosmors_cpcm_ln_gamma_298k": crs_298,
                "opencosmors_cpcm_ln_gamma_253k": crs_253,
                "opencosmors_comb_253k": dc.get("opencosmors_comb_253k"),
                "opencosmors_res_253k": dc.get("opencosmors_res_253k"),
                "diff_crs_minus_sac_298k": round(float(crs_298) - float(sac_298), 6)
                if (sac_298 is not None and crs_298 is not None)
                else None,
                "diff_crs_minus_sac_253k": round(float(crs_253) - float(sac_253), 6)
                if (sac_253 is not None and crs_253 is not None)
                else None,
                "hbd_area_a2": rec["hbd_area_a2"],
                "nonpolar_area_a2": rec["nonpolar_area_a2"],
                "hba_area_a2": rec["hba_area_a2"],
                "total_area_a2": rec["total_area_a2"],
            }
        )
        if rec["chemical_name"] in featured_sigma_names:
            orca_r = orca_rec_by_id.get(rec["catalog_id"], {})
            sigma_curves["solutes"][rec["chemical_name"]] = {
                "canonical_smiles": rec["canonical_smiles"],
                "headline_engine": rec["headline_engine"],
                "cosmo_sac_sigma_profile": rec["sigma_profile"] if sac_eng else None,
                "orca_cpcm_sigma_profile": orca_r.get("sigma_profile"),
            }

    # Build ternary head-to-head table (COSMO-SAC vs ORCA 6.1.1 CPCM openCOSMORS24a across all pairs)
    orca_tern_by_key = {
        (t["penetrating_cpa_name"], t["amide_modulator_name"]): t
        for t in stage2_orca_only["ternary_cocktails"]
    }
    ternary_rows: list[dict[str, Any]] = []
    t_sac_lng, t_crs_lng = [], []
    t_sac_syn, t_crs_syn = [], []
    t_sac_aw, t_crs_aw = [], []
    t_sac_ge, t_crs_ge = [], []

    for t_sac in stage2_both["ternary_cocktails"]:
        key = (t_sac["penetrating_cpa_name"], t_sac["amide_modulator_name"])
        t_crs = orca_tern_by_key.get(key, {})
        is_sac = t_sac["status"] in {"cosmo_sac_vt2005", "cosmo_sac_ud2017"}
        is_crs = t_crs.get("status") == "opencosmors_orca"
        if is_sac and is_crs:
            t_sac_lng.append(float(t_sac["ln_gamma_cpa_253k"]))
            t_crs_lng.append(float(t_crs["ln_gamma_cpa_253k"]))
            t_sac_syn.append(float(t_sac["synergy_delta_lng_cpa_253k"]))
            t_crs_syn.append(float(t_crs["synergy_delta_lng_cpa_253k"]))
            t_sac_aw.append(float(t_sac["water_activity_253k"]))
            t_crs_aw.append(float(t_crs["water_activity_253k"]))
            t_sac_ge.append(float(t_sac["excess_gibbs_ge_rt_253k"]))
            t_crs_ge.append(float(t_crs["excess_gibbs_ge_rt_253k"]))

        ternary_rows.append(
            {
                "cocktail_id": t_sac["cocktail_id"],
                "penetrating_cpa_name": t_sac["penetrating_cpa_name"],
                "amide_modulator_name": t_sac["amide_modulator_name"],
                "sac_status": t_sac["status"] if is_sac else "absent_fallback_orca",
                "sac_ln_gamma_cpa_253k": t_sac["ln_gamma_cpa_253k"] if is_sac else None,
                "sac_synergy_delta_lng_cpa_253k": t_sac["synergy_delta_lng_cpa_253k"] if is_sac else None,
                "sac_water_activity_253k": t_sac["water_activity_253k"] if is_sac else None,
                "sac_ge_rt_253k": t_sac["excess_gibbs_ge_rt_253k"] if is_sac else None,
                "orca_cpcm_ln_gamma_cpa_253k": t_crs.get("ln_gamma_cpa_253k") if is_crs else None,
                "orca_cpcm_synergy_delta_lng_cpa_253k": t_crs.get("synergy_delta_lng_cpa_253k") if is_crs else None,
                "orca_cpcm_water_activity_253k": t_crs.get("water_activity_253k") if is_crs else None,
                "orca_cpcm_ge_rt_253k": t_crs.get("excess_gibbs_ge_rt_253k") if is_crs else None,
            }
        )

    err_298_arr = np.array([abs(r["error_298k"]) for r in qc_mismatch_rows], dtype=float)
    err_253_arr = np.array([abs(r["error_253k"]) for r in qc_mismatch_rows], dtype=float)
    qc_mismatch_summary = {
        "vcw_strict_guard_blocked_mismatch": bool(vcw_blocked_mismatch),
        "vcw_guard_reason": vcw_block_reason,
        "n_solutes_tested": len(qc_mismatch_rows),
        "mae_298k": round(float(np.mean(err_298_arr)), 4),
        "rmse_298k": round(float(np.sqrt(np.mean(err_298_arr**2))), 4),
        "max_abs_err_298k": round(float(np.max(err_298_arr)), 4),
        "mae_253k": round(float(np.mean(err_253_arr)), 4),
        "rmse_253k": round(float(np.sqrt(np.mean(err_253_arr**2))), 4),
        "max_abs_err_253k": round(float(np.max(err_253_arr)), 4),
        "sign_inversions_at_253k": int(sum(1 for r in qc_mismatch_rows if r["sign_inversion_253k"])),
        "rows": qc_mismatch_rows,
    }

    coverage_counts = {
        "total_pubchem_solutes": len(binary_rows),
        "vt2005_count": sum(1 for r in binary_rows if r["cosmo_sac_source"] == "cosmo_sac_vt2005"),
        "ud2017_count": sum(1 for r in binary_rows if r["cosmo_sac_source"] == "cosmo_sac_ud2017"),
        "orca_cpcm_only_solutes": [
            r["chemical_name"] for r in binary_rows if r["cosmo_sac_source"] == "absent" and r["opencosmors_cpcm_ln_gamma_253k"] is not None
        ],
        "orca_cpcm_total_covered": sum(1 for r in binary_rows if r["opencosmors_cpcm_ln_gamma_253k"] is not None),
        "ternary_total_pairs": len(ternary_rows),
        "ternary_both_engines_overlap": len(t_sac_lng),
        "ternary_orca_cpcm_total": sum(1 for r in ternary_rows if r["orca_cpcm_ln_gamma_cpa_253k"] is not None),
    }

    # Subgroup correlation diagnostics and ice Ih liquidus threshold audit (a_w,ice(253.15 K) = 0.823)
    aw_ice_253k = 0.823
    polyol_alcohol_ether_names = {
        "Ethylene glycol",
        "Propylene glycol",
        "2,3-Butanediol",
        "1,3-Propanediol",
        "Diethylene glycol",
        "Triethylene glycol",
        "2-Methoxyethanol",
        "Glycerol",
        "Ethanol",
        "Methanol",
        "D-Sorbitol",
    }
    sub_pae = [
        r
        for r in binary_rows
        if r["chemical_name"] in polyol_alcohol_ether_names
        and r["cosmo_sac_ln_gamma_253k"] is not None
        and r["opencosmors_cpcm_ln_gamma_253k"] is not None
    ]
    bin_sign_disagreements_253k = [
        r["chemical_name"]
        for r in binary_rows
        if r["cosmo_sac_ln_gamma_253k"] is not None
        and r["opencosmors_cpcm_ln_gamma_253k"] is not None
        and ((float(r["cosmo_sac_ln_gamma_253k"]) < 0.0) != (float(r["opencosmors_cpcm_ln_gamma_253k"]) < 0.0))
    ]
    tern_ov_rows = [
        t for t in ternary_rows if t["sac_ge_rt_253k"] is not None and t["orca_cpcm_ge_rt_253k"] is not None
    ]
    tern_no_dmso = [t for t in tern_ov_rows if t["penetrating_cpa_name"] != "Dimethyl sulfoxide"]
    tern_no_dmso_sulf = [
        t for t in tern_no_dmso if t["penetrating_cpa_name"] != "Sulfolane"
    ]
    orca_aw_exceed = sum(
        1 for t in ternary_rows if t["orca_cpcm_water_activity_253k"] is not None and float(t["orca_cpcm_water_activity_253k"]) > aw_ice_253k
    )
    sac_aw_exceed = sum(
        1 for t in ternary_rows if t["sac_water_activity_253k"] is not None and float(t["sac_water_activity_253k"]) > aw_ice_253k
    )
    subgroup_and_reference_audit = {
        "reference_state": "pure_component_supercooled_liquid",
        "crystalline_solid_solutes_at_253_298k_count": 7,
        "surface_area_split_cutoff_e_per_a2": 0.01,
        "cosmo_sac_hbond_energy_threshold_sigma_hb_e_per_a2": 0.0084,
        "ice_ih_water_activity_threshold_253k": aw_ice_253k,
        "ternary_orca_aw_exceeds_ice_ih_count": orca_aw_exceed,
        "ternary_orca_total": sum(1 for t in ternary_rows if t["orca_cpcm_water_activity_253k"] is not None),
        "ternary_sac_aw_exceeds_ice_ih_count": sac_aw_exceed,
        "ternary_sac_total": sum(1 for t in ternary_rows if t["sac_water_activity_253k"] is not None),
        "binary_sign_disagreements_253k_count": len(bin_sign_disagreements_253k),
        "binary_sign_disagreements_253k_solutes": bin_sign_disagreements_253k,
        "binary_polyols_alcohols_ethers_253k": _pair_stats(
            [float(r["cosmo_sac_ln_gamma_253k"]) for r in sub_pae],
            [float(r["opencosmors_cpcm_ln_gamma_253k"]) for r in sub_pae],
        ),
        "ternary_ge_rt_excl_dmso_253k": _pair_stats(
            [float(t["sac_ge_rt_253k"]) for t in tern_no_dmso],
            [float(t["orca_cpcm_ge_rt_253k"]) for t in tern_no_dmso],
        ),
        "ternary_lng_cpa_excl_dmso_sulfolane_253k": _pair_stats(
            [float(t["sac_ln_gamma_cpa_253k"]) for t in tern_no_dmso_sulf],
            [float(t["orca_cpcm_ln_gamma_cpa_253k"]) for t in tern_no_dmso_sulf],
        ),
        "ternary_ge_rt_excl_dmso_sulfolane_253k": _pair_stats(
            [float(t["sac_ge_rt_253k"]) for t in tern_no_dmso_sulf],
            [float(t["orca_cpcm_ge_rt_253k"]) for t in tern_no_dmso_sulf],
        ),
        "opencosmors24a_parameterization_note": (
            "openCOSMORS24a is parameterized specifically for ORCA CPCM surfaces; the blocked QC-mismatch "
            "diagnostic quantifies the bias of pairing CPCM solutes with legacy DFT-COSMO water rather than "
            "endorsing legacy COSMO under openCOSMORS24a."
        ),
    }

    payload = {
        "experiment": "exp2_stage2_solvation",
        "nist_cosmo_sac_parity": nist_parity,
        "coverage": coverage_counts,
        "binary_head_to_head_stats": {
            "ln_gamma_298k": _pair_stats(sac_298_ov, crs_298_ov),
            "ln_gamma_253k": _pair_stats(sac_253_ov, crs_253_ov),
            "temp_shift_253k_minus_298k": _pair_stats(sac_dt_ov, crs_dt_ov),
        },
        "ternary_head_to_head_stats_253k": {
            "ln_gamma_cpa_253k": _pair_stats(t_sac_lng, t_crs_lng),
            "synergy_delta_lng_cpa_253k": _pair_stats(t_sac_syn, t_crs_syn),
            "water_activity_253k": _pair_stats(t_sac_aw, t_crs_aw),
            "excess_gibbs_ge_rt_253k": _pair_stats(t_sac_ge, t_crs_ge),
        },
        "subgroup_and_reference_audit": subgroup_and_reference_audit,
        "ethanol_dft_opt_vs_mmff94_sp_audit": ethanol_dft_opt_audit,
        "stereo_guard_audit": stereo_guard_audit,
        "qc_level_mismatch_audit": qc_mismatch_summary,
        "binary_solutes": binary_rows,
        "ternary_cocktails": ternary_rows,
        "sigma_profiles_featured": sigma_curves,
    }

    write_json(RESULTS_DIR / "exp2_stage2_solvation.json", payload)
    write_csv(RESULTS_DIR / "exp2_nist_parity.csv", list(parity_rows[0].keys()), parity_rows)
    write_csv(RESULTS_DIR / "exp2_binary_head_to_head.csv", list(binary_rows[0].keys()), binary_rows)
    write_csv(RESULTS_DIR / "exp2_ternary_head_to_head.csv", list(ternary_rows[0].keys()), ternary_rows)
    write_csv(RESULTS_DIR / "exp2_qc_mismatch_error.csv", list(qc_mismatch_rows[0].keys()), qc_mismatch_rows)
    return payload


if __name__ == "__main__":
    res = run_experiment_2()
    print(
        f"Exp 2 complete: NIST max_err={res['nist_cosmo_sac_parity']['max_abs_err_vs_nist_python']:.2e}, "
        f"binary 253K Spearman={res['binary_head_to_head_stats']['ln_gamma_253k']['spearman_rho']}, "
        f"ternary overlap={res['coverage']['ternary_both_engines_overlap']}/{res['coverage']['ternary_total_pairs']}, "
        f"QC mismatch MAE(253K)={res['qc_level_mismatch_audit']['mae_253k']}"
    )
