# Copyright 2026 Sujal Gupta
# SPDX-License-Identifier: AGPL-3.0-only

"""Automated integrity verifier for the VCW experimental benchmark suite."""

from __future__ import annotations

import ast
import csv
import json
import math
import struct
from pathlib import Path
from typing import Any

from common import EXPERIMENTS_DIR, FIGURES_DIR, RESULTS_DIR, sha256_file


def _check_finite(obj: Any, path_str: str = "") -> list[str]:
    errs: list[str] = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            errs.append(f"Non-finite float at {path_str}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            errs.extend(_check_finite(v, f"{path_str}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            errs.extend(_check_finite(v, f"{path_str}[{i}]"))
    return errs


def _png_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path} is not a valid PNG")
    w, h = struct.unpack(">II", data[16:24])
    return int(w), int(h)


def verify_all() -> dict[str, Any]:
    errors: list[str] = []

    # 1. Required JSON files, finite numeric values, and scientific pass invariants
    req_json = (
        "environment_manifest.json",
        "exp1_stage1_curation.json",
        "exp2_stage2_solvation.json",
        "exp3_stage3_rheology_md.json",
        "exp4_stage4_surrogate_biophysics.json",
        "exp5_security_determinism_audit.json",
        "exp6_experimental_ground_truth.json",
    )
    loaded: dict[str, Any] = {}
    for fn in req_json:
        p = RESULTS_DIR / fn
        if not p.is_file():
            errors.append(f"Missing required JSON: {p}")
            continue
        parsed = json.loads(p.read_text(encoding="utf-8"))
        loaded[fn] = parsed
        errors.extend(_check_finite(parsed, fn))

    # 1b. Enforce scientific pass invariants across all 5 experiments
    e1 = loaded.get("exp1_stage1_curation.json")
    if e1:
        if not all(r.get("deterministic_exact") for r in e1.get("determinism", [])):
            errors.append("Exp 1 determinism invariant failed")
        ab_full = next((r for r in e1.get("hazard_panel_ablation", []) if r.get("pipeline_key") == "vcw_full"), None)
        if not ab_full or ab_full.get("hazard_block_rate") != 1.0 or ab_full.get("benign_retention_rate") != 1.0 or not ab_full.get("dipolar_dmso_dedup_matched"):
            errors.append("Exp 1 full Stage 1 safety ablation failed")
        if e1.get("hazard_panel_total_entries") != 29:
            errors.append(f"Exp 1 hazard panel count mismatch: {e1.get('hazard_panel_total_entries')}")

    e2 = loaded.get("exp2_stage2_solvation.json")
    if e2:
        np_d = e2.get("nist_cosmo_sac_parity", {})
        if not (np_d.get("all_within_nist_python_tol") and np_d.get("all_within_nist_fortran_tol")):
            errors.append("Exp 2 NIST COSMO-SAC parity tolerance failed")
        if not e2.get("stereo_guard_audit", {}).get("all_stereo_invariants_passed"):
            errors.append("Exp 2 stereochemical guard invariant failed")
        if not e2.get("stereo_guard_audit", {}).get("e2e_chiral_2R3R_2S3S_blocked_in_both_engines"):
            errors.append("Exp 2 end-to-end diastereomer blocking failed")
        if not e2.get("qc_level_mismatch_audit", {}).get("vcw_strict_guard_blocked_mismatch"):
            errors.append("Exp 2 CPCM vs COSMO QC-level guard failed")
        if not e2.get("ethanol_dft_opt_vs_mmff94_sp_audit", {}).get("available"):
            errors.append("Exp 2 missing persisted ethanol DFT-opt vs MMFF94 SP CPCM audit")

    e3 = loaded.get("exp3_stage3_rheology_md.json")
    if e3:
        if not all(r.get("gmx_em_converged") for r in e3.get("single_solute_gromacs_em", [])):
            errors.append("Exp 3 single-solute GROMACS EM convergence failed")
        if not all(r.get("em_converged") for r in e3.get("cocktail_gromacs_253k", [])):
            errors.append("Exp 3 cocktail GROMACS EM convergence failed")
        if not e3.get("cocktail_reproducibility", {}).get("all_em_converged"):
            errors.append("Exp 3 cocktail reproducibility EM convergence failed")
        if len(e3.get("cocktail_density_trajectory", [])) < 4:
            errors.append("Exp 3 missing multi-duration cocktail density trajectory")

    e4 = loaded.get("exp4_stage4_surrogate_biophysics.json")
    if e4:
        al = e4.get("active_learning_simulation", {})
        if not al.get("cwr_prior_disabled_to_prevent_hopkins_leakage"):
            errors.append("Exp 4 active learning must disable Hopkins CWR prior to prevent target leakage")
        if al.get("group_disjoint_round0_leaks", 1) != 0:
            errors.append(f"Exp 4 Round 0 group leakage detected: {al.get('group_disjoint_round0_leaks')}")
        cwr = e4.get("hopkins_cwr_audit", {})
        if cwr.get("out_of_range_gating_passed") != cwr.get("out_of_range_gating_total"):
            errors.append("Exp 4 Hopkins CWR out-of-range gating failed")
        if float(cwr.get("overall_r2_log10", 0.0)) < 0.95:
            errors.append(f"Exp 4 Hopkins CWR in-sample R^2 unexpectedly low: {cwr.get('overall_r2_log10')}")
        if float(cwr.get("loo_cv_r2_log10", 0.0)) < 0.85:
            errors.append(f"Exp 4 Hopkins CWR LOO-CV R^2 unexpectedly low: {cwr.get('loo_cv_r2_log10')}")
        ode = e4.get("kleinhans_2p_ode_audit", {})
        if not (0.85 <= float(ode.get("asymptotic_order_vmin_dmso", 0.0)) <= 1.15):
            errors.append(f"Exp 4 DMSO asymptotic ODE order out of first-order bounds: {ode.get('asymptotic_order_vmin_dmso')}")

    e5 = loaded.get("exp5_security_determinism_audit.json")
    if e5:
        if e5.get("failed_probes", 1) != 0 or e5.get("pass_rate", 0.0) != 1.0:
            errors.append(f"Exp 5 security/determinism audit had failures: {e5.get('failed_probes')}")
        if not all(d.get("deterministic") for d in e5.get("stage_determinism", [])):
            errors.append("Exp 5 4-stage determinism failed")

    e6 = loaded.get("exp6_experimental_ground_truth.json")
    if e6:
        s6a = e6.get("exp6a_stage2_thermodynamics", {})
        if int(s6a.get("n_aw_rows", 0)) < 120 or int(s6a.get("n_tm_rows", 0)) < 80:
            errors.append(f"Exp 6A insufficient a_w/T_m coverage: {s6a.get('n_aw_rows')}/{s6a.get('n_tm_rows')}")
        s6b = e6.get("exp6b_stage3_viscometry_and_md", {})
        md_boxes = s6b.get("gromacs_100ps_npt_boxes", [])
        if len(md_boxes) < 4 or not all(float(b.get("npt_duration_ps", 0)) >= 99.9 for b in md_boxes):
            errors.append("Exp 6B missing live 100 ps GROMACS NPT trajectories")
        ck4_b = next((b for b in md_boxes if b.get("box_id") == "CK4_GLY40"), None)
        if ck4_b is not None and ck4_b.get("ref_density_253k_kg_m3") is not None:
            errors.append("Exp 6B CK4_GLY40 must not store an extrapolated non-verbatim -20 C Melinder reference density")
        s6c = e6.get("exp6c_stage4_expanded_real_benchmarks", {})
        ds_sum = s6c.get("expanded_vitrification_dataset_summary", {})
        if ds_sum.get("synthetic_mock_rows_included", 1) != 0:
            errors.append("Exp 6C expanded real dataset must contain 0 synthetic mock rows")
        if float(ds_sum.get("featurizer_parity_max_abs_diff_vs_vcw", 1.0)) > 1e-10:
            errors.append("Exp 6C generalized featurizer parity check failed")
        if s6c.get("expanded_active_learning", {}).get("group_disjoint_round0_leaks", 1) != 0:
            errors.append("Exp 6C Round 0 composition-group leakage detected")
        cwr_aud = s6c.get("multisolute_and_peg200_cwr_gating_audit", {})
        if not cwr_aud.get("all_unfitted_properly_gated_to_none"):
            errors.append("Exp 6C unfitted CWR gating invariant failed")
        if int(cwr_aud.get("n_calibrated_predicted", 0)) != int(cwr_aud.get("n_calibrated_probed", -1)):
            errors.append("Exp 6C calibrated PEG 200 / clinical multi-solute CWR coverage incomplete")
        if float(cwr_aud.get("calibrated_max_fold_err", 99.0)) > 2.5:
            errors.append(f"Exp 6C calibrated CWR max fold error exceeded 2.5x: {cwr_aud.get('calibrated_max_fold_err')}")

    # 2. Verify CSV files parse cleanly and contain rows
    csv_files = sorted(RESULTS_DIR.glob("*.csv"))
    if len(csv_files) < 12:
        errors.append(f"Expected >= 12 CSV tables in results/, found {len(csv_files)}")
    for cp in csv_files:
        with cp.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
            if not rows:
                errors.append(f"Empty CSV table: {cp.name}")

    # 3. Verify all 7 figure stems + TOC when figures/ has been rendered locally
    req_figs = (
        "Figure_1_Stage1_Curation_Safety_Throughput",
        "Figure_2_Stage2_Continuum_Solvation",
        "Figure_3_Stage3_Rheology_Tg_GROMACS",
        "Figure_4_Stage4_Surrogates_ActiveLearning",
        "Figure_5_Biophysics_CWR_Kleinhans2P",
        "Figure_6_Security_Determinism_Guardrails",
        "Figure_7_Experimental_Physical_Validation",
        "TOC_Graphic",
    )
    figures_present = FIGURES_DIR.is_dir() and (
        any(FIGURES_DIR.glob("*.png")) or any(FIGURES_DIR.glob("*.pdf"))
    )
    fig_dims: dict[str, tuple[int, int]] = {}
    if figures_present:
        for stem in req_figs:
            png_p = FIGURES_DIR / f"{stem}.png"
            pdf_p = FIGURES_DIR / f"{stem}.pdf"
            if not png_p.is_file() or png_p.stat().st_size < 10_000:
                errors.append(f"Missing or undersized PNG: {png_p.name}")
            else:
                w, h = _png_size(png_p)
                fig_dims[stem] = (w, h)
                if stem == "TOC_Graphic":
                    # 8.25 cm x 4.45 cm at 600 DPI -> ~1949 x 1051 px
                    if not (1900 <= w <= 2000 and 1000 <= h <= 1100):
                        errors.append(f"TOC_Graphic PNG size {w}x{h} outside expected 600 DPI ACS JCIM dimensions")
                elif w < 1800 or h < 900:
                    errors.append(f"Figure {stem}.png resolution {w}x{h} is below 300 DPI two-column target")
            if not pdf_p.is_file() or pdf_p.stat().st_size < 5_000:
                errors.append(f"Missing or undersized PDF: {pdf_p.name}")

    # 4. Verify SHA256SUMS.txt matches every file byte-for-byte
    sums_path = RESULTS_DIR / "SHA256SUMS.txt"
    checked_hashes = 0
    if not sums_path.is_file():
        errors.append("Missing SHA256SUMS.txt")
    else:
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split("  ", 1)
            if len(parts) != 2:
                errors.append(f"Malformed SHA256SUMS line: {line!r}")
                continue
            expected_h, rel = parts
            target = EXPERIMENTS_DIR / rel
            if not target.is_file():
                errors.append(f"SHA256SUMS target missing: {rel}")
                continue
            actual_h = sha256_file(target)
            if actual_h != expected_h:
                errors.append(f"SHA-256 mismatch for {rel}: expected {expected_h}, got {actual_h}")
            checked_hashes += 1

    # 5. Verify Python AST validity and zero em/en dashes across all authored scripts and docs
    for src in sorted(EXPERIMENTS_DIR.glob("*.py")) + sorted(EXPERIMENTS_DIR.glob("*.md")):
        txt = src.read_text(encoding="utf-8")
        if "\u2014" in txt or "\u2013" in txt:
            errors.append(f"Forbidden em/en dash found in {src.name}")
        if src.suffix == ".py":
            try:
                ast.parse(txt, filename=str(src))
            except SyntaxError as exc:
                errors.append(f"SyntaxError in {src.name}: {exc}")

    return {
        "passed": len(errors) == 0,
        "error_count": len(errors),
        "errors": errors,
        "csv_count": len(csv_files),
        "figures_present": figures_present,
        "figure_dimensions_px": fig_dims,
        "verified_sha256_entries": checked_hashes,
    }


if __name__ == "__main__":
    report = verify_all()
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)
