# Copyright 2026 Sujal Gupta
# SPDX-License-Identifier: AGPL-3.0-only (see LICENSE)

"""Scientific honesty tests across Stages 1-3, COSMO-SAC VT-2005, openCOSMO-RS ORCA, and GROMACS."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import (
    FAKE_ORCA_ENERGY_HEADER_HEX,
    ORCA_TEST_PROFILES_DIR,
    REPO_ROOT,
    VT2005_SIBLING_DIR,
    decode_hex_str,
)
from vcw import cosmo_sac
from vcw.pipeline_al import load_demo_vendor_catalog_csv
from vcw.pipeline_chem import (
    build_orca_command,
    curate_catalog_csv,
    evaluate_solvation_stage,
    prepare_3d_solvation_stage,
    probe_orcacosmo_status,
    resolve_orcacosmo_dir,
)
from vcw.schemas import DataOrigin, validate_mass_balance_wt_pct


def test_no_orcacosmo_no_fake_orca_headers_and_no_vt2005_profiles_in_repo() -> None:
    forbidden_header = decode_hex_str(FAKE_ORCA_ENERGY_HEADER_HEX)
    skip_dirs = {".venv", ".vcw_runtime", "__pycache__", ".pytest_cache", ".ruff_cache", ".git"}

    orcacosmo_files: list[str] = []
    vt2005_files: list[str] = []
    header_hits: list[str] = []

    for path in sorted(REPO_ROOT.rglob("*")):
        if path.is_dir() or any(part in skip_dirs for part in path.parts) or path.name == ".DS_Store":
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        low_name = path.name.lower()
        if low_name.endswith(".orcacosmo"):
            orcacosmo_files.append(rel)
        if (
            "vt2005_profiles" in path.parts
            or (low_name.startswith("vt2005-") and low_name.endswith("-prof.txt"))
            or low_name.startswith("sigma_profile_database_index")
        ):
            vt2005_files.append(rel)
        if path.name != "uv.lock":
            text = path.read_text(encoding="utf-8", errors="replace")
            if forbidden_header in text:
                header_hits.append(rel)

    assert not orcacosmo_files, f"Found bundled .orcacosmo files in repo: {orcacosmo_files}"
    assert not vt2005_files, f"Found bundled VT-2005 profile files in repo: {vt2005_files}"
    assert not header_hits, f"Found synthetic ORCA header string in repo: {header_hits}"


def test_mass_balance_and_stage1_curation_invariants() -> None:
    assert math.isclose(validate_mass_balance_wt_pct([25.0, 15.0, 6.0, 54.0]), 100.0, abs_tol=1e-6)
    with pytest.raises(ValueError, match="Mass balance violation"):
        validate_mass_balance_wt_pct({"cpa": 30.0, "water": 69.5})

    trehalose_smi = "OC[C@H]1O[C@H](O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O"
    synthetic_catalog = "\n".join(
        [
            "catalog_id,chemical_name,smiles,price_usd_per_100g",
            "T_01,Ethylene glycol primary,OCCO,9.50",
            "T_02,Ethylene glycol alias,C(CO)O,10.00",
            "T_03,Formamide,NC=O,16.20",
            f"T_04,Trehalose,{trehalose_smi},42.00",
            "T_05,Broken valence SMILES,OCC(O)(CO)(O)C((,12.00",
            "T_06,Methyl hydroperoxide,COO,55.00",
            "T_07,Ethylene oxide,C1CO1,38.00",
            "T_08,Acetyl chloride,CC(=O)Cl,19.80",
        ]
    )

    out = curate_catalog_csv(synthetic_catalog)
    assert out["input_sha256"] == hashlib.sha256(synthetic_catalog.encode("utf-8")).hexdigest()
    retained_by_id = {c["catalog_id"]: c for c in out["candidates"]}
    quarantined_by_id = {q["catalog_id"]: q for q in out["quarantined"]}

    assert retained_by_id["T_01"]["canonical_smiles"] == "OCCO"
    assert quarantined_by_id["T_02"]["reason_code"] == "DUPLICATE_STRUCTURE"
    assert retained_by_id["T_03"]["cryo_role"] == "penetrating_solute"
    assert retained_by_id["T_04"]["cryo_role"] == "extracellular_protectant"
    assert 342.0 <= retained_by_id["T_04"]["mw"] <= 342.6
    assert quarantined_by_id["T_05"]["reason_code"] == "INVALID_SMILES"
    assert quarantined_by_id["T_06"]["reason_code"] == "REACTIVE_PEROXIDE"
    assert quarantined_by_id["T_07"]["reason_code"] == "REACTIVE_EPOXIDE"
    assert quarantined_by_id["T_08"]["reason_code"] == "REACTIVE_ACYL_HALIDE"

    demo_out = curate_catalog_csv(load_demo_vendor_catalog_csv())
    assert demo_out["total_rows"] == 22
    assert len(demo_out["candidates"]) + len(demo_out["quarantined"]) == 22


def test_cosmo_sac_nist_reference_agreement_within_1e6(monkeypatch: pytest.MonkeyPatch) -> None:
    env_vt = os.environ.get("VCW_VT2005_DIR")
    vt_dir = Path(env_vt) if env_vt is not None else VT2005_SIBLING_DIR
    if not vt_dir.is_dir():
        pytest.skip(f"External NIST VT-2005 profile folder not present at {vt_dir}")

    monkeypatch.setenv("VCW_VT2005_DIR", str(vt_dir))
    monkeypatch.setenv("VCW_ORCACOSMO_DIR", "")

    ref_path = REPO_ROOT / "data" / "cosmo_sac_reference_lngamma.json"
    assert ref_path.is_file(), "Expected NIST reference ln(gamma) fixture at data/cosmo_sac_reference_lngamma.json"
    ref_doc = json.loads(ref_path.read_text(encoding="utf-8"))
    tol = float(ref_doc.get("tolerance_vs_notebook", 1e-6))
    assert tol <= 1e-6

    # Ensure reference fixture stores only computed scalar outputs, never raw profile arrays
    assert "area_a2" not in ref_path.read_text(encoding="utf-8")

    # Check direct cosmo_sac.ln_gamma_parts against every NIST reference case within 1e-6
    for case in ref_doc["cases"]:
        smi = case["canonical_smiles"]
        temp_k = float(case["temperature_k"])
        x_sol = float(case["x_solute"])

        res = evaluate_solvation_stage(
            [{"catalog_id": "REF", "chemical_name": smi, "canonical_smiles": smi}],
            temps_k=[temp_k],
            solute_mole_fraction=x_sol,
        )
        rec = res["records"][0]
        assert rec["status"] == "cosmo_sac_vt2005"
        assert rec["data_origin"] == DataOrigin.cosmo_sac_vt2005.value
        assert rec["profile_source"]
        license_note = rec.get("license_note") or rec.get("cosmo_sac", {}).get("license_note") or ""
        assert "academic non-commercial" in license_note.lower()

        computed_lng = rec["ln_gamma_by_temp_k"][f"{temp_k:.2f}"]
        assert computed_lng is not None
        assert abs(float(computed_lng) - float(case["ln_gamma_solute"])) <= 1e-6, (
            f"COSMO-SAC mismatch for {smi} at {temp_k} K: got {computed_lng}, expected {case['ln_gamma_solute']}"
        )


def test_stage2_skips_or_falls_back_cleanly_when_vt2005_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_vt_dir = tmp_path / "no_vt2005_here"
    monkeypatch.setenv("VCW_VT2005_DIR", str(empty_vt_dir))
    monkeypatch.setenv("VCW_DISABLE_VT2005_AUTODETECT", "1")
    monkeypatch.setenv("VCW_ORCACOSMO_DIR", "")
    monkeypatch.setenv("VCW_DISABLE_ORCA_AUTODETECT", "1")

    # Also patch any module-level fallback constant if present so sandbox ../COSMOSAC is hidden
    for attr_name in ("DEFAULT_SANDBOX_VT2005_DIR", "SANDBOX_VT2005_DIR", "VT2005_DIR"):
        if hasattr(cosmo_sac, attr_name):
            monkeypatch.setattr(cosmo_sac, attr_name, empty_vt_dir)

    res = evaluate_solvation_stage(
        [
            {"catalog_id": "NO_PROF_1", "chemical_name": "DMSO", "canonical_smiles": "CS(C)=O"},
            {"catalog_id": "NO_PROF_2", "chemical_name": "Trehalose", "canonical_smiles": "OCC(O)CO"},
        ]
    )
    allowed_provenance = {"cosmo_sac_vt2005", "cosmo_sac_ud2017", "opencosmors_orca", "pending_external_qc"}
    for rec in res["records"]:
        assert rec["status"] in allowed_provenance
        assert rec["status"] == "pending_external_qc"
        assert rec["ln_gamma_298k"] is None
        assert rec["ln_gamma_253k"] is None
        assert rec["sigma_profile"] is None
        assert all(v is None for v in rec["ln_gamma_by_temp_k"].values())
        assert "! DFT BP86 def2-TZVPD CPCM" in rec["orca_inp_content"]


def test_opencosmors_real_orca_regression_and_uploaded_profiles(monkeypatch: pytest.MonkeyPatch) -> None:
    # Verify zero top-level static LGPL imports in vcw/*.py
    for py_path in sorted((REPO_ROOT / "vcw").glob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("opencosmorspy")
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("opencosmorspy")

    # Unit-test ORCA command construction (shell=False list argv)
    assert build_orca_command("/usr/local/bin/orca", "c1_orca6_cpcm.inp") == [
        "/usr/local/bin/orca",
        "c1_orca6_cpcm.inp",
    ]

    env_orca = os.environ.get("VCW_ORCACOSMO_DIR")
    orca_dir = Path(env_orca) if env_orca is not None else ORCA_TEST_PROFILES_DIR
    if not orca_dir.is_dir():
        pytest.skip(f"External ORCA test directory not present at {orca_dir}")
    if importlib.util.find_spec("opencosmorspy") is None:
        pytest.skip("opencosmorspy not installed in environment")

    monkeypatch.setenv("VCW_ORCACOSMO_DIR", str(orca_dir))

    candidates = [
        {"catalog_id": "ORCA_ACET", "chemical_name": "Acetamide", "canonical_smiles": "CC(N)=O"},
        {"catalog_id": "ORCA_MEOH", "chemical_name": "Methanol", "canonical_smiles": "CO"},
        {"catalog_id": "ORCA_ETOH", "chemical_name": "Ethanol", "canonical_smiles": "CCO"},
        {"catalog_id": "ORCA_BENZ", "chemical_name": "Benzene", "canonical_smiles": "c1ccccc1"},
        {"catalog_id": "ORCA_NONE", "chemical_name": "Sucrose", "canonical_smiles": "OC[C@H]1O[C@H](O[C@]2(CO)O[C@H](CO)[C@@H](O)[C@@H]2O)[C@H](O)[C@@H](O)[C@@H]1O"},
    ]
    res = evaluate_solvation_stage(candidates, temps_k=[298.15, 253.15], solute_mole_fraction=0.20)
    by_id = {r["catalog_id"]: r for r in res["records"]}

    assert by_id["ORCA_ACET"]["opencosmors"]["available"] is True
    assert by_id["ORCA_MEOH"]["opencosmors"]["available"] is True
    assert by_id["ORCA_ETOH"]["opencosmors"]["available"] is True
    assert by_id["ORCA_BENZ"]["opencosmors"]["available"] is True
    assert by_id["ORCA_NONE"]["status"] == "pending_external_qc"
    assert by_id["ORCA_NONE"]["ln_gamma_298k"] is None

    # QC-consistent regression values on TU Hamburg ORCA fixtures (openCOSMORS24a, x=0.2 in water, 298.15 K):
    # Acetamide (COSMO+COSMO) = -0.549, Methanol (CPCM+CPCM) = 0.479, Ethanol (CPCM+CPCM) = 0.809, Benzene (CPCM+CPCM) = 3.145
    assert abs(float(by_id["ORCA_ACET"]["opencosmors_ln_gamma_298k"]) - (-0.549)) < 0.01
    assert abs(float(by_id["ORCA_MEOH"]["opencosmors_ln_gamma_298k"]) - 0.479) < 0.01
    assert abs(float(by_id["ORCA_ETOH"]["opencosmors_ln_gamma_298k"]) - 0.809) < 0.01
    assert abs(float(by_id["ORCA_BENZ"]["opencosmors_ln_gamma_298k"]) - 3.145) < 0.01

    # Also test uploaded_orcacosmo dictionary path without VCW_ORCACOSMO_DIR (both matching and mismatched QC levels)
    monkeypatch.setenv("VCW_ORCACOSMO_DIR", "")
    water_text = (orca_dir / "water.orcacosmo").read_text(encoding="utf-8")
    etoh_text = (orca_dir / "ethanol.orcacosmo").read_text(encoding="utf-8")
    acet_cosmo_text = (
        orca_dir / "C2H5NO_002_Acetamide" / "COSMO_TZVPD" / "C2H5NO_002_Acetamide_CnfS1_c000.orcacosmo"
    ).read_text(encoding="utf-8")
    res_up = evaluate_solvation_stage(
        [{"catalog_id": "UP_ETOH", "chemical_name": "Ethanol", "canonical_smiles": "CCO"}],
        temps_k=[298.15],
        uploaded_orcacosmo={"O": water_text, "CCO": etoh_text},
    )
    rec_up = res_up["records"][0]
    assert rec_up["opencosmors"]["available"] is True
    assert abs(float(rec_up["opencosmors_ln_gamma_298k"]) - 0.809) < 0.01

    # Mismatched COSMO solute + CPCM water must return null openCOSMO-RS with explicit QC-mismatch reason
    res_mismatch = evaluate_solvation_stage(
        [{"catalog_id": "UP_ACET_MIS", "chemical_name": "Acetamide", "canonical_smiles": "CC(N)=O"}],
        temps_k=[298.15],
        uploaded_orcacosmo={"O": water_text, "CC(N)=O": acet_cosmo_text},
    )
    rec_mis = res_mismatch["records"][0]
    assert rec_mis["opencosmors"]["available"] is False
    assert "QC level mismatch" in (rec_mis["opencosmors"]["reason"] or "")

    # Without water .orcacosmo, openCOSMO-RS must report null with a clear reason
    res_no_water = evaluate_solvation_stage(
        [{"catalog_id": "UP_ETOH_NOWAT", "chemical_name": "Ethanol", "canonical_smiles": "CCO"}],
        temps_k=[298.15],
        uploaded_orcacosmo={"CCO": etoh_text},
    )
    rec_nw = res_no_water["records"][0]
    assert rec_nw["opencosmors"]["available"] is False
    assert "water" in rec_nw["opencosmors"]["reason"].lower()


def test_stage2_autodetects_sibling_orcacosmo_and_computes_dual_acetamide_lngamma(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not ORCA_TEST_PROFILES_DIR.is_dir():
        pytest.skip(f"Sibling ORCA test directory not present at {ORCA_TEST_PROFILES_DIR}")
    if importlib.util.find_spec("opencosmorspy") is None:
        pytest.skip("opencosmorspy not installed in environment")

    from vcw import stage2_solvation

    monkeypatch.delenv("VCW_ORCACOSMO_DIR", raising=False)
    monkeypatch.delenv("VCW_DISABLE_ORCA_AUTODETECT", raising=False)
    if ORCA_TEST_PROFILES_DIR.resolve() == stage2_solvation.DEFAULT_SANDBOX_ORCACOSMO_DIR.resolve():
        monkeypatch.setattr(stage2_solvation, "DEFAULT_USER_ORCACOSMO_DIR", tmp_path / "isolated_user_orca")
    else:
        monkeypatch.setattr(stage2_solvation, "DEFAULT_SANDBOX_ORCACOSMO_DIR", tmp_path / "isolated_sandbox_orca")
    if VT2005_SIBLING_DIR.is_dir():
        monkeypatch.delenv("VCW_VT2005_DIR", raising=False)

    status = probe_orcacosmo_status()
    assert status["orcacosmo_available"] is True
    assert status["water_orcacosmo_available"] is True
    assert resolve_orcacosmo_dir() == ORCA_TEST_PROFILES_DIR.resolve()

    demo = curate_catalog_csv(load_demo_vendor_catalog_csv())
    res = evaluate_solvation_stage(demo["candidates"], temps_k=[298.15, 253.15])
    by_id = {r["catalog_id"]: r for r in res["records"]}
    acet = by_id["VCW_008"]

    assert acet["chemical_name"] == "Acetamide"
    assert acet["opencosmors_ln_gamma_298k"] is not None
    assert acet["opencosmors_ln_gamma_253k"] is not None
    assert abs(float(acet["opencosmors_ln_gamma_298k"]) - (-0.549)) < 0.01

    if VT2005_SIBLING_DIR.is_dir():
        assert acet["cosmo_sac_ln_gamma_298k"] is not None
        assert acet["headline_engine"] == "cosmo_sac_vt2005"
    else:
        assert acet["status"] == "opencosmors_orca"
        assert acet["headline_engine"] == "opencosmors_orca"
        assert acet["cosmo_sac_ln_gamma_253k"] is not None


def test_stage3_hydration_provenance_and_live_gromacs() -> None:
    candidates = [
        {"catalog_id": "S3_DMSO", "chemical_name": "DMSO", "canonical_smiles": "CS(C)=O"},
        {"catalog_id": "S3_FORM", "chemical_name": "Formamide", "canonical_smiles": "NC=O"},
    ]

    res_display = prepare_3d_solvation_stage(candidates, run_gmx_solvate=False)
    for rec in res_display["records"]:
        assert rec["energy_minimized"] <= rec["energy_initial"] + 1e-4
        assert rec["shell_waters_provenance"] == "display_placement_not_md"
        assert rec["gmx_solvated"] is False
        assert len(rec["viewer_3d"]["shell_waters"]) > 0

    gmx_bin = shutil.which("gmx") or ("/opt/homebrew/bin/gmx" if Path("/opt/homebrew/bin/gmx").is_file() else None)
    if gmx_bin is None:
        pytest.skip("gmx executable not installed")

    res_gmx = prepare_3d_solvation_stage([candidates[0]], run_gmx_solvate=True)
    rec_gmx = res_gmx["records"][0]
    assert rec_gmx["gmx_solvated"] is True
    assert rec_gmx["shell_waters_provenance"] == "gromacs_solvate"
    assert rec_gmx["water_molecules_in_box"] > 500
    assert "SOL" in rec_gmx["gro_content"]


def test_external_profile_regression_tests_skip_cleanly_when_dirs_absent(tmp_path: Path) -> None:
    missing_vt = tmp_path / "absent_vt2005"
    missing_orca = tmp_path / "absent_orca"
    child_env = {
        **os.environ,
        "VCW_VT2005_DIR": str(missing_vt),
        "VCW_ORCACOSMO_DIR": str(missing_orca),
    }
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            str(REPO_ROOT / "tests" / "test_science_honesty.py"),
            "-k",
            "test_cosmo_sac_nist_reference_agreement_within_1e6 or test_opencosmors_real_orca_regression_and_uploaded_profiles",
        ],
        cwd=str(REPO_ROOT),
        env=child_env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, f"Expected clean pytest skip (exit 0), got {proc.returncode}:\n{proc.stdout}\n{proc.stderr}"
    assert "2 skipped" in proc.stdout


def test_stage4_hopkins_ranges_baseline_cv_validation_and_2p_accuracy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import csv
    from fastapi.testclient import TestClient
    from tests.conftest import make_isolated_app
    from vcw.pipeline_al import (
        _HOPKINS_FIT_RANGE_WT,
        _mixture_solute_ln_gamma_253k,
        parse_formulation_csv,
        run_active_learning_plate,
        simulate_cell_osmotic_excursion,
    )

    # 1. _HOPKINS_FIT_RANGE_WT exactly matches min/max wt% in data/hopkins2012_cwr_benchmark.csv
    derived: dict[str, list[float]] = {}
    with (REPO_ROOT / "data" / "hopkins2012_cwr_benchmark.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if not row["critical_warming_rate_c_min"].strip():
                continue
            smi = (row["penetrating_cpa_smiles"] or row["extracellular_sugar_smiles"]).strip()
            pct = float(row["penetrating_cpa_pct"] or 0.0) + float(row["extracellular_sugar_pct"] or 0.0)
            derived.setdefault(smi, []).append(pct)
    derived_ranges = {k: (min(v), max(v)) for k, v in derived.items()}
    assert derived_ranges == _HOPKINS_FIT_RANGE_WT

    # 2. parse_formulation_csv rejects malformed uploads with clean ValueError (zero raw pydantic text)
    bad_csvs = [
        # pct > 0 without name column
        "well_id,penetrating_cpa_pct,water_pct,state\nA1,40,60,glass\n",
        # unknown solute name without SMILES
        "well_id,penetrating_cpa_name,penetrating_cpa_pct,water_pct,state\nA1,Unobtainium,40,60,glass\n",
        # invalid SMILES
        "well_id,penetrating_cpa_name,penetrating_cpa_smiles,penetrating_cpa_pct,water_pct,state\nA1,Custom,(((",
        "well_id,penetrating_cpa_name,penetrating_cpa_smiles,penetrating_cpa_pct,water_pct,state\nA1,Custom,(((,40,60,glass\n",
        # unknown *_wt_pct column
        "well_id,penetrating_cpa_name,penetrating_cpa_pct,foo_wt_pct,water_pct,state\nA1,DMSO,30,10,60,glass\n",
        # non-positive cooling_rate_c_min
        "well_id,penetrating_cpa_name,penetrating_cpa_pct,water_pct,state,cooling_rate_c_min\nA1,DMSO,40,60,glass,-5\n",
        # duplicate well_id
        "well_id,penetrating_cpa_name,penetrating_cpa_pct,water_pct,state\nA1,DMSO,40,60,glass\nA1,DMSO,30,70,ice\n",
    ]
    for bad in bad_csvs:
        with pytest.raises(ValueError) as exc_info:
            parse_formulation_csv(bad, origin=DataOrigin.uploaded_assay)
        msg = str(exc_info.value).lower()
        assert "pydantic" not in msg and "errors.pydantic.dev" not in msg

    too_many = "well_id,penetrating_cpa_name,penetrating_cpa_pct,water_pct,state\n" + "".join(
        f"W{i},DMSO,40,60,glass\n" for i in range(2001)
    )
    with pytest.raises(ValueError, match="2000"):
        parse_formulation_csv(too_many, origin=DataOrigin.uploaded_assay)

    # 3. Neat 100% DMSO in /api/pipeline/stage4/score-mix returns clean 422 without pydantic internals
    ctx = make_isolated_app(tmp_path, monkeypatch)
    client = TestClient(ctx.app, base_url="http://127.0.0.1:8765")
    r_neat = client.post(
        "/api/pipeline/stage4/score-mix",
        json={"penetrating_cpa_name": "Dimethyl sulfoxide", "penetrating_cpa_pct": 100.0, "water_pct": 0.0},
    )
    assert r_neat.status_code == 422
    assert "pydantic" not in r_neat.text.lower()

    # 4. Pre-lab CV includes baseline LR comparison; 40% DMSO 1-step 2P Vmin matches Radau reference (~0.4515)
    prelab = run_active_learning_plate()
    cv = prelab["cv_metrics"]
    assert cv["baseline_auc"] is not None
    assert cv["baseline_brier"] is not None
    assert cv["baseline_features"] == ["total_solute_pct", "log10_cooling_rate_c_min"]
    ex40 = simulate_cell_osmotic_excursion({"penetrating_cpa_smiles": "CS(C)=O", "penetrating_cpa_pct": 40.0, "water_pct": 60.0})
    assert abs(float(ex40["cell_vmin_1step_ratio"]) - 0.4515) <= 0.005

    # 5. Mixture ln(gamma) returns None if active solutes mix COSMO-SAC and openCOSMO-RS
    mixed_val, mixed_src = _mixture_solute_ln_gamma_253k(
        {"penetrating_cpa_smiles": "CS(C)=O", "penetrating_cpa_pct": 25.0, "amide_modulator_smiles": "NC=O", "amide_modulator_pct": 15.0},
        {"CS(C)=O": (-1.5, "cosmo_sac_vt2005"), "NC=O": (-0.4, "opencosmors_orca")},
    )
    assert mixed_val is None and mixed_src is None


def test_final_adversarial_audit_regressions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from fastapi.testclient import TestClient
    from tests.conftest import make_isolated_app
    from vcw.cosmo_sac import (
        SIGMA_GRID,
        extract_header_vcosmo_a3,
        ud_profile_for_inchikey,
    )
    from vcw.schemas import is_valid_cas_number
    from vcw.pipeline_al import (
        parse_formulation_csv,
        run_active_learning_plate,
        score_custom_formulation,
        simulate_cell_osmotic_excursion,
    )
    from vcw.stage1_curation import curate_catalog_csv
    from rdkit import Chem
    from vcw.stage2_solvation import (
        _assemble_orcacosmo_from_orca_run,
        _build_orca6_cpcm_input,
        _load_opencosmors_engine,
        _opencosmors_ln_gamma,
        _orca_geometry_matches_key,
        _parse_orcacosmo_text,
        _smiles_from_orcacosmo_atoms,
    )
    from vcw.stage3_gromacs import (
        _sanitize_gmx_log,
        _subzero_vft_viscosity,
        _unwrap_molecule_pbc_nm,
        compute_mixture_rheology_and_tg,
        simulate_cocktail_md_box,
    )

    # 1. ORCA parser rejects negative atom counts immediately without hanging, and matches DMSO + 1-center chiral geometry
    with pytest.raises(ValueError, match="XYZ_FILE"):
        _parse_orcacosmo_text("x : DFT_CPCM\n#XYZ_FILE\n-3\ncomment\n")

    for label, smi in (("DMSO", "CS(C)=O"), ("MPD", "COCC(O)CO")):
        _, deck = _build_orca6_cpcm_input(label, label, smi)
        assert "cut_area 0.035710648" in deck and "radius[1]  1.3" in deck
        atoms: list[tuple[str, float, float, float]] = []
        in_xyz = False
        for line in deck.splitlines():
            s = line.strip()
            if s.startswith("* xyz"):
                in_xyz = True
                continue
            if in_xyz:
                if s == "*":
                    break
                parts = s.split()
                atoms.append((parts[0], float(parts[1]), float(parts[2]), float(parts[3])))
        geom_smi = _smiles_from_orcacosmo_atoms(atoms)
        assert geom_smi is not None
        assert _orca_geometry_matches_key(geom_smi, Chem.MolFromSmiles(smi))

    if (ORCA_TEST_PROFILES_DIR / "ethanol.orcacosmo").is_file() and (ORCA_TEST_PROFILES_DIR / "water.orcacosmo").is_file():
        eth_raw = (ORCA_TEST_PROFILES_DIR / "ethanol.orcacosmo").read_text(encoding="utf-8")
        eth_parts = eth_raw.split("#" * 50)
        energy_sec = next(p for p in eth_parts if "#ENERGY" in p)
        dipole_sec = next(p for p in eth_parts if "#DIPOLE" in p)
        xyz_sec = next(p for p in eth_parts if "#XYZ_FILE" in p).strip().splitlines()
        cosmo_sec = next(p for p in eth_parts if p.strip().startswith("#COSMO\n")).strip().split("\n", 1)[1]
        corr_list = [p for p in eth_parts if p.strip().startswith("#COSMO_corrected") or p.strip().startswith("#CPCM_corrected")]
        energy_hdr = decode_hex_str(FAKE_ORCA_ENERGY_HEADER_HEX)
        energy_line = next(ln for ln in energy_sec.splitlines() if energy_hdr in ln)
        dip_vals = dipole_sec.strip().splitlines()[-1].strip()
        inp_deck = "! DFT BP86 def2-TZVPD CPCM TightSCF\n* xyz 0 1\n" + "\n".join(xyz_sec[3:]) + "\n*\n"
        orca_stdout = f"{energy_line}\nx,y,z [Debye]: {dip_vals}\n****ORCA TERMINATED NORMALLY****\n"
        cpcm_p = tmp_path / "eth.cpcm"
        cpcm_p.write_text(cosmo_sec + "\n", encoding="utf-8")
        corr_p = None
        if corr_list:
            corr_p = tmp_path / "eth.cpcm_corr"
            corr_p.write_text(corr_list[0].strip().split("\n", 1)[1] + "\n", encoding="utf-8")
        assembled_orca = _assemble_orcacosmo_from_orca_run("eth", inp_deck, orca_stdout, cpcm_p, corr_p)
        assert assembled_orca is not None and "#ADJACENCY_MATRIX" in assembled_orca
        rebuilt_p = tmp_path / "eth.orcacosmo"
        rebuilt_p.write_text(assembled_orca, encoding="utf-8")
        eng = _load_opencosmors_engine()
        if eng is not None:
            ref_lng = _opencosmors_ln_gamma(
                eng, ORCA_TEST_PROFILES_DIR / "ethanol.orcacosmo", ORCA_TEST_PROFILES_DIR / "water.orcacosmo", [298.15, 253.15], 0.20
            )
            reb_lng = _opencosmors_ln_gamma(
                eng, rebuilt_p, ORCA_TEST_PROFILES_DIR / "water.orcacosmo", [298.15, 253.15], 0.20
            )
            assert ref_lng == reb_lng

    # 2. UD-2017 header volume parser, CAS checksum, and protonation/diastereomer-safe InChIKey resolution
    assert is_valid_cas_number("67-68-5")
    assert not is_valid_cas_number("107-21-2")
    assert extract_header_vcosmo_a3('# meta: {"volume [A^3]": 123.45, "area [A^2]": 150.0}\n0.0 1.0\n') == pytest.approx(123.45)

    vt_dir = tmp_path / "profiles" / "VT2005"
    vt_dir.mkdir(parents=True)
    (vt_dir / "Sigma_Profile_Database_Index_v2.txt").write_text(
        "Index no.\tFormula\tCompound Name\tCAS-Number\tVcosmo, A3\n1\tH2O\tWATER\t7732-18-5\t25.7\n",
        encoding="utf-8",
    )
    ud_dir = tmp_path / "profiles" / "UD" / "sigma"
    ud_dir.mkdir(parents=True)
    grid_body = "\n".join(
        f"{s:.3f} {100.0 if abs(float(s)) < 1e-6 else 0.0:.4f}" for s in SIGMA_GRID
    )
    (vt_dir / "VT2005-0001-PROF.txt").write_text(grid_body, encoding="utf-8")
    sample_sigma = f'# meta: {{"volume [A^3]": 90.0}}\n{grid_body}\n'
    (ud_dir / "QGZKDVFQNNGYKY-UHFFFAOYSA-N.sigma").write_text(sample_sigma, encoding="utf-8")
    (ud_dir / "FBPFZTCFMRRESA-JGWLITMVSA-N.sigma").write_text(sample_sigma, encoding="utf-8")
    (ud_dir / "PUPZLCDOIYMWBV-BYPYZUCNSA-N.sigma").write_text(sample_sigma, encoding="utf-8")
    # Confirm neutral NH3 (-N) resolves, while [NH4+] (-O) is rejected
    assert ud_profile_for_inchikey("QGZKDVFQNNGYKY-UHFFFAOYSA-N", vt_dir) is not None
    assert ud_profile_for_inchikey("QGZKDVFQNNGYKY-UHFFFAOYSA-O", vt_dir) is None
    # D-Mannitol must NOT cross-match diastereomeric D-Sorbitol
    assert (
        ud_profile_for_inchikey(
            "FBPFZTCFMRRESA-KVTDHHQDSA-N",
            vt_dir,
            enantiomer_inchikey="FBPFZTCFMRRESA-NQXXGFSBSA-N",
            allow_flat_fallback=False,
        )
        is None
    )
    # Enantiomeric (S)-1,3-butanediol matches (R)-1,3-butanediol cleanly
    enan_match = ud_profile_for_inchikey(
        "PUPZLCDOIYMWBV-SCSAIBSYSA-N",
        vt_dir,
        enantiomer_inchikey="PUPZLCDOIYMWBV-BYPYZUCNSA-N",
        allow_flat_fallback=True,
    )
    assert enan_match is not None

    # 3. Stage 1 curation edge cases + bundled catalog invariants
    edge_csv = (
        "catalog_id,chemical_name,smiles,cas_number\n"
        "C1,=CMD|'/C calc'!A0,OCCO,107-21-2\n"
        "C1,Imidic formamide,OC=N,\n"
        "C2,Multi-token leak,OCCO C1OC1,\n"
        "C3,Molecular hydrogen,[H][H],\n"
        "C4,Enol glyceraldehyde,OC=C(O)CO,\n"
        "C5,DL-Glyceraldehyde,O=CC(O)CO,\n"
        "C6,Deuterated formamide,[2H]C(=O)N,\n"
    )
    s1 = curate_catalog_csv(edge_csv, min_h_bonds=0)
    retained_names = {r["chemical_name"]: r for r in s1["candidates"]}
    quarantined_by_name = {r["chemical_name"]: r for r in s1["quarantined"]}
    assert "OC=N" not in {r["canonical_smiles"] for r in s1["candidates"]}
    assert retained_names["Imidic formamide"]["canonical_smiles"] == "NC=O"
    assert retained_names["Imidic formamide"]["catalog_id"] != retained_names["=CMD|'/C calc'!A0"]["catalog_id"]
    assert retained_names["=CMD|'/C calc'!A0"]["cas_number"] is None
    assert "\nC1,'=CMD" in s1["clean_csv"] or ",'=CMD" in s1["clean_csv"]
    assert "Deuterated formamide" in retained_names
    assert quarantined_by_name["Multi-token leak"]["reason_code"] == "INVALID_SMILES"
    assert quarantined_by_name["Multi-token leak"]["matched_rule"] == "VCW:SingleTokenSmiles"
    assert quarantined_by_name["Molecular hydrogen"]["reason_code"] == "INVALID_SMILES"
    assert quarantined_by_name["Molecular hydrogen"]["matched_rule"] == "VCW:MinHeavyAtoms"
    assert quarantined_by_name["Enol glyceraldehyde"]["reason_code"] == "REACTIVE_ALDEHYDE"
    assert quarantined_by_name["DL-Glyceraldehyde"]["reason_code"] == "REACTIVE_ALDEHYDE"
    with pytest.raises(ValueError, match="max_penetrating_mw"):
        curate_catalog_csv("chemical_name,smiles\nEG,OCCO\n", max_penetrating_mw=300.0, max_extracellular_mw=200.0)

    s1_demo = curate_catalog_csv((REPO_ROOT / "data" / "demo_vendor_catalog.csv").read_text(encoding="utf-8"))
    assert len(s1_demo["candidates"]) == 11 and len(s1_demo["quarantined"]) == 11
    s1_pub = curate_catalog_csv((REPO_ROOT / "data" / "pubchem_cryo_benchmark.csv").read_text(encoding="utf-8"))
    assert len(s1_pub["candidates"]) == 25 and len(s1_pub["quarantined"]) == 7

    # 4. Stage 2 API rejects salts/ions and ternary mass > 95% with clean 422
    ctx = make_isolated_app(tmp_path, monkeypatch)
    client = TestClient(ctx.app, base_url="http://127.0.0.1:8765")
    for bad_smi in ["[Na+].[Cl-]", "[NH4+]", "OCCO C1OC1"]:
        res_bad = client.post(
            "/api/pipeline/stage2",
            json={"candidates": [{"catalog_id": "X1", "chemical_name": "Bad", "canonical_smiles": bad_smi}]},
        )
        assert res_bad.status_code == 422
    res_tern = client.post(
        "/api/pipeline/stage2",
        json={
            "candidates": [{"catalog_id": "C1", "chemical_name": "DMSO", "canonical_smiles": "CS(C)=O"}],
            "ternary_cpa_wt_pct": 60.0,
            "ternary_amide_wt_pct": 50.0,
        },
    )
    assert res_tern.status_code == 422

    # 5. Stage 3 VFT sub-zero monotonicity & pole guard, dilute water cap, PBC bond unwrap, and log scrubbing
    assert _subzero_vft_viscosity(100.0, 298.15 / 0.77, 253.15) >= 100.0
    prev_eta253 = 0.0
    for wt in (40.0, 60.0, 75.0, 85.0, 92.0, 95.0):
        rheo = compute_mixture_rheology_and_tg(
            [("OCC1OC(OC2C(O)C(O)C(O)OC2CO)C(O)C(O)C1O", wt)],
            round(100.0 - wt, 2),
        )
        eta25 = float(rheo["est_viscosity_298k_mpas"])
        eta_m20 = float(rheo["est_viscosity_253k_mpas"])
        assert eta_m20 >= eta25
        assert eta_m20 >= prev_eta253
        prev_eta253 = eta_m20

    dilute_box = simulate_cocktail_md_box(
        penetrating_cpa_name="None",
        penetrating_cpa_pct=0.0,
        extracellular_sugar_name="D-Raffinose",
        extracellular_sugar_smiles="OCC1OC(OCC2OC(OC3(CO)OC(CO)C(O)C3O)C(O)C(O)C2O)C(O)C(O)C1O",
        extracellular_sugar_pct=0.1,
        run_gmx_md=False,
    )
    assert dilute_box["box_nm"] <= 4.5
    assert dilute_box["target_molecule_counts"]["TIP4P/Ice H2O"] <= 4000

    wrapped_coords = np.array([[0.05, 1.0, 1.0], [2.93, 1.0, 1.0]], dtype=float)
    unwrapped = _unwrap_molecule_pbc_nm(wrapped_coords, [(0, 1)], 3.0)
    assert float(np.linalg.norm(unwrapped[1] - unwrapped[0])) == pytest.approx(0.12, abs=1e-6)

    scrubbed = _sanitize_gmx_log("Error in /private/tmp/gmx_xyz/topol.top\nHardware detected on host SecretMac.local:\n")
    assert "/private/tmp" not in scrubbed and "SecretMac" not in scrubbed

    # 6. Stage 4 high-wt% washout schema, pre-round mass balance, structure-based 2P Ps, and grouped CV anti-leakage
    high_gly = score_custom_formulation(
        penetrating_cpa_name="Glycerol",
        penetrating_cpa_smiles="OCC(O)CO",
        penetrating_cpa_pct=80.0,
        water_pct=20.0,
    )
    assert high_gly["well"]["cell_vmax_washout_ratio"] > 3.5

    quarter_pct = score_custom_formulation(
        penetrating_cpa_name="Dimethyl sulfoxide",
        penetrating_cpa_smiles="CS(C)=O",
        penetrating_cpa_pct=20.25,
        amide_modulator_name="Formamide",
        amide_modulator_smiles="NC=O",
        amide_modulator_pct=15.25,
        extracellular_sugar_name="D-(+)-Trehalose",
        extracellular_sugar_smiles="OCC1OC(OC2C(O)C(O)C(O)OC2CO)C(O)C(O)C1O",
        extracellular_sugar_pct=10.25,
        water_pct=54.25,
    )
    qw = quarter_pct["well"]
    assert (
        qw["penetrating_cpa_pct"] + qw["amide_modulator_pct"] + qw["extracellular_sugar_pct"] + qw["water_pct"]
    ) == pytest.approx(100.0, abs=0.05)

    ex_pen_slot = simulate_cell_osmotic_excursion({"penetrating_cpa_smiles": "CS(C)=O", "penetrating_cpa_pct": 40.0, "water_pct": 60.0})
    ex_sug_slot = simulate_cell_osmotic_excursion({"extracellular_sugar_smiles": "CS(C)=O", "extracellular_sugar_pct": 40.0, "water_pct": 60.0})
    assert ex_pen_slot["cell_vmin_1step_ratio"] == pytest.approx(ex_sug_slot["cell_vmin_1step_ratio"], abs=1e-6)
    assert ex_pen_slot["penetrating_molality_mol_kg"] == pytest.approx(ex_sug_slot["penetrating_molality_mol_kg"], abs=1e-6)

    tre_in_pen = simulate_cell_osmotic_excursion(
        {
            "penetrating_cpa_smiles": "OCC1OC(OC2C(O)C(O)C(O)OC2CO)C(O)C(O)C1O",
            "penetrating_cpa_pct": 40.0,
            "water_pct": 60.0,
        }
    )
    assert tre_in_pen["penetrating_molality_mol_kg"] == 0.0

    # Replicate-well pure-noise compositions must be grouped together in CV so out-of-fold AUC cannot leak to ~0.99
    rep_lines = ["well_id,penetrating_cpa_name,penetrating_cpa_smiles,penetrating_cpa_pct,water_pct,state"]
    w_idx = 1
    for c_idx in range(12):
        pct = 15.0 + 3.0 * c_idx
        state = "glass" if (c_idx % 2 == 0) else "ice"
        for _ in range(4):
            rep_lines.append(f"W{w_idx},Dimethyl sulfoxide,CS(C)=O,{pct:.1f},{100.0 - pct:.1f},{state}")
            w_idx += 1
    rep_res = run_active_learning_plate(
        uploaded_plate_csv="\n".join(rep_lines) + "\n",
    )
    assert rep_res["cv_metrics"]["n_unique_compositions"] == 12
    assert float(rep_res["cv_metrics"]["oof_roc_auc"]) < 0.85


def test_stage4_orca_mixture_fallback_ud2017_stereo_cwr_sucrose_and_metadata_audit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import csv
    import io
    from rdkit import Chem
    from vcw.cosmo_sac import SIGMA_GRID
    from vcw.pipeline_al import (
        KNOWN_SOLUTE_SMILES,
        _build_solute_lngamma_map,
        _mixture_excess_gibbs_253k,
        _mixture_solute_ln_gamma_253k,
        _verified_vt_profile,
        estimate_critical_warming_rate,
        run_active_learning_plate,
        score_custom_formulation,
    )
    from vcw.stage1_curation import curate_catalog_csv
    from vcw.stage2_solvation import (
        DEFAULT_USER_ORCA_GENERATED_CACHE_DIR,
        _load_opencosmors_engine,
        _scan_orcacosmo_dir_entries,
        evaluate_solvation_stage,
    )

    # 1. Mixed COSMO-SAC + ORCA-only solute (e.g. DMSO + Formamide + Trehalose) uses homogeneous openCOSMO-RS
    #    instead of dropping solute_ln_gamma_253k to None, while inconsistent QC levels (CPCM vs COSMO) still return None.
    tre_smi = KNOWN_SOLUTE_SMILES["trehalose"]
    dual_records = [
        {
            "canonical_smiles": "CS(C)=O",
            "cosmo_sac_ln_gamma_253k": -1.42,
            "opencosmors_ln_gamma_253k": -1.18,
            "provenance": "cosmo_sac_vt2005",
            "opencosmors": {"available": True, "qc_level": "CPCM"},
        },
        {
            "canonical_smiles": "NC=O",
            "cosmo_sac_ln_gamma_253k": -0.58,
            "opencosmors_ln_gamma_253k": -0.44,
            "provenance": "cosmo_sac_vt2005",
            "opencosmors": {"available": True, "qc_level": "CPCM"},
        },
        {
            "canonical_smiles": tre_smi,
            "cosmo_sac_ln_gamma_253k": None,
            "opencosmors_ln_gamma_253k": -2.35,
            "provenance": "opencosmors_orca",
            "opencosmors": {"available": True, "qc_level": "CPCM"},
        },
        {
            "canonical_smiles": "CC(N)=O",
            "cosmo_sac_ln_gamma_253k": None,
            "opencosmors_ln_gamma_253k": -0.62,
            "provenance": "opencosmors_orca",
            "opencosmors": {"available": True, "qc_level": "COSMO"},
        },
    ]
    lng_map = _build_solute_lngamma_map({"CS(C)=O", "NC=O", tre_smi, "CC(N)=O"}, dual_records)

    # Pure COSMO-SAC mixture prefers COSMO-SAC
    sac_val, sac_src = _mixture_solute_ln_gamma_253k(
        {"penetrating_cpa_smiles": "CS(C)=O", "penetrating_cpa_pct": 30.0, "amide_modulator_smiles": "NC=O", "amide_modulator_pct": 15.0},
        lng_map,
    )
    assert sac_val is not None and sac_src == "cosmo_sac_vt2005"

    # Mixed VT-2005 + ORCA-only Trehalose falls back cleanly to homogeneous CPCM openCOSMO-RS
    orca_val, orca_src = _mixture_solute_ln_gamma_253k(
        {
            "penetrating_cpa_smiles": "CS(C)=O",
            "penetrating_cpa_pct": 24.0,
            "amide_modulator_smiles": "NC=O",
            "amide_modulator_pct": 14.0,
            "extracellular_sugar_smiles": tre_smi,
            "extracellular_sugar_pct": 6.0,
        },
        lng_map,
    )
    assert orca_val is not None and orca_src == "opencosmors_orca"
    assert -1.5 < orca_val < -0.4

    # Mismatched QC levels (CPCM DMSO + COSMO Acetamide) MUST return (None, None)
    mis_val, mis_src = _mixture_solute_ln_gamma_253k(
        {
            "penetrating_cpa_smiles": "CS(C)=O",
            "penetrating_cpa_pct": 25.0,
            "amide_modulator_smiles": "CC(N)=O",
            "amide_modulator_pct": 15.0,
        },
        lng_map,
    )
    assert mis_val is None and mis_src is None

    # 2. UD-2017 disk-fallback provenance string ("ud_2017" -> "cosmo_sac_ud2017") and stereo-safe _verified_vt_profile
    vt_dir = tmp_path / "profiles" / "VT2005"
    vt_dir.mkdir(parents=True)
    (vt_dir / "Sigma_Profile_Database_Index_v2.txt").write_text(
        "Index No.\tChemical Formula\tCompound Name\tCAS #\tVcosmo, A3\tCOSMO Segments\n"
        "1\tH2O\tWATER\t7732-18-5\t25.7\t51\n",
        encoding="utf-8",
    )
    grid_body = "\n".join(
        f"{s:.3f} {100.0 if abs(float(s)) < 1e-6 else 0.0:.4f}" for s in SIGMA_GRID
    )
    (vt_dir / "VT2005-0001-PROF.txt").write_text(grid_body + "\n", encoding="utf-8")
    ud_dir = tmp_path / "profiles" / "UD" / "sigma"
    ud_dir.mkdir(parents=True)
    sample_sigma = f'# meta: {{"volume [A^3]": 90.0}}\n{grid_body}\n'
    (ud_dir / "XSQUKJJJFZCRTK-UHFFFAOYSA-N.sigma").write_text(sample_sigma, encoding="utf-8")
    (ud_dir / "FBPFZTCFMRRESA-JGWLITMVSA-N.sigma").write_text(sample_sigma, encoding="utf-8")
    (ud_dir / "PUPZLCDOIYMWBV-BYPYZUCNSA-N.sigma").write_text(sample_sigma, encoding="utf-8")

    monkeypatch.setenv("VCW_VT2005_DIR", str(vt_dir))
    monkeypatch.setenv("VCW_ORCACOSMO_DIR", "")
    # Urea resolved from disk UD-2017 MUST carry "cosmo_sac_ud2017" (not "cosmo_sac_vt2005")
    disk_map = _build_solute_lngamma_map({"NC(N)=O"}, solvation_records=None)
    assert "NC(N)=O" in disk_map
    assert disk_map["NC(N)=O"]["cosmo_sac"][1] == "cosmo_sac_ud2017"
    # Enantiomeric (S)-1,3-butanediol matches (R)-1,3-butanediol in UD-2017 via _verified_vt_profile
    assert _verified_vt_profile("C[C@@H](O)CCO", vt_dir) is not None
    # Diastereomeric D-Mannitol must NOT cross-match D-Sorbitol in UD-2017 via _verified_vt_profile
    assert _verified_vt_profile("OC[C@@H](O)[C@@H](O)[C@H](O)[C@H](O)CO", vt_dir) is None

    # 3. Canonical Sucrose SMILES matches Hopkins 2012 CWR fit, and all KNOWN_SOLUTE_SMILES are RDKit canonical
    for k_nm, k_smi in KNOWN_SOLUTE_SMILES.items():
        if not k_smi:
            continue
        assert Chem.MolToSmiles(Chem.MolFromSmiles(k_smi), canonical=True) == k_smi, (
            f"KNOWN_SOLUTE_SMILES[{k_nm!r}] is not canonical RDKit SMILES"
        )
    s1_pub = curate_catalog_csv((REPO_ROOT / "data" / "pubchem_cryo_benchmark.csv").read_text(encoding="utf-8"))
    suc_can = next(c["canonical_smiles"] for c in s1_pub["candidates"] if c["chemical_name"] == "Sucrose")
    cwr_suc, risk_suc, _ = estimate_critical_warming_rate(
        {"extracellular_sugar_smiles": suc_can, "extracellular_sugar_pct": 60.0, "water_pct": 40.0}
    )
    assert cwr_suc is not None and 200000.0 <= cwr_suc <= 400000.0 and risk_suc == "high"

    # 4. Stage 4 plate_csv neutralizes spreadsheet formula prefixes on chemical names while preserving negative floats
    evil_cands = [
        {"catalog_id": "E1", "chemical_name": "=CMD|'/C calc'!A0", "canonical_smiles": "CS(C)=O", "cryo_role": "penetrating_solute"},
        {"catalog_id": "E2", "chemical_name": "Formamide", "canonical_smiles": "NC=O", "cryo_role": "penetrating_solute"},
    ]
    evil_s4 = run_active_learning_plate(candidates=evil_cands)
    csv_rows = list(csv.DictReader(io.StringIO(evil_s4["plate_csv"])))
    assert any(r["penetrating_cpa_name"].startswith("'=CMD") for r in csv_rows)
    assert all(float(r["est_tg_c"]) < 0.0 for r in csv_rows)

    # 5. Live openCOSMO-RS Stage 4 G^E/RT + flat PC_004 lookup when self-owned ORCA 6 cache + opencosmorspy exist
    if (
        _load_opencosmors_engine() is not None
        and DEFAULT_USER_ORCA_GENERATED_CACHE_DIR.is_dir()
        and (DEFAULT_USER_ORCA_GENERATED_CACHE_DIR / "h2o_solvent_orca6_cpcm.orcacosmo").is_file()
        and (DEFAULT_USER_ORCA_GENERATED_CACHE_DIR / "vcw_011_orca6_cpcm.orcacosmo").is_file()
        and (DEFAULT_USER_ORCA_GENERATED_CACHE_DIR / "vcw_001_orca6_cpcm.orcacosmo").is_file()
    ):
        monkeypatch.setenv("VCW_ORCACOSMO_DIR", str(DEFAULT_USER_ORCA_GENERATED_CACHE_DIR))
        if VT2005_SIBLING_DIR.is_dir():
            monkeypatch.setenv("VCW_VT2005_DIR", str(VT2005_SIBLING_DIR))
        orca_entries = _scan_orcacosmo_dir_entries(DEFAULT_USER_ORCA_GENERATED_CACHE_DIR)
        assert "CC(O)C(C)O" in orca_entries  # Flat PC_004 2,3-Butanediol resolves without re-running ORCA
        assert "C[C@@H](O)[C@@H](C)O" not in orca_entries  # Specified diastereomer never cross-matches meso profile

        s2_pub = evaluate_solvation_stage(s1_pub["candidates"])
        assert s2_pub["summary"]["pending_external_qc_count"] == 0
        custom_tre = score_custom_formulation(
            penetrating_cpa_name="Dimethyl sulfoxide",
            penetrating_cpa_smiles="CS(C)=O",
            penetrating_cpa_pct=24.0,
            amide_modulator_name="Formamide",
            amide_modulator_smiles="NC=O",
            amide_modulator_pct=14.0,
            extracellular_sugar_name="D-(+)-Trehalose",
            extracellular_sugar_smiles=tre_smi,
            extracellular_sugar_pct=6.0,
            water_pct=56.0,
            candidates=s1_pub["candidates"],
            solvation_records=s2_pub["records"],
        )["well"]
        assert custom_tre["solute_ln_gamma_253k"] is not None
        assert custom_tre["solute_ln_gamma_source"] == "opencosmors_orca"
        assert custom_tre["ternary_ge_rt_253k"] is not None
        assert math.isfinite(float(custom_tre["ternary_ge_rt_253k"]))

        # Verify direct _mixture_excess_gibbs_253k openCOSMO-RS path agrees with score_custom_formulation
        direct_ge = _mixture_excess_gibbs_253k(
            custom_tre,
            None,
            None,
            orca_engine=_load_opencosmors_engine(),
            orca_profiles=orca_entries,
            water_orca_entries=orca_entries["O"],
            preferred_orca_qc_level="CPCM",
        )
        assert direct_ge == custom_tre["ternary_ge_rt_253k"]

        # Full 96-well plate with VT-2005 + ORCA leaves ZERO None ln(gamma) or G^E/RT across all 96 wells,
        # and every well containing an ORCA-only solute (Trehalose, Sucrose, Raffinose, or 3-Methoxy-1,2-propanediol)
        # resolves homogeneously via opencosmors_orca.
        plate_s4 = run_active_learning_plate(
            candidates=s1_pub["candidates"],
            solvation_records=s2_pub["records"],
        )
        assert all(w["solute_ln_gamma_253k"] is not None for w in plate_s4["wells"])
        assert all(w["ternary_ge_rt_253k"] is not None for w in plate_s4["wells"])
        orca_only_names = {"D-(+)-Trehalose", "Sucrose", "D-Raffinose", "3-Methoxy-1,2-propanediol"}
        orca_only_wells = [
            w
            for w in plate_s4["wells"]
            if (w["extracellular_sugar_pct"] > 0.0 and w["extracellular_sugar_name"] in orca_only_names)
            or (w["penetrating_cpa_pct"] > 0.0 and w["penetrating_cpa_name"] in orca_only_names)
        ]
        assert len(orca_only_wells) > 0
        assert all(w["solute_ln_gamma_source"] == "opencosmors_orca" for w in orca_only_wells)

    # 6. README Stage 1 accuracy, UI tooltip hygiene, and CITATION.cff ORCiD + affiliation checks
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "thiiranes" not in readme_text.lower()
    assert "primary alkyl halides" not in readme_text.lower()

    html_text = (REPO_ROOT / "vcw" / "static" / "index.html").read_text(encoding="utf-8")
    js_text = (REPO_ROOT / "vcw" / "static" / "app.js").read_text(encoding="utf-8")
    assert "decided by slot" not in html_text.lower()
    assert "permeability by slot" not in js_text.lower()
    assert "uncited" not in html_text.lower()
    assert "uncited" not in js_text.lower()

    cff_text = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert "https://orcid.org/0009-0000-6128-7488" in cff_text
    assert "Department of Life Sciences, Deshbandhu College, University of Delhi" in cff_text


def test_stage4_engine_alignment_uploaded_orca_ez_stereo_and_pool_dedup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from collections import Counter
    from fastapi.testclient import TestClient
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from tests.conftest import make_isolated_app
    from vcw.pipeline_al import (
        KNOWN_SOLUTE_SMILES,
        _build_candidate_pool,
        _build_solute_lngamma_map,
        _mixture_solute_ln_gamma_253k,
        _preferred_orca_qc_for_row,
        run_active_learning_plate,
        score_custom_formulation,
    )
    from vcw.stage2_solvation import (
        DEFAULT_USER_ORCA_GENERATED_CACHE_DIR,
        _load_opencosmors_engine,
        _scan_orcacosmo_dir_entries,
    )

    # 1. Stage 4 G^E/RT must NEVER leak disk VT-2005 when Stage 2 records reject/pend ln(gamma)
    if VT2005_SIBLING_DIR.is_dir():
        monkeypatch.setenv("VCW_VT2005_DIR", str(VT2005_SIBLING_DIR))

    rec_qc_mismatch = [
        {
            "canonical_smiles": "CS(C)=O",
            "cosmo_sac_ln_gamma_253k": None,
            "opencosmors_ln_gamma_253k": -2.72,
            "provenance": "opencosmors_orca",
            "opencosmors": {"available": True, "qc_level": "CPCM"},
        },
        {
            "canonical_smiles": "NC=O",
            "cosmo_sac_ln_gamma_253k": None,
            "opencosmors_ln_gamma_253k": -0.17,
            "provenance": "opencosmors_orca",
            "opencosmors": {"available": True, "qc_level": "COSMO"},
        },
    ]
    w_mis = score_custom_formulation(
        penetrating_cpa_name="Dimethyl sulfoxide",
        penetrating_cpa_smiles="CS(C)=O",
        penetrating_cpa_pct=30.0,
        amide_modulator_name="Formamide",
        amide_modulator_smiles="NC=O",
        amide_modulator_pct=20.0,
        water_pct=50.0,
        solvation_records=rec_qc_mismatch,
    )["well"]
    assert w_mis["solute_ln_gamma_253k"] is None
    assert w_mis["solute_ln_gamma_source"] is None
    assert w_mis["ternary_ge_rt_253k"] is None

    rec_pending = [
        {
            "canonical_smiles": "CS(C)=O",
            "status": "pending_external_qc",
            "provenance": "pending_external_qc",
            "cosmo_sac_ln_gamma_253k": None,
            "opencosmors_ln_gamma_253k": None,
        },
        {
            "canonical_smiles": "NC=O",
            "status": "pending_external_qc",
            "provenance": "pending_external_qc",
            "cosmo_sac_ln_gamma_253k": None,
            "opencosmors_ln_gamma_253k": None,
        },
    ]
    cands_two = [
        {"catalog_id": "C1", "chemical_name": "Dimethyl sulfoxide", "canonical_smiles": "CS(C)=O", "cryo_role": "penetrating_solute"},
        {"catalog_id": "C2", "chemical_name": "Formamide", "canonical_smiles": "NC=O", "cryo_role": "penetrating_solute"},
    ]
    w_pend = score_custom_formulation(
        penetrating_cpa_name="Dimethyl sulfoxide",
        penetrating_cpa_smiles="CS(C)=O",
        penetrating_cpa_pct=30.0,
        amide_modulator_name="Formamide",
        amide_modulator_smiles="NC=O",
        amide_modulator_pct=20.0,
        water_pct=50.0,
        candidates=cands_two,
        solvation_records=rec_pending,
    )["well"]
    assert w_pend["solute_ln_gamma_253k"] is None
    assert w_pend["solute_ln_gamma_source"] is None
    assert w_pend["ternary_ge_rt_253k"] is None

    plate_pend = run_active_learning_plate(candidates=cands_two, solvation_records=rec_pending)
    assert all(w["solute_ln_gamma_253k"] is None for w in plate_pend["wells"])
    assert all(w["ternary_ge_rt_253k"] is None for w in plate_pend["wells"])

    # 2. Mixed known QC ("CPCM") + unknown/missing QC ("") MUST reject (None, None), while all-legacy still works
    rec_half_qc = [
        {
            "canonical_smiles": "CS(C)=O",
            "opencosmors_ln_gamma_253k": -2.72,
            "provenance": "opencosmors_orca",
            "opencosmors": {"available": True, "qc_level": "CPCM"},
        },
        {
            "canonical_smiles": "NC=O",
            "opencosmors_ln_gamma_253k": -0.17,
            "provenance": "opencosmors_orca",
        },
    ]
    row_mix = {
        "penetrating_cpa_smiles": "CS(C)=O",
        "penetrating_cpa_pct": 30.0,
        "amide_modulator_smiles": "NC=O",
        "amide_modulator_pct": 20.0,
    }
    lmap_half = _build_solute_lngamma_map({"CS(C)=O", "NC=O"}, rec_half_qc)
    assert _mixture_solute_ln_gamma_253k(row_mix, lmap_half) == (None, None)
    assert _preferred_orca_qc_for_row(row_mix, lmap_half) is None
    legacy_map = {"CS(C)=O": (-2.72, "opencosmors_orca"), "NC=O": (-0.17, "opencosmors_orca")}
    leg_val, leg_src = _mixture_solute_ln_gamma_253k(row_mix, legacy_map)
    assert leg_val is not None and leg_src == "opencosmors_orca"

    # 3. Single-solute _build_candidate_pool fallback produces zero duplicate (smiles, pct) wells
    pool_single = _build_candidate_pool([("Dimethyl sulfoxide", "CS(C)=O")], [], [])
    comp_counts = Counter((r["penetrating_cpa_smiles"], r["penetrating_cpa_pct"]) for r in pool_single)
    assert all(cnt == 1 for cnt in comp_counts.values()), f"Duplicate single-solute pool wells: {comp_counts}"

    # 4. _scan_orcacosmo_dir_entries E/Z double-bond safety and (E,R)/(E,S) enantiomer inversion
    def _write_synthetic_orca(dest: Path, smi: str, label: str) -> None:
        m = Chem.AddHs(Chem.MolFromSmiles(smi))
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        assert AllChem.EmbedMolecule(m, params) == 0
        AllChem.MMFFOptimizeMolecule(m, maxIters=200)
        conf = m.GetConformer()
        atom_lines = [
            f"  {m.GetAtomWithIdx(i).GetSymbol()} {conf.GetAtomPosition(i).x:.6f} {conf.GetAtomPosition(i).y:.6f} {conf.GetAtomPosition(i).z:.6f}"
            for i in range(m.GetNumAtoms())
        ]
        dest.write_text(
            f"{label} : DFT_CPCM_BP86_def2-TZVPD_SP\n"
            "#XYZ_FILE\n"
            f"{m.GetNumAtoms()}\n"
            "synthetic\n"
            + "\n".join(atom_lines)
            + "\n\nSURFACE POINTS (A.U.)\n"
            "x y z area potential charge\n"
            "---\n"
            "0.0 0.0 0.0 1.0 0.0 0.0\n",
            encoding="utf-8",
        )

    ez_dir = tmp_path / "ez_orca"
    ez_dir.mkdir()
    _write_synthetic_orca(ez_dir / "e_butene.orcacosmo", "C/C=C/C", "e_butene")
    _write_synthetic_orca(ez_dir / "er_pentenol.orcacosmo", "C/C=C/[C@@H](C)O", "er_pentenol")
    ez_entries = _scan_orcacosmo_dir_entries(ez_dir)
    assert "C/C=C/C" in ez_entries
    assert "CC=CC" not in ez_entries  # Flat alkene must NOT cross-match geometric E isomer
    assert "C/C=C\\C" not in ez_entries
    assert "C/C=C/[C@@H](C)O" in ez_entries
    assert "C/C=C/[C@H](C)O" in ez_entries  # Mirror-image (E,S) enantiomer resolves cleanly
    assert "C/C=C\\[C@@H](C)O" not in ez_entries  # Geometric diastereomer (Z,R) must NOT match
    assert "CC=CC(C)O" not in ez_entries  # Flat alkene-alcohol must NOT match

    # 5. Uploaded-only .orcacosmo profiles flow through Stage 2 -> Stage 4 API and populate BOTH ln(gamma) and G^E/RT
    if (
        _load_opencosmors_engine() is not None
        and DEFAULT_USER_ORCA_GENERATED_CACHE_DIR.is_dir()
        and (DEFAULT_USER_ORCA_GENERATED_CACHE_DIR / "h2o_solvent_orca6_cpcm.orcacosmo").is_file()
        and (DEFAULT_USER_ORCA_GENERATED_CACHE_DIR / "vcw_001_orca6_cpcm.orcacosmo").is_file()
        and (DEFAULT_USER_ORCA_GENERATED_CACHE_DIR / "vcw_011_orca6_cpcm.orcacosmo").is_file()
    ):
        monkeypatch.setenv("VCW_VT2005_DIR", "off")
        monkeypatch.setenv("VCW_ORCACOSMO_DIR", "off")
        monkeypatch.setenv("VCW_DISABLE_VT2005_AUTODETECT", "1")
        monkeypatch.setenv("VCW_DISABLE_ORCA_AUTODETECT", "1")
        tre_smi = KNOWN_SOLUTE_SMILES["trehalose"]
        uploaded_orca = {
            "O": (DEFAULT_USER_ORCA_GENERATED_CACHE_DIR / "h2o_solvent_orca6_cpcm.orcacosmo").read_text(encoding="utf-8"),
            "CS(C)=O": (DEFAULT_USER_ORCA_GENERATED_CACHE_DIR / "vcw_001_orca6_cpcm.orcacosmo").read_text(encoding="utf-8"),
            tre_smi: (DEFAULT_USER_ORCA_GENERATED_CACHE_DIR / "vcw_011_orca6_cpcm.orcacosmo").read_text(encoding="utf-8"),
        }
        cands_up = [
            {"catalog_id": "U1", "chemical_name": "Dimethyl sulfoxide", "canonical_smiles": "CS(C)=O", "cryo_role": "penetrating_solute"},
            {"catalog_id": "U2", "chemical_name": "D-(+)-Trehalose", "canonical_smiles": tre_smi, "cryo_role": "extracellular_protectant"},
        ]
        ctx = make_isolated_app(tmp_path, monkeypatch, subdir="uploaded_s4_rt")
        client = TestClient(ctx.app, base_url="http://127.0.0.1:8765")
        r_s2 = client.post(
            "/api/pipeline/stage2",
            json={"candidates": cands_up, "uploaded_orcacosmo": uploaded_orca},
        )
        assert r_s2.status_code == 200
        s2_recs = r_s2.json()["records"]
        assert all(r["status"] == "opencosmors_orca" for r in s2_recs)

        r_mix = client.post(
            "/api/pipeline/stage4/score-mix",
            json={
                "penetrating_cpa_name": "Dimethyl sulfoxide",
                "penetrating_cpa_smiles": "CS(C)=O",
                "penetrating_cpa_pct": 30.0,
                "extracellular_sugar_name": "D-(+)-Trehalose",
                "extracellular_sugar_smiles": tre_smi,
                "extracellular_sugar_pct": 10.0,
                "water_pct": 60.0,
                "candidates": cands_up,
                "solvation_records": s2_recs,
                "uploaded_orcacosmo": uploaded_orca,
            },
        )
        assert r_mix.status_code == 200
        mix_w = r_mix.json()["well"]
        assert mix_w["solute_ln_gamma_source"] == "opencosmors_orca"
        assert mix_w["solute_ln_gamma_253k"] is not None
        assert mix_w["ternary_ge_rt_253k"] is not None and math.isfinite(float(mix_w["ternary_ge_rt_253k"]))

        r_s4 = client.post(
            "/api/pipeline/stage4",
            json={
                "candidates": cands_up,
                "solvation_records": s2_recs,
                "uploaded_orcacosmo": uploaded_orca,
            },
        )
        assert r_s4.status_code == 200
        wells_up = r_s4.json()["wells"]
        assert len(wells_up) == 96
        assert all(w["solute_ln_gamma_source"] == "opencosmors_orca" for w in wells_up)
        assert all(w["ternary_ge_rt_253k"] is not None for w in wells_up)

    # 6. UI engine-specific tooltip hygiene for Well Inspector pred-lngamma and UD-2017 / openCOSMO-RS labels
    js_text = (REPO_ROOT / "vcw" / "static" / "app.js").read_text(encoding="utf-8")
    assert "COSMO-SAC (UD-2017)" in js_text
    assert "COSMO-SAC (VT-2005)" in js_text
    assert 'solute-mole-weighted ln(gamma, 253.15 K, supercooled-liquid reference)' in js_text
    assert "uploaded_orcacosmo=UPLOADED_ORCACOSMO" in js_text





