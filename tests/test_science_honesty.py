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


