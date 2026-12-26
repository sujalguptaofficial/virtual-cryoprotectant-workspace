# Copyright 2026 Sujal Gupta
# SPDX-License-Identifier: AGPL-3.0-only (see LICENSE)

"""End-to-end real-data parity benchmark across PubChem, NIST VT-2005, ORCA openCOSMO-RS, GROMACS TIP4P/Ice, and Hopkins 2012 CWR."""

from __future__ import annotations

from collections import Counter
import csv
import importlib.util
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

from tests.conftest import ORCA_TEST_PROFILES_DIR, REPO_ROOT, VT2005_SIBLING_DIR, make_isolated_app
from vcw import cosmo_sac
from vcw.pipeline_al import compute_recipe_osmotic_metrics, estimate_critical_warming_rate


def test_pubchem_benchmark_stage1_exact_parity_and_electrophile_quarantine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pubchem_csv_path = REPO_ROOT / "data" / "pubchem_cryo_benchmark.csv"
    assert pubchem_csv_path.is_file()
    raw_csv = pubchem_csv_path.read_text(encoding="utf-8")
    pubchem_rows = {r["catalog_id"]: r for r in csv.DictReader(io.StringIO(raw_csv))}
    assert len(pubchem_rows) == 32

    ctx = make_isolated_app(tmp_path, monkeypatch)
    client = TestClient(ctx.app, base_url="http://127.0.0.1:8765")

    r_s1 = client.post("/api/pipeline/stage1", json={"csv_text": raw_csv})
    assert r_s1.status_code == 200
    s1 = r_s1.json()
    assert s1["total_rows"] == 32

    cands_by_id = {c["catalog_id"]: c for c in s1["candidates"]}
    quar_by_id = {q["catalog_id"]: q for q in s1["quarantined"]}
    assert len(cands_by_id) + len(quar_by_id) == 32

    # Verify PC_004 (CID 262, achiral 2,3-butanediol) carries its exact PubChem CAS 513-85-9
    assert pubchem_rows["PC_004"]["cas_number"] == "513-85-9"
    assert cands_by_id["PC_004"]["cas_number"] == "513-85-9"
    if VT2005_SIBLING_DIR.is_dir():
        from vcw import cosmo_sac

        # VT2005-0569 (569.car) is physically (2R,3S) meso-butane-2,3-diol (OWBTYPJTUOEWEK-ZXZARUISSA-N):
        # meso (5341-95-7) and stereo-unspecified flat PC_004 (513-85-9) resolve, while chiral (2R,3R)/(2S,3S)
        # are blocked even when passed with spoofed meso or flat CAS hints.
        assert cosmo_sac.CAS_TO_SMILES["6982-25-8"] == "C[C@H](O)[C@@H](C)O"
        assert cosmo_sac.CAS_TO_SMILES["5341-95-7"] == "C[C@H](O)[C@@H](C)O"
        assert cosmo_sac.CAS_TO_SMILES["513-85-9"] == "CC(O)C(C)O"
        assert cosmo_sac.profile_for_smiles("C[C@@H](O)[C@@H](C)O", VT2005_SIBLING_DIR) is None
        assert cosmo_sac.profile_for_smiles("C[C@@H](O)[C@@H](C)O", VT2005_SIBLING_DIR, cas_hint="6982-25-8") is None
        assert cosmo_sac.profile_for_smiles("C[C@@H](O)[C@@H](C)O", VT2005_SIBLING_DIR, cas_hint="5341-95-7") is None
        assert cosmo_sac.profile_for_smiles("C[C@@H](O)[C@@H](C)O", VT2005_SIBLING_DIR, cas_hint="513-85-9") is None
        assert cosmo_sac.profile_for_smiles("C[C@H](O)[C@H](C)O", VT2005_SIBLING_DIR, cas_hint="19132-06-0") is None
        assert cosmo_sac.profile_for_smiles("C[C@H](O)[C@H](C)O", VT2005_SIBLING_DIR, cas_hint="6982-25-8") is None
        assert cosmo_sac.profile_for_smiles("CC(O)C(C)O", VT2005_SIBLING_DIR, cas_hint="513-85-9") is not None
        assert cosmo_sac.profile_for_smiles("C[C@H](O)[C@@H](C)O", VT2005_SIBLING_DIR, cas_hint="5341-95-7") is not None
        assert cosmo_sac.profile_for_smiles("C[C@@H](O)[C@H](C)O", VT2005_SIBLING_DIR) is not None

    # Verify dipolar DMSO C[S+](C)[O-] normalizes to CS(C)=O and deduplicates against PC_001
    assert cands_by_id["PC_001"]["canonical_smiles"] == "CS(C)=O"
    assert quar_by_id["PC_032"]["reason_code"] == "DUPLICATE_STRUCTURE"

    # Verify all hazardous impurities and out-of-window molecules are quarantined with exact codes
    assert quar_by_id["PC_026"]["reason_code"] == "SALT_OR_MIXTURE"
    assert quar_by_id["PC_027"]["reason_code"] == "REACTIVE_ALDEHYDE"
    assert quar_by_id["PC_028"]["reason_code"] == "REACTIVE_PEROXIDE"
    assert quar_by_id["PC_029"]["reason_code"] == "REACTIVE_EPOXIDE"
    assert quar_by_id["PC_030"]["reason_code"] == "REACTIVE_ACYL_HALIDE"
    assert quar_by_id["PC_031"]["reason_code"] == "OUTSIDE_CPA_WINDOW"

    # Verify extracellular vs penetrating classification on Sorbitol, Trehalose, Sucrose, Raffinose
    for extra_id in ("PC_022", "PC_023", "PC_024", "PC_025"):
        assert cands_by_id[extra_id]["cryo_role"] == "extracellular_protectant"
    for pen_id in ("PC_001", "PC_002", "PC_004", "PC_011", "PC_014", "PC_016", "PC_017"):
        assert cands_by_id[pen_id]["cryo_role"] == "penetrating_solute"

    # Compare every retained candidate directly against standalone RDKit AND PubChem ground-truth metadata
    for cid_key, cand in cands_by_id.items():
        ref = pubchem_rows[cid_key]
        mol = Chem.MolFromSmiles(cand["canonical_smiles"])
        assert mol is not None
        assert abs(cand["mw"] - round(float(Descriptors.MolWt(mol)), 2)) <= 1e-6
        assert abs(cand["mw"] - float(ref["pubchem_mw"])) <= 0.08
        assert abs(cand["tpsa"] - round(float(Descriptors.TPSA(mol)), 2)) <= 1e-6
        assert cand["hbd"] == int(rdMolDescriptors.CalcNumHBD(mol)) == int(ref["pubchem_hbd"])
        assert cand["inchikey"] == ref["pubchem_inchikey"]


def test_stage2_ternary_cocktails_and_expanded_vt2005_orca_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not VT2005_SIBLING_DIR.is_dir():
        pytest.skip("Sibling VT-2005 folder not present")

    monkeypatch.setenv("VCW_VT2005_DIR", str(VT2005_SIBLING_DIR))
    if ORCA_TEST_PROFILES_DIR.is_dir():
        monkeypatch.setenv("VCW_ORCACOSMO_DIR", str(ORCA_TEST_PROFILES_DIR))

    pubchem_csv = (REPO_ROOT / "data" / "pubchem_cryo_benchmark.csv").read_text(encoding="utf-8")
    ctx = make_isolated_app(tmp_path, monkeypatch)
    client = TestClient(ctx.app, base_url="http://127.0.0.1:8765")

    cands = client.post("/api/pipeline/stage1", json={"csv_text": pubchem_csv}).json()[
        "candidates"
    ]
    r_s2 = client.post(
        "/api/pipeline/stage2",
        json={"candidates": cands, "ternary_cpa_wt_pct": 30.0, "ternary_amide_wt_pct": 20.0},
    )
    assert r_s2.status_code == 200
    s2 = r_s2.json()
    by_id = {r["catalog_id"]: r for r in s2["records"]}

    # Expanded VT-2005 lookup resolves 2,3-Butanediol, DMF, DMAc, 2-Pyrrolidone, NMP, Sulfolane, Sorbitol
    for newly_supported_id in ("PC_004", "PC_006", "PC_008", "PC_013", "PC_015", "PC_016", "PC_017", "PC_019", "PC_024"):
        assert by_id[newly_supported_id]["cosmo_sac_ln_gamma_253k"] is not None, (
            f"Expected VT-2005 COSMO-SAC ln(gamma, 253 K) for {newly_supported_id}"
        )

    # Direct reference parity check on ternary [30 wt% DMSO + 20 wt% Formamide + 50 wt% Water] at 253.15 K
    tern_map = {
        (t["penetrating_cpa_smiles"], t["amide_modulator_smiles"]): t
        for t in s2["ternary_cocktails"]
    }
    dmso_form = tern_map[("CS(C)=O", "NC=O")]
    wat_vt = cosmo_sac.profile_for_smiles("O", VT2005_SIBLING_DIR)
    dmso_vt = cosmo_sac.profile_for_smiles("CS(C)=O", VT2005_SIBLING_DIR)
    form_vt = cosmo_sac.profile_for_smiles("NC=O", VT2005_SIBLING_DIR)
    assert wat_vt is not None and dmso_vt is not None and form_vt is not None

    dmso_mw = float(Descriptors.MolWt(Chem.MolFromSmiles("CS(C)=O")))
    form_mw = float(Descriptors.MolWt(Chem.MolFromSmiles("NC=O")))
    n_vec = np.array([30.0 / dmso_mw, 20.0 / form_mw, 50.0 / 18.01528], dtype=float)
    x_vec = n_vec / float(n_vec.sum())
    ref_lng = cosmo_sac.ln_gamma(253.15, x_vec, [dmso_vt, form_vt, wat_vt])
    ref_ge = float(np.dot(x_vec, ref_lng))

    assert abs(float(dmso_form["cosmo_sac_ln_gamma_cpa_253k"]) - float(ref_lng[0])) <= 1e-6
    assert abs(float(dmso_form["cosmo_sac_ge_rt_253k"]) - ref_ge) <= 1e-6
    # Amide addition at constant CPA:water ratio shifts DMSO ln(gamma); verify exact formula vs independent calculation
    n_bin_ref = np.array([30.0 / dmso_mw, 50.0 / 18.01528], dtype=float)
    x_bin_ref = n_bin_ref / float(n_bin_ref.sum())
    ref_bin_lng = cosmo_sac.ln_gamma(253.15, x_bin_ref, [dmso_vt, wat_vt])
    assert abs(float(dmso_form["cosmo_sac_synergy_delta_lng_cpa_253k"]) - float(ref_lng[0] - ref_bin_lng[0])) <= 1e-6
    # DMSO + NMP has positive Delta ln(gamma_CPA) (~+0.288) at constant CPA:water ratio (no H-bond donor complexation)
    dmso_nmp = tern_map[("CS(C)=O", "CN1CCCC1=O")]
    assert float(dmso_nmp["cosmo_sac_synergy_delta_lng_cpa_253k"]) > 0.25
    # All 13 x 8 = 104 ternary pairs are evaluated with zero silent truncation
    assert s2["summary"]["ternary_pairs_evaluated"] == 104
    assert s2["summary"]["ternary_pairs_possible"] == 104
    assert s2["summary"]["ternary_pairs_truncated"] is False
    # Top row of ternary table ranks favorable attractive G^E/RT within COSMO-SAC ahead of repulsive alcohol-amide pairs
    assert s2["ternary_cocktails"][0]["penetrating_cpa_name"] == "Dimethyl sulfoxide"
    assert float(s2["ternary_cocktails"][0]["excess_gibbs_ge_rt_253k"]) < -0.3

    # If openCOSMO-RS and ORCA test profiles are present, verify QC-consistent ternary parity:
    # Methanol (COSMO) + Acetamide (COSMO) + Water (COSMO) computes openCOSMO-RS,
    # whereas Ethanol (CPCM only) + Acetamide (COSMO only) must NOT mix QC levels.
    if ORCA_TEST_PROFILES_DIR.is_dir() and importlib.util.find_spec("opencosmorspy") is not None:
        etoh_acet = tern_map[("CCO", "CC(N)=O")]
        assert etoh_acet["opencosmors_ln_gamma_cpa_253k"] is None
        assert etoh_acet["status"] == "cosmo_sac_vt2005"

        meoh_acet = tern_map[("CO", "CC(N)=O")]
        assert meoh_acet["opencosmors_ln_gamma_cpa_253k"] is not None
        assert meoh_acet["cosmo_sac_ln_gamma_cpa_253k"] is not None

        from opencosmorspy.cosmors import COSMORS
        from opencosmorspy.parameterization import openCOSMORS24a

        crs = COSMORS(openCOSMORS24a())
        crs.add_molecule(
            [str(ORCA_TEST_PROFILES_DIR / "CH4O_001_methanol/COSMO_TZVPD/CH4O_001_methanol_c000.orcacosmo")]
        )
        crs.add_molecule(
            [str(ORCA_TEST_PROFILES_DIR / "C2H5NO_002_Acetamide/COSMO_TZVPD/C2H5NO_002_Acetamide_CnfS1_c000.orcacosmo")]
        )
        crs.add_molecule([str(ORCA_TEST_PROFILES_DIR / "H2O/COSMO_TZVPD/H2O_c000.orcacosmo")])
        meoh_mw = float(Descriptors.MolWt(Chem.MolFromSmiles("CO")))
        acet_mw = float(Descriptors.MolWt(Chem.MolFromSmiles("CC(N)=O")))
        n_ma = np.array([30.0 / meoh_mw, 20.0 / acet_mw, 50.0 / 18.01528], dtype=float)
        x_ma = n_ma / float(n_ma.sum())
        crs.add_job(x_ma, 253.15, refst="pure_component")
        direct_lng = crs.calculate()["tot"]["lng"][0]
        assert abs(float(meoh_acet["opencosmors_ln_gamma_cpa_253k"]) - float(direct_lng[0])) <= 1e-5
        assert abs(float(meoh_acet["opencosmors_ln_gamma_amide_253k"]) - float(direct_lng[1])) <= 1e-5


def test_stage3_itp_top_tip4p_ice_compiles_and_runs_in_live_gromacs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gmx_bin = shutil.which("gmx") or ("/opt/homebrew/bin/gmx" if Path("/opt/homebrew/bin/gmx").is_file() else None)
    if gmx_bin is None:
        pytest.skip("gmx executable not installed")

    ctx = make_isolated_app(tmp_path, monkeypatch)
    client = TestClient(ctx.app, base_url="http://127.0.0.1:8765")

    test_cands = [
        {"catalog_id": "PC_001", "chemical_name": "Dimethyl sulfoxide", "canonical_smiles": "CS(C)=O"},
        {
            "catalog_id": "PC_022",
            "chemical_name": "D-(+)-Trehalose",
            "canonical_smiles": "OC[C@H]1O[C@H](O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O",
        },
    ]
    r_s3 = client.post(
        "/api/pipeline/stage3",
        json={"candidates": test_cands, "run_gmx_solvate": True},
    )
    assert r_s3.status_code == 200
    records = r_s3.json()["records"]
    assert len(records) == 2

    for rec in records:
        assert rec["gmx_solvated"] is True
        assert rec["water_model"] == "TIP4P/Ice (Abascal 2005)"
        assert "OW_ice" in rec["itp_content"] and "MW_ice" in rec["itp_content"]
        assert "virtual_sites3" in rec["top_content"]

        run_dir = tmp_path / f"gmx_{rec['catalog_id']}"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / rec["gro_filename"]).write_text(rec["gro_content"], encoding="utf-8")
        (run_dir / rec["itp_filename"]).write_text(rec["itp_content"], encoding="utf-8")
        (run_dir / rec["top_filename"]).write_text(rec["top_content"], encoding="utf-8")
        (run_dir / rec["mdp_filename"]).write_text(rec["mdp_content"], encoding="utf-8")

        em_mdp = (
            "integrator = steep\n"
            "emtol = 1000.0\n"
            "nsteps = 150\n"
            "cutoff-scheme = Verlet\n"
            "coulombtype = PME\n"
            "rcoulomb = 1.0\n"
            "rvdw = 1.0\n"
            "pbc = xyz\n"
        )
        (run_dir / "em.mdp").write_text(em_mdp, encoding="utf-8")

        nt_flag = "-ntomp" if Path(gmx_bin).stem.lower().startswith("gmx_mpi") else "-nt"
        nt_val = str(max(1, min(2, os.cpu_count() or 1)))
        grompp_em = subprocess.run(
            [gmx_bin, "grompp", "-f", "em.mdp", "-c", rec["gro_filename"], "-p", rec["top_filename"], "-o", "em.tpr", "-maxwarn", "1"],
            cwd=run_dir,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert grompp_em.returncode == 0, f"gmx grompp (em) failed for {rec['chemical_name']}:\n{grompp_em.stderr}"

        mdrun_em = subprocess.run(
            [gmx_bin, "mdrun", "-deffnm", "em", nt_flag, nt_val],
            cwd=run_dir,
            capture_output=True,
            text=True,
            timeout=45,
            check=False,
        )
        assert mdrun_em.returncode == 0, f"gmx mdrun (em) failed for {rec['chemical_name']}:\n{mdrun_em.stderr}"

        # Short 20-step 253.15 K NPT run using the exact exported Stage 3 .mdp (with nsteps trimmed to 20 for test speed)
        short_npt = rec["mdp_content"].replace("nsteps                  = 50000", "nsteps                  = 20")
        (run_dir / "npt_short.mdp").write_text(short_npt, encoding="utf-8")
        grompp_npt = subprocess.run(
            [gmx_bin, "grompp", "-f", "npt_short.mdp", "-c", "em.gro", "-p", rec["top_filename"], "-o", "npt.tpr", "-maxwarn", "1"],
            cwd=run_dir,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert grompp_npt.returncode == 0, f"gmx grompp (npt) failed for {rec['chemical_name']}:\n{grompp_npt.stderr}"

        mdrun_npt = subprocess.run(
            [gmx_bin, "mdrun", "-deffnm", "npt", nt_flag, nt_val],
            cwd=run_dir,
            capture_output=True,
            text=True,
            timeout=45,
            check=False,
        )
        assert mdrun_npt.returncode == 0, f"gmx mdrun (npt) failed for {rec['chemical_name']}:\n{mdrun_npt.stderr}"


def test_stage4_hopkins2012_cwr_plate_osmolality_and_warming_risk_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hopkins_csv = (REPO_ROOT / "data" / "hopkins2012_cwr_benchmark.csv").read_text(encoding="utf-8")
    pubchem_csv = (REPO_ROOT / "data" / "pubchem_cryo_benchmark.csv").read_text(encoding="utf-8")

    ctx = make_isolated_app(tmp_path, monkeypatch)
    client = TestClient(ctx.app, base_url="http://127.0.0.1:8765")

    cands = client.post("/api/pipeline/stage1", json={"csv_text": pubchem_csv}).json()[
        "candidates"
    ]
    s2_recs = client.post("/api/pipeline/stage2", json={"candidates": cands}).json()[
        "records"
    ]
    r_s4 = client.post(
        "/api/pipeline/stage4",
        json={"candidates": cands, "solvation_records": s2_recs, "uploaded_plate_csv": hopkins_csv},
    )
    assert r_s4.status_code == 200
    s4 = r_s4.json()

    assert s4["empty_wells_masked"] == 2
    assert s4["training_rows_used"] == 49
    assert s4["viability_model_status"] == "no_viability_data"
    assert s4["cv_metrics"]["oof_roc_auc"] is not None and s4["cv_metrics"]["oof_roc_auc"] >= 0.85
    assert s4["cv_metrics"]["oof_brier"] is not None and s4["cv_metrics"]["oof_brier"] <= 0.16
    assert len(s4["wells"]) == 96
    assert all(
        (w["amide_modulator_pct"] > 0.0 or w["extracellular_sugar_pct"] > 0.0)
        for w in s4["wells"][:72]
    )

    for w in s4["wells"]:
        osm_ref, pen_mol_ref, load_ref = compute_recipe_osmotic_metrics(w)
        cwr_ref, risk_ref, _ = estimate_critical_warming_rate(w)
        assert abs(float(w["osmolality_osm_kg"]) - osm_ref) <= 1e-6
        assert abs(float(w["penetrating_molality_mol_kg"]) - pen_mol_ref) <= 1e-6
        assert w["loading_protocol"] == load_ref
        if cwr_ref is None:
            assert w["est_cwr_c_min"] is None
        else:
            assert w["est_cwr_c_min"] is not None
            assert abs(float(w["est_cwr_c_min"]) - cwr_ref) <= 1e-6
        assert w["est_cwr_c_min"] != 1.0e9
        assert w["devitrification_risk"] == risk_ref

    # No well ever emits the old 1e9 clamp artifact; compare in-range controls when both exist
    pos_cwr = [float(w["est_cwr_c_min"]) for w in s4["wells"] if w["well_role"] == "positive_control" and w["est_cwr_c_min"] is not None]
    ice_cwr = [float(w["est_cwr_c_min"]) for w in s4["wells"] if w["well_role"] == "ice_control" and w["est_cwr_c_min"] is not None]
    if pos_cwr and ice_cwr:
        assert min(ice_cwr) > min(pos_cwr)
        assert math.isfinite(max(ice_cwr))


def test_edge_cases_uff_fallback_vacuum_grompp_and_boundary_wt_pct(tmp_path: Path) -> None:
    from vcw.pipeline_chem import prepare_3d_solvation_stage, evaluate_solvation_stage

    # 1. Boron-containing solute triggers UFF + Gasteiger fallback cleanly and generates valid .itp/.top
    uff_out = prepare_3d_solvation_stage(
        [{"catalog_id": "BORIC", "chemical_name": "Boric acid", "canonical_smiles": "OB(O)O"}],
        run_gmx_solvate=False,
    )
    rec = uff_out["records"][0]
    assert rec["force_field"] == "UFF"
    assert rec["ligand_charge_method"] == "Gasteiger-UFF"
    assert "[ atoms ]" in rec["itp_content"]
    assert "[ molecules ]" in rec["top_content"]

    gmx_bin = shutil.which("gmx") or ("/opt/homebrew/bin/gmx" if Path("/opt/homebrew/bin/gmx").is_file() else None)
    if gmx_bin is not None:
        vac_dir = tmp_path / "vac_grompp"
        vac_dir.mkdir()
        (vac_dir / rec["gro_filename"]).write_text(rec["gro_content"], encoding="utf-8")
        (vac_dir / rec["itp_filename"]).write_text(rec["itp_content"], encoding="utf-8")
        (vac_dir / rec["top_filename"]).write_text(rec["top_content"], encoding="utf-8")
        (vac_dir / rec["mdp_filename"]).write_text(rec["mdp_content"], encoding="utf-8")
        g_res = subprocess.run(
            [
                gmx_bin,
                "grompp",
                "-f",
                rec["mdp_filename"],
                "-c",
                rec["gro_filename"],
                "-p",
                rec["top_filename"],
                "-o",
                "vac.tpr",
                "-maxwarn",
                "1",
            ],
            cwd=vac_dir,
            capture_output=True,
            text=True,
            timeout=25,
            check=False,
        )
        assert g_res.returncode == 0, f"Vacuum UFF grompp failed:\n{g_res.stderr}"

    # 2. Boundary ternary wt% where cpa + amide >= 99% returns an empty ternary list instead of dividing by zero water
    boundary_s2 = evaluate_solvation_stage(
        [
            {"catalog_id": "C1", "chemical_name": "DMSO", "canonical_smiles": "CS(C)=O"},
            {"catalog_id": "C2", "chemical_name": "Formamide", "canonical_smiles": "NC=O"},
        ],
        ternary_cpa_wt_pct=60.0,
        ternary_amide_wt_pct=39.5,
    )
    assert boundary_s2["ternary_cocktails"] == []

    # 3. Zero-solute pure water row returns None CWR (not defined) and 0.0 osmolality
    osm_w, pen_w, prot_w = compute_recipe_osmotic_metrics({"water_pct": 100.0})
    cwr_w, risk_w, note_w = estimate_critical_warming_rate({"water_pct": 100.0})
    assert osm_w == 0.0 and pen_w == 0.0 and prot_w == "1-step"
    assert cwr_w is None and risk_w == "unknown"
    assert "Hopkins" not in note_w


def test_frontend_app_js_renders_all_four_stages_and_dom_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    html = (REPO_ROOT / "vcw" / "static" / "index.html").read_text(encoding="utf-8")
    js_path = REPO_ROOT / "vcw" / "static" / "app.js"
    js_text = js_path.read_text(encoding="utf-8")

    html_id_list = re.findall(r'\bid="([^"]+)"', html)
    duplicate_ids = {k: v for k, v in Counter(html_id_list).items() if v > 1}
    assert not duplicate_ids, f"Duplicate HTML id attributes found in index.html: {duplicate_ids}"
    html_ids = set(html_id_list)
    js_ids = set(re.findall(r'\$\("([^"]+)"\)', js_text))
    missing_ids = sorted(js_ids - html_ids - {"s2-smiles-datalist"})
    assert not missing_ids, f"DOM IDs referenced in app.js missing from index.html: {missing_ids}"
    s4_section = html.split('id="panel-stage4"', 1)[1]
    assert 'id="stage2-ternary-card"' not in s4_section, "Stage 4 must not contain a duplicate Stage 2 ternary card"

    if shutil.which("node") is None:
        pytest.skip("node binary not available")
    if VT2005_SIBLING_DIR.is_dir():
        monkeypatch.setenv("VCW_VT2005_DIR", str(VT2005_SIBLING_DIR))

    ctx = make_isolated_app(tmp_path, monkeypatch)
    client = TestClient(ctx.app, base_url="http://127.0.0.1:8765")

    demo = client.get("/api/demo-data").json()
    sys_status = client.get("/api/system/status").json()
    s1 = client.post("/api/pipeline/stage1", json={"csv_text": demo["pubchem_cryo_benchmark_csv"]}).json()
    s2 = client.post(
        "/api/pipeline/stage2",
        json={"candidates": s1["candidates"], "temps_k": [298.15, 253.15]},
    ).json()
    s3 = client.post(
        "/api/pipeline/stage3",
        json={"candidates": s1["candidates"][:3], "run_gmx_solvate": False},
    ).json()
    s4 = client.post(
        "/api/pipeline/stage4",
        json={
            "candidates": s1["candidates"],
            "solvation_records": s2["records"],
            "uploaded_plate_csv": demo["hopkins2012_cwr_benchmark_csv"],
        },
    ).json()

    node_runner = """
const fs = require("fs");
const vm = require("vm");
const payloads = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const elements = new Map();
const listeners = new Map();
function makeCtx() {
  const noop = () => {};
  return {
    setTransform: noop, clearRect: noop, fillRect: noop, beginPath: noop, moveTo: noop,
    lineTo: noop, stroke: noop, fill: noop, arc: noop, save: noop, restore: noop,
    translate: noop, rotate: noop, setLineDash: noop, fillText: noop, closePath: noop,
    createRadialGradient: () => ({ addColorStop: noop })
  };
}
function makeEl(id) {
  return {
    id, value: "", textContent: "", innerHTML: "", className: "", title: "",
    hidden: false, disabled: false, checked: false, files: [], style: {},
    attributes: {}, children: [],
    get firstChild() { return this.children[0] || null; },
    classList: {
      _s: new Set(),
      add(c) { this._s.add(c); },
      remove(c) { this._s.delete(c); },
      toggle(c, f) {
        if (f === undefined) { this._s.has(c) ? this._s.delete(c) : this._s.add(c); }
        else if (f) this._s.add(c); else this._s.delete(c);
      },
      contains(c) { return this._s.has(c); }
    },
    setAttribute(k, v) { this.attributes[k] = String(v); },
    getAttribute(k) { return this.attributes[k] ?? null; },
    removeAttribute(k) { delete this.attributes[k]; },
    appendChild(ch) { this.children.push(ch); return ch; },
    removeChild(ch) { const i = this.children.indexOf(ch); if (i >= 0) this.children.splice(i, 1); return ch; },
    remove() {},
    click() { const fn = listeners.get(this.id + ":click"); if (fn) return fn({ preventDefault(){}, stopPropagation(){}, target: this }); },
    addEventListener(ev, fn) { listeners.set((this.id || "anon") + ":" + ev, fn); },
    getContext() { return makeCtx(); },
    getBoundingClientRect() { return { left: 0, top: 0, width: 880, height: 380 }; },
    setPointerCapture() {},
    closest() { return null; }
  };
}
function getEl(id) {
  if (!elements.has(id)) elements.set(id, makeEl(id));
  return elements.get(id);
}
const cwrBtn = makeEl("metric-cwr");
cwrBtn.setAttribute("data-plate-metric", "cwr_risk");
const coolBtn = makeEl("metric-cool");
coolBtn.setAttribute("data-plate-metric", "cooling_state");
const viabBtn = makeEl("metric-viab");
viabBtn.setAttribute("data-plate-metric", "viability");
const modeUploadBtn = makeEl("mode-upload");
modeUploadBtn.setAttribute("data-s4-mode", "upload");

const sandbox = {
  console, Math, Number, String, Boolean, Array, Object, Promise, Error, Set, Map, JSON,
  parseFloat, parseInt, isFinite,
  setTimeout: () => 1, clearTimeout: () => {},
  setInterval: () => 1, clearInterval: () => {},
  requestAnimationFrame: () => 1,
  Blob: function(){},
  URL: { createObjectURL: () => "blob:1", revokeObjectURL: () => {} },
  DOMParser: function() { return { parseFromString: () => ({ querySelector: () => null, querySelectorAll: () => [] }) }; },
  XMLSerializer: function() { return { serializeToString: () => "<svg/>" }; },
  FormData: function(){},
  navigator: { clipboard: { writeText: async () => {} } },
  fetch: async (url) => {
    let data = {};
    if (url.includes("/api/system/status")) data = payloads.sys_status;
    else if (url.includes("/api/demo-data")) data = payloads.demo;
    else if (url.includes("/api/pipeline/stage1")) data = payloads.s1;
    else if (url.includes("/api/pipeline/stage2")) data = payloads.s2;
    else if (url.includes("/api/pipeline/stage3")) data = payloads.s3;
    else if (url.includes("/api/pipeline/stage4")) data = payloads.s4;
    return { ok: true, status: 200, headers: { get: () => "application/json" }, json: async () => data };
  },
  document: {
    readyState: "complete",
    hidden: false,
    documentElement: makeEl("html"),
    body: makeEl("body"),
    getElementById: getEl,
    createElement: (t) => makeEl(t),
    createElementNS: (_ns, t) => makeEl(t),
    querySelector: (sel) => sel.includes("viability") ? viabBtn : null,
    querySelectorAll: (sel) => {
      if (sel === "[data-plate-metric]") return [coolBtn, cwrBtn, viabBtn];
      if (sel === "[data-s4-mode]") return [modeUploadBtn];
      return [];
    },
    addEventListener: () => {}
  },
  window: null
};
sandbox.window = {
  devicePixelRatio: 1, innerWidth: 1280, innerHeight: 800,
  matchMedia: () => ({ matches: true }),
  addEventListener: () => {}
};
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[3], "utf8"), sandbox);
(async () => {
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  await getEl("btn-load-pubchem-catalog").click();
  await getEl("btn-run-stage1").click();
  await new Promise((r) => setImmediate(r));
  await getEl("btn-run-stage2").click();
  await new Promise((r) => setImmediate(r));
  await getEl("btn-run-stage3").click();
  await new Promise((r) => setImmediate(r));
  listeners.get("mode-upload:click")();
  await getEl("btn-load-hopkins-plate").click();
  await getEl("btn-run-stage4").click();
  await new Promise((r) => setImmediate(r));
  listeners.get("metric-cwr:click")();
  console.log(JSON.stringify({
    s1_retained: getEl("kpi-s1-retained").textContent,
    s1_quar: getEl("kpi-s1-quar").textContent,
    s2_tern: getEl("stage2-ternary-tbody").innerHTML.includes("Dimethyl sulfoxide"),
    s3_itp_enabled: !getEl("btn-download-itp").disabled,
    s3_top_enabled: !getEl("btn-download-top").disabled,
    s4_rows: getEl("kpi-s4-rows").textContent,
    s4_osm: getEl("pred-osmolality").innerHTML,
    s4_cwr: getEl("pred-cwr").innerHTML,
    s4_scale: getEl("plate-scale-caption").textContent
  }));
})().catch((e) => { console.error(e); process.exit(1); });
"""
    payload_file = tmp_path / "payloads.json"
    runner_file = tmp_path / "runner.js"
    payload_file.write_text(json.dumps({"sys_status": sys_status, "demo": demo, "s1": s1, "s2": s2, "s3": s3, "s4": s4}), encoding="utf-8")
    runner_file.write_text(node_runner, encoding="utf-8")

    proc = subprocess.run(
        ["node", str(runner_file), str(payload_file), str(js_path)],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"Frontend app.js execution failed:\n{proc.stderr}"
    rendered = json.loads(proc.stdout.strip())
    assert rendered["s1_retained"] == "25"
    assert rendered["s1_quar"] == "7"
    assert rendered["s2_tern"] is True
    assert rendered["s3_itp_enabled"] is True
    assert rendered["s3_top_enabled"] is True
    assert rendered["s4_rows"] == "49"
    assert "Osm/kg" in rendered["s4_osm"]
    assert "0 C/min" not in rendered["s4_cwr"]
    assert ("C/min" in rendered["s4_cwr"]) or ("Out of range" in rendered["s4_cwr"])
    assert "warming devitrification risk" in rendered["s4_scale"]


def test_clean_csv_cas_roundtrip_hopkins_table1_cwr_and_viability_floor_ranking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vcw.pipeline_al import run_active_learning_plate
    from vcw.stage1_curation import curate_catalog_csv
    from vcw.stage2_solvation import evaluate_solvation_stage

    # 1. Stage 1 clean_csv preserves cas_number so exported CSV matches in-memory Stage 2 VT-2005 results
    if VT2005_SIBLING_DIR.is_dir():
        monkeypatch.setenv("VCW_VT2005_DIR", str(VT2005_SIBLING_DIR))
        cas_catalog = (
            "catalog_id,chemical_name,cas_number,smiles\n"
            "CAS_1,2-(2-Methoxyethoxy)ethanol,111-77-3,COCCOCCO\n"
            "CAS_2,Tetrahydrofurfuryl alcohol,97-99-4,OCC1CCCO1\n"
        )
        s1_out = curate_catalog_csv(cas_catalog)
        s2_mem = evaluate_solvation_stage(s1_out["candidates"])
        clean_rows = list(csv.DictReader(io.StringIO(s1_out["clean_csv"])))
        s2_csv = evaluate_solvation_stage(clean_rows)
        for r_mem, r_csv in zip(s2_mem["records"], s2_csv["records"]):
            assert r_mem["cosmo_sac_ln_gamma_253k"] is not None
            assert r_mem["cosmo_sac_ln_gamma_253k"] == r_csv["cosmo_sac_ln_gamma_253k"]

    # 2. Hopkins 2012 Table 1 (PMC3500404) OLS fit covers all 28 measured CWR rows across 5 solutes (incl. PEG 200)
    hopkins_rows = list(csv.DictReader((REPO_ROOT / "data" / "hopkins2012_cwr_benchmark.csv").open(encoding="utf-8")))
    measured_cwr_rows = [r for r in hopkins_rows if r["critical_warming_rate_c_min"].strip()]
    assert len(measured_cwr_rows) == 28
    for row in measured_cwr_rows:
        meas = float(row["critical_warming_rate_c_min"])
        est, risk, note = estimate_critical_warming_rate(row)
        assert est is not None
        assert "Table 1" in note and "Table 3" not in note
        ratio = est / meas
        is_peg = row.get("extracellular_sugar_smiles", "").strip() == "OCCOCCOCCOCCO"
        lo_bnd, hi_bnd = (0.44, 2.25) if is_peg else (0.50, 2.00)
        assert lo_bnd <= ratio <= hi_bnd, f"CWR fit error out of bounds on {row['well_id']}: est={est}, meas={meas}"
        if row["well_id"] == "A9":
            assert risk == "moderate"
        elif row["well_id"] == "A11":
            assert risk == "high"
        elif row["well_id"] == "B1":
            assert est < 1800.0

    # Verify unfitted solutes return None / unknown instead of fabricated amide or class-analog constants
    cwr_amide, risk_amide, note_amide = estimate_critical_warming_rate(
        {
            "penetrating_cpa_smiles": "CS(C)=O",
            "penetrating_cpa_pct": 30.0,
            "amide_modulator_smiles": "NC=O",
            "amide_modulator_pct": 18.0,
            "water_pct": 52.0,
        }
    )
    assert cwr_amide is None and risk_amide == "unknown"
    assert "Outside fitted Hopkins 2012" in note_amide
    cwr_analog, risk_analog, _ = estimate_critical_warming_rate(
        {
            "penetrating_cpa_smiles": "CC(O)CO",
            "penetrating_cpa_pct": 34.0,
            "extracellular_sugar_smiles": "OC[C@H]1O[C@H](O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O",
            "extracellular_sugar_pct": 8.0,
            "water_pct": 58.0,
        }
    )
    assert cwr_analog is None and risk_analog == "unknown"
    cwr_fit_mix, risk_fit_mix, note_fit_mix = estimate_critical_warming_rate(
        {
            "penetrating_cpa_smiles": "CS(C)=O",
            "penetrating_cpa_pct": 22.0,
            "amide_modulator_smiles": "OCCO",
            "amide_modulator_pct": 22.0,
            "water_pct": 56.0,
        }
    )
    assert cwr_fit_mix is not None and math.isfinite(cwr_fit_mix)
    assert risk_fit_mix in {"low", "moderate", "high"}
    assert "uncalibrated" in note_fit_mix.lower()

    # Verify pre-lab Row A1..A6 avoid high devitrification risk and sample viability plate top well is viable glass
    prelab_out = run_active_learning_plate()
    assert all(w["devitrification_risk"] != "high" for w in prelab_out["wells"][:6])
    sample_viab_csv = (REPO_ROOT / "data" / "sample_96well_upload.csv").read_text(encoding="utf-8")
    sample_out = run_active_learning_plate(uploaded_plate_csv=sample_viab_csv, viability_floor_pct=70.0)
    top_well = sample_out["wells"][0]
    assert top_well["meets_viability_floor"] is True
    assert top_well["predicted_state"] == "glass"
    assert top_well["est_cwr_c_min"] is None or float(top_well["est_cwr_c_min"]) < 250000.0

    # 3. Conflicting cytotoxic high-wt% glass plate: viable non-ice recipes strictly outrank below-floor toxic glass
    conflict_lines = [
        "well_id,penetrating_cpa_name,penetrating_cpa_pct,amide_modulator_name,amide_modulator_pct,extracellular_sugar_name,extracellular_sugar_pct,water_pct,state,viability_pct"
    ]
    w_idx = 0
    for pct, st, viab in (
        (20.0, "ice", 74.0),
        (22.0, "ice", 76.0),
        (24.0, "ice", 78.0),
        (26.0, "ice", 79.0),
        (32.0, "haze", 92.0),
        (34.0, "haze", 91.0),
        (36.0, "haze", 90.0),
        (38.0, "glass", 89.0),
        (46.0, "glass", 24.0),
        (48.0, "glass", 18.0),
        (50.0, "glass", 12.0),
        (52.0, "glass", 8.0),
    ):
        for sol in ("DMSO", "Ethylene glycol"):
            w_idx += 1
            conflict_lines.append(f"W{w_idx},{sol},{pct},None,0.0,None,0.0,{100.0 - pct},{st},{viab}")

    conflict_out = run_active_learning_plate(uploaded_plate_csv="\n".join(conflict_lines), viability_floor_pct=80.0)
    primary = conflict_out["wells"][:72]
    met_flags = [bool(w["meets_viability_floor"]) for w in primary]
    assert sum(met_flags) >= 20, f"Expected >= 20 viable primary candidates when 300+ exist in pool, got {sum(met_flags)}"
    # Every viable primary candidate must appear before any below-floor fallback candidate
    seen_false = False
    for w in primary:
        if not w["meets_viability_floor"]:
            seen_false = True
        else:
            assert not seen_false, f"Viable well {w['well_id']} ranked after below-floor toxic well"


def test_zwitterions_sol_residue_collision_and_cli_module_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gmx_bin = shutil.which("gmx") or ("/opt/homebrew/bin/gmx" if Path("/opt/homebrew/bin/gmx").is_file() else None)
    if gmx_bin is not None:
        from vcw.stage3_gromacs import prepare_3d_solvation_stage

        edge_cands = [
            {"catalog_id": "SOL", "chemical_name": "Betaine zwitterion", "canonical_smiles": "C[N+](C)(C)CC(=O)[O-]"},
            {"catalog_id": "ZW_PRO", "chemical_name": "L-Proline zwitterion", "canonical_smiles": "O=C([O-])[C@@H]1CCC[NH2+]1"},
        ]
        s3_edge = prepare_3d_solvation_stage(edge_cands, run_gmx_solvate=True)
        for rec in s3_edge["records"]:
            d = tmp_path / f"gmx_edge_{rec['catalog_id']}"
            d.mkdir()
            (d / rec["gro_filename"]).write_text(rec["gro_content"], encoding="utf-8")
            (d / rec["itp_filename"]).write_text(rec["itp_content"], encoding="utf-8")
            (d / rec["top_filename"]).write_text(rec["top_content"], encoding="utf-8")
            (d / "em.mdp").write_text(
                "integrator = steep\nemtol = 1000.0\nnsteps = 100\ncutoff-scheme = Verlet\n"
                "coulombtype = PME\nrcoulomb = 1.0\nrvdw = 1.0\npbc = xyz\n",
                encoding="utf-8",
            )
            g_em = subprocess.run(
                [gmx_bin, "grompp", "-f", "em.mdp", "-c", rec["gro_filename"], "-p", rec["top_filename"], "-o", "em.tpr"],
                cwd=d,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            assert g_em.returncode == 0, f"gmx grompp failed on {rec['catalog_id']}:\n{g_em.stderr}"
            assert "WARNING" not in (g_em.stderr + g_em.stdout)

    # CLI module entrypoints match FastAPI HTTP endpoints bit-for-bit on real PubChem + Hopkins benchmarks
    env = dict(os.environ)
    if VT2005_SIBLING_DIR.is_dir():
        env["VCW_VT2005_DIR"] = str(VT2005_SIBLING_DIR)
        monkeypatch.setenv("VCW_VT2005_DIR", str(VT2005_SIBLING_DIR))
    if ORCA_TEST_PROFILES_DIR.is_dir():
        env["VCW_ORCACOSMO_DIR"] = str(ORCA_TEST_PROFILES_DIR)
        monkeypatch.setenv("VCW_ORCACOSMO_DIR", str(ORCA_TEST_PROFILES_DIR))

    pubchem_path = REPO_ROOT / "data" / "pubchem_cryo_benchmark.csv"
    hopkins_path = REPO_ROOT / "data" / "hopkins2012_cwr_benchmark.csv"

    cli_s1 = json.loads(
        subprocess.run(
            [sys.executable, "-m", "vcw.stage1_curation", str(pubchem_path), "--json"],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        ).stdout
    )
    cli_s4 = json.loads(
        subprocess.run(
            [sys.executable, "-m", "vcw.pipeline_al", "--catalog", str(pubchem_path), "--plate", str(hopkins_path), "--json"],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout
    )

    ctx = make_isolated_app(tmp_path, monkeypatch, subdir="cli_parity_rt")
    client = TestClient(ctx.app, base_url="http://127.0.0.1:8765")

    web_s1 = client.post("/api/pipeline/stage1", json={"csv_text": pubchem_path.read_text(encoding="utf-8")}).json()
    web_s2 = client.post("/api/pipeline/stage2", json={"candidates": web_s1["candidates"]}).json()
    web_s4 = client.post(
        "/api/pipeline/stage4",
        json={
            "candidates": web_s1["candidates"],
            "solvation_records": web_s2["records"],
            "uploaded_plate_csv": hopkins_path.read_text(encoding="utf-8"),
        },
    ).json()

    assert cli_s1["summary"] == web_s1["summary"]
    assert cli_s4["cv_metrics"] == web_s4["cv_metrics"]
    assert [w["recipe_id"] for w in cli_s4["wells"]] == [w["recipe_id"] for w in web_s4["wells"]]
    assert [w["est_cwr_c_min"] for w in cli_s4["wells"]] == [w["est_cwr_c_min"] for w in web_s4["wells"]]



