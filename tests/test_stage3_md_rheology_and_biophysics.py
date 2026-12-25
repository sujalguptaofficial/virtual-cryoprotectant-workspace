# Copyright 2026 Sujal Gupta
# SPDX-License-Identifier: AGPL-3.0-only (see LICENSE)

"""Verification suite for Stage 3/4 rheology, Gordon-Taylor Tg, live GROMACS PME EM & 253.15 K cocktail NPT, Kleinhans 2P cell volume, and UD-2017 COSMO-SAC."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.conftest import EXTERNAL_LOCAL_PATH_HEX, REPO_ROOT, VT2005_SIBLING_DIR, decode_hex_tokens, make_isolated_app
from vcw import cosmo_sac
from vcw.pipeline_al import (
    compute_recipe_osmotic_metrics,
    estimate_critical_warming_rate,
    simulate_cell_osmotic_excursion,
)
from vcw.pipeline_chem import (
    compute_mixture_rheology_and_tg,
    compute_solute_rheology_and_tg,
    evaluate_solvation_stage,
)


def test_pure_and_aqueous_rheology_and_gordon_taylor_tg_literature_benchmarks() -> None:
    # 1. Supercooled pure water baseline (Dehaoui, Issenmann & Caupin, PNAS 2015: 0.89 mPa.s at 25 C, 4.33 mPa.s at -20 C)
    pure_w = compute_mixture_rheology_and_tg([], 100.0)
    assert pure_w["est_viscosity_298k_mpas"] == 0.89
    assert abs(pure_w["est_viscosity_253k_mpas"] - 4.33) <= 0.15
    assert abs(pure_w["est_tg_c"] - (-137.2)) <= 0.2
    assert pure_w["viscosity_tier"] == "low"

    # 2. Aqueous DMSO anchors (Cowie & Toporowski 1961; maximum is near x_DMSO ~ 0.33, ~68 wt%; 40/50 wt% marked approximate)
    dmso_sol = compute_solute_rheology_and_tg("CS(C)=O")
    dmso_50 = compute_mixture_rheology_and_tg([("CS(C)=O", 50.0)], 50.0)
    assert dmso_sol["pure_viscosity_298k_mpas"] == 1.99
    assert dmso_50["est_viscosity_298k_mpas"] > dmso_sol["pure_viscosity_298k_mpas"]
    assert dmso_50["est_viscosity_298k_mpas"] == 3.75
    assert "approximate" in dmso_sol["rheology_source"].lower()
    assert "68 wt%" in dmso_sol["rheology_source"]

    # 3. Chemical viscosity tier ordering, Segur & Oberstar 25 C glycerol interpolation (3.18 mPa.s), sulfolane solid at 25 C
    form_sol = compute_solute_rheology_and_tg("NC=O")
    pg_sol = compute_solute_rheology_and_tg("CC(O)CO")
    gly_sol = compute_solute_rheology_and_tg("OCC(O)CO")
    sulfo_sol = compute_solute_rheology_and_tg("O=S1(=O)CCCC1")
    assert form_sol["viscosity_tier"] == "low"
    assert dmso_sol["viscosity_tier"] == "moderate"
    assert pg_sol["viscosity_tier"] == "high"
    assert gly_sol["viscosity_tier"] == "very_high"
    assert gly_sol["pure_viscosity_298k_mpas"] == 934.0
    assert gly_sol["aq_viscosity_40wt_298k_mpas"] == 3.18
    assert sulfo_sol["pure_state_298k"] == "crystalline_solid"
    assert sulfo_sol["pure_viscosity_298k_mpas"] is None

    # Monotone PCHIP interpolation never overshoots maximum anchor across [0, 1]
    from vcw.stage3_gromacs import WATER_VISCOSITY_298K_MPAS, _binary_aq_viscosity_298k, _solute_rheology_params

    for smi_chk in ("COCCO", "CNC=O", "CN(C)C=O", "CC(=O)N(C)C", "CN1CCCC1=O"):
        _, _, e40, e50, e100, _, _, _ = _solute_rheology_params(smi_chk)
        max_anchor = max(WATER_VISCOSITY_298K_MPAS, e40, e50, e100)
        for step_i in range(101):
            assert _binary_aq_viscosity_298k(smi_chk, step_i / 100.0) <= max_anchor + 1e-9

    # 4. Crystalline disaccharides report pure_viscosity_298k_mpas=None and match Chen et al. (2000) Gordon-Taylor Tg
    tre_smi = "OC[C@H]1O[C@H](O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O"
    tre_sol = compute_solute_rheology_and_tg(tre_smi)
    assert tre_sol["pure_state_298k"] == "crystalline_solid"
    assert tre_sol["pure_viscosity_298k_mpas"] is None
    assert abs(tre_sol["tg_40wt_c"] - (-106.0)) <= 4.5
    tre_80 = compute_mixture_rheology_and_tg([(tre_smi, 80.0)], 20.0)
    assert abs(tre_80["est_tg_c"] - (-28.0)) <= 4.5

    # 5. Multi-component organ vitrification benchmarks (Baudot & Odagescu, Cryobiology 2004: VS55 Tg = -123 C, DP6 Tg = -129 C)
    vs55 = compute_mixture_rheology_and_tg([("CS(C)=O", 24.2), ("NC=O", 14.0), ("CC(O)CO", 16.8)], 45.0)
    dp6 = compute_mixture_rheology_and_tg([("CS(C)=O", 23.4), ("CC(O)CO", 18.0)], 58.6)
    assert abs(vs55["est_tg_c"] - (-123.0)) <= 4.0
    assert abs(dp6["est_tg_c"] - (-129.0)) <= 2.5
    assert vs55["est_viscosity_253k_mpas"] > vs55["est_viscosity_298k_mpas"] * 4.0

    # 6. Unseen chemical structure falls back deterministically via RDKit H-bond/MW estimators
    novel = compute_solute_rheology_and_tg("OCC(OC)CO")
    assert novel["aq_viscosity_40wt_298k_mpas"] > 1.2
    assert -150.0 <= novel["tg_pure_c"] <= 100.0


def test_stage3_live_gromacs_pme_em_interaction_energy_and_sanitized_terminal_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gmx_bin = shutil.which("gmx") or ("/opt/homebrew/bin/gmx" if Path("/opt/homebrew/bin/gmx").is_file() else None)
    if gmx_bin is None:
        pytest.skip("gmx executable not installed")

    ctx = make_isolated_app(tmp_path, monkeypatch)
    client = TestClient(ctx.app, base_url="http://127.0.0.1:8765")

    cands = [
        {"catalog_id": "C1", "chemical_name": "Dimethyl sulfoxide", "canonical_smiles": "CS(C)=O"},
        {"catalog_id": "C2", "chemical_name": "Formamide", "canonical_smiles": "NC=O"},
        {"catalog_id": "C3", "chemical_name": "Glycerol", "canonical_smiles": "OCC(O)CO"},
        {
            "catalog_id": "C4",
            "chemical_name": "D-(+)-Trehalose",
            "canonical_smiles": "OC[C@H]1O[C@H](O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O",
        },
    ]
    res = client.post("/api/pipeline/stage3", json={"candidates": cands, "run_gmx_solvate": True})
    assert res.status_code == 200
    body = res.json()
    assert "gmx_binary" not in body
    assert body["summary"]["gmx_em_count"] == 4
    by_id = {r["catalog_id"]: r for r in body["records"]}

    forbidden_paths = decode_hex_tokens(EXTERNAL_LOCAL_PATH_HEX)
    for cid, rec in by_id.items():
        assert rec["gmx_solvated"] is True
        assert rec["gmx_em_converged"] is True
        assert rec["gmx_em_potential_kj_mol"] is not None and rec["gmx_em_potential_kj_mol"] < -20000.0
        assert rec["gmx_solute_water_interaction_kj_mol"] is not None and rec["gmx_solute_water_interaction_kj_mol"] < -20.0
        assert rec["gmx_em_snapshot_solute_water_sr_kj_mol"] == rec["gmx_solute_water_interaction_kj_mol"]
        assert "MMFF94-derived 12-6 approximation" in rec["force_field_note"]
        assert "MMFF94-derived 12-6 approximation" in rec["itp_content"]
        assert rec["gmx_solute_water_coul_kj_mol"] is not None
        assert rec["gmx_solute_water_lj_kj_mol"] is not None
        assert rec["gmx_box_density_g_l"] is not None and 900.0 <= rec["gmx_box_density_g_l"] <= 1150.0
        log_txt = rec["gmx_terminal_log"]
        assert isinstance(log_txt, str) and len(log_txt) > 300
        assert "Steepest Descents" in log_txt
        assert "EM-snapshot solute-water real-space" in log_txt
        assert "Coul-SR" in log_txt and "-SOL" in log_txt
        en_section = log_txt.split("=== gmx energy", 1)[-1]
        assert "Average" not in en_section
        # Exact parity between gmx solvate solvent count in log and retained periodic 4-site waters
        m_sol = re.search(r"Number of solvent molecules:\s*(\d+)", log_txt)
        assert m_sol is not None and int(m_sol.group(1)) == rec["water_molecules_in_box"]
        for tok in forbidden_paths:
            assert tok not in log_txt.lower(), f"Host path leaked in {cid} GROMACS log"
        assert "/private/var/" not in log_txt


def test_stage3_concentrated_cocktail_253k_npt_edge_cases_and_remote_tunnel_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = make_isolated_app(tmp_path, monkeypatch, share_mode=True)
    client = TestClient(ctx.app, base_url="http://127.0.0.1:8765")

    forbidden_paths = decode_hex_tokens(EXTERNAL_LOCAL_PATH_HEX)
    gmx_bin = shutil.which("gmx") or ("/opt/homebrew/bin/gmx" if Path("/opt/homebrew/bin/gmx").is_file() else None)
    if gmx_bin is not None:
        # 1. Default UI box_nm=2.6 preset must pack bulky D-(+)-Trehalose first so sugar count > 0 and wt% matches
        r_md = client.post(
            "/api/pipeline/stage3/cocktail-md",
            json={
                "penetrating_cpa_name": "Dimethyl sulfoxide",
                "penetrating_cpa_smiles": "CS(C)=O",
                "penetrating_cpa_pct": 24.0,
                "amide_modulator_name": "Formamide",
                "amide_modulator_smiles": "NC=O",
                "amide_modulator_pct": 14.0,
                "extracellular_sugar_name": "D-(+)-Trehalose",
                "extracellular_sugar_pct": 6.0,
                "water_pct": 56.0,
                "box_nm": 2.6,
                "temp_k": 233.15,
                "npt_steps": 100,
                "run_gmx_md": True,
            },
        )
        assert r_md.status_code == 200
        md = r_md.json()
        assert md["status"] in {"gmx_md_completed", "gmx_md_completed_em_not_converged"}
        assert isinstance(md["em_converged"], bool)
        assert isinstance(md["em_steps"], int) and md["em_steps"] > 0
        assert "not equilibrated" in md["density_note"]
        assert "npt_density_drift_kg_m3" in md
        assert md["npt_pressure_bar"] is not None
        assert md["npt_temp_k"] is not None
        assert md["gmx_md_executed"] is True
        assert md["temperature_k"] == 233.15
        assert md["molecule_counts"]["D-(+)-Trehalose"] >= 2
        assert abs(md["actual_box_wt_pct"]["D-(+)-Trehalose"] - 6.0) <= 2.5
        assert abs(md["actual_box_wt_pct"]["TIP4P/Ice H2O"] - 56.0) <= 4.0
        assert md["total_solute_molecules"] >= 15
        assert md["water_molecules_in_box"] >= 80
        assert md["npt_density_kg_m3"] is not None and 880.0 <= md["npt_density_kg_m3"] <= 1300.0
        assert md["npt_temperature_k"] is not None and 200.0 <= md["npt_temperature_k"] <= 265.0
        assert md["viewer_3d"]["is_cocktail"] is True
        for tok in forbidden_paths:
            assert tok not in md["gmx_terminal_log"].lower()

        # 2. Extreme steric crowding: 75 wt% D-Raffinose in a 2.0 nm box scales water stoichiometrically without diluting
        raff_smi = "OC[C@H]1O[C@H](OC[C@H]2O[C@H](O[C@]3(CO)O[C@H](CO)[C@@H](O)[C@@H]3O)[C@H](O)[C@@H](O)[C@@H]2O)[C@H](O)[C@@H](O)[C@H]1O"
        r_crowd = client.post(
            "/api/pipeline/stage3/cocktail-md",
            json={
                "penetrating_cpa_name": "None",
                "penetrating_cpa_pct": 0.0,
                "amide_modulator_name": "None",
                "amide_modulator_pct": 0.0,
                "extracellular_sugar_name": "D-Raffinose",
                "extracellular_sugar_smiles": raff_smi,
                "extracellular_sugar_pct": 75.0,
                "water_pct": 25.0,
                "box_nm": 2.0,
                "npt_steps": 60,
                "run_gmx_md": True,
            },
        )
        assert r_crowd.status_code == 200
        md_crowd = r_crowd.json()
        assert md_crowd["status"] in {"gmx_md_completed", "gmx_md_completed_em_not_converged"}
        assert isinstance(md_crowd["em_converged"], bool)
        assert md_crowd["molecule_counts"]["D-Raffinose"] >= 5
        assert md_crowd["actual_box_wt_pct"]["D-Raffinose"] >= 68.0

    # Boundary & validation errors: mass-balance mismatch, zero solutes, duplicate solute, invalid SMILES
    assert (
        client.post(
            "/api/pipeline/stage3/cocktail-md",
            json={"penetrating_cpa_name": "DMSO", "penetrating_cpa_pct": 65.0, "amide_modulator_name": "Formamide", "amide_modulator_pct": 50.0, "water_pct": 10.0, "run_gmx_md": False},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/pipeline/stage3/cocktail-md",
            json={"penetrating_cpa_pct": 0.0, "amide_modulator_pct": 0.0, "extracellular_sugar_pct": 0.0, "water_pct": 100.0, "run_gmx_md": False},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/pipeline/stage3/cocktail-md",
            json={"penetrating_cpa_name": "Formamide", "penetrating_cpa_smiles": "NC=O", "penetrating_cpa_pct": 20.0, "amide_modulator_name": "Formamide", "amide_modulator_smiles": "NC=O", "amide_modulator_pct": 15.0, "run_gmx_md": False},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/pipeline/stage3/cocktail-md",
            json={"penetrating_cpa_name": "Bad", "penetrating_cpa_smiles": "(((", "penetrating_cpa_pct": 25.0, "run_gmx_md": False},
        ).status_code
        == 422
    )

    # Remote tunnel (--share): live GROMACS cocktail MD is blocked with 403 MD_LOCAL_ONLY, while pre-MD lattice works cleanly
    tunnel_client = TestClient(ctx.app, base_url="https://demo.trycloudflare.com")
    tunnel_hdrs = {
        "X-Forwarded-For": "203.0.113.55",
        "X-Forwarded-Proto": "https",
        "Host": "demo.trycloudflare.com",
        "Origin": "https://demo.trycloudflare.com",
    }
    r_remote_block = tunnel_client.post(
        "/api/pipeline/stage3/cocktail-md",
        json={"penetrating_cpa_name": "Dimethyl sulfoxide", "penetrating_cpa_pct": 30.0, "run_gmx_md": True},
        headers=tunnel_hdrs,
    )
    assert r_remote_block.status_code == 403
    assert r_remote_block.json()["detail"] == "MD_LOCAL_ONLY"

    r_remote_lattice = tunnel_client.post(
        "/api/pipeline/stage3/cocktail-md",
        json={"penetrating_cpa_name": "Dimethyl sulfoxide", "penetrating_cpa_pct": 30.0, "amide_modulator_name": "Formamide", "amide_modulator_pct": 15.0, "run_gmx_md": False},
        headers=tunnel_hdrs,
    )
    assert r_remote_lattice.status_code == 200
    assert r_remote_lattice.json()["status"] == "pre_md_box_prepared"
    for tok in forbidden_paths:
        assert tok not in r_remote_lattice.text.lower()


def test_kleinhans_2p_cell_osmotic_excursion_and_ud2017_inchikey_solvation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Pure water boundary condition
    ex_w = simulate_cell_osmotic_excursion({"water_pct": 100.0})
    assert ex_w["cell_vmin_1step_ratio"] == 1.0
    assert ex_w["cell_vmin_protocol_ratio"] == 1.0
    assert ex_w["cell_vmax_washout_ratio"] == 1.0
    assert ex_w["osmotic_safety_verdict"] == "safe"

    # 2. 10 wt% DMSO slow-freeze cryomedium is safe for direct 1-step loading
    dmso_10 = {"penetrating_cpa_smiles": "CS(C)=O", "penetrating_cpa_pct": 10.0, "water_pct": 90.0}
    ex_d10 = simulate_cell_osmotic_excursion(dmso_10)
    _, _, prot_d10 = compute_recipe_osmotic_metrics(dmso_10)
    assert prot_d10 == "1-step"
    assert ex_d10["cell_vmin_1step_ratio"] >= 0.58
    assert ex_d10["cell_vmax_washout_ratio"] <= 1.35
    assert ex_d10["osmotic_safety_verdict"] == "safe"

    # 3. Slow-permeating 35 wt% Glycerol (Ps = 0.32e-3 cm/min) shrinks harder in 2-step (< 0.55) and escalates to 3-step ramp
    gly_35 = {"penetrating_cpa_smiles": "OCC(O)CO", "penetrating_cpa_pct": 35.0, "water_pct": 65.0}
    eg_25 = {"penetrating_cpa_smiles": "OCCO", "penetrating_cpa_pct": 25.0, "water_pct": 75.0}
    ex_gly = simulate_cell_osmotic_excursion(gly_35)
    _, pen_m_gly, prot_gly = compute_recipe_osmotic_metrics(gly_35)
    _, _, prot_eg = compute_recipe_osmotic_metrics(eg_25)
    assert pen_m_gly < 7.5  # Old naive molality cutoff would have stopped at 2-step
    assert ex_gly["cell_vmin_2step_ratio"] < 0.55
    assert prot_gly == "3-step ramp"
    assert prot_eg == "2-step"

    # Concentrated multi-solute recipe keeps recommended_protocol, loading_protocol, and cell_vmin_protocol_ratio synced
    tre_glass_row = {
        "penetrating_cpa_smiles": "CS(C)=O",
        "penetrating_cpa_pct": 24.0,
        "amide_modulator_smiles": "NC=O",
        "amide_modulator_pct": 14.0,
        "extracellular_sugar_smiles": "OC[C@H]1O[C@H](O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O",
        "extracellular_sugar_pct": 6.0,
        "water_pct": 56.0,
    }
    ex_tg = simulate_cell_osmotic_excursion(tre_glass_row)
    _, _, prot_tg = compute_recipe_osmotic_metrics(tre_glass_row)
    assert prot_tg == "3-step ramp"
    assert ex_tg["recommended_protocol"] == prot_tg
    assert ex_tg["cell_vmin_protocol_ratio"] == ex_tg["cell_vmin_3step_ratio"]

    # 4. CWR range gating: unfitted solutes and out-of-range concentrations return None; fitted mixtures are labeled uncalibrated
    tre_smi = "OC[C@H]1O[C@H](O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O"
    cwr_unfitted, risk_unfitted, note_unfitted = estimate_critical_warming_rate(
        {
            "penetrating_cpa_smiles": "CS(C)=O",
            "penetrating_cpa_pct": 26.0,
            "amide_modulator_smiles": "NC=O",
            "amide_modulator_pct": 13.0,
            "extracellular_sugar_smiles": tre_smi,
            "extracellular_sugar_pct": 8.0,
            "water_pct": 53.0,
        }
    )
    assert cwr_unfitted is None and risk_unfitted == "unknown"
    assert "Outside fitted Hopkins 2012" in note_unfitted

    cwr_low_dmso, risk_low_dmso, _ = estimate_critical_warming_rate(
        {
            "penetrating_cpa_smiles": "CS(C)=O",
            "penetrating_cpa_pct": 26.0,
            "water_pct": 74.0,
        }
    )
    assert cwr_low_dmso is None and risk_low_dmso == "unknown"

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

    # 5. UD-2017 InChIKey COSMO-SAC profile resolves Urea (PC_018) when UD/sigma is installed alongside VT-2005
    ud_dir = cosmo_sac.resolve_ud_sigma_dir(VT2005_SIBLING_DIR) if VT2005_SIBLING_DIR.is_dir() else None
    if ud_dir is not None:
        monkeypatch.setenv("VCW_VT2005_DIR", str(VT2005_SIBLING_DIR))
        monkeypatch.setenv("VCW_ORCACOSMO_DIR", "off")
        s2_ud = evaluate_solvation_stage(
            [
                {"catalog_id": "PC_018", "chemical_name": "Urea", "canonical_smiles": "NC(N)=O"},
                {
                    "catalog_id": "PC_023",
                    "chemical_name": "Sucrose",
                    "canonical_smiles": "OC[C@H]1O[C@H](O[C@]2(CO)O[C@H](CO)[C@@H](O)[C@@H]2O)[C@H](O)[C@@H](O)[C@@H]1O",
                },
            ]
        )
        rec_by_id = {r["catalog_id"]: r for r in s2_ud["records"]}
        assert rec_by_id["PC_018"]["cosmo_sac_ln_gamma_253k"] is not None
        assert "XSQUKJJJFZCRTK-UHFFFAOYSA-N.sigma" in (rec_by_id["PC_018"]["profile_source"] or "")
        # Non-volatile Sucrose has neither VT-2005 nor UD-2017 gas-phase profile, so it stays honestly pending_external_qc
        assert rec_by_id["PC_023"]["status"] == "pending_external_qc"
        assert rec_by_id["PC_023"]["cosmo_sac_ln_gamma_253k"] is None
        assert "CPCM" in rec_by_id["PC_023"]["orca_inp_content"]


def test_frontend_stage3_cocktail_and_viscosity_vm_flow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    node_bin = shutil.which("node")
    if node_bin is None:
        pytest.skip("node not installed")

    ctx = make_isolated_app(tmp_path, monkeypatch)
    client = TestClient(ctx.app, base_url="http://127.0.0.1:8765")

    r_static = client.get("/static/app.js")
    assert r_static.status_code == 200
    assert "no-cache" in r_static.headers.get("Cache-Control", "")

    demo = client.get("/api/demo-data").json()
    sys_status = client.get("/api/system/status").json()
    s1 = client.post("/api/pipeline/stage1", json={"csv_text": demo["demo_vendor_catalog_csv"]}).json()
    s2 = client.post("/api/pipeline/stage2", json={"candidates": s1["candidates"]}).json()
    s3 = client.post("/api/pipeline/stage3", json={"candidates": s1["candidates"][:3], "run_gmx_solvate": False}).json()
    # Inject representative PME Coul-SR and LJ-SR terms on record 0 to verify frontend tooltip field binding
    s3["records"][0]["gmx_solute_water_interaction_kj_mol"] = -47.4
    s3["records"][0]["gmx_solute_water_coul_kj_mol"] = -31.2
    s3["records"][0]["gmx_solute_water_lj_kj_mol"] = -16.2
    s3["records"][0]["gmx_em_potential_kj_mol"] = -48905.7
    ck = client.post(
        "/api/pipeline/stage3/cocktail-md",
        json={
            "penetrating_cpa_name": "Dimethyl sulfoxide",
            "penetrating_cpa_pct": 24.0,
            "amide_modulator_name": "Formamide",
            "amide_modulator_pct": 14.0,
            "extracellular_sugar_name": "D-(+)-Trehalose",
            "extracellular_sugar_pct": 6.0,
            "run_gmx_md": False,
        },
    ).json()
    s4 = client.post("/api/pipeline/stage4", json={"candidates": s1["candidates"], "solvation_records": s2["records"]}).json()

    payload_file = tmp_path / "s3_vm_payloads.json"
    payload_file.write_text(
        json.dumps({"sys_status": sys_status, "demo": demo, "s1": s1, "s2": s2, "s3": s3, "ck": ck, "s4": s4}),
        encoding="utf-8",
    )

    vm_script = """
    const fs = require("fs");
    const vm = require("vm");
    const payloads = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
    const html = fs.readFileSync("vcw/static/index.html", "utf8");
    const js = fs.readFileSync("vcw/static/app.js", "utf8");
    const elements = {};
    const listeners = {};
    function makeEl(id) {
      return {
        id, value: "", textContent: "", innerHTML: "", className: "", title: "",
        hidden: id.endsWith("-modal") || id === "code-drawer",
        disabled: false, checked: false, files: [], style: {}, attrs: {}, children: [],
        get firstChild() { return this.children[0] || null; },
        classList: { _s: new Set(), add(c){this._s.add(c);}, remove(c){this._s.delete(c);}, toggle(c,f){if(f===undefined){this._s.has(c)?this._s.delete(c):this._s.add(c);}else if(f)this._s.add(c);else this._s.delete(c);}, contains(c){return this._s.has(c);} },
        setAttribute(k, v) { this.attrs[k] = String(v); },
        getAttribute(k) { return this.attrs[k] || ""; },
        removeAttribute(k) { delete this.attrs[k]; },
        appendChild(ch) { this.children.push(ch); return ch; },
        removeChild(ch) { const i = this.children.indexOf(ch); if (i >= 0) this.children.splice(i, 1); return ch; },
        remove() {},
        click() { const fn = listeners[this.id + ":click"]; if (fn) return fn({ preventDefault(){}, stopPropagation(){}, target: this }); },
        addEventListener(ev, fn) { listeners[this.id + ":" + ev] = fn; },
        getBoundingClientRect() { return { left: 0, top: 0, width: 880, height: 380 }; },
        setPointerCapture() {},
        getContext() {
          const noop = () => {};
          return {
            setTransform: noop, clearRect: noop, fillRect: noop, beginPath: noop, moveTo: noop,
            lineTo: noop, stroke: noop, fill: noop, arc: noop, save: noop, restore: noop,
            translate: noop, rotate: noop, setLineDash: noop, fillText: noop, closePath: noop,
            createRadialGradient: () => ({ addColorStop: noop })
          };
        }
      };
    }
    for (const m of html.matchAll(/\\bid="([^"]+)"/g)) elements[m[1]] = makeEl(m[1]);
    elements["s1-max-pen-mw"].value = "180.0";
    elements["s1-max-logp"].value = "0.5";
    elements["s1-min-hbonds"].value = "1";
    elements["s1-max-extra-mw"].value = "600.0";
    elements["s3-ck-cpa-pct"].value = "24.0";
    elements["s3-ck-amide-pct"].value = "14.0";
    elements["s3-ck-sugar-pct"].value = "6.0";
    const viscMetricBtn = makeEl("metric-visc");
    viscMetricBtn.setAttribute("data-plate-metric", "viscosity");

    const sandbox = {
      console, Math, Number, String, Boolean, Array, Object, Promise, Error, Set, Map, JSON, parseFloat, parseInt, isFinite,
      setTimeout: () => 1, clearTimeout: () => {}, setInterval: () => 1, clearInterval: () => {}, requestAnimationFrame: () => 1,
      DOMParser: function() { return { parseFromString: () => ({ querySelector: () => null, querySelectorAll: () => [] }) }; },
      XMLSerializer: function() { return { serializeToString: () => "<svg/>" }; },
      FormData: function(){}, Blob: function(){}, URL: { createObjectURL: () => "blob:1", revokeObjectURL: () => {} },
      navigator: { clipboard: { writeText: async () => {} } },
      fetch: async (url) => {
        let data = {};
        if (url.includes("/api/system/status")) data = payloads.sys_status;
        else if (url.includes("/api/demo-data")) data = payloads.demo;
        else if (url.includes("/api/pipeline/stage1")) data = payloads.s1;
        else if (url.includes("/api/pipeline/stage2")) data = payloads.s2;
        else if (url.includes("/api/pipeline/stage3/cocktail-md")) data = payloads.ck;
        else if (url.includes("/api/pipeline/stage3")) data = payloads.s3;
        else if (url.includes("/api/pipeline/stage4")) data = payloads.s4;
        return { ok: true, status: 200, headers: { get: () => "application/json" }, json: async () => data };
      },
      document: {
        readyState: "complete", hidden: false, documentElement: makeEl("html"), body: makeEl("body"),
        getElementById(id) { if (!elements[id]) elements[id] = makeEl(id); return elements[id]; },
        createElement: (t) => makeEl(t), createElementNS: (_ns, t) => makeEl(t),
        querySelector: () => null,
        querySelectorAll: (sel) => sel === "[data-plate-metric]" ? [viscMetricBtn] : [],
        addEventListener: () => {}
      },
      window: { devicePixelRatio: 1, innerWidth: 1440, innerHeight: 900, scrollTo: () => {}, matchMedia: () => ({ matches: true }), addEventListener: () => {} }
    };
    vm.runInNewContext(js, sandbox);
    (async () => {
      await new Promise((r) => setImmediate(r));
      await new Promise((r) => setImmediate(r));
      await elements["btn-run-stage1"].click();
      await elements["btn-run-stage3"].click();
      if (!elements["status-banner"].textContent.includes("Please execute Stage 2 first")) process.exit(21);
      await elements["btn-run-stage2"].click();
      await elements["btn-run-stage3"].click();
      if (!elements["stage3-table-body"].innerHTML.includes("mPa.s")) process.exit(11);
      if (!elements["stage3-table-body"].innerHTML.includes("Coul-SR = -31.2 kJ/mol, LJ-SR = -16.2 kJ/mol")) process.exit(20);
      if (!elements["s3-m-visc"].textContent.includes("mPa.s")) process.exit(12);

      // Inspector tab switching shows .itp force field content
      listeners["s3-inspector-tabs:click"]({ target: { closest: () => ({ getAttribute: () => "itp" }) } });
      if (!elements["s3-gmx-log-pre"].textContent.includes("[ atoms ]")) process.exit(13);

      // Concentrated cocktail simulation populates recipe viscosity, Tg, molecule counts, and 3D cocktail view
      await elements["btn-run-cocktail-md"].click();
      if (!elements["s3-ck-visc"].textContent.includes("mPa.s")) process.exit(14);
      if (!elements["s3-ck-tg"].textContent.includes("C")) process.exit(15);
      if (!elements["s3-viewer-title"].textContent.includes("253.15 K concentrated cocktail")) process.exit(16);

      // Stage 4 renders cell volume 2P bounds, viscosity & Tg, and supports Viscosity plate color mode
      await elements["btn-run-stage4"].click();
      if (!elements["pred-cellvol"].innerHTML.includes("V0")) process.exit(17);
      if (!elements["pred-viscosity"].innerHTML.includes("mPa.s")) process.exit(18);
      viscMetricBtn.click();
      if (!elements["plate-scale-caption"].textContent.includes("dynamic viscosity")) process.exit(19);
    })().catch((e) => { console.error(e); process.exit(1); });
    """
    runner_file = tmp_path / "s3_vm_runner.js"
    runner_file.write_text(vm_script, encoding="utf-8")
    proc = subprocess.run(
        [node_bin, str(runner_file), str(payload_file)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"Stage 3/4 viscosity & cocktail VM test failed ({proc.returncode}):\n{proc.stderr}"


def test_lightweight_console_bars_and_cocktail_thermal_viewer_dropdown_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    html_text = (REPO_ROOT / "vcw" / "static" / "index.html").read_text(encoding="utf-8")
    js_text = (REPO_ROOT / "vcw" / "static" / "app.js").read_text(encoding="utf-8")

    # 1. Every <details> across Stages 1 to 4 is collapsed by default (no 'open' attribute), and 'Uncut' is removed
    expected_details_ids = (
        "stage1-quarantine-details",
        "stage1-console-details",
        "stage2-console-details",
        "stage3-gmx-log-details",
        "stage4-calibration-details",
        "stage4-cv-details",
        "stage4-console-details",
    )
    for det_id in expected_details_ids:
        det_match = re.search(rf'<details[^>]+id="{det_id}"[^>]*>', html_text)
        assert det_match is not None, f"Missing <details id='{det_id}'>"
        assert not re.search(r"\bopen\b", det_match.group(0)), f"{det_id} must stay collapsed until clicked"

    assert "uncut" not in html_text.lower()
    assert "uncut" not in js_text.lower()
    assert '<span id="s3-log-title">GROMACS console output</span>' in html_text

    # 2. Backend console_log across Stages 1, 2, 4, and custom mix contains real engine diagnostics and zero host paths
    ctx = make_isolated_app(tmp_path, monkeypatch)
    client = TestClient(ctx.app, base_url="http://127.0.0.1:8765")
    forbidden_paths = decode_hex_tokens(EXTERNAL_LOCAL_PATH_HEX)

    demo = client.get("/api/demo-data").json()
    s1 = client.post("/api/pipeline/stage1", json={"csv_text": demo["demo_vendor_catalog_csv"]}).json()
    assert "=== Stage 1: RDKit catalog curation" in s1["console_log"]
    assert "[RETAINED]" in s1["console_log"]
    assert "[QUARANTINED]" in s1["console_log"]

    s2 = client.post("/api/pipeline/stage2", json={"candidates": s1["candidates"]}).json()
    assert "=== Stage 2: continuum solvation thermodynamics ===" in s2["console_log"]
    assert "[SOLVED]" in s2["console_log"]
    assert "Ternary cocktail solvation" in s2["console_log"]

    s4 = client.post(
        "/api/pipeline/stage4",
        json={"candidates": s1["candidates"], "solvation_records": s2["records"]},
    ).json()
    assert "[Stage 4] LightGBM " in s4["console_log"]
    assert "96-well plate layout: 96 wells" in s4["console_log"]
    assert "oof_roc_auc=" in s4["console_log"] and "oof_brier=" in s4["console_log"]
    assert "unavailable (None)" not in s4["console_log"]

    s4_custom = client.post(
        "/api/pipeline/stage4/score-mix",
        json={
            "penetrating_cpa_name": "Dimethyl sulfoxide",
            "penetrating_cpa_pct": 24.0,
            "amide_modulator_name": "Formamide",
            "amide_modulator_pct": 14.0,
            "extracellular_sugar_name": "D-(+)-Trehalose",
            "extracellular_sugar_pct": 6.0,
            "candidates": s1["candidates"],
            "solvation_records": s2["records"],
        },
    ).json()
    assert "[Stage 4 Custom Mix]" in s4_custom["console_log"]

    for log_blob in (s1["console_log"], s2["console_log"], s4["console_log"], s4_custom["console_log"]):
        for tok in forbidden_paths:
            assert tok not in log_blob.lower()

    # 3. 3D cocktail viewer round-robin sampling & PBC unwrapping: Low-viscosity amide mix shows BOTH CPA and amide
    r_amide_mix = client.post(
        "/api/pipeline/stage3/cocktail-md",
        json={
            "penetrating_cpa_name": "Ethylene glycol",
            "penetrating_cpa_smiles": "OCCO",
            "penetrating_cpa_pct": 30.0,
            "amide_modulator_name": "Formamide",
            "amide_modulator_smiles": "NC=O",
            "amide_modulator_pct": 18.0,
            "extracellular_sugar_name": "None",
            "extracellular_sugar_pct": 0.0,
            "water_pct": 52.0,
            "box_nm": 2.6,
            "run_gmx_md": False,
        },
    )
    assert r_amide_mix.status_code == 200
    ck_amide = r_amide_mix.json()
    sol_atoms = ck_amide["viewer_3d"]["solute_atoms"]
    sol_bonds = ck_amide["viewer_3d"]["solute_bonds"]
    role_counts: dict[str, int] = {}
    for atom_row in sol_atoms:
        role_tag = str(atom_row[5])
        role_counts[role_tag] = role_counts.get(role_tag, 0) + 1
    assert role_counts.get("penetrating_cpa", 0) >= 60
    assert role_counts.get("amide_modulator", 0) >= 60
    for a_idx, b_idx, _order in sol_bonds:
        dx = sol_atoms[a_idx][1] - sol_atoms[b_idx][1]
        dy = sol_atoms[a_idx][2] - sol_atoms[b_idx][2]
        dz = sol_atoms[a_idx][3] - sol_atoms[b_idx][3]
        assert math.sqrt(dx * dx + dy * dy + dz * dz) < 2.15

    # 4. Live GROMACS 253.15 K NVT+NPT thermal & density convergence on default Trehalose-stabilized glass preset
    gmx_bin = shutil.which("gmx") or ("/opt/homebrew/bin/gmx" if Path("/opt/homebrew/bin/gmx").is_file() else None)
    if gmx_bin is not None:
        r_tre_253 = client.post(
            "/api/pipeline/stage3/cocktail-md",
            json={
                "penetrating_cpa_name": "Dimethyl sulfoxide",
                "penetrating_cpa_smiles": "CS(C)=O",
                "penetrating_cpa_pct": 24.0,
                "amide_modulator_name": "Formamide",
                "amide_modulator_smiles": "NC=O",
                "amide_modulator_pct": 14.0,
                "extracellular_sugar_name": "D-(+)-Trehalose",
                "extracellular_sugar_pct": 6.0,
                "water_pct": 56.0,
                "box_nm": 2.6,
                "temp_k": 253.15,
                "npt_steps": 250,
                "run_gmx_md": True,
            },
        )
        assert r_tre_253.status_code == 200
        md_253 = r_tre_253.json()
        assert md_253["gmx_md_executed"] is True
        assert md_253["npt_temperature_k"] is not None
        assert 235.0 <= md_253["npt_temperature_k"] <= 270.0
        assert md_253["npt_density_kg_m3"] is not None
        assert 1000.0 <= md_253["npt_density_kg_m3"] <= 1260.0
        assert "=== gmx mdrun -deffnm nvt" in md_253["gmx_terminal_log"]
        assert "=== gmx mdrun -deffnm npt" in md_253["gmx_terminal_log"]
        assert "A. Bondi" in md_253["gmx_terminal_log"]
        assert "seamlessly" not in md_253["gmx_terminal_log"].lower()
        assert "[ atomtypes ]" in md_253["itp_content"] and "[ moleculetype ]" in md_253["itp_content"]
        assert abs(md_253["actual_box_wt_pct"]["TIP4P/Ice H2O"] - 56.0) <= 1.0
        for tok in forbidden_paths:
            assert tok not in md_253["gmx_terminal_log"].lower()

        # Preset 2 (Low-viscosity amide mix: 30% EG + 18% Formamide + 52% H2O) must equilibrate above pure water density
        r_amide_live = client.post(
            "/api/pipeline/stage3/cocktail-md",
            json={
                "penetrating_cpa_name": "Ethylene glycol",
                "penetrating_cpa_smiles": "OCCO",
                "penetrating_cpa_pct": 30.0,
                "amide_modulator_name": "Formamide",
                "amide_modulator_smiles": "NC=O",
                "amide_modulator_pct": 18.0,
                "extracellular_sugar_name": "None",
                "extracellular_sugar_pct": 0.0,
                "water_pct": 52.0,
                "box_nm": 2.6,
                "temp_k": 253.15,
                "npt_steps": 250,
                "run_gmx_md": True,
            },
        )
        assert r_amide_live.status_code == 200
        md_amide_live = r_amide_live.json()
        assert 235.0 <= md_amide_live["npt_temperature_k"] <= 270.0
        assert 1000.0 <= md_amide_live["npt_density_kg_m3"] <= 1260.0
        assert abs(md_amide_live["actual_box_wt_pct"]["Ethylene glycol"] - 30.0) <= 1.5
        assert abs(md_amide_live["actual_box_wt_pct"]["Formamide"] - 18.0) <= 1.5
        assert abs(md_amide_live["actual_box_wt_pct"]["TIP4P/Ice H2O"] - 52.0) <= 1.5

        # High-amide multi-solute recipe (20% EG + 45% Formamide + 10% Trehalose + 25% H2O) scales all species uniformly
        r_hi_amide = client.post(
            "/api/pipeline/stage3/cocktail-md",
            json={
                "penetrating_cpa_name": "Ethylene glycol",
                "penetrating_cpa_smiles": "OCCO",
                "penetrating_cpa_pct": 20.0,
                "amide_modulator_name": "Formamide",
                "amide_modulator_smiles": "NC=O",
                "amide_modulator_pct": 45.0,
                "extracellular_sugar_name": "D-(+)-Trehalose",
                "extracellular_sugar_pct": 10.0,
                "water_pct": 25.0,
                "box_nm": 2.6,
                "temp_k": 253.15,
                "npt_steps": 250,
                "run_gmx_md": True,
            },
        )
        assert r_hi_amide.status_code == 200
        md_hi_amide = r_hi_amide.json()
        assert abs(md_hi_amide["actual_box_wt_pct"]["Ethylene glycol"] - 20.0) <= 2.5
        assert abs(md_hi_amide["actual_box_wt_pct"]["Formamide"] - 45.0) <= 2.5
        assert abs(md_hi_amide["actual_box_wt_pct"]["D-(+)-Trehalose"] - 10.0) <= 2.5
        assert abs(md_hi_amide["actual_box_wt_pct"]["TIP4P/Ice H2O"] - 25.0) <= 2.5
        assert 1010.0 <= md_hi_amide["npt_density_kg_m3"] <= 1260.0
        # Verify single-solute live GROMACS log emits GROMACS's native Bondi (1964) van der Waals radii citation
        s3_live = client.post(
            "/api/pipeline/stage3",
            json={"candidates": s1["candidates"][:1], "run_gmx_solvate": True},
        ).json()
        assert "A. Bondi" in s3_live["records"][0]["gmx_terminal_log"]
        assert "van der Waals Volumes and Radii" in s3_live["records"][0]["gmx_terminal_log"]
        # Verify unwrapped intramolecular bonds after real GROMACS periodic boundary trajectories
        md_atoms = md_253["viewer_3d"]["solute_atoms"]
        for a_idx, b_idx, _order in md_253["viewer_3d"]["solute_bonds"]:
            dx = md_atoms[a_idx][1] - md_atoms[b_idx][1]
            dy = md_atoms[a_idx][2] - md_atoms[b_idx][2]
            dz = md_atoms[a_idx][3] - md_atoms[b_idx][3]
            assert math.sqrt(dx * dx + dy * dy + dz * dz) < 2.25

    # 5. Frontend Node VM check: Stage 1/2/3/4 console bars stay closed, populate logs, copy cleanly, and handle 'None' dropdown
    node_bin = shutil.which("node")
    if node_bin is not None:
        sys_status = client.get("/api/system/status").json()
        s3 = client.post("/api/pipeline/stage3", json={"candidates": s1["candidates"][:2], "run_gmx_solvate": False}).json()
        payload_path = tmp_path / "console_vm_payloads.json"
        payload_path.write_text(
            json.dumps(
                {
                    "sys_status": sys_status,
                    "demo": demo,
                    "s1": s1,
                    "s2": s2,
                    "s3": s3,
                    "ck": ck_amide,
                    "s4": s4,
                    "s4_custom": s4_custom,
                }
            ),
            encoding="utf-8",
        )
        vm_code = """
        const fs = require("fs");
        const vm = require("vm");
        const payloads = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
        const html = fs.readFileSync("vcw/static/index.html", "utf8");
        const js = fs.readFileSync("vcw/static/app.js", "utf8");
        const elements = {};
        const listeners = {};
        const postedCocktailBodies = [];
        let lastCopied = "";
        function makeEl(id) {
          return {
            id, value: "", textContent: "", innerHTML: "", className: "", title: "",
            open: false, options: [], selectedOptions: [],
            hidden: id.endsWith("-modal") || id === "code-drawer",
            disabled: false, checked: false, files: [], style: {}, attrs: {}, children: [],
            get firstChild() { return this.children[0] || null; },
            classList: { _s: new Set(), add(c){this._s.add(c);}, remove(c){this._s.delete(c);}, toggle(c,f){if(f===undefined){this._s.has(c)?this._s.delete(c):this._s.add(c);}else if(f)this._s.add(c);else this._s.delete(c);}, contains(c){return this._s.has(c);} },
            setAttribute(k, v) { this.attrs[k] = String(v); },
            getAttribute(k) { return this.attrs[k] || ""; },
            removeAttribute(k) { delete this.attrs[k]; },
            appendChild(ch) { this.children.push(ch); return ch; },
            removeChild(ch) { const i = this.children.indexOf(ch); if (i >= 0) this.children.splice(i, 1); return ch; },
            remove() {},
            click() { const fn = listeners[this.id + ":click"]; if (fn) return fn({ preventDefault(){}, stopPropagation(){}, target: this }); },
            dispatch(ev) { const fn = listeners[this.id + ":" + ev]; if (fn) return fn({ preventDefault(){}, stopPropagation(){}, target: this }); },
            addEventListener(ev, fn) { listeners[this.id + ":" + ev] = fn; },
            getBoundingClientRect() { return { left: 0, top: 0, width: 880, height: 380 }; },
            setPointerCapture() {},
            getContext() {
              const noop = () => {};
              return {
                setTransform: noop, clearRect: noop, fillRect: noop, beginPath: noop, moveTo: noop,
                lineTo: noop, stroke: noop, fill: noop, arc: noop, save: noop, restore: noop,
                translate: noop, rotate: noop, setLineDash: noop, fillText: noop, closePath: noop,
                measureText: () => ({ width: 40 }),
                createRadialGradient: () => ({ addColorStop: noop })
              };
            }
          };
        }
        for (const m of html.matchAll(/\\bid="([^"]+)"/g)) elements[m[1]] = makeEl(m[1]);
        elements["s1-max-pen-mw"].value = "180.0";
        elements["s1-max-logp"].value = "0.5";
        elements["s1-min-hbonds"].value = "1";
        elements["s1-max-extra-mw"].value = "600.0";
        elements["s3-cocktail-preset"].value = "trehalose_glass";
        elements["s3-ck-cpa-pct"].value = "24.0";
        elements["s3-ck-amide-pct"].value = "14.0";
        elements["s3-ck-sugar-pct"].value = "6.0";
        elements["s4-beta"].value = "1.2";
        elements["s4-viability-floor"].value = "70.0";

        const sandbox = {
          console, Math, Number, String, Boolean, Array, Object, Promise, Error, Set, Map, JSON, parseFloat, parseInt, isFinite,
          setTimeout: () => 1, clearTimeout: () => {}, setInterval: () => 1, clearInterval: () => {}, requestAnimationFrame: () => 1,
          DOMParser: function() { return { parseFromString: () => ({ querySelector: () => null, querySelectorAll: () => [] }) }; },
          XMLSerializer: function() { return { serializeToString: () => "<svg/>" }; },
          FormData: function(){}, Blob: function(){}, URL: { createObjectURL: () => "blob:1", revokeObjectURL: () => {} },
          navigator: { clipboard: { writeText: async (t) => { lastCopied = t; } } },
          fetch: async (url, opts) => {
            let data = {};
            if (url.includes("/api/system/status")) data = payloads.sys_status;
            else if (url.includes("/api/demo-data")) data = payloads.demo;
            else if (url.includes("/api/pipeline/stage1")) data = payloads.s1;
            else if (url.includes("/api/pipeline/stage2")) data = payloads.s2;
            else if (url.includes("/api/pipeline/stage3/cocktail-md")) {
              postedCocktailBodies.push(JSON.parse(opts.body));
              data = payloads.ck;
            }
            else if (url.includes("/api/pipeline/stage3")) data = payloads.s3;
            else if (url.includes("/api/pipeline/stage4/score-mix")) data = payloads.s4_custom;
            else if (url.includes("/api/pipeline/stage4")) data = payloads.s4;
            return { ok: true, status: 200, headers: { get: () => "application/json" }, json: async () => data };
          },
          document: {
            readyState: "complete", hidden: false, documentElement: makeEl("html"), body: makeEl("body"),
            getElementById(id) { if (!elements[id]) elements[id] = makeEl(id); return elements[id]; },
            createElement: (t) => makeEl(t), createElementNS: (_ns, t) => makeEl(t),
            querySelector: () => null,
            querySelectorAll: () => [],
            addEventListener: () => {}
          },
          window: { devicePixelRatio: 1, innerWidth: 1440, innerHeight: 900, scrollTo: () => {}, matchMedia: () => ({ matches: true }), addEventListener: () => {} }
        };
        vm.runInNewContext(js, sandbox);
        (async () => {
          await new Promise((r) => setImmediate(r));
          await new Promise((r) => setImmediate(r));

          await elements["btn-run-stage1"].click();
          await elements["btn-run-stage2"].click();
          await elements["btn-run-stage3"].click();
          await elements["btn-run-stage4"].click();

          if (!elements["s1-console-pre"].textContent.includes("=== Stage 1: RDKit catalog curation")) process.exit(31);
          if (!elements["s2-console-pre"].textContent.includes("=== Stage 2: continuum solvation thermodynamics ===")) process.exit(32);
          if (!elements["s4-console-pre"].textContent.includes("[Stage 4] LightGBM")) process.exit(33);
          if (!elements["s1-log-badge"].textContent.includes("console lines")) process.exit(34);
          if (!elements["s2-log-badge"].textContent.includes("console lines")) process.exit(35);
          if (!elements["s4-log-badge"].textContent.includes("console lines")) process.exit(36);

          // Stage 3 title uses 'GROMACS console output: ...' without 'Uncut'
          if (!elements["s3-log-title"].textContent.startsWith("GROMACS console output:")) process.exit(37);
          if (elements["s3-log-title"].textContent.toLowerCase().includes("uncut")) process.exit(38);

          // All console <details> remain collapsed (open === false) after pipeline runs
          for (const dId of ["stage1-console-details", "stage2-console-details", "stage3-gmx-log-details", "stage4-console-details"]) {
            if (elements[dId].open !== false) process.exit(39);
          }

          // Copy buttons copy console output cleanly
          elements["btn-copy-s1-log"].click();
          if (!lastCopied.includes("=== Stage 1: RDKit catalog curation")) process.exit(40);
          elements["btn-copy-s2-log"].click();
          if (!lastCopied.includes("=== Stage 2: continuum solvation thermodynamics ===")) process.exit(41);
          elements["btn-copy-s4-log"].click();
          if (!lastCopied.includes("[Stage 4] LightGBM")) process.exit(42);

          // Custom mix scoring appends [Stage 4 Custom Mix] to Stage 4 console output without opening <details>
          elements["pour-cpa-select"].value = "Dimethyl sulfoxide";
          elements["pour-cpa"].value = "24";
          await elements["btn-score-custom-pour"].click();
          if (!elements["s4-console-pre"].textContent.includes("[Stage 4 Custom Mix]")) process.exit(43);
          if (elements["stage4-console-details"].open !== false) process.exit(44);

          // Stage 3 cocktail dropdown 'None' zeroes wt%, updates water %, switches preset to stage4_active, and posts valid payload
          elements["s3-ck-amide-select"].value = "None";
          elements["s3-ck-amide-select"].dispatch("change");
          if (elements["s3-ck-amide-pct"].value !== "0.0") process.exit(45);
          if (elements["s3-ck-water-lbl"].textContent !== "Water 70.0%") process.exit(46);
          if (elements["s3-cocktail-preset"].value !== "stage4_active") process.exit(47);

          // Selecting a sugar after setting None auto-populates default 6.0 wt%
          elements["s3-ck-sugar-select"].value = "None";
          elements["s3-ck-sugar-select"].dispatch("change");
          if (elements["s3-ck-sugar-pct"].value !== "0.0") process.exit(48);
          elements["s3-ck-sugar-select"].value = "D-(+)-Trehalose";
          elements["s3-ck-sugar-select"].dispatch("change");
          if (elements["s3-ck-sugar-pct"].value !== "6.0") process.exit(49);

          await elements["btn-run-cocktail-md"].click();
          if (postedCocktailBodies.length !== 1) process.exit(50);
          if (postedCocktailBodies[0].amide_modulator_name !== "None" || postedCocktailBodies[0].amide_modulator_pct !== 0) process.exit(51);
          if (postedCocktailBodies[0].npt_steps !== 250) process.exit(52);

          // Typing 0 into a cocktail pct input and blurring ('change') resets its dropdown to 'None'
          elements["s3-ck-sugar-pct"].value = "0";
          elements["s3-ck-sugar-pct"].dispatch("change");
          if (elements["s3-ck-sugar-select"].value !== "None" || elements["s3-ck-sugar-pct"].value !== "0.0") process.exit(53);

          // Selecting a chemical when cpa + amide already sum to 95.0% borrows 5.0 wt% instead of leaving 0.0%
          elements["s3-ck-cpa-select"].value = "Dimethyl sulfoxide";
          elements["s3-ck-cpa-pct"].value = "55.0";
          elements["s3-ck-amide-select"].value = "Formamide";
          elements["s3-ck-amide-pct"].value = "40.0";
          elements["s3-ck-sugar-select"].value = "D-(+)-Trehalose";
          elements["s3-ck-sugar-select"].dispatch("change");
          if (elements["s3-ck-sugar-pct"].value !== "5.0" || elements["s3-ck-cpa-pct"].value !== "50.0") process.exit(54);
        })().catch((e) => { console.error(e); process.exit(1); });
        """
        vm_runner = tmp_path / "console_vm_runner.js"
        vm_runner.write_text(vm_code, encoding="utf-8")
        proc = subprocess.run(
            [node_bin, str(vm_runner), str(payload_path)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert proc.returncode == 0, f"Console & cocktail dropdown VM test failed ({proc.returncode}):\n{proc.stderr}"
