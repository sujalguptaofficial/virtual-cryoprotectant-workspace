# Copyright 2026 Sujal Gupta
# SPDX-License-Identifier: AGPL-3.0-only

"""Experiment 3: Stage 3 Gordon-Taylor Tg, sub-zero VFT rheology vs naive baselines, and live GROMACS TIP4P/Ice benchmarks."""

from __future__ import annotations

import math
import statistics
import time
from typing import Any

import numpy as np

from common import (
    RESULTS_DIR,
    ensure_output_dirs,
    ensure_vcw_on_path,
    write_csv,
    write_json,
)

# Ideal gas constant in kJ/(mol*K) for fixed-Ea Arrhenius baseline
R_KJ_MOL_K = 0.008314462618
WATER_ARRHENIUS_EA_KJ_MOL = 17.0  # Liquid water activation energy near 298 K


def _arrhenius_scale(eta_298: float, temp_k: float = 253.15, ea_kj_mol: float = WATER_ARRHENIUS_EA_KJ_MOL) -> float:
    """Naive constant-activation-energy Arrhenius scaling from 298.15 K to sub-zero temp_k."""
    exponent = (ea_kj_mol / R_KJ_MOL_K) * ((1.0 / temp_k) - (1.0 / 298.15))
    return float(eta_298 * math.exp(exponent))


def _naive_linear_mix(solute_slots: list[tuple[str, float]], water_wt_pct: float) -> dict[str, Any]:
    """Naive linear weight-fraction viscosity and Tg baseline (ignores water plasticization and non-ideal H-bond maxima)."""
    from vcw.stage3_gromacs import WATER_TG_CELSIUS, WATER_VISCOSITY_298K_MPAS, _solute_rheology_params

    w_w = water_wt_pct / 100.0
    tg_lin = w_w * WATER_TG_CELSIUS
    eta_lin_298 = w_w * WATER_VISCOSITY_298K_MPAS
    all_liquid = True
    for smi, pct in solute_slots:
        w_i = pct / 100.0
        p_state, p_eta, _a40, _a50, end_eta, tg_pure_c, _k_gt, _src = _solute_rheology_params(smi)
        tg_lin += w_i * tg_pure_c
        if p_eta is None:
            all_liquid = False
            eta_lin_298 += w_i * end_eta
        else:
            eta_lin_298 += w_i * p_eta
    return {
        "linear_tg_c": round(tg_lin, 2),
        "linear_eta_298k_mpas": round(eta_lin_298, 2),
        "linear_eta_253k_arrhenius_mpas": round(_arrhenius_scale(eta_lin_298, 253.15), 2),
        "all_liquid_pure_solutes": all_liquid,
    }


def run_experiment_3() -> dict[str, Any]:
    ensure_vcw_on_path()
    ensure_output_dirs()

    from vcw.stage3_gromacs import (
        compute_mixture_rheology_and_tg,
        compute_solute_rheology_and_tg,
        prepare_3d_solvation_stage,
        simulate_cocktail_md_box,
    )

    # 1. Aqueous binary rheology and Gordon-Taylor Tg sweeps (0 to 60 wt%, plus 80 wt% for disaccharides)
    binary_solutes = [
        ("Dimethyl sulfoxide", "CS(C)=O"),
        ("Ethylene glycol", "OCCO"),
        ("Propylene glycol", "CC(O)CO"),
        ("Glycerol", "OCC(O)CO"),
        ("Formamide", "NC=O"),
        ("Acetamide", "CC(N)=O"),
        ("D-(+)-Trehalose", "OC[C@H]1O[C@H](O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O"),
        ("Sucrose", "OC[C@H]1O[C@@](CO)(O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@@H](O)[C@@H]1O"),
    ]
    wt_grid = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    binary_sweep_rows: list[dict[str, Any]] = []
    for name, smi in binary_solutes:
        sol_info = compute_solute_rheology_and_tg(smi)
        for wt in wt_grid:
            slots = [(smi, wt)] if wt > 0.0 else []
            vcw_mix = compute_mixture_rheology_and_tg(slots, 100.0 - wt)
            naive = _naive_linear_mix(slots, 100.0 - wt)
            arr_from_vcw298 = round(_arrhenius_scale(vcw_mix["est_viscosity_298k_mpas"], 253.15), 2)
            binary_sweep_rows.append(
                {
                    "solute_name": name,
                    "smiles": smi,
                    "pure_state_298k": sol_info["pure_state_298k"],
                    "solute_wt_pct": wt,
                    "water_wt_pct": round(100.0 - wt, 1),
                    "vcw_gt_tg_c": vcw_mix["est_tg_c"],
                    "naive_linear_tg_c": naive["linear_tg_c"],
                    "tg_diff_linear_minus_gt_c": round(naive["linear_tg_c"] - vcw_mix["est_tg_c"], 2),
                    "vcw_eta_298k_mpas": vcw_mix["est_viscosity_298k_mpas"],
                    "naive_linear_eta_298k_mpas": naive["linear_eta_298k_mpas"],
                    "vcw_vft_eta_253k_mpas": vcw_mix["est_viscosity_253k_mpas"],
                    "arrhenius_eta_253k_mpas": arr_from_vcw298,
                    "vft_to_arrhenius_ratio_253k": round(
                        vcw_mix["est_viscosity_253k_mpas"] / max(arr_from_vcw298, 1e-6), 3
                    ),
                    "viscosity_tier": vcw_mix["viscosity_tier"],
                }
            )

    # 2. Literature benchmark comparison: Gordon-Taylor Tg & sub-zero viscosity vs naive baselines
    # Exact published references verified against Cryobiology / PNAS / Ind. Eng. Chem.
    lit_tg_benchmarks = [
        {
            "label": "Pure supercooled water",
            "benchmark_type": "calibration_anchor",
            "slots": [],
            "water_wt_pct": 100.0,
            "lit_tg_c": -137.15,
            "lit_eta_298k": 0.89,
            "lit_eta_253k": 4.33,
            "source": "Dehaoui, Issenmann & Caupin, PNAS 2015 (VFT calibration anchor)",
        },
        {
            "label": "Glycerol 40 wt% aq",
            "benchmark_type": "calibration_anchor",
            "slots": [("OCC(O)CO", 40.0)],
            "water_wt_pct": 60.0,
            "lit_tg_c": None,
            "lit_eta_298k": 3.18,
            "lit_eta_253k": None,
            "source": "Segur & Oberstar, Ind. Eng. Chem. 1951 (25 C interpolated PCHIP anchor)",
        },
        {
            "label": "DMSO 50 wt% aq",
            "benchmark_type": "calibration_anchor",
            "slots": [("CS(C)=O", 50.0)],
            "water_wt_pct": 50.0,
            "lit_tg_c": None,
            "lit_eta_298k": 2.86,
            "lit_eta_253k": None,
            "source": "Grande et al., J. Chem. Thermodyn. 2007 (25 C viscometry; 50 wt% = 2.86 mPa.s, 71.3 wt% binary max = 3.74 mPa.s)",
        },
        {
            "label": "DMSO 71.3 wt% aq (binary max)",
            "benchmark_type": "calibration_anchor",
            "slots": [("CS(C)=O", 71.26)],
            "water_wt_pct": 28.74,
            "lit_tg_c": None,
            "lit_eta_298k": 3.74,
            "lit_eta_253k": None,
            "source": "Grande et al., J. Chem. Thermodyn. 2007 (25 C binary viscosity peak at x_DMSO = 0.3638, 71.26 wt% = 3.735 mPa.s)",
        },
        {
            "label": "Glycerol 80 wt% aq",
            "benchmark_type": "calibration_anchor",
            "slots": [("OCC(O)CO", 80.0)],
            "water_wt_pct": 20.0,
            "lit_tg_c": None,
            "lit_eta_298k": 45.14,
            "lit_eta_253k": None,
            "source": "Segur & Oberstar, Ind. Eng. Chem. 1951 (80 wt% 25 C log-interpolated from 60.1 cP at 20 C and 33.9 cP at 30 C)",
        },
        {
            "label": "Trehalose 40 wt% aq",
            "benchmark_type": "in_sample_tg_calibration",
            "slots": [("OC[C@H]1O[C@H](O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O", 40.0)],
            "water_wt_pct": 60.0,
            "lit_tg_c": -106.0,
            "lit_eta_298k": 5.45,
            "lit_eta_253k": None,
            "source": "Chen, Fowler & Toner, Cryobiology 2000 (in-sample calibration check; trehalose Tg/k_GT fitted from same paper)",
        },
        {
            "label": "Trehalose 80 wt% aq",
            "benchmark_type": "in_sample_tg_calibration",
            "slots": [("OC[C@H]1O[C@H](O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O", 80.0)],
            "water_wt_pct": 20.0,
            "lit_tg_c": -28.0,
            "lit_eta_298k": None,
            "lit_eta_253k": None,
            "source": "Chen, Fowler & Toner, Cryobiology 2000 (in-sample calibration check; trehalose Tg/k_GT fitted from same paper)",
        },
        {
            "label": "DP6 (22.8% DMSO + 22.2% PG; 3M+3M aq core)",
            "benchmark_type": "out_of_sample_cocktail_tg",
            "slots": [("CS(C)=O", 22.8), ("CC(O)CO", 22.2)],
            "water_wt_pct": 55.0,
            "lit_tg_c": -119.0,
            "lit_eta_298k": None,
            "lit_eta_253k": None,
            "source": "Sampaio-Pinto et al., Adv. Mater. 2021 Table 1 / Elliott et al., Cryobiology 2017 (3 M DMSO + 3 M PG ideal-vol wt% aq core; omits Euro-Collins glucose/salts)",
        },
        {
            "label": "VS4 (20.7% DMSO + 14.5% PG + 12.0% Form; aq core)",
            "benchmark_type": "out_of_sample_cocktail_tg",
            "slots": [("CS(C)=O", 20.7), ("CC(O)CO", 14.5), ("NC=O", 12.0)],
            "water_wt_pct": 52.8,
            "lit_tg_c": -125.0,
            "lit_eta_298k": None,
            "lit_eta_253k": None,
            "source": "Sampaio-Pinto et al., Adv. Mater. 2021 Table 1 / Elliott et al., Cryobiology 2017 (2.75 M DMSO + 1.97 M PG + 2.76 M formamide ideal-vol wt% aq core; omits Euro-Collins carrier)",
        },
        {
            "label": "VS55 (23.2% DMSO + 13.4% Form + 16.1% PG; aq core)",
            "benchmark_type": "out_of_sample_cocktail_tg",
            "slots": [("CS(C)=O", 23.2), ("NC=O", 13.4), ("CC(O)CO", 16.1)],
            "water_wt_pct": 47.3,
            "lit_tg_c": -123.0,
            "lit_eta_298k": None,
            "lit_eta_253k": None,
            "source": "Sampaio-Pinto et al., Adv. Mater. 2021 Table 1 / Elliott et al., Cryobiology 2017 (3.1 M DMSO + 3.1 M formamide + 2.2 M PG ideal-vol wt% aq core; omits Euro-Collins carrier)",
        },
        {
            "label": "M22 small-molecule core (59 wt% 5-CPA mix)",
            "benchmark_type": "out_of_sample_cocktail_tg",
            "slots": [
                ("CS(C)=O", 22.3),
                ("NC=O", 12.86),
                ("OCCO", 16.84),
                ("CNC=O", 3.0),
                ("COCC(O)CO", 4.0),
            ],
            "water_wt_pct": 41.0,
            "lit_tg_c": -124.0,
            "lit_eta_298k": None,
            "lit_eta_253k": None,
            "source": "Sampaio-Pinto et al., Adv. Mater. 2021 Table 1 / Elliott et al., Cryobiology 2017 (Tg) & Ehrlich et al., PLoS One 2020 (59 wt% core; omits 5.8% polymers & LM5 carrier)",
        },
    ]

    lit_comparison_rows: list[dict[str, Any]] = []
    vcw_tg_abs_errs: list[float] = []
    lin_tg_abs_errs: list[float] = []
    insample_tre_vcw_errs: list[float] = []
    insample_tre_lin_errs: list[float] = []
    oos_ck_vcw_errs: list[float] = []
    oos_ck_lin_errs: list[float] = []
    for item in lit_tg_benchmarks:
        vcw_m = compute_mixture_rheology_and_tg(item["slots"], item["water_wt_pct"])
        naive_m = _naive_linear_mix(item["slots"], item["water_wt_pct"])
        arr_253 = round(_arrhenius_scale(vcw_m["est_viscosity_298k_mpas"], 253.15), 2)
        vcw_tg_err = round(abs(vcw_m["est_tg_c"] - item["lit_tg_c"]), 2) if item["lit_tg_c"] is not None else None
        lin_tg_err = round(abs(naive_m["linear_tg_c"] - item["lit_tg_c"]), 2) if item["lit_tg_c"] is not None else None
        if vcw_tg_err is not None and item["slots"]:
            vcw_tg_abs_errs.append(vcw_tg_err)
            lin_tg_abs_errs.append(lin_tg_err)
            if item["benchmark_type"] == "in_sample_tg_calibration":
                insample_tre_vcw_errs.append(vcw_tg_err)
                insample_tre_lin_errs.append(lin_tg_err)
            elif item["benchmark_type"] == "out_of_sample_cocktail_tg":
                oos_ck_vcw_errs.append(vcw_tg_err)
                oos_ck_lin_errs.append(lin_tg_err)
        lit_comparison_rows.append(
            {
                "formulation": item["label"],
                "benchmark_type": item["benchmark_type"],
                "lit_tg_c": item["lit_tg_c"],
                "vcw_gt_tg_c": vcw_m["est_tg_c"],
                "naive_linear_tg_c": naive_m["linear_tg_c"],
                "vcw_tg_abs_err_c": vcw_tg_err,
                "linear_tg_abs_err_c": lin_tg_err,
                "lit_eta_298k_mpas": item["lit_eta_298k"],
                "vcw_eta_298k_mpas": vcw_m["est_viscosity_298k_mpas"],
                "naive_linear_eta_298k_mpas": naive_m["linear_eta_298k_mpas"],
                "lit_eta_253k_mpas": item["lit_eta_253k"],
                "vcw_vft_eta_253k_mpas": vcw_m["est_viscosity_253k_mpas"],
                "arrhenius_eta_253k_mpas": arr_253,
                "source": item["source"],
            }
        )

    # 3. Live GROMACS TIP4P/Ice single-solute PME EM benchmarks across 8 representative solutes
    single_solute_specs = [
        {"catalog_id": "S3_01", "chemical_name": "Dimethyl sulfoxide", "canonical_smiles": "CS(C)=O", "cryo_role": "penetrating_solute"},
        {"catalog_id": "S3_02", "chemical_name": "Ethylene glycol", "canonical_smiles": "OCCO", "cryo_role": "penetrating_solute"},
        {"catalog_id": "S3_03", "chemical_name": "Propylene glycol", "canonical_smiles": "CC(O)CO", "cryo_role": "penetrating_solute"},
        {"catalog_id": "S3_04", "chemical_name": "Glycerol", "canonical_smiles": "OCC(O)CO", "cryo_role": "penetrating_solute"},
        {"catalog_id": "S3_05", "chemical_name": "Formamide", "canonical_smiles": "NC=O", "cryo_role": "penetrating_solute"},
        {"catalog_id": "S3_06", "chemical_name": "Acetamide", "canonical_smiles": "CC(N)=O", "cryo_role": "penetrating_solute"},
        {
            "catalog_id": "S3_07",
            "chemical_name": "D-(+)-Trehalose",
            "canonical_smiles": "OC[C@H]1O[C@H](O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O",
            "cryo_role": "extracellular_protectant",
        },
        {
            "catalog_id": "S3_08",
            "chemical_name": "Sucrose",
            "canonical_smiles": "OC[C@H]1O[C@@](CO)(O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@@H](O)[C@@H]1O",
            "cryo_role": "extracellular_protectant",
        },
    ]

    single_solute_rows: list[dict[str, Any]] = []
    for spec in single_solute_specs:
        t0 = time.perf_counter()
        out = prepare_3d_solvation_stage([spec], run_gmx_solvate=True)
        elapsed_s = time.perf_counter() - t0
        rec = out["records"][0]
        single_solute_rows.append(
            {
                "catalog_id": rec["catalog_id"],
                "chemical_name": rec["chemical_name"],
                "canonical_smiles": rec["canonical_smiles"],
                "cryo_role": spec["cryo_role"],
                "force_field": rec["force_field"],
                "atom_count": rec["atom_count_with_h"],
                "box_nm": rec["box_nm"],
                "water_molecules_in_box": rec["water_molecules_in_box"],
                "gmx_solvated": rec["gmx_solvated"],
                "gmx_em_converged": rec["gmx_em_converged"],
                "gmx_em_steps": rec["gmx_em_steps"],
                "gmx_em_potential_kj_mol": rec["gmx_em_potential_kj_mol"],
                "gmx_em_fmax_kj_mol_nm": rec["gmx_em_fmax_kj_mol_nm"],
                "gmx_solute_water_sr_kj_mol": rec["gmx_solute_water_interaction_kj_mol"],
                "gmx_solute_water_coul_kj_mol": rec["gmx_solute_water_coul_kj_mol"],
                "gmx_solute_water_lj_kj_mol": rec["gmx_solute_water_lj_kj_mol"],
                "gmx_box_density_g_l": rec["gmx_box_density_g_l"],
                "hbond_contacts_2p9a": rec["hbond_contacts_2p9a"],
                "first_shell_waters_3p6a": rec["first_shell_waters_3p6a"],
                "wall_time_s": round(elapsed_s, 3),
            }
        )

    # 4. Live GROMACS TIP4P/Ice multi-solute stoichiometric 253.15 K cocktail boxes
    cocktail_specs = [
        {
            "cocktail_id": "CK_DMSO_FORM_TRE",
            "label": "DMSO 25% + Formamide 15% + Trehalose 6% + H2O 54%",
            "kwargs": dict(
                penetrating_cpa_name="Dimethyl sulfoxide",
                penetrating_cpa_smiles="CS(C)=O",
                penetrating_cpa_pct=25.0,
                amide_modulator_name="Formamide",
                amide_modulator_smiles="NC=O",
                amide_modulator_pct=15.0,
                extracellular_sugar_name="D-(+)-Trehalose",
                extracellular_sugar_smiles="OC[C@H]1O[C@H](O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O",
                extracellular_sugar_pct=6.0,
                water_pct=54.0,
                temp_k=253.15,
                npt_steps=500,
                run_gmx_md=True,
            ),
            "target_wt_map": {
                "Dimethyl sulfoxide": 25.0,
                "Formamide": 15.0,
                "D-(+)-Trehalose": 6.0,
                "TIP4P/Ice H2O": 54.0,
            },
        },
        {
            "cocktail_id": "CK_EG_FORM_SUC",
            "label": "EG 24% + Formamide 14% + Sucrose 6% + H2O 56%",
            "kwargs": dict(
                penetrating_cpa_name="Ethylene glycol",
                penetrating_cpa_smiles="OCCO",
                penetrating_cpa_pct=24.0,
                amide_modulator_name="Formamide",
                amide_modulator_smiles="NC=O",
                amide_modulator_pct=14.0,
                extracellular_sugar_name="Sucrose",
                extracellular_sugar_smiles="OC[C@H]1O[C@@](CO)(O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@@H](O)[C@@H]1O",
                extracellular_sugar_pct=6.0,
                water_pct=56.0,
                temp_k=253.15,
                npt_steps=500,
                run_gmx_md=True,
            ),
            "target_wt_map": {
                "Ethylene glycol": 24.0,
                "Formamide": 14.0,
                "Sucrose": 6.0,
                "TIP4P/Ice H2O": 56.0,
            },
        },
        {
            "cocktail_id": "CK_PG_ACET",
            "label": "PG 26% + Acetamide 14% + H2O 60%",
            "kwargs": dict(
                penetrating_cpa_name="Propylene glycol",
                penetrating_cpa_smiles="CC(O)CO",
                penetrating_cpa_pct=26.0,
                amide_modulator_name="Acetamide",
                amide_modulator_smiles="CC(N)=O",
                amide_modulator_pct=14.0,
                extracellular_sugar_name="None",
                extracellular_sugar_smiles="",
                extracellular_sugar_pct=0.0,
                water_pct=60.0,
                temp_k=253.15,
                npt_steps=500,
                run_gmx_md=True,
            ),
            "target_wt_map": {
                "Propylene glycol": 26.0,
                "Acetamide": 14.0,
                "TIP4P/Ice H2O": 60.0,
            },
        },
        {
            "cocktail_id": "CK_GLY_40",
            "label": "Glycerol 40% + H2O 60%",
            "kwargs": dict(
                penetrating_cpa_name="Glycerol",
                penetrating_cpa_smiles="OCC(O)CO",
                penetrating_cpa_pct=40.0,
                amide_modulator_name="None",
                amide_modulator_smiles="",
                amide_modulator_pct=0.0,
                extracellular_sugar_name="None",
                extracellular_sugar_smiles="",
                extracellular_sugar_pct=0.0,
                water_pct=60.0,
                temp_k=253.15,
                npt_steps=500,
                run_gmx_md=True,
            ),
            "target_wt_map": {
                "Glycerol": 40.0,
                "TIP4P/Ice H2O": 60.0,
            },
        },
    ]

    cocktail_rows: list[dict[str, Any]] = []
    cocktail_packing_detail: list[dict[str, Any]] = []
    for ck in cocktail_specs:
        t0 = time.perf_counter()
        res = simulate_cocktail_md_box(**ck["kwargs"])
        elapsed_s = time.perf_counter() - t0
        actual_wt = res["actual_box_wt_pct"]
        wt_errs = [abs(float(actual_wt.get(sp_k, 0.0)) - float(t_v)) for sp_k, t_v in ck["target_wt_map"].items()]
        for sp_k, t_v in ck["target_wt_map"].items():
            cocktail_packing_detail.append(
                {
                    "cocktail_id": ck["cocktail_id"],
                    "species": sp_k,
                    "target_wt_pct": t_v,
                    "packed_wt_pct": float(actual_wt.get(sp_k, 0.0)),
                    "abs_err_wt_pct": round(abs(float(actual_wt.get(sp_k, 0.0)) - float(t_v)), 2),
                    "target_molecules": int(res["target_molecule_counts"].get(sp_k, 0)),
                    "packed_molecules": int(res["molecule_counts"].get(sp_k, 0)),
                }
            )
        cocktail_rows.append(
            {
                "cocktail_id": ck["cocktail_id"],
                "label": ck["label"],
                "status": res["status"],
                "temperature_k": res["temperature_k"],
                "box_nm": res["box_nm"],
                "total_solute_molecules": res["total_solute_molecules"],
                "water_molecules_in_box": res["water_molecules_in_box"],
                "max_wt_pct_packing_err": round(max(wt_errs), 2),
                "mean_wt_pct_packing_err": round(statistics.mean(wt_errs), 2),
                "em_converged": res["em_converged"],
                "em_steps": res["em_steps"],
                "em_potential_kj_mol": res["em_potential_kj_mol"],
                "em_fmax_kj_mol_nm": res["em_fmax_kj_mol_nm"],
                "npt_steps": res["npt_steps"],
                "npt_duration_ps": res["npt_duration_ps"],
                "npt_temperature_k": res["npt_temperature_k"],
                "npt_density_kg_m3": res["npt_density_kg_m3"],
                "npt_density_drift_kg_m3": res["npt_density_drift_kg_m3"],
                "npt_pressure_bar": res["npt_pressure_bar"],
                "est_tg_c": res["est_tg_c"],
                "est_viscosity_298k_mpas": res["est_viscosity_298k_mpas"],
                "est_viscosity_253k_mpas": res["est_viscosity_253k_mpas"],
                "wall_time_s": round(elapsed_s, 3),
            }
        )

    # 5. Reproducibility across 3 independent live GROMACS runs on CK_DMSO_FORM_TRE
    repro_runs: list[dict[str, Any]] = []
    lead_ck = cocktail_specs[0]
    for rep in range(1, 4):
        t0 = time.perf_counter()
        r_out = simulate_cocktail_md_box(**lead_ck["kwargs"])
        el_s = time.perf_counter() - t0
        repro_runs.append(
            {
                "replicate": rep,
                "status": r_out["status"],
                "em_converged": r_out["em_converged"],
                "em_potential_kj_mol": r_out["em_potential_kj_mol"],
                "npt_temperature_k": r_out["npt_temperature_k"],
                "npt_density_kg_m3": r_out["npt_density_kg_m3"],
                "npt_density_drift_kg_m3": r_out["npt_density_drift_kg_m3"],
                "molecule_counts": r_out["molecule_counts"],
                "actual_box_wt_pct": r_out["actual_box_wt_pct"],
                "wall_time_s": round(el_s, 3),
            }
        )

    dens_vals = [float(r["npt_density_kg_m3"]) for r in repro_runs if r["npt_density_kg_m3"] is not None]
    temp_vals = [float(r["npt_temperature_k"]) for r in repro_runs if r["npt_temperature_k"] is not None]
    time_vals = [float(r["wall_time_s"]) for r in repro_runs]
    repro_summary = {
        "cocktail_id": lead_ck["cocktail_id"],
        "n_replicates": len(repro_runs),
        "all_em_converged": all(bool(r["em_converged"]) for r in repro_runs),
        "identical_molecule_counts": len({str(r["molecule_counts"]) for r in repro_runs}) == 1,
        "density_mean_kg_m3": round(statistics.mean(dens_vals), 2) if dens_vals else None,
        "density_std_kg_m3": round(statistics.stdev(dens_vals), 2) if len(dens_vals) > 1 else 0.0,
        "temperature_mean_k": round(statistics.mean(temp_vals), 2) if temp_vals else None,
        "temperature_std_k": round(statistics.stdev(temp_vals), 2) if len(temp_vals) > 1 else 0.0,
        "wall_time_mean_s": round(statistics.mean(time_vals), 3),
        "wall_time_std_s": round(statistics.stdev(time_vals), 3) if len(time_vals) > 1 else 0.0,
        "runs": repro_runs,
    }

    # 6. Four independent short-NPT runs from minimized starting boxes (0.5, 1.0, 2.0, 5.0 ps at 253.15 K)
    density_traj_rows: list[dict[str, Any]] = []
    for n_steps in (250, 500, 1000, 2500):
        kw = dict(lead_ck["kwargs"])
        kw["npt_steps"] = n_steps
        t0 = time.perf_counter()
        d_out = simulate_cocktail_md_box(**kw)
        el_s = time.perf_counter() - t0
        density_traj_rows.append(
            {
                "cocktail_id": lead_ck["cocktail_id"],
                "run_protocol": "independent_short_npt_from_minimized_box",
                "npt_steps": int(d_out["npt_steps"]),
                "npt_duration_ps": float(d_out["npt_duration_ps"]),
                "em_converged": bool(d_out["em_converged"]),
                "em_potential_kj_mol": d_out["em_potential_kj_mol"],
                "npt_temperature_k": d_out["npt_temperature_k"],
                "npt_density_kg_m3": d_out["npt_density_kg_m3"],
                "npt_density_drift_kg_m3": d_out["npt_density_drift_kg_m3"],
                "npt_pressure_bar": d_out["npt_pressure_bar"],
                "wall_time_s": round(el_s, 3),
            }
        )

    from vcw.stage3_gromacs import _RAW_SOLUTE_RHEOLOGY_REF

    unreferenced_entries = [
        (smi, tup[0]) for smi, tup in _RAW_SOLUTE_RHEOLOGY_REF.items() if "unreferenced empirical" in tup[7].lower()
    ]
    rheology_ledger_audit = {
        "total_entries": len(_RAW_SOLUTE_RHEOLOGY_REF),
        "unreferenced_tg_default_total": len(unreferenced_entries),
        "unreferenced_tg_default_liquids": sum(1 for _, st in unreferenced_entries if st == "liquid"),
        "unreferenced_tg_default_solids": sum(1 for _, st in unreferenced_entries if st != "liquid"),
        "unreferenced_tg_solid_smiles": [smi for smi, st in unreferenced_entries if st != "liquid"],
        "k_gt_lt_1_solutes": {smi: tup[6] for smi, tup in _RAW_SOLUTE_RHEOLOGY_REF.items() if tup[6] < 1.0},
    }

    payload = {
        "experiment": "exp3_stage3_rheology_md",
        "rheology_ledger_audit": rheology_ledger_audit,
        "tg_benchmark_summary": {
            "n_non_water_tg_benchmarks": len(vcw_tg_abs_errs),
            "vcw_gt_mae_c": round(statistics.mean(vcw_tg_abs_errs), 2),
            "vcw_gt_max_err_c": round(max(vcw_tg_abs_errs), 2),
            "naive_linear_mae_c": round(statistics.mean(lin_tg_abs_errs), 2),
            "naive_linear_max_err_c": round(max(lin_tg_abs_errs), 2),
            "in_sample_trehalose_n": len(insample_tre_vcw_errs),
            "in_sample_trehalose_gt_mae_c": round(statistics.mean(insample_tre_vcw_errs), 2),
            "in_sample_trehalose_linear_mae_c": round(statistics.mean(insample_tre_lin_errs), 2),
            "out_of_sample_cocktails_n": len(oos_ck_vcw_errs),
            "out_of_sample_cocktails_gt_mae_c": round(statistics.mean(oos_ck_vcw_errs), 2),
            "out_of_sample_cocktails_gt_max_err_c": round(max(oos_ck_vcw_errs), 2),
            "out_of_sample_cocktails_linear_mae_c": round(statistics.mean(oos_ck_lin_errs), 2),
            "out_of_sample_cocktails_linear_max_err_c": round(max(oos_ck_lin_errs), 2),
            "linear_beats_gt_on_cocktails": [
                r["formulation"]
                for r in lit_comparison_rows
                if r["benchmark_type"] == "out_of_sample_cocktail_tg"
                and r["linear_tg_abs_err_c"] is not None
                and r["vcw_tg_abs_err_c"] is not None
                and r["linear_tg_abs_err_c"] < r["vcw_tg_abs_err_c"]
            ],
        },
        "literature_rheology_tg_benchmarks": lit_comparison_rows,
        "binary_rheology_sweeps": binary_sweep_rows,
        "single_solute_gromacs_em": single_solute_rows,
        "cocktail_gromacs_253k": cocktail_rows,
        "cocktail_stoichiometry_detail": cocktail_packing_detail,
        "cocktail_reproducibility": repro_summary,
        "cocktail_density_sweep_protocol": "4 independent short-NPT runs (0.5, 1.0, 2.0, 5.0 ps) each started from a fresh minimized box, not one continuous trajectory",
        "cocktail_density_trajectory": density_traj_rows,
    }

    write_json(RESULTS_DIR / "exp3_stage3_rheology_md.json", payload)
    write_csv(RESULTS_DIR / "exp3_literature_tg_rheology.csv", list(lit_comparison_rows[0].keys()), lit_comparison_rows)
    write_csv(RESULTS_DIR / "exp3_binary_rheology_sweeps.csv", list(binary_sweep_rows[0].keys()), binary_sweep_rows)
    write_csv(RESULTS_DIR / "exp3_single_solute_gmx.csv", list(single_solute_rows[0].keys()), single_solute_rows)
    write_csv(RESULTS_DIR / "exp3_cocktail_gmx_253k.csv", list(cocktail_rows[0].keys()), cocktail_rows)
    write_csv(
        RESULTS_DIR / "exp3_cocktail_stoichiometry.csv",
        list(cocktail_packing_detail[0].keys()),
        cocktail_packing_detail,
    )
    write_csv(
        RESULTS_DIR / "exp3_cocktail_density_trajectory.csv",
        list(density_traj_rows[0].keys()),
        density_traj_rows,
    )
    return payload


if __name__ == "__main__":
    res = run_experiment_3()
    print(
        f"Exp 3 complete: GT Tg MAE={res['tg_benchmark_summary']['vcw_gt_mae_c']} C "
        f"(vs linear {res['tg_benchmark_summary']['naive_linear_mae_c']} C), "
        f"single-solute GMX EM={sum(1 for r in res['single_solute_gromacs_em'] if r['gmx_em_converged'])}/{len(res['single_solute_gromacs_em'])}, "
        f"cocktails={len(res['cocktail_gromacs_253k'])}"
    )
