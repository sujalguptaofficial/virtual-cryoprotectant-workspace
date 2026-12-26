# Copyright 2026 Sujal Gupta
# SPDX-License-Identifier: AGPL-3.0-only

"""Experiment 6: Primary-literature experimental ground-truth validation across Stages 2, 3, and 4 (VCW v1.9.4).

Validates VCW v1.9.4 using 100%-verbatim verified primary literature (NIST TRC ThermoML,
Copernicus ACP, NCBI PMC JATS XML) and explicitly segregated IIR secondary-fluid handbook
reference correlations (Melinder 2010):

- Exp 6A (Stage 2): COSMO-SAC (VT-2005/UD-2017) and ORCA 6.1.1 CPCM (openCOSMORS24a) vs
  Ideal Raoult's law against primary isothermal water activity a_w (n = 129 points across
  8 solutes, 298.15 and 310.15 K) and solid-liquid ice freezing-point depression T_m via
  Murphy & Koop (2005) a_w,ice(T) (n = 36 primary binary + multi-solute points and n = 52
  Melinder 2010 IIR handbook points).
- Exp 6B (Stage 3): VCW v1.9.4 Stage 3 rheology (Grande et al. 2007 DMSO + Segur & Oberstar
  80 wt% glycerol 25 C PCHIP + sub-zero VFT) vs Arrhenius against primary NIST ThermoML
  viscometry and Melinder (2010) IIR handbook sub-zero viscosity/density tables (-30 to 25 C),
  PLUS live 100 ps (50,000-step, dt = 0.002 ps) 253.15 K TIP4P/Ice C-rescale NPT GROMACS
  trajectories on CK4 (40 wt% glycerol), CK1 (DMSO/Formamide/Trehalose), 48 wt% glycerol,
  and 41 wt% ethylene glycol.
- Exp 6C (Stage 4): Expanded 40-point measured Tg benchmark (Gordon-Taylor vs linear mixing),
  v1.9.4 PEG 200 & calibrated clinical multi-solute CWR accuracy + unfitted gating audit, and
  10-model nested-CV + binary-to-multi-solute transfer + 20-seed leak-free active learning
  using VCW v1.9.4's native multi-solute CSV parser and featurizer across all 132 real rows.
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import shutil
import statistics
import subprocess
import tempfile
import time
import warnings
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import lightgbm as lgb
import numpy as np
from scipy.optimize import brentq
from scipy.stats import pearsonr, spearmanr, ttest_rel, wilcoxon
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import (
    GLOBAL_SEED,
    ORCA_CPCM_ZIP_PATH,
    ORCA_LOCAL_CACHE_DIR,
    RESULTS_DIR,
    VCW_DATA_DIR,
    VT2005_DIR_DEFAULT,
    ensure_output_dirs,
    ensure_vcw_on_path,
    write_csv,
    write_json,
)

MW_WATER = 18.01528  # g/mol IUPAC standard
R_KJ_MOL_K = 0.008314462618
WATER_ARRHENIUS_EA_KJ_MOL = 17.0

# Canonical SMILES for all solutes in Datasets A, B, and C
SMILES_MAP: dict[str, str] = {
    "DMSO": "CS(C)=O",
    "Ethylene glycol": "OCCO",
    "Propylene glycol": "CC(O)CO",
    "Glycerol": "OCC(O)CO",
    "1,3-Propanediol": "OCCCO",
    "2,3-Butanediol": "CC(O)C(C)O",
    "2,3-Butanediol (2R,3R)": "C[C@@H](O)[C@@H](C)O",
    "1,4-Butanediol": "OCCCCO",
    "2,5-Hexanediol": "CC(O)CCC(C)O",
    "1,2,6-Hexanetriol": "OCC(O)CCCCO",
    "1,3-Cyclohexanediol": "OC1CCCC(O)C1",
    "Ethanol": "CCO",
    "Methanol": "CO",
    "Formamide": "NC=O",
    "Acetamide": "CC(N)=O",
    "N-Methylformamide": "CNC=O",
    "3-Methoxy-1,2-propanediol": "COCC(O)CO",
    "Urea": "NC(N)=O",
    "PEG 200": "OCCOCCOCCOCCO",  # Tetraethylene glycol (MW 194.23 Da, mean oligomer of PEG 200)
    "PEG 400": "OCCOCCOCCOCCOCCOCCOCCOCCO",  # Octaethylene glycol (MW 370.44 Da, representative PEG 400)
    "D-Glucose": "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
    "D-Fructose": "OC[C@H]1OC(O)(CO)[C@@H](O)[C@@H]1O",
    "Sucrose": "OC[C@H]1O[C@@](CO)(O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@@H](O)[C@@H]1O",
    "D-Trehalose": "OC[C@H]1O[C@H](O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O",
    "Raffinose": "OC[C@H]1O[C@H](OC[C@H]2O[C@H](O[C@]3(CO)O[C@H](CO)[C@@H](O)[C@@H]3O)[C@H](O)[C@@H](O)[C@@H]2O)[C@H](O)[C@@H](O)[C@H]1O",
}


def murphy_koop_aw_ice(temp_k: float) -> float:
    """Exact equilibrium ice Ih / supercooled liquid water activity ratio (Murphy & Koop, QJRMS 2005, Eqs. 7 & 10)."""
    t = float(temp_k)
    ln_pi = 9.550426 - 5723.265 / t + 3.53068 * math.log(t) - 0.00728332 * t
    ln_pw = (
        54.842763
        - 6763.22 / t
        - 4.210 * math.log(t)
        + 0.000367 * t
        + math.tanh(0.0415 * (t - 218.8))
        * (53.878 - 1331.22 / t - 9.44523 * math.log(t) + 0.014025 * t)
    )
    return float(math.exp(ln_pi - ln_pw))


def _arrhenius_scale(eta_298: float, temp_k: float, ea_kj_mol: float = WATER_ARRHENIUS_EA_KJ_MOL) -> float:
    exponent = (ea_kj_mol / R_KJ_MOL_K) * ((1.0 / float(temp_k)) - (1.0 / 298.15))
    return float(eta_298 * math.exp(exponent))


def _mol_wt(smiles: str) -> float:
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    m = Chem.MolFromSmiles(smiles)
    if m is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    return float(Descriptors.MolWt(m))


def _reg_stats(y_true: list[float], y_pred: list[float]) -> dict[str, Any]:
    if len(y_true) < 2:
        return {"n": len(y_true)}
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    err = yp - yt
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else float("nan")
    r_val, _ = pearsonr(yt, yp) if np.std(yt) > 1e-12 and np.std(yp) > 1e-12 else (float("nan"), float("nan"))
    rho_val, _ = spearmanr(yt, yp) if np.std(yt) > 1e-12 and np.std(yp) > 1e-12 else (float("nan"), float("nan"))
    return {
        "n": int(len(y_true)),
        "r2": round(float(r2), 4) if math.isfinite(r2) else None,
        "pearson_r": round(float(r_val), 4) if math.isfinite(r_val) else None,
        "spearman_rho": round(float(rho_val), 4) if math.isfinite(rho_val) else None,
        "mae": round(float(np.mean(np.abs(err))), 4),
        "rmse": round(float(np.sqrt(np.mean(err**2))), 4),
        "mean_bias_pred_minus_obs": round(float(np.mean(err)), 4),
        "max_abs_err": round(float(np.max(np.abs(err))), 4),
    }


def _extract_orca_archive(dest_dir: Path) -> dict[str, Path]:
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
        return extracted
    raise FileNotFoundError("ORCA 6.1.1 CPCM profile archive not found.")


# =====================================================================
# EXP 6A: STAGE 2 EXPERIMENTAL WATER ACTIVITY (a_w) AND ICE T_m
# =====================================================================


def _run_exp6a_stage2_thermodynamics() -> dict[str, Any]:
    """Validate COSMO-SAC and ORCA 6.1.1 CPCM openCOSMORS24a vs Ideal Raoult on Dataset A."""
    from rdkit import Chem
    from vcw import cosmo_sac
    from vcw import stage2_solvation as s2

    # Sanity-check Murphy & Koop (2005) checkpoints
    mk_253 = murphy_koop_aw_ice(253.15)
    mk_273 = murphy_koop_aw_ice(273.15)
    assert abs(mk_253 - 0.822701) < 1e-5, f"Murphy & Koop 253.15 K mismatch: {mk_253}"
    assert abs(mk_273 - 0.999903) < 1e-5, f"Murphy & Koop 273.15 K mismatch: {mk_273}"

    water_vt = cosmo_sac.profile_for_smiles("O", VT2005_DIR_DEFAULT)
    if water_vt is None:
        raise RuntimeError("Missing VT-2005 water profile")

    COSMORS_cls, Param_cls = s2._load_opencosmors_engine()

    with tempfile.TemporaryDirectory(prefix="vcw_exp6a_") as tmp_str:
        orca_dir = Path(tmp_str) / "orca26"
        orca_dir.mkdir(parents=True, exist_ok=True)
        _extract_orca_archive(orca_dir)
        orca_entries_map = s2._scan_orcacosmo_dir_entries(orca_dir)
        cpcm_water_path = orca_dir / "h2o_solvent_xlyofnoqvpjjnp-uhfffaoysa-n_orca6_cpcm.orcacosmo"

        def _get_sac_profile(sol_name: str):
            smi = SMILES_MAP[sol_name]
            p = cosmo_sac.profile_for_smiles(smi, VT2005_DIR_DEFAULT)
            if p is None:
                m = Chem.MolFromSmiles(smi)
                ik = Chem.MolToInchiKey(m)
                enant_ik, allow_flat = s2._ud_stereo_lookup_flags(m)
                p = cosmo_sac.ud_profile_for_inchikey(
                    ik, VT2005_DIR_DEFAULT, enantiomer_inchikey=enant_ik, allow_flat_fallback=allow_flat
                )
            return p

        def _get_orca_path(sol_name: str) -> Path | None:
            smi = SMILES_MAP[sol_name]
            m = Chem.MolFromSmiles(smi)
            can_smi = Chem.MolToSmiles(m, canonical=True) if m is not None else smi
            hits = s2._lookup_orca_entries(orca_entries_map, can_smi, m)
            cpcm = next((e for e in hits if e.get("qc_level") == "CPCM"), None)
            return Path(cpcm["path"]) if cpcm is not None else None

        def _sac_aw(sol_names: list[str], x_sols: list[float], temp_k: float) -> float | None:
            profs = [_get_sac_profile(sn) for sn in sol_names]
            if any(p is None for p in profs):
                return None
            xw = 1.0 - sum(x_sols)
            lng = cosmo_sac.ln_gamma(float(temp_k), [*x_sols, xw], [*profs, water_vt])
            return float(xw * math.exp(float(lng[-1])))

        def _orca_aw_batch(sol_names: list[str], jobs: list[tuple[list[float], float]]) -> list[float | None]:
            paths = [_get_orca_path(sn) for sn in sol_names]
            if any(p is None for p in paths):
                return [None] * len(jobs)
            crs = COSMORS_cls(Param_cls())
            for p in paths:
                crs.add_molecule([str(p)])
            crs.add_molecule([str(cpcm_water_path)])
            for x_sols, temp_k in jobs:
                xw = 1.0 - sum(x_sols)
                crs.add_job(np.array([*x_sols, xw], dtype=float), float(temp_k), refst="pure_component")
            res = crs.calculate()
            lng_tot = res["tot"]["lng"]
            out: list[float | None] = []
            for idx_j, (x_sols, _) in enumerate(jobs):
                xw = 1.0 - sum(x_sols)
                out.append(float(xw * math.exp(float(lng_tot[idx_j, -1]))))
            return out

        def _solve_tm(aw_fn: Callable[[float], float]) -> float | None:
            def _resid(t_k: float) -> float:
                aw_v = aw_fn(t_k)
                return math.log(max(aw_v, 1e-12)) - math.log(murphy_koop_aw_ice(t_k))

            # Scan from 273.15 down to 175 K to bracket root cleanly
            t_grid = [273.20, 270.0, 265.0, 260.0, 250.0, 240.0, 230.0, 220.0, 210.0, 200.0, 190.0, 180.0]
            f_prev = _resid(t_grid[0])
            for idx_t in range(1, len(t_grid)):
                t_lo = t_grid[idx_t]
                t_hi = t_grid[idx_t - 1]
                f_cur = _resid(t_lo)
                if f_prev * f_cur <= 0.0:
                    return float(brentq(_resid, t_lo, t_hi, xtol=1e-4, maxiter=50))
                f_prev = f_cur
            return None

        # --- A2 + A3: Verbatim primary experimental isothermal water activity a_w ---
        aw_specs: list[dict[str, Any]] = []

        # Marcolli & Peter (2005) Table 3 (298.15 K, AquaLab 3TE)
        marcolli_data: dict[str, list[tuple[float, float]]] = {
            "Ethylene glycol": [
                (0.0557, 0.048), (0.1104, 0.097), (0.1789, 0.152), (0.2997, 0.258),
                (0.3956, 0.354), (0.4680, 0.427), (0.5530, 0.511), (0.6300, 0.593),
                (0.6991, 0.665), (0.7580, 0.737), (0.8078, 0.790), (0.8600, 0.845),
                (0.9140, 0.915), (0.9610, 0.969),
            ],
            "Glycerol": [
                (0.1078, 0.113), (0.1977, 0.167), (0.3189, 0.255), (0.4144, 0.346),
                (0.5171, 0.448), (0.6053, 0.545), (0.6880, 0.636), (0.7615, 0.726),
                (0.8094, 0.783), (0.8500, 0.837), (0.8853, 0.880), (0.9204, 0.929),
                (0.9479, 0.956), (0.9678, 0.975), (0.9864, 0.988),
            ],
            "Propylene glycol": [
                (0.0796, 0.083), (0.1699, 0.174), (0.2753, 0.285), (0.3635, 0.380),
                (0.4330, 0.436), (0.5248, 0.540), (0.5938, 0.604), (0.6750, 0.678),
                (0.7399, 0.742), (0.7953, 0.790), (0.8547, 0.847), (0.9078, 0.910),
                (0.9572, 0.961),
            ],
            "1,3-Propanediol": [
                (0.0755, 0.072), (0.1687, 0.160), (0.2795, 0.270), (0.3661, 0.362),
                (0.4403, 0.441), (0.5318, 0.537), (0.6015, 0.608), (0.6805, 0.687),
                (0.7439, 0.753), (0.7997, 0.808), (0.8535, 0.862), (0.9044, 0.914),
                (0.9559, 0.964),
            ],
            "2,3-Butanediol": [
                (0.0864, 0.113), (0.1574, 0.200), (0.2619, 0.332), (0.3454, 0.425),
                (0.4145, 0.496), (0.4847, 0.563), (0.5588, 0.627), (0.6284, 0.685),
                (0.6998, 0.744), (0.7682, 0.797), (0.8327, 0.843), (0.9096, 0.916),
                (0.9670, 0.971),
            ],
            "1,4-Butanediol": [
                (0.1153, 0.134), (0.2021, 0.226), (0.2877, 0.327), (0.3663, 0.418),
                (0.4271, 0.485), (0.4953, 0.559), (0.5633, 0.626), (0.6311, 0.690),
                (0.6915, 0.746), (0.7529, 0.798), (0.8138, 0.846), (0.8627, 0.887),
                (0.9062, 0.924), (0.9379, 0.953), (0.9627, 0.970), (0.9802, 0.986),
            ],
        }
        for s_name, pts in marcolli_data.items():
            for xw, aw_obs in pts:
                aw_specs.append(
                    {
                        "solute": s_name,
                        "temp_k": 298.15,
                        "x_water": xw,
                        "x_solute": 1.0 - xw,
                        "aw_obs": aw_obs,
                        "source": "Marcolli & Peter (2005)",
                        "doi": "10.5194/acp-5-1545-2005",
                    }
                )

        # Zafarani-Moattar et al. (2016) Set #2: ALL 19 D-Sucrose points (298.15 K)
        suc_zm2016 = [
            (0.4335, 0.9919), (0.6622, 0.9873), (0.7615, 0.9852), (0.9766, 0.9812),
            (1.0002, 0.9807), (1.1848, 0.9764), (1.2152, 0.9754), (1.2570, 0.9749),
            (1.4139, 0.9718), (1.7817, 0.9633), (1.9074, 0.9596), (2.3272, 0.9494),
            (2.5131, 0.9449), (2.5355, 0.9434), (2.7387, 0.9377), (2.8242, 0.9360),
            (4.2075, 0.8994), (5.3280, 0.8697), (5.3643, 0.8668),
        ]
        n_w_kg = 1000.0 / MW_WATER
        for m_mol, aw_obs in suc_zm2016:
            xw = n_w_kg / (n_w_kg + m_mol)
            aw_specs.append(
                {
                    "solute": "Sucrose",
                    "temp_k": 298.15,
                    "x_water": xw,
                    "x_solute": 1.0 - xw,
                    "aw_obs": aw_obs,
                    "source": "Zafarani-Moattar et al. (2016)",
                    "doi": "10.1016/j.fluid.2016.08.025",
                }
            )

        # Kushare et al. (2019) Set #0: Urea 298.15 K (10 non-zero molalities)
        urea_kush2019 = [
            (0.1140, 0.9979), (0.19362, 0.9965), (0.28479, 0.9949), (0.39658, 0.9929),
            (0.50814, 0.9910), (0.60506, 0.9894), (0.6864, 0.9880), (0.8137, 0.9859),
            (0.8799, 0.9848), (1.03192, 0.9824),
        ]
        for m_mol, aw_obs in urea_kush2019:
            xw = n_w_kg / (n_w_kg + m_mol)
            aw_specs.append(
                {
                    "solute": "Urea",
                    "temp_k": 298.15,
                    "x_water": xw,
                    "x_solute": 1.0 - xw,
                    "aw_obs": aw_obs,
                    "source": "Kushare et al. (2019)",
                    "doi": "10.1021/acs.jced.8b01121",
                }
            )

        # Zafarani-Moattar et al. (2019) Set #6: Urea 298.15 K (6 mass fractions)
        mw_urea = _mol_wt(SMILES_MAP["Urea"])
        urea_zm2019 = [
            (0.0477, 0.9859), (0.0508, 0.9840), (0.0535, 0.9829),
            (0.0589, 0.9819), (0.0730, 0.9765), (0.0876, 0.9725),
        ]
        for w_u, aw_obs in urea_zm2019:
            nu = w_u / mw_urea
            nw = (1.0 - w_u) / MW_WATER
            xw = nw / (nw + nu)
            aw_specs.append(
                {
                    "solute": "Urea",
                    "temp_k": 298.15,
                    "x_water": xw,
                    "x_solute": 1.0 - xw,
                    "aw_obs": aw_obs,
                    "source": "Zafarani-Moattar et al. (2019)",
                    "doi": "10.1021/acs.jced.9b00076",
                }
            )

        # Held & Sadowski (2016) Set #5: alpha-D-Trehalose 310.15 K (10 osmotic coefficients -> exact a_w)
        tre_hs2016 = [
            (0.0499, 1.0307), (0.0998, 1.0365), (0.1997, 1.0197), (0.2995, 0.9990),
            (0.3989, 1.0097), (0.4992, 1.0224), (0.5995, 0.9904), (0.6932, 1.0189),
            (1.4691, 1.0634), (1.9824, 1.0799),
        ]
        for m_mol, phi_val in tre_hs2016:
            xw = n_w_kg / (n_w_kg + m_mol)
            aw_obs = float(math.exp(-phi_val * (MW_WATER / 1000.0) * m_mol))
            aw_specs.append(
                {
                    "solute": "D-Trehalose",
                    "temp_k": 310.15,
                    "x_water": xw,
                    "x_solute": 1.0 - xw,
                    "aw_obs": round(aw_obs, 6),
                    "source": "Held & Sadowski (2016)",
                    "doi": "10.1016/j.fluid.2015.07.004",
                }
            )

        # Group isothermal a_w specs by solute for fast batched openCOSMORS24a evaluation
        by_sol_aw: dict[str, list[int]] = {}
        for idx_s, sp in enumerate(aw_specs):
            by_sol_aw.setdefault(sp["solute"], []).append(idx_s)
        orca_aw_vals: list[float | None] = [None] * len(aw_specs)
        for sol_name, idxs in by_sol_aw.items():
            jobs = [([aw_specs[i]["x_solute"]], aw_specs[i]["temp_k"]) for i in idxs]
            preds = _orca_aw_batch([sol_name], jobs)
            for i, pval in zip(idxs, preds):
                orca_aw_vals[i] = pval

        aw_rows: list[dict[str, Any]] = []
        for idx_s, sp in enumerate(aw_specs):
            sac_v = _sac_aw([sp["solute"]], [sp["x_solute"]], sp["temp_k"])
            orca_v = orca_aw_vals[idx_s]
            raoult_v = float(sp["x_water"])
            obs_v = float(sp["aw_obs"])
            aw_rows.append(
                {
                    "solute": sp["solute"],
                    "temp_k": sp["temp_k"],
                    "x_water": round(sp["x_water"], 6),
                    "aw_obs": round(obs_v, 6),
                    "aw_raoult": round(raoult_v, 6),
                    "aw_cosmo_sac": round(sac_v, 6) if sac_v is not None else None,
                    "aw_orca_cpcm": round(orca_v, 6) if orca_v is not None else None,
                    "err_raoult": round(raoult_v - obs_v, 6),
                    "err_cosmo_sac": round(sac_v - obs_v, 6) if sac_v is not None else None,
                    "err_orca_cpcm": round(orca_v - obs_v, 6) if orca_v is not None else None,
                    "source": sp["source"],
                    "doi": sp["doi"],
                }
            )

        # --- A4 + C3: Solid-Liquid Ice Freezing-Point Depression T_m ---
        tm_specs: list[dict[str, Any]] = []

        def _wt_to_x(sol_wt_pairs: list[tuple[str, float]]) -> tuple[list[str], list[float], float]:
            tot_w = sum(w for _, w in sol_wt_pairs)
            w_wat = 100.0 - tot_w
            moles = [w / _mol_wt(SMILES_MAP[sn]) for sn, w in sol_wt_pairs]
            n_wat = w_wat / MW_WATER
            n_tot = sum(moles) + n_wat
            return [sn for sn, _ in sol_wt_pairs], [m / n_tot for m in moles], n_wat / n_tot

        # Primary binary DMSO (Mohs 2011, Weng 2011, Plowas 2013)
        for xw, tm_k in [(0.973, 269.723), (0.899, 257.739), (0.847, 240.369), (0.800, 222.417), (0.751, 217.268)]:
            tm_specs.append({
                "system": "DMSO", "solutes": ["DMSO"], "x_sols": [1.0 - xw], "x_water": xw,
                "wt_pct_total": round(100.0 * (1.0 - xw) * _mol_wt(SMILES_MAP["DMSO"]) / ((1.0 - xw) * _mol_wt(SMILES_MAP["DMSO"]) + xw * MW_WATER), 2),
                "tm_obs_k": tm_k, "provenance_tier": "primary_experimental_binary",
                "source": "Mohs et al. (2011)", "doi": "10.1016/j.fluid.2011.01.026",
            })
        for m_dmso, tm_k in [(1.0, 271.53), (2.0, 268.94), (3.0, 266.20), (5.0, 260.12), (9.0, 245.67)]:
            xw = n_w_kg / (n_w_kg + m_dmso)
            wt_d = 100.0 * (m_dmso * _mol_wt(SMILES_MAP["DMSO"])) / (1000.0 + m_dmso * _mol_wt(SMILES_MAP["DMSO"]))
            tm_specs.append({
                "system": "DMSO", "solutes": ["DMSO"], "x_sols": [1.0 - xw], "x_water": xw,
                "wt_pct_total": round(wt_d, 2), "tm_obs_k": tm_k,
                "provenance_tier": "primary_experimental_binary",
                "source": "Weng et al. (2011)", "doi": "10.1021/je2002607",
            })
        xw_p = 1.0 - 0.0513
        tm_specs.append({
            "system": "DMSO", "solutes": ["DMSO"], "x_sols": [0.0513], "x_water": xw_p,
            "wt_pct_total": round(100.0 * 0.0513 * _mol_wt(SMILES_MAP["DMSO"]) / (0.0513 * _mol_wt(SMILES_MAP["DMSO"]) + xw_p * MW_WATER), 2),
            "tm_obs_k": 270.2, "provenance_tier": "primary_experimental_binary",
            "source": "Plowas et al. (2013)", "doi": "10.1021/je400149j",
        })

        # Primary binary 1,4-Butanediol (Zobrist 2008)
        for w2, tm_k in [(0.101, 270.2), (0.199, 267.3), (0.304, 263.2), (0.396, 258.4)]:
            sols, xs, xw = _wt_to_x([("1,4-Butanediol", w2 * 100.0)])
            tm_specs.append({
                "system": "1,4-Butanediol", "solutes": sols, "x_sols": xs, "x_water": xw,
                "wt_pct_total": round(w2 * 100.0, 2), "tm_obs_k": tm_k,
                "provenance_tier": "primary_experimental_binary",
                "source": "Zobrist et al. (2008)", "doi": "10.5194/acp-8-5221-2008",
            })

        # Primary binary D-Sucrose (Migliori 2007)
        for w2, tm_k in [(0.05, 272.65), (0.10, 272.25), (0.20, 271.65), (0.30, 270.25), (0.40, 268.65), (0.50, 263.85), (0.60, 260.15)]:
            sols, xs, xw = _wt_to_x([("Sucrose", w2 * 100.0)])
            tm_specs.append({
                "system": "Sucrose", "solutes": sols, "x_sols": xs, "x_water": xw,
                "wt_pct_total": round(w2 * 100.0, 2), "tm_obs_k": tm_k,
                "provenance_tier": "primary_experimental_binary",
                "source": "Migliori et al. (2007)", "doi": "10.1021/je700062x",
            })

        # Primary binary Raffinose (Zobrist 2008)
        for w2, tm_k in [(0.101, 272.9), (0.201, 272.0), (0.400, 269.2), (0.514, 265.8)]:
            sols, xs, xw = _wt_to_x([("Raffinose", w2 * 100.0)])
            tm_specs.append({
                "system": "Raffinose", "solutes": sols, "x_sols": xs, "x_water": xw,
                "wt_pct_total": round(w2 * 100.0, 2), "tm_obs_k": tm_k,
                "provenance_tier": "primary_experimental_binary",
                "source": "Zobrist et al. (2008)", "doi": "10.5194/acp-8-5221-2008",
            })

        # Primary multi-solute cocktails DP6 and VS55 dilutions (Han et al. 2022, carrier-free aq core)
        # 100% DP6: 3.0 M DMSO (234.4 g/L) + 3.0 M PG (228.3 g/L) = 46.27% w/v = 44.9% w/w (density ~1.0305 g/mL)
        # Volumetric dilution d of DP6 (rho_dil = 1 + d * (1.0305 - 1)): wt% = (d * 46.27) / rho_dil
        dp6_ratio_dmso = 234.4 / (234.4 + 228.3)
        for dil, tm_c in [(0.25, -4.0), (0.50, -10.3), (0.75, -19.4), (1.00, -29.8)]:
            rho_d = 1.0 + dil * (46.27 / 44.9 - 1.0)
            tot_wt = (dil * 46.27) / rho_d
            w_dmso = tot_wt * dp6_ratio_dmso
            w_pg = tot_wt * (1.0 - dp6_ratio_dmso)
            sols, xs, xw = _wt_to_x([("DMSO", w_dmso), ("Propylene glycol", w_pg)])
            tm_specs.append({
                "system": f"DP6 ({int(dil*100)}% core)", "solutes": sols, "x_sols": xs, "x_water": xw,
                "wt_pct_total": round(tot_wt, 2), "tm_obs_k": round(tm_c + 273.15, 2),
                "provenance_tier": "primary_experimental_multisolute_core",
                "source": "Han et al. (2022) [aq core; omits 1x EC carrier]", "doi": "10.1016/j.cryobiol.2022.02.005",
            })

        # 100% VS55: 24.22% w/v DMSO + 16.74% w/v PG + 13.96% w/v Formamide = 54.92% w/v (55.00% incl HEPES) = 52.62% w/w
        vs55_sum_wv = 24.22 + 16.74 + 13.96
        for dil, tm_c in [(0.25, -5.2), (0.50, -13.5), (0.75, -27.5), (0.85, -31.2), (0.95, -36.9), (1.00, -44.8)]:
            rho_v = 1.0 + dil * (55.00 / 52.62 - 1.0)
            tot_wt = (dil * vs55_sum_wv) / rho_v
            w_dmso = tot_wt * (24.22 / vs55_sum_wv)
            w_pg = tot_wt * (16.74 / vs55_sum_wv)
            w_form = tot_wt * (13.96 / vs55_sum_wv)
            sols, xs, xw = _wt_to_x([("DMSO", w_dmso), ("Propylene glycol", w_pg), ("Formamide", w_form)])
            tm_specs.append({
                "system": f"VS55 ({int(dil*100)}% core)", "solutes": sols, "x_sols": xs, "x_water": xw,
                "wt_pct_total": round(tot_wt, 2), "tm_obs_k": round(tm_c + 273.15, 2),
                "provenance_tier": "primary_experimental_multisolute_core",
                "source": "Han et al. (2022) [aq core; omits 1x EC carrier]", "doi": "10.1016/j.cryobiol.2022.02.005",
            })

        # Melinder (2010) IIR Secondary-Fluid Handbook T_f Reference Correlations (explicitly segregated!)
        melinder_tf: dict[str, list[tuple[float, float]]] = {
            "Ethylene glycol": [
                (5.0, -1.653), (10.0, -3.401), (15.0, -5.446), (20.0, -7.932), (25.0, -10.960),
                (30.0, -14.597), (35.0, -18.891), (40.0, -23.874), (45.0, -29.575),
                (50.0, -36.028), (55.0, -43.283), (56.0, -44.837),
            ],
            "Propylene glycol": [
                (15.0, -5.004), (20.0, -7.164), (25.0, -9.971), (30.0, -13.082), (35.0, -16.575),
                (40.0, -20.792), (45.0, -26.174), (50.0, -33.104), (55.0, -41.750), (57.0, -45.657),
            ],
            "Glycerol": [
                (19.5, -4.926), (24.5, -6.918), (29.5, -9.224), (34.5, -11.924), (39.5, -15.049),
                (44.5, -18.646), (49.5, -22.853), (54.5, -27.968), (59.5, -34.517), (63.0, -40.385),
            ],
            "Ethanol": [
                (11.0, -5.005), (16.0, -7.659), (21.0, -11.842), (26.0, -16.583), (31.0, -21.338),
                (36.0, -25.878), (41.0, -30.180), (46.0, -34.317), (51.0, -38.343), (56.0, -42.188),
                (60.0, -44.937),
            ],
            "Methanol": [
                (7.8, -5.004), (12.8, -8.862), (17.8, -13.082), (22.8, -17.778), (27.8, -23.023),
                (32.8, -28.872), (37.8, -35.379), (42.8, -42.623), (47.4, -50.035),
            ],
        }
        for s_name, pts in melinder_tf.items():
            for wt_pct, tf_c in pts:
                sols, xs, xw = _wt_to_x([(s_name, wt_pct)])
                tm_specs.append({
                    "system": s_name, "solutes": sols, "x_sols": xs, "x_water": xw,
                    "wt_pct_total": wt_pct, "tm_obs_k": round(tf_c + 273.15, 3),
                    "provenance_tier": "iir_handbook_correlation",
                    "source": "Melinder (2010) IIR Handbook correlation", "doi": "ISBN:978-2-913149-76-2",
                })

        # Solve T_m and evaluate a_w(T_m,obs) for all 3 models
        # Cache COSMORS instances per unique solute tuple for speed
        crs_cache: dict[tuple[str, ...], list[Path] | None] = {}
        for sp in tm_specs:
            key = tuple(sp["solutes"])
            if key not in crs_cache:
                paths = [_get_orca_path(sn) for sn in key]
                crs_cache[key] = None if any(p is None for p in paths) else [p for p in paths if p is not None]

        tm_rows: list[dict[str, Any]] = []
        for sp in tm_specs:
            sols = sp["solutes"]
            xs = sp["x_sols"]
            xw = sp["x_water"]
            tm_obs = float(sp["tm_obs_k"])
            aw_obs_tm = murphy_koop_aw_ice(tm_obs)

            # 1. Ideal Raoult's law
            tm_raoult = _solve_tm(lambda _t, x_val=xw: x_val)

            # 2. COSMO-SAC
            sac_profs = [_get_sac_profile(sn) for sn in sols]
            if all(p is not None for p in sac_profs):
                aw_sac_at_obs = _sac_aw(sols, xs, tm_obs)
                tm_sac = _solve_tm(lambda tk, s_l=sols, x_l=xs: float(_sac_aw(s_l, x_l, tk)))
            else:
                aw_sac_at_obs = None
                tm_sac = None

            # 3. ORCA 6.1.1 CPCM openCOSMORS24a
            key = tuple(sols)
            orca_paths = crs_cache[key]
            if orca_paths is not None:
                def _eval_orca_single(tk: float, p_list=orca_paths, x_l=xs, xw_v=xw) -> float:
                    crs = COSMORS_cls(Param_cls())
                    for p in p_list:
                        crs.add_molecule([str(p)])
                    crs.add_molecule([str(cpcm_water_path)])
                    crs.add_job(np.array([*x_l, xw_v], dtype=float), float(tk), refst="pure_component")
                    res = crs.calculate()
                    return float(xw_v * math.exp(float(res["tot"]["lng"][0, -1])))

                aw_orca_at_obs = _eval_orca_single(tm_obs)
                tm_orca = _solve_tm(_eval_orca_single)
            else:
                aw_orca_at_obs = None
                tm_orca = None

            tm_rows.append(
                {
                    "system": sp["system"],
                    "provenance_tier": sp["provenance_tier"],
                    "wt_pct_total": sp["wt_pct_total"],
                    "x_water": round(xw, 6),
                    "tm_obs_k": round(tm_obs, 3),
                    "tm_obs_c": round(tm_obs - 273.15, 3),
                    "aw_ice_at_tm_obs": round(aw_obs_tm, 6),
                    "tm_raoult_k": round(tm_raoult, 3) if tm_raoult is not None else None,
                    "tm_cosmo_sac_k": round(tm_sac, 3) if tm_sac is not None else None,
                    "tm_orca_cpcm_k": round(tm_orca, 3) if tm_orca is not None else None,
                    "err_tm_raoult_k": round(tm_raoult - tm_obs, 3) if tm_raoult is not None else None,
                    "err_tm_cosmo_sac_k": round(tm_sac - tm_obs, 3) if tm_sac is not None else None,
                    "err_tm_orca_cpcm_k": round(tm_orca - tm_obs, 3) if tm_orca is not None else None,
                    "aw_cosmo_sac_at_tm": round(aw_sac_at_obs, 6) if aw_sac_at_obs is not None else None,
                    "aw_orca_cpcm_at_tm": round(aw_orca_at_obs, 6) if aw_orca_at_obs is not None else None,
                    "source": sp["source"],
                    "doi": sp["doi"],
                }
            )

    # Compute summary metrics cleanly segmented by engine coverage and provenance tier
    def _aw_summary(subset: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {"n_total": len(subset)}
        out["ideal_raoult"] = _reg_stats([r["aw_obs"] for r in subset], [r["aw_raoult"] for r in subset])
        sac_sub = [r for r in subset if r["aw_cosmo_sac"] is not None]
        orca_sub = [r for r in subset if r["aw_orca_cpcm"] is not None]
        both_sub = [r for r in subset if r["aw_cosmo_sac"] is not None and r["aw_orca_cpcm"] is not None]
        out["cosmo_sac_all_covered"] = _reg_stats([r["aw_obs"] for r in sac_sub], [r["aw_cosmo_sac"] for r in sac_sub])
        out["orca_cpcm_all_covered"] = _reg_stats([r["aw_obs"] for r in orca_sub], [r["aw_orca_cpcm"] for r in orca_sub])
        out["head_to_head_both_engines"] = {
            "n": len(both_sub),
            "ideal_raoult": _reg_stats([r["aw_obs"] for r in both_sub], [r["aw_raoult"] for r in both_sub]),
            "cosmo_sac": _reg_stats([r["aw_obs"] for r in both_sub], [r["aw_cosmo_sac"] for r in both_sub]),
            "orca_cpcm": _reg_stats([r["aw_obs"] for r in both_sub], [r["aw_orca_cpcm"] for r in both_sub]),
        }
        return out

    def _tm_summary(subset: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {"n_total": len(subset)}
        r_sub = [r for r in subset if r["tm_raoult_k"] is not None]
        sac_sub = [r for r in subset if r["tm_cosmo_sac_k"] is not None]
        orca_sub = [r for r in subset if r["tm_orca_cpcm_k"] is not None]
        both_sub = [r for r in subset if r["tm_cosmo_sac_k"] is not None and r["tm_orca_cpcm_k"] is not None and r["tm_raoult_k"] is not None]
        out["ideal_raoult_tm_k"] = _reg_stats([r["tm_obs_k"] for r in r_sub], [r["tm_raoult_k"] for r in r_sub])
        out["cosmo_sac_tm_k"] = _reg_stats([r["tm_obs_k"] for r in sac_sub], [r["tm_cosmo_sac_k"] for r in sac_sub])
        out["orca_cpcm_tm_k"] = _reg_stats([r["tm_obs_k"] for r in orca_sub], [r["tm_orca_cpcm_k"] for r in orca_sub])
        sac_r_sub = [r for r in sac_sub if r["tm_raoult_k"] is not None]
        if len(sac_r_sub) >= 2:
            out["ideal_raoult_on_cosmo_sac_solved_tm_k"] = _reg_stats(
                [r["tm_obs_k"] for r in sac_r_sub], [r["tm_raoult_k"] for r in sac_r_sub]
            )
        if len(both_sub) >= 2:
            out["head_to_head_both_engines_tm_k"] = {
                "n": len(both_sub),
                "ideal_raoult": _reg_stats([r["tm_obs_k"] for r in both_sub], [r["tm_raoult_k"] for r in both_sub]),
                "cosmo_sac": _reg_stats([r["tm_obs_k"] for r in both_sub], [r["tm_cosmo_sac_k"] for r in both_sub]),
                "orca_cpcm": _reg_stats([r["tm_obs_k"] for r in both_sub], [r["tm_orca_cpcm_k"] for r in both_sub]),
            }
            out["head_to_head_both_engines_aw"] = {
                "n": len(both_sub),
                "ideal_raoult": _reg_stats([r["aw_ice_at_tm_obs"] for r in both_sub], [r["x_water"] for r in both_sub]),
                "cosmo_sac": _reg_stats([r["aw_ice_at_tm_obs"] for r in both_sub], [r["aw_cosmo_sac_at_tm"] for r in both_sub]),
                "orca_cpcm": _reg_stats([r["aw_ice_at_tm_obs"] for r in both_sub], [r["aw_orca_cpcm_at_tm"] for r in both_sub]),
            }
        return out

    aw_by_solute = {
        sol: _aw_summary([r for r in aw_rows if r["solute"] == sol])
        for sol in sorted({r["solute"] for r in aw_rows})
    }
    tm_prim_bin = [r for r in tm_rows if r["provenance_tier"] == "primary_experimental_binary"]
    tm_prim_multi = [r for r in tm_rows if r["provenance_tier"] == "primary_experimental_multisolute_core"]
    tm_iir = [r for r in tm_rows if r["provenance_tier"] == "iir_handbook_correlation"]
    tm_dmso = [r for r in tm_prim_bin if r["system"] == "DMSO"]
    tm_sugars = [r for r in tm_prim_bin if r["system"] in {"Sucrose", "Raffinose"}]

    write_csv(RESULTS_DIR / "exp6a_stage2_aw_validation.csv", list(aw_rows[0].keys()), aw_rows)
    write_csv(RESULTS_DIR / "exp6a_stage2_tm_validation.csv", list(tm_rows[0].keys()), tm_rows)

    return {
        "murphy_koop_2005_checkpoints": {"aw_ice_273_15k": round(mk_273, 6), "aw_ice_253_15k": round(mk_253, 6)},
        "isothermal_aw_summary": _aw_summary(aw_rows),
        "isothermal_aw_by_solute": aw_by_solute,
        "tm_primary_binary_summary": _tm_summary(tm_prim_bin),
        "tm_primary_binary_dmso_summary": _tm_summary(tm_dmso),
        "tm_primary_binary_sugars_summary": _tm_summary(tm_sugars),
        "tm_primary_multisolute_core_summary": _tm_summary(tm_prim_multi),
        "tm_iir_handbook_melinder_summary": _tm_summary(tm_iir),
        "tm_all_combined_summary": _tm_summary(tm_rows),
        "n_aw_rows": len(aw_rows),
        "n_tm_rows": len(tm_rows),
    }


# =====================================================================
# EXP 6B: STAGE 3 VISCOMETRY/DENSITY + LIVE 100 ps GROMACS NPT
# =====================================================================


def _run_one_100ps_npt(spec: dict[str, Any]) -> dict[str, Any]:
    """Run VCW EM+NVT+1ps box setup followed by continuous 100 ps (50,000 steps) 253.15 K C-rescale NPT."""
    from vcw.stage3_gromacs import simulate_cocktail_md_box

    t_all = time.perf_counter()
    init_res = simulate_cocktail_md_box(**spec["vcw_kwargs"])
    gmx_bin = shutil.which("gmx") or shutil.which("gmx_mpi")
    if not gmx_bin:
        raise RuntimeError("GROMACS binary not found on PATH")

    n_steps = 50000
    dt_ps = 0.002
    dur_ps = n_steps * dt_ps  # 100.0 ps
    with tempfile.TemporaryDirectory(prefix=f"vcw_exp6b_{spec['box_id']}_") as td:
        tp = Path(td)
        (tp / "start.gro").write_text(init_res["gro_content"], encoding="utf-8")
        (tp / "topol.top").write_text(init_res["top_content"], encoding="utf-8")
        # Use exact VCW exported equilibration .mdp (V-rescale + C-rescale, 253.15 K, dt = 0.002 ps, 50,000 steps)
        # Keep nstenergy = 500 (1.0 ps, exact multiple of nstcalcenergy = 100) for clean zero-warning grompp
        mdp_text = (
            init_res["mdp_content"]
            .replace("nsteps                  = 50000", f"nsteps                  = {n_steps}")
            .replace("tau_t                   = 0.5", "tau_t                   = 0.1")
            .replace("tau_p                   = 2.0", "tau_p                   = 1.2")
        )
        (tp / "npt100.mdp").write_text(mdp_text, encoding="utf-8")
        t_md = time.perf_counter()
        g_proc = subprocess.run(
            [gmx_bin, "grompp", "-f", "npt100.mdp", "-c", "start.gro", "-p", "topol.top", "-o", "npt100.tpr"],
            cwd=tp,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if g_proc.returncode != 0:
            raise RuntimeError(f"grompp failed for {spec['box_id']}: {g_proc.stderr[-1200:]}")
        m_proc = subprocess.run(
            [gmx_bin, "mdrun", "-deffnm", "npt100", "-ntmpi", "1", "-ntomp", "4"],
            cwd=tp,
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        md_wall_s = time.perf_counter() - t_md
        if m_proc.returncode != 0:
            raise RuntimeError(f"mdrun failed for {spec['box_id']}: {m_proc.stderr[-400:]}")

        # Extract full time-series density, temperature, and pressure (0 to 100 ps)
        en_full = subprocess.run(
            [gmx_bin, "energy", "-f", "npt100.edr", "-o", "series.xvg"],
            input="Temperature\nPressure\nDensity\n\n",
            cwd=tp,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        # Extract last-50 ps (50 to 100 ps) equilibrated statistics directly from gmx energy
        en_eq = subprocess.run(
            [gmx_bin, "energy", "-f", "npt100.edr", "-b", "50.0", "-o", "eq50_100.xvg"],
            input="Temperature\nPressure\nDensity\n\n",
            cwd=tp,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        _ = en_full
        times: list[float] = []
        temps: list[float] = []
        press: list[float] = []
        rhos: list[float] = []
        for ln in (tp / "series.xvg").read_text(encoding="utf-8", errors="replace").splitlines():
            s = ln.strip()
            if not s or s.startswith(("#", "@")):
                continue
            pts = s.split()
            if len(pts) >= 4:
                times.append(float(pts[0]))
                temps.append(float(pts[1]))
                press.append(float(pts[2]))
                rhos.append(float(pts[3]))

        t_arr = np.asarray(times, dtype=float)
        rho_arr = np.asarray(rhos, dtype=float)
        temp_arr = np.asarray(temps, dtype=float)
        p_arr = np.asarray(press, dtype=float)

        # Compute window means at [0-5], [5-10], [10-20], [20-50], [50-100] ps and checkpoint snapshots
        windows: dict[str, dict[str, float]] = {}
        for w_lbl, t0, t1 in (
            ("0_to_5ps", 0.0, 5.0),
            ("5_to_20ps", 5.0, 20.0),
            ("20_to_50ps", 20.0, 50.0),
            ("50_to_100ps", 50.0, 100.01),
            ("75_to_100ps", 75.0, 100.01),
        ):
            m = (t_arr >= t0) & (t_arr <= t1)
            if np.any(m):
                windows[w_lbl] = {
                    "density_mean_kg_m3": round(float(np.mean(rho_arr[m])), 2),
                    "density_std_kg_m3": round(float(np.std(rho_arr[m], ddof=1)) if int(np.sum(m)) > 1 else 0.0, 2),
                    "temp_mean_k": round(float(np.mean(temp_arr[m])), 2),
                    "pressure_mean_bar": round(float(np.mean(p_arr[m])), 1),
                }

        # Parse gmx energy last-50 ps drift
        eq_drift = None
        for eln in (en_eq.stdout or "").splitlines():
            pts = eln.split()
            if len(pts) >= 5 and pts[0] == "Density":
                try:
                    eq_drift = round(float(pts[4]), 2)
                except ValueError:
                    pass

        # Sample trajectory points every 5 ps for plotting & CSV
        sampled_traj: list[dict[str, Any]] = []
        for target_t in [0.0, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]:
            idx_near = int(np.argmin(np.abs(t_arr - target_t)))
            sampled_traj.append(
                {
                    "box_id": spec["box_id"],
                    "label": spec["label"],
                    "time_ps": round(float(t_arr[idx_near]), 2),
                    "temperature_k": round(float(temp_arr[idx_near]), 2),
                    "pressure_bar": round(float(p_arr[idx_near]), 1),
                    "density_kg_m3": round(float(rho_arr[idx_near]), 2),
                }
            )

    eq50 = windows["50_to_100ps"]
    eq75 = windows["75_to_100ps"]
    ref_rho = spec.get("ref_density_253k_kg_m3")
    err_1ps = round(float(init_res["npt_density_kg_m3"]) - ref_rho, 2) if ref_rho is not None else None
    err_50_100 = round(float(eq50["density_mean_kg_m3"]) - ref_rho, 2) if ref_rho is not None else None
    pct_err_50_100 = round(100.0 * err_50_100 / ref_rho, 2) if (err_50_100 is not None and ref_rho) else None

    return {
        "box_id": spec["box_id"],
        "label": spec["label"],
        "actual_box_wt_pct": init_res["actual_box_wt_pct"],
        "total_solute_molecules": init_res["total_solute_molecules"],
        "water_molecules_in_box": init_res["water_molecules_in_box"],
        "init_1ps_density_kg_m3": init_res["npt_density_kg_m3"],
        "init_1ps_temperature_k": init_res["npt_temperature_k"],
        "npt_duration_ps": dur_ps,
        "npt_steps": n_steps,
        "eq_50_100ps_density_mean_kg_m3": eq50["density_mean_kg_m3"],
        "eq_50_100ps_density_std_kg_m3": eq50["density_std_kg_m3"],
        "eq_50_100ps_density_drift_kg_m3": eq_drift,
        "eq_50_100ps_temp_mean_k": eq50["temp_mean_k"],
        "eq_50_100ps_pressure_mean_bar": eq50["pressure_mean_bar"],
        "eq_75_100ps_density_mean_kg_m3": eq75["density_mean_kg_m3"],
        "density_shift_1ps_to_eq_kg_m3": round(eq50["density_mean_kg_m3"] - float(init_res["npt_density_kg_m3"]), 2),
        "ref_density_253k_kg_m3": ref_rho,
        "ref_density_source": spec.get("ref_density_source"),
        "err_1ps_vs_ref_kg_m3": err_1ps,
        "err_eq_50_100ps_vs_ref_kg_m3": err_50_100,
        "rel_err_eq_50_100ps_pct": pct_err_50_100,
        "md_100ps_wall_time_s": round(md_wall_s, 2),
        "total_wall_time_s": round(time.perf_counter() - t_all, 2),
        "windows": windows,
        "sampled_trajectory": sampled_traj,
    }


def _run_exp6b_stage3_viscometry_and_100ps_md() -> dict[str, Any]:
    """Validate Stage 3 rheology against primary ThermoML & Melinder IIR curves + 100 ps 253.15 K NPT MD."""
    from vcw.stage3_gromacs import compute_mixture_rheology_and_tg

    visc_rows: list[dict[str, Any]] = []

    def _add_visc(
        sol_name: str,
        wt_pct: float,
        temp_k: float,
        eta_obs: float,
        rho_obs: float | None,
        prov_tier: str,
        source: str,
        doi: str,
    ) -> None:
        from vcw.stage3_gromacs import _subzero_vft_viscosity

        smi = SMILES_MAP[sol_name]
        slots = [(smi, wt_pct)] if wt_pct > 1e-6 else []
        vcw_m = compute_mixture_rheology_and_tg(slots, 100.0 - wt_pct)
        eta_298 = float(vcw_m["est_viscosity_298k_mpas"])
        tg_mix_k = float(vcw_m["est_tg_c"]) + 273.15
        eta_vcw_t = eta_298 if abs(temp_k - 298.15) < 0.05 else float(_subzero_vft_viscosity(eta_298, tg_mix_k, temp_k))
        eta_arr_t = eta_298 if abs(temp_k - 298.15) < 0.05 else _arrhenius_scale(eta_298, temp_k)
        log_err_vcw = math.log10(max(eta_vcw_t, 1e-9)) - math.log10(max(eta_obs, 1e-9))
        log_err_arr = math.log10(max(eta_arr_t, 1e-9)) - math.log10(max(eta_obs, 1e-9))
        rel_err_vcw = (eta_vcw_t - eta_obs) / eta_obs
        fold_vcw = max(eta_vcw_t / eta_obs, eta_obs / eta_vcw_t)
        fold_arr = max(eta_arr_t / eta_obs, eta_obs / eta_arr_t)
        visc_rows.append(
            {
                "solute": sol_name,
                "provenance_tier": prov_tier,
                "temp_k": round(temp_k, 2),
                "temp_c": round(temp_k - 273.15, 2),
                "wt_pct": round(wt_pct, 2),
                "rho_obs_kg_m3": round(rho_obs, 2) if rho_obs is not None else None,
                "eta_obs_mpas": round(eta_obs, 4),
                "eta_vcw_mpas": round(eta_vcw_t, 4),
                "eta_arrhenius_mpas": round(eta_arr_t, 4),
                "rel_err_vcw_pct": round(100.0 * rel_err_vcw, 2),
                "log10_err_vcw": round(log_err_vcw, 4),
                "log10_err_arrhenius": round(log_err_arr, 4),
                "fold_err_vcw": round(fold_vcw, 3),
                "fold_err_arrhenius": round(fold_arr, 3),
                "source": source,
                "doi": doi,
            }
        )

    def _x_to_wt(sol_name: str, x_sol: float) -> float:
        mw = _mol_wt(SMILES_MAP[sol_name])
        return 100.0 * (x_sol * mw) / (x_sol * mw + (1.0 - x_sol) * MW_WATER)

    # 1. Grande et al. (2007) primary 298.15 K DMSO + water (n = 23 non-zero points)
    grande_dmso = [
        (0.0238, 1009.50, 1.0331), (0.0489, 1021.56, 1.2576), (0.0796, 1034.64, 1.5966),
        (0.1183, 1048.91, 2.0675), (0.1587, 1061.32, 2.5493), (0.2036, 1072.50, 3.0165),
        (0.2379, 1079.21, 3.3011), (0.2768, 1085.26, 3.5372), (0.3074, 1088.96, 3.6564),
        (0.3335, 1091.44, 3.7144), (0.3638, 1093.61, 3.7353), (0.3906, 1095.11, 3.7169),
        (0.4412, 1097.04, 3.6062), (0.5193, 1098.34, 3.3124), (0.5677, 1098.66, 3.1016),
        (0.6195, 1098.86, 2.8832), (0.6813, 1098.85, 2.6556), (0.7595, 1098.49, 2.4317),
        (0.8095, 1098.02, 2.3203), (0.8856, 1097.30, 2.1754), (0.9407, 1096.83, 2.0799),
        (0.9781, 1096.41, 2.0241), (1.0000, 1096.29, 1.9960),
    ]
    for xd, rho, eta in grande_dmso:
        _add_visc("DMSO", _x_to_wt("DMSO", xd), 298.15, eta, rho, "primary_thermoml_298k", "Grande et al. (2007)", "10.1016/j.jct.2006.12.012")

    # 2. George & Sastry (2003) primary 298.15 K diols (variable is x_H2O)
    gs_pg = [
        (0.0440, 1033.39, 41.249), (0.0987, 1034.15, 38.410), (0.1484, 1034.84, 35.744),
        (0.2498, 1036.30, 30.202), (0.3494, 1037.80, 24.829), (0.4494, 1039.24, 19.708),
        (0.5029, 1039.87, 17.139), (0.5499, 1040.27, 14.997), (0.5597, 1040.33, 14.565),
        (0.6501, 1040.20, 10.839), (0.7499, 1037.73, 7.287), (0.8500, 1030.31, 4.325),
        (0.9003, 1023.26, 3.049), (0.9115, 1021.26, 2.782), (0.9154, 1020.51, 2.692),
        (0.9270, 1018.16, 2.425), (0.9367, 1016.02, 2.208), (0.9504, 1012.69, 1.907),
        (0.9551, 1011.46, 1.806), (0.9600, 1010.13, 1.701), (0.9696, 1007.36, 1.501),
        (0.9797, 1004.21, 1.294), (0.9902, 1000.65, 1.083), (0.9923, 999.90, 1.041),
        (0.9948, 998.99, 0.992),
    ]
    for xw, rho, eta in gs_pg:
        _add_visc("Propylene glycol", _x_to_wt("Propylene glycol", 1.0 - xw), 298.15, eta, rho, "primary_thermoml_298k", "George & Sastry (2003)", "10.1021/je0340755")

    gs_13pdo = [
        (0.0622, 1050.19, 37.147), (0.1496, 1050.32, 32.924), (0.2563, 1050.38, 27.677),
        (0.3500, 1050.30, 23.093), (0.4555, 1049.74, 18.092), (0.5000, 1049.21, 16.068),
        (0.5548, 1048.18, 13.670), (0.6522, 1044.85, 9.731), (0.7553, 1038.16, 6.136),
        (0.8522, 1027.32, 3.434), (0.9085, 1018.19, 2.220), (0.9147, 1017.03, 2.104),
        (0.9255, 1014.92, 1.910), (0.9350, 1012.97, 1.749), (0.9548, 1008.63, 1.442),
        (0.9556, 1008.44, 1.430), (0.9602, 1007.37, 1.365), (0.9700, 1005.00, 1.233),
        (0.9801, 1002.45, 1.107), (0.9897, 999.90, 0.997), (0.9921, 999.25, 0.971),
        (0.9951, 998.42, 0.939),
    ]
    for xw, rho, eta in gs_13pdo:
        _add_visc("1,3-Propanediol", _x_to_wt("1,3-Propanediol", 1.0 - xw), 298.15, eta, rho, "primary_thermoml_298k", "George & Sastry (2003)", "10.1021/je0340755")

    gs_23bdo = [
        (0.0546, 999.76, 41.887), (0.1435, 1001.87, 36.730), (0.2458, 1004.58, 30.500),
        (0.3539, 1007.87, 24.044), (0.4502, 1011.19, 18.635), (0.4989, 1013.01, 16.077),
        (0.5503, 1014.99, 13.544), (0.6581, 1019.13, 8.918), (0.7518, 1021.95, 5.811),
        (0.8626, 1021.36, 3.267), (0.9092, 1017.89, 2.463), (0.9148, 1017.25, 2.372),
        (0.9248, 1015.95, 2.210), (0.9305, 1015.11, 2.118), (0.9350, 1014.40, 2.044),
        (0.9452, 1012.61, 1.878), (0.9542, 1010.78, 1.729), (0.9703, 1006.89, 1.453),
        (0.9800, 1004.10, 1.278), (0.9903, 1000.70, 1.083), (0.9925, 999.91, 1.040),
        (0.9951, 998.95, 0.990),
    ]
    for xw, rho, eta in gs_23bdo:
        _add_visc("2,3-Butanediol", _x_to_wt("2,3-Butanediol", 1.0 - xw), 298.15, eta, rho, "primary_thermoml_298k", "George & Sastry (2003)", "10.1021/je0340755")

    # 3. Hoga, Torres & Volpe (2018) primary 298.15 K Glycerol, EG, Ethanol (non-zero points)
    hoga_gly = [
        (0.0998, 1086.64, 2.6306), (0.1549, 1119.16, 4.4156), (0.2534, 1159.99, 10.400),
        (0.2959, 1173.10, 14.914), (0.3504, 1187.09, 22.908), (0.4006, 1197.86, 33.730),
        (0.4983, 1214.40, 65.723), (0.6046, 1227.93, 126.31), (0.7006, 1237.44, 220.14),
        (0.7942, 1245.06, 358.24), (0.8993, 1251.84, 584.38), (1.0000, 1257.65, 900.44),
    ]
    for xs, rho, eta in hoga_gly:
        _add_visc("Glycerol", _x_to_wt("Glycerol", xs), 298.15, eta, rho, "primary_thermoml_298k", "Hoga et al. (2018)", "10.1016/j.jct.2018.02.022")

    hoga_eg = [
        (0.0494, 1016.76, 1.2528), (0.0986, 1032.78, 1.6802), (0.1483, 1046.12, 2.1667),
        (0.2072, 1058.86, 2.8109), (0.2980, 1073.51, 3.9358), (0.3921, 1084.09, 5.2608),
        (0.5007, 1092.56, 6.9593), (0.6004, 1098.09, 8.6621), (0.7012, 1102.30, 10.549),
        (0.7907, 1105.22, 12.236), (0.8900, 1107.80, 14.115), (1.0000, 1110.23, 16.223),
    ]
    for xs, rho, eta in hoga_eg:
        _add_visc("Ethylene glycol", _x_to_wt("Ethylene glycol", xs), 298.15, eta, rho, "primary_thermoml_298k", "Hoga et al. (2018)", "10.1016/j.jct.2018.02.022")

    hoga_etoh = [
        (0.0497, 977.99, 1.4322), (0.1004, 961.40, 1.9469), (0.1499, 948.90, 2.2424),
        (0.1984, 931.84, 2.3706), (0.2499, 918.95, 2.4286), (0.3499, 892.28, 2.2633),
        (0.4989, 860.04, 1.9557), (0.6956, 826.05, 1.5722), (1.0000, 785.26, 1.0914),
    ]
    for xs, rho, eta in hoga_etoh:
        _add_visc("Ethanol", _x_to_wt("Ethanol", xs), 298.15, eta, rho, "primary_thermoml_298k", "Hoga et al. (2018)", "10.1016/j.jct.2018.02.022")

    # 4. Sun & Teja (2003/2004) primary near-ambient EG and PG
    for tk, xs, rho, eta in [(296.45, 0.25, 1068.0, 3.69), (297.05, 0.50, 1094.0, 7.61), (297.35, 0.75, 1106.0, 12.3)]:
        _add_visc("Ethylene glycol", _x_to_wt("Ethylene glycol", xs), tk, eta, rho, "primary_thermoml_298k", "Sun & Teja (2003)", "10.1021/je025610o")
    for tk, xs, rho, eta in [(296.65, 0.25, 1040.0, 7.39), (297.05, 0.50, 1042.0, 17.5), (296.80, 0.75, 1038.0, 32.4)]:
        _add_visc("Propylene glycol", _x_to_wt("Propylene glycol", xs), tk, eta, rho, "primary_thermoml_298k", "Sun & Teja (2004)", "10.1021/je049960h")

    # 5. Migliori et al. (2007) primary sub-zero/near-zero Sucrose (268.15, 273.15, 293.15 K)
    mig_suc = [
        (40.0, 268.15, 25.48), (40.0, 273.15, 19.81), (40.0, 293.15, 7.53),
        (50.0, 268.15, 92.4), (50.0, 273.15, 66.8), (50.0, 293.15, 20.09),
        (60.0, 268.15, 491.8), (60.0, 273.15, 316.5), (60.0, 293.15, 83.9),
    ]
    for wt_s, tk, eta in mig_suc:
        tier = "primary_thermoml_subzero" if tk <= 273.2 else "primary_thermoml_298k"
        _add_visc("Sucrose", wt_s, tk, eta, None, tier, "Migliori et al. (2007)", "10.1021/je700062x")

    # 6. Melinder (2010) IIR Secondary-Fluid Handbook Reference Correlations (explicitly segregated!)
    melinder_visc: list[tuple[str, float, list[tuple[float, float, float]]]] = [
        ("Ethylene glycol", 243.15, [(46.0, 1080.11, 34.53), (51.0, 1087.90, 43.31), (56.0, 1093.98, 55.99)]),
        ("Ethylene glycol", 253.15, [(41.0, 1069.16, 15.64), (46.0, 1077.54, 18.79), (51.0, 1085.01, 22.98), (56.0, 1090.98, 28.76)]),
        ("Ethylene glycol", 263.15, [(26.0, 1041.04, 5.832), (31.0, 1049.54, 6.826), (36.0, 1058.01, 7.975), (41.0, 1066.33, 9.352), (46.0, 1074.27, 11.07), (51.0, 1081.44, 13.30), (56.0, 1087.30, 16.23)]),
        ("Ethylene glycol", 273.15, [(11.0, 1016.11, 2.418), (21.0, 1031.48, 3.303), (31.0, 1047.13, 4.443), (41.0, 1062.81, 5.979), (51.0, 1077.25, 8.306), (56.0, 1082.99, 9.941)]),
        ("Ethylene glycol", 298.15, [(11.0, 1011.75, 1.154), (21.0, 1024.79, 1.492), (31.0, 1037.91, 1.929), (41.0, 1051.43, 2.524), (51.0, 1064.39, 3.360), (56.0, 1069.69, 3.854)]),
        ("Propylene glycol", 243.15, [(52.0, 1065.65, 262.84), (57.0, 1069.69, 351.70)]),
        ("Propylene glycol", 253.15, [(42.0, 1051.79, 55.14), (47.0, 1057.04, 73.30), (52.0, 1061.69, 97.05), (57.0, 1065.61, 132.69)]),
        ("Propylene glycol", 263.15, [(27.0, 1030.37, 10.39), (32.0, 1036.97, 13.95), (37.0, 1042.89, 18.59), (42.0, 1048.12, 24.48), (47.0, 1052.82, 31.91), (52.0, 1057.06, 41.77), (57.0, 1060.63, 56.66)]),
        ("Propylene glycol", 298.15, [(15.0, 1009.01, 1.495), (22.0, 1014.69, 1.919), (32.0, 1023.53, 2.727), (42.0, 1030.77, 3.923), (52.0, 1036.61, 5.580), (57.0, 1038.28, 6.696)]),
        ("Glycerol", 243.15, [(58.0, 1171.88, 223.76), (63.0, 1187.83, 407.49)]),
        ("Glycerol", 253.15, [(48.0, 1138.08, 42.53), (53.0, 1153.09, 60.78), (58.0, 1167.74, 91.43), (63.0, 1183.79, 159.20)]),
        ("Glycerol", 263.15, [(33.0, 1088.92, 8.722), (38.0, 1104.06, 11.56), (43.0, 1119.48, 15.71), (48.0, 1134.51, 21.57), (53.0, 1148.86, 29.92), (58.0, 1163.10, 43.41), (63.0, 1179.08, 71.51)]),
        ("Glycerol", 273.15, [(19.5, 1050.36, 3.352), (28.0, 1072.74, 4.471), (38.0, 1101.23, 7.067), (48.0, 1130.47, 12.45), (58.0, 1158.11, 23.46), (63.0, 1173.88, 36.43)]),
        ("Glycerol", 298.15, [(19.5, 1042.73, 1.483), (28.0, 1064.26, 2.039), (38.0, 1091.39, 2.913), (48.0, 1119.06, 4.624), (58.0, 1145.01, 7.735), (63.0, 1159.90, 10.72)]),
        ("Ethanol", 243.15, [(45.0, 960.87, 47.37), (50.0, 952.72, 41.49), (55.0, 943.19, 34.44), (60.0, 932.08, 26.88)]),
        ("Ethanol", 253.15, [(30.0, 973.04, 24.11), (35.0, 968.37, 24.49), (40.0, 961.94, 24.06), (45.0, 954.03, 22.75), (50.0, 945.01, 20.60), (55.0, 935.07, 17.80), (60.0, 924.00, 14.71)]),
        ("Methanol", 243.15, [(37.4, 963.38, 14.84), (42.4, 957.59, 14.16), (47.4, 950.80, 12.96)]),
        ("Methanol", 253.15, [(27.4, 969.73, 8.793), (32.4, 964.99, 8.841), (37.4, 959.29, 8.709), (42.4, 952.58, 8.393), (47.4, 944.99, 7.838)]),
    ]
    for s_name, tk, pts in melinder_visc:
        tier = "iir_handbook_subzero" if tk <= 273.2 else "iir_handbook_298k"
        for wt_p, rho, eta in pts:
            _add_visc(s_name, wt_p, tk, eta, rho, tier, "Melinder (2010) IIR Handbook correlation", "ISBN:978-2-913149-76-2")

    def _visc_summary(subset: list[dict[str, Any]]) -> dict[str, Any]:
        if not subset:
            return {"n": 0}
        le_v = np.array([abs(r["log10_err_vcw"]) for r in subset], dtype=float)
        le_a = np.array([abs(r["log10_err_arrhenius"]) for r in subset], dtype=float)
        f_v = np.array([r["fold_err_vcw"] for r in subset], dtype=float)
        f_a = np.array([r["fold_err_arrhenius"] for r in subset], dtype=float)
        bias_v = np.array([r["log10_err_vcw"] for r in subset], dtype=float)
        return {
            "n": len(subset),
            "vcw_mae_log10": round(float(np.mean(le_v)), 4),
            "vcw_rmse_log10": round(float(np.sqrt(np.mean(le_v**2))), 4),
            "vcw_mean_bias_log10": round(float(np.mean(bias_v)), 4),
            "vcw_median_fold_err": round(float(np.median(f_v)), 3),
            "vcw_max_fold_err": round(float(np.max(f_v)), 3),
            "arrhenius_mae_log10": round(float(np.mean(le_a)), 4),
            "arrhenius_rmse_log10": round(float(np.sqrt(np.mean(le_a**2))), 4),
            "arrhenius_median_fold_err": round(float(np.median(f_a)), 3),
            "arrhenius_max_fold_err": round(float(np.max(f_a)), 3),
        }

    # Explicit quantitative audit of VCW v1.9.4 298.15 K DMSO curve against Grande et al. (2007)
    dmso_vcw_40 = compute_mixture_rheology_and_tg([("CS(C)=O", 40.0)], 60.0)["est_viscosity_298k_mpas"]
    dmso_vcw_50 = compute_mixture_rheology_and_tg([("CS(C)=O", 50.0)], 50.0)["est_viscosity_298k_mpas"]
    dmso_vcw_peak = compute_mixture_rheology_and_tg([("CS(C)=O", 71.26)], 28.74)["est_viscosity_298k_mpas"]
    # Exact linear interpolation between bracketing Grande (2007) mole-fraction points for 40 wt% and 50 wt%
    mw_dmso = _mol_wt("CS(C)=O")
    x_40 = (40.0 / mw_dmso) / (40.0 / mw_dmso + 60.0 / MW_WATER)
    x_50 = (50.0 / mw_dmso) / (50.0 / mw_dmso + 50.0 / MW_WATER)
    gx = np.array([p[0] for p in grande_dmso], dtype=float)
    ge = np.array([p[2] for p in grande_dmso], dtype=float)
    dmso_obs_40 = float(np.interp(x_40, gx, ge))
    dmso_obs_50 = float(np.interp(x_50, gx, ge))
    dmso_grande_rows = [r for r in visc_rows if r["solute"] == "DMSO" and r["provenance_tier"] == "primary_thermoml_298k"]
    dmso_anchor_audit = {
        "source": "Grande et al. (2007) J. Chem. Thermodyn. 39, 1049-1056 (10.1016/j.jct.2006.12.012)",
        "true_peak_x_dmso": 0.3638,
        "true_peak_wt_pct": round(_x_to_wt("DMSO", 0.3638), 2),
        "true_peak_eta_298k_mpas": 3.7353,
        "at_peak_vcw_mpas": round(dmso_vcw_peak, 3),
        "at_40wt_x_dmso": round(x_40, 4),
        "at_40wt_vcw_mpas": round(dmso_vcw_40, 3),
        "at_40wt_grande2007_interp_mpas": round(dmso_obs_40, 3),
        "at_40wt_vcw_overestimate_pct": round(100.0 * (dmso_vcw_40 - dmso_obs_40) / dmso_obs_40, 2),
        "at_50wt_x_dmso": round(x_50, 4),
        "at_50wt_vcw_mpas": round(dmso_vcw_50, 3),
        "at_50wt_grande2007_interp_mpas": round(dmso_obs_50, 3),
        "at_50wt_vcw_overestimate_pct": round(100.0 * (dmso_vcw_50 - dmso_obs_50) / dmso_obs_50, 2),
        "grande_23pt_median_fold_err": round(float(np.median([r["fold_err_vcw"] for r in dmso_grande_rows])), 3),
        "grande_23pt_max_fold_err": round(float(np.max([r["fold_err_vcw"] for r in dmso_grande_rows])), 3),
        "dhondge2008_near_zero_density_outlier_flagged": "275.15 K, x_DMSO=0.3984 (1158.3 kg/m^3 omitted; clean 277.15-283.15 K isotherms verified at 1113.7-1108.6 kg/m^3)",
    }

    # --- Live 100 ps (50,000 steps) 253.15 K TIP4P/Ice C-rescale NPT GROMACS Trajectories ---
    md_specs = [
        {
            "box_id": "CK4_GLY40",
            "label": "CK4: Glycerol 40 wt% + TIP4P/Ice H2O 60 wt%",
            "ref_density_253k_kg_m3": None,
            "ref_density_source": "Supercooled below T_f = -15.4 C (no verbatim Melinder -20 C entry; Melinder -10 C brackets 38 wt% = 1104.06 and 43 wt% = 1119.48 kg/m^3)",
            "vcw_kwargs": dict(
                penetrating_cpa_name="Glycerol", penetrating_cpa_smiles="OCC(O)CO", penetrating_cpa_pct=40.0,
                amide_modulator_name="None", amide_modulator_smiles="", amide_modulator_pct=0.0,
                extracellular_sugar_name="None", extracellular_sugar_smiles="", extracellular_sugar_pct=0.0,
                water_pct=60.0, temp_k=253.15, npt_steps=500, run_gmx_md=True,
            ),
        },
        {
            "box_id": "CK1_DMSO_FORM_TRE",
            "label": "CK1: DMSO 25% + Formamide 15% + Trehalose 6% + H2O 54%",
            "ref_density_253k_kg_m3": None,
            "ref_density_source": "Quaternary cocktail (equilibration drift benchmark; no published -20 C pycnometry)",
            "vcw_kwargs": dict(
                penetrating_cpa_name="Dimethyl sulfoxide", penetrating_cpa_smiles="CS(C)=O", penetrating_cpa_pct=25.0,
                amide_modulator_name="Formamide", amide_modulator_smiles="NC=O", amide_modulator_pct=15.0,
                extracellular_sugar_name="D-(+)-Trehalose", extracellular_sugar_smiles=SMILES_MAP["D-Trehalose"], extracellular_sugar_pct=6.0,
                water_pct=54.0, temp_k=253.15, npt_steps=500, run_gmx_md=True,
            ),
        },
        {
            "box_id": "GLY48_MELINDER",
            "label": "Glycerol 48 wt% + TIP4P/Ice H2O 52 wt% (Melinder -20 C)",
            "ref_density_253k_kg_m3": 1138.08,
            "ref_density_source": "Melinder (2010) IIR Handbook verbatim at -20 C, 48 wt% glycerol (1138.08 kg/m^3)",
            "vcw_kwargs": dict(
                penetrating_cpa_name="Glycerol", penetrating_cpa_smiles="OCC(O)CO", penetrating_cpa_pct=48.0,
                amide_modulator_name="None", amide_modulator_smiles="", amide_modulator_pct=0.0,
                extracellular_sugar_name="None", extracellular_sugar_smiles="", extracellular_sugar_pct=0.0,
                water_pct=52.0, temp_k=253.15, npt_steps=500, run_gmx_md=True,
            ),
        },
        {
            "box_id": "EG41_MELINDER",
            "label": "Ethylene glycol 41 wt% + TIP4P/Ice H2O 59 wt% (Melinder -20 C)",
            "ref_density_253k_kg_m3": 1069.16,
            "ref_density_source": "Melinder (2010) IIR Handbook verbatim at -20 C, 41 wt% EG (1069.16 kg/m^3)",
            "vcw_kwargs": dict(
                penetrating_cpa_name="Ethylene glycol", penetrating_cpa_smiles="OCCO", penetrating_cpa_pct=41.0,
                amide_modulator_name="None", amide_modulator_smiles="", amide_modulator_pct=0.0,
                extracellular_sugar_name="None", extracellular_sugar_smiles="", extracellular_sugar_pct=0.0,
                water_pct=59.0, temp_k=253.15, npt_steps=500, run_gmx_md=True,
            ),
        },
    ]

    # Run 2 concurrent 4-thread GROMACS jobs on 10-core Apple M5 for fast deterministic completion
    md_results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_run_one_100ps_npt, sp) for sp in md_specs]
        for fut in futs:
            md_results.append(fut.result())

    traj_csv_rows = [pt for r in md_results for pt in r["sampled_trajectory"]]
    write_csv(RESULTS_DIR / "exp6b_stage3_viscosity_validation.csv", list(visc_rows[0].keys()), visc_rows)
    write_csv(RESULTS_DIR / "exp6b_gromacs_100ps_npt.csv", list(traj_csv_rows[0].keys()), traj_csv_rows)

    return {
        "n_viscosity_rows": len(visc_rows),
        "viscosity_by_tier": {
            "primary_thermoml_298k": _visc_summary([r for r in visc_rows if r["provenance_tier"] == "primary_thermoml_298k"]),
            "primary_thermoml_subzero": _visc_summary([r for r in visc_rows if r["provenance_tier"] == "primary_thermoml_subzero"]),
            "iir_handbook_298k": _visc_summary([r for r in visc_rows if r["provenance_tier"] == "iir_handbook_298k"]),
            "iir_handbook_subzero_all": _visc_summary([r for r in visc_rows if r["provenance_tier"] == "iir_handbook_subzero"]),
            "iir_handbook_minus20c": _visc_summary([r for r in visc_rows if r["provenance_tier"] == "iir_handbook_subzero" and abs(r["temp_c"] + 20.0) < 0.5]),
            "iir_handbook_minus30c": _visc_summary([r for r in visc_rows if r["provenance_tier"] == "iir_handbook_subzero" and abs(r["temp_c"] + 30.0) < 0.5]),
        },
        "viscosity_by_solute_subzero": {
            sol: _visc_summary([r for r in visc_rows if r["solute"] == sol and r["temp_c"] <= 0.5])
            for sol in sorted({r["solute"] for r in visc_rows if r["temp_c"] <= 0.5})
        },
        "dmso_298k_anchor_bias_audit": dmso_anchor_audit,
        "gromacs_100ps_npt_boxes": md_results,
    }


# =====================================================================
# EXP 6C: EXPANDED REAL Tg, MULTI-SOLUTE CWR, ML SURROGATES, TRANSFER & AL
# =====================================================================


def _featurize_generalized(rows: list[dict[str, Any]]) -> np.ndarray:
    """N-component physical featurizer identical to vcw.pipeline_al._featurize_rows on 1-to-3 slot rows.

    Generalizes cleanly to clinical cocktails with 2+ penetrating solutes (e.g. DP6, VS55, VMP, M22)
    without distorting sugar_ratio or amide_ratio, while matching vcw._featurize_rows to 1e-12
    on all binary and standard 3-slot (penetrating + amide + sugar) recipes.
    """
    from vcw.pipeline_al import _solute_descriptors

    feats = np.zeros((len(rows), 11), dtype=float)
    for i, r in enumerate(rows):
        comps: list[tuple[str, str, float]] = r["components"]  # (role, smiles, wt_pct)
        pen_pct = sum(p for role, _, p in comps if role == "penetrating")
        amide_pct = sum(p for role, _, p in comps if role == "amide")
        sugar_pct = sum(p for role, _, p in comps if role == "sugar")
        water_pct = float(r["water_pct"])
        total_solute = 100.0 - water_pct

        amide_ratio = amide_pct / max(pen_pct, 1.0)
        sugar_ratio = sugar_pct / max(total_solute, 1.0)

        polar_density = 0.0
        hbond_molality = 0.0
        pen_logp_num = 0.0
        for role, smi, pct in comps:
            if pct <= 1e-6:
                continue
            mw, logp, tpsa, hb = _solute_descriptors(smi)
            polar_density += pct * (tpsa / max(mw, 1.0))
            hbond_molality += (pct / max(mw, 1.0)) * hb
            if role == "penetrating":
                pen_logp_num += pct * logp
        pen_logp = (pen_logp_num / pen_pct) if pen_pct > 1e-6 else -0.8
        log_cr = math.log10(float(r["cooling_rate_c_min"]))
        feats[i] = [
            pen_pct,
            amide_pct,
            sugar_pct,
            water_pct,
            total_solute,
            amide_ratio,
            sugar_ratio,
            polar_density,
            hbond_molality,
            pen_logp,
            log_cr,
        ]
    return feats


def _run_exp6c_expanded_tg_cwr_ml_al() -> dict[str, Any]:
    """Expanded 40-point Tg benchmark, multi-solute CWR audit, and binary+multi-solute ML & AL."""
    from exp4_stage4_surrogate_biophysics import (
        ClosedFormRBFKernelRidge,
        _bootstrap_metric_ci,
        _expected_calibration_error,
        _fit_bagged_lgbm,
        _inner_cv_select,
        _paired_p_values,
    )
    from vcw.pipeline_al import (
        _featurize_rows,
        _glass_monotone_vector,
        estimate_critical_warming_rate,
        parse_formulation_csv,
    )
    from vcw.schemas import DataOrigin
    from vcw.stage3_gromacs import WATER_TG_CELSIUS, _solute_rheology_params, compute_mixture_rheology_and_tg

    # --- 1. Expanded 40-point measured aqueous Tg benchmark (Gordon-Taylor vs Linear mixing) ---
    tg_specs: list[dict[str, Any]] = []

    def _add_tg(label: str, group: str, slots: list[tuple[str, float]], obs_tg_c: float, source: str, doi: str) -> None:
        tot_s = sum(p for _, p in slots)
        wat_pct = round(100.0 - tot_s, 4)
        smi_slots = [(SMILES_MAP[sn], pct) for sn, pct in slots]
        vcw_m = compute_mixture_rheology_and_tg(smi_slots, wat_pct)
        gt_tg = float(vcw_m["est_tg_c"])
        lin_tg = (wat_pct / 100.0) * WATER_TG_CELSIUS
        for smi, pct in smi_slots:
            _, _, _, _, _, tg_pure_c, _, _ = _solute_rheology_params(smi)
            lin_tg += (pct / 100.0) * tg_pure_c
        tg_specs.append(
            {
                "formulation": label,
                "benchmark_group": group,
                "total_solute_wt_pct": round(tot_s, 2),
                "obs_tg_c": round(obs_tg_c, 2),
                "vcw_gt_tg_c": round(gt_tg, 2),
                "linear_tg_c": round(lin_tg, 2),
                "gt_abs_err_c": round(abs(gt_tg - obs_tg_c), 2),
                "linear_abs_err_c": round(abs(lin_tg - obs_tg_c), 2),
                "source": source,
                "doi": doi,
            }
        )

    # In-sample Trehalose calibration points (Chen 2000, n = 2)
    _add_tg("Trehalose 40 wt% aq", "in_sample_trehalose", [("D-Trehalose", 40.0)], -106.0, "Chen et al. (2000)", "10.1006/cryo.2000.2244")
    _add_tg("Trehalose 80 wt% aq", "in_sample_trehalose", [("D-Trehalose", 80.0)], -28.0, "Chen et al. (2000)", "10.1006/cryo.2000.2244")

    # Out-of-sample Zobrist et al. (2008) Table A1 binary Tg curves (n = 18 aqueous points)
    for w_pct, tg_k in [(49.9, 150.0), (60.4, 153.4), (70.0, 155.6), (79.9, 156.2), (89.0, 156.3)]:
        _add_tg(f"1,4-Butanediol {w_pct:.1f} wt%", "oos_binary_diol_zobrist2008", [("1,4-Butanediol", w_pct)], tg_k - 273.15, "Zobrist et al. (2008)", "10.5194/acp-8-5221-2008")
    for w_pct, tg_k in [(59.9, 180.9), (64.9, 189.3), (76.0, 206.2), (76.1, 207.7), (78.9, 220.0), (84.9, 221.1), (90.7, 241.6), (95.0, 263.1)]:
        _add_tg(f"D-Glucose {w_pct:.1f} wt%", "oos_binary_sugar_zobrist2008", [("D-Glucose", w_pct)], tg_k - 273.15, "Zobrist et al. (2008)", "10.5194/acp-8-5221-2008")
    for w_pct, tg_k in [(59.9, 194.0), (60.7, 191.3), (70.4, 219.7), (77.2, 234.8), (84.9, 269.6)]:
        _add_tg(f"Raffinose {w_pct:.1f} wt%", "oos_binary_sugar_zobrist2008", [("Raffinose", w_pct)], tg_k - 273.15, "Zobrist et al. (2008)", "10.5194/acp-8-5221-2008")

    # Out-of-sample Han et al. (2022) Table 3 true amorphous Tg (excluding freeze-concentrated Tg', n = 9)
    dp6_r = 234.4 / (234.4 + 228.3)
    _add_tg("DP6 100% (Han 2022, EC aq core)", "oos_multisolute_cocktails", [("DMSO", 44.9 * dp6_r), ("Propylene glycol", 44.9 * (1.0 - dp6_r))], -115.4, "Han et al. (2022)", "10.1016/j.cryobiol.2022.02.005")
    vs55_sum_wv = 24.22 + 16.74 + 13.96
    for dil, tg_c in [(0.85, -118.7), (0.95, -120.0), (1.00, -120.1)]:
        rho_v = 1.0 + dil * (55.00 / 52.62 - 1.0)
        tot_wt = (dil * vs55_sum_wv) / rho_v
        _add_tg(
            f"VS55 {int(dil*100)}% (Han 2022, EC aq core)",
            "oos_multisolute_cocktails",
            [("DMSO", tot_wt * 24.22 / vs55_sum_wv), ("Propylene glycol", tot_wt * 16.74 / vs55_sum_wv), ("Formamide", tot_wt * 13.96 / vs55_sum_wv)],
            tg_c, "Han et al. (2022)", "10.1016/j.cryobiol.2022.02.005",
        )
    # M22 small-molecule core (59.0 wt% at 100%: DMSO 22.3, Form 12.86, EG 16.84, NMF 3.0, 3-MPD 4.0)
    m22_core_sum = 22.3 + 12.86 + 16.84 + 3.0 + 4.0
    for dil, tg_c in [(0.80, -124.1), (0.85, -124.4), (0.90, -122.5), (0.95, -123.4), (1.00, -122.5)]:
        rho_m = 1.0 + dil * (64.81 / 63.2 - 1.0)
        # Scale small-molecule core proportionately by dilution
        scale = dil * (1.02547 / rho_m)
        _add_tg(
            f"M22 {int(dil*100)}% core (Han 2022, omits polymers/LM5)",
            "oos_multisolute_cocktails",
            [("DMSO", 22.3 * scale), ("Formamide", 12.86 * scale), ("Ethylene glycol", 16.84 * scale), ("N-Methylformamide", 3.0 * scale), ("3-Methoxy-1,2-propanediol", 4.0 * scale)],
            tg_c, "Han et al. (2022)", "10.1016/j.cryobiol.2022.02.005",
        )

    # Out-of-sample Wowk et al. (2018) Table 1 DP6 + additives (UCV carrier omitted, n = 6)
    _add_tg("DP6 (Wowk 2018, UCV aq core)", "oos_multisolute_cocktails", [("DMSO", 44.9 * dp6_r), ("Propylene glycol", 44.9 * (1.0 - dp6_r))], -115.0, "Wowk et al. (2018)", "10.1016/j.cryobiol.2018.04.006")
    _add_tg("DP6 + 6% (2R,3R)-2,3-BD (Wowk 2018)", "oos_multisolute_cocktails", [("DMSO", 44.9 * dp6_r), ("Propylene glycol", 44.9 * (1.0 - dp6_r)), ("2,3-Butanediol (2R,3R)", 5.8)], -110.0, "Wowk et al. (2018)", "10.1016/j.cryobiol.2018.04.006")
    _add_tg("DP6 + 6% 1,3-CHD (Wowk 2018)", "oos_multisolute_cocktails", [("DMSO", 44.9 * dp6_r), ("Propylene glycol", 44.9 * (1.0 - dp6_r)), ("1,3-Cyclohexanediol", 5.8)], -110.0, "Wowk et al. (2018)", "10.1016/j.cryobiol.2018.04.006")
    _add_tg("DP6 + 12% PEG 400 (Wowk 2018)", "oos_multisolute_cocktails", [("DMSO", 44.9 * dp6_r), ("Propylene glycol", 44.9 * (1.0 - dp6_r)), ("PEG 400", 11.4)], -110.0, "Wowk et al. (2018)", "10.1016/j.cryobiol.2018.04.006")
    _add_tg("DP6 + 6% Sucrose (Wowk 2018)", "oos_multisolute_cocktails", [("DMSO", 44.9 * dp6_r), ("Propylene glycol", 44.9 * (1.0 - dp6_r)), ("Sucrose", 5.7)], -113.0, "Wowk et al. (2018)", "10.1016/j.cryobiol.2018.04.006")
    _add_tg("DP6 + 17.1% Sucrose (Wowk 2018)", "oos_multisolute_cocktails", [("DMSO", 44.9 * dp6_r), ("Propylene glycol", 44.9 * (1.0 - dp6_r)), ("Sucrose", 15.8)], -107.0, "Wowk et al. (2018)", "10.1016/j.cryobiol.2018.04.006")

    # Out-of-sample Sampaio-Pinto et al. (2021) Table 1 cocktails (n = 5)
    _add_tg("DP6 (Sampaio-Pinto 2021)", "oos_multisolute_cocktails", [("DMSO", 22.8), ("Propylene glycol", 22.2)], -119.0, "Sampaio-Pinto et al. (2021)", "10.1002/adma.202008517")
    _add_tg("VS4 (Sampaio-Pinto 2021)", "oos_multisolute_cocktails", [("DMSO", 20.7), ("Propylene glycol", 14.5), ("Formamide", 12.0)], -125.0, "Sampaio-Pinto et al. (2021)", "10.1002/adma.202008517")
    _add_tg("VS55 (Sampaio-Pinto 2021)", "oos_multisolute_cocktails", [("DMSO", 23.2), ("Formamide", 13.4), ("Propylene glycol", 16.1)], -123.0, "Sampaio-Pinto et al. (2021)", "10.1002/adma.202008517")
    _add_tg("VS83 (Sampaio-Pinto 2021, aq core)", "oos_multisolute_cocktails", [("DMSO", 33.9), ("Formamide", 19.6), ("Propylene glycol", 23.6)], -119.0, "Sampaio-Pinto et al. (2021)", "10.1002/adma.202008517")
    _add_tg("M22 core (Sampaio-Pinto 2021)", "oos_multisolute_cocktails", [("DMSO", 22.3), ("Formamide", 12.86), ("Ethylene glycol", 16.84), ("N-Methylformamide", 3.0), ("3-Methoxy-1,2-propanediol", 4.0)], -124.0, "Sampaio-Pinto et al. (2021)", "10.1002/adma.202008517")

    def _tg_grp_stats(sub: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n": len(sub),
            "vcw_gt_mae_c": round(float(np.mean([r["gt_abs_err_c"] for r in sub])), 2),
            "vcw_gt_rmse_c": round(float(np.sqrt(np.mean([r["gt_abs_err_c"] ** 2 for r in sub]))), 2),
            "vcw_gt_max_err_c": round(float(np.max([r["gt_abs_err_c"] for r in sub])), 2),
            "linear_mae_c": round(float(np.mean([r["linear_abs_err_c"] for r in sub])), 2),
            "linear_rmse_c": round(float(np.sqrt(np.mean([r["linear_abs_err_c"] ** 2 for r in sub]))), 2),
            "linear_max_err_c": round(float(np.max([r["linear_abs_err_c"] for r in sub])), 2),
        }

    tg_oos_all = [r for r in tg_specs if r["benchmark_group"] != "in_sample_trehalose"]
    tg_oos_sug = [r for r in tg_specs if r["benchmark_group"] == "oos_binary_sugar_zobrist2008"]
    tg_oos_diol = [r for r in tg_specs if r["benchmark_group"] == "oos_binary_diol_zobrist2008"]
    tg_oos_ck = [r for r in tg_specs if r["benchmark_group"] == "oos_multisolute_cocktails"]

    # --- 2. Multi-solute & PEG 200 CWR Calibration & Gating Audit (v1.9.4) ---
    cwr_audit_specs = [
        # Calibrated PEG 200 (Hopkins 2012 Table 1)
        ("PEG 200 52 wt% (Hopkins T1)", True, {"extracellular_sugar_smiles": SMILES_MAP["PEG 200"], "extracellular_sugar_pct": 52.0, "water_pct": 48.0}, 185.0 * 60.0, "10.1016/j.cryobiol.2012.05.010"),
        ("PEG 200 46 wt% (Hopkins T1)", True, {"extracellular_sugar_smiles": SMILES_MAP["PEG 200"], "extracellular_sugar_pct": 46.0, "water_pct": 54.0}, 1040.0 * 60.0, "10.1016/j.cryobiol.2012.05.010"),
        ("PEG 200 42 wt% (Hopkins T1)", True, {"extracellular_sugar_smiles": SMILES_MAP["PEG 200"], "extracellular_sugar_pct": 42.0, "water_pct": 58.0}, 11700.0 * 60.0, "10.1016/j.cryobiol.2012.05.010"),
        # Calibrated Han 2024 multi-solute VS55 & VMP via native extra_solutes
        ("VS55 75% (Han 2024)", True, {"penetrating_cpa_smiles": "CS(C)=O", "penetrating_cpa_pct": 17.6, "amide_modulator_smiles": "NC=O", "amide_modulator_pct": 10.1, "extra_solutes": [{"name": "Propylene glycol", "smiles": "CC(O)CO", "pct": 12.1, "role": "penetrating"}], "water_pct": 60.2}, 150000.0, "10.1016/j.cryobiol.2024.104977"),
        ("VS55 90% (Han 2024)", True, {"penetrating_cpa_smiles": "CS(C)=O", "penetrating_cpa_pct": 21.0, "amide_modulator_smiles": "NC=O", "amide_modulator_pct": 12.1, "extra_solutes": [{"name": "Propylene glycol", "smiles": "CC(O)CO", "pct": 14.5, "role": "penetrating"}], "water_pct": 52.4}, 92.0, "10.1016/j.cryobiol.2024.104977"),
        ("VS55 100% (Han 2024)", True, {"penetrating_cpa_smiles": "CS(C)=O", "penetrating_cpa_pct": 23.2, "amide_modulator_smiles": "NC=O", "amide_modulator_pct": 13.4, "extra_solutes": [{"name": "Propylene glycol", "smiles": "CC(O)CO", "pct": 16.1, "role": "penetrating"}], "water_pct": 47.3}, 50.0, "10.1016/j.cryobiol.2024.104977"),
        ("VMP 92% (Han 2024)", True, {"penetrating_cpa_smiles": "CS(C)=O", "penetrating_cpa_pct": 19.8, "amide_modulator_smiles": "NC=O", "amide_modulator_pct": 11.4, "extra_solutes": [{"name": "Ethylene glycol", "smiles": "OCCO", "pct": 14.9, "role": "penetrating"}], "water_pct": 53.9}, 36626.0, "10.1016/j.cryobiol.2024.104977"),
        ("VMP 96% (Han 2024)", True, {"penetrating_cpa_smiles": "CS(C)=O", "penetrating_cpa_pct": 20.6, "amide_modulator_smiles": "NC=O", "amide_modulator_pct": 11.9, "extra_solutes": [{"name": "Ethylene glycol", "smiles": "OCCO", "pct": 15.6, "role": "penetrating"}], "water_pct": 51.9}, 2300.0, "10.1016/j.cryobiol.2024.104977"),
        ("VMP 100% (Han 2024)", True, {"penetrating_cpa_smiles": "CS(C)=O", "penetrating_cpa_pct": 21.4, "amide_modulator_smiles": "NC=O", "amide_modulator_pct": 12.3, "extra_solutes": [{"name": "Ethylene glycol", "smiles": "OCCO", "pct": 16.2, "role": "penetrating"}], "water_pct": 50.1}, 190.0, "10.1016/j.cryobiol.2024.104977"),
        # Calibrated Wowk 2018 DP6 & DP6 + Sucrose
        ("DP6 UCV (Wowk 2018)", True, {"penetrating_cpa_smiles": "CS(C)=O", "penetrating_cpa_pct": 22.8, "extra_solutes": [{"name": "Propylene glycol", "smiles": "CC(O)CO", "pct": 22.1, "role": "penetrating"}], "water_pct": 55.1}, 189.0, "10.1016/j.cryobiol.2018.04.006"),
        ("DP6 + 6% Sucrose (Wowk 2018)", True, {"penetrating_cpa_smiles": "CS(C)=O", "penetrating_cpa_pct": 22.8, "extracellular_sugar_smiles": SMILES_MAP["Sucrose"], "extracellular_sugar_pct": 5.7, "extra_solutes": [{"name": "Propylene glycol", "smiles": "CC(O)CO", "pct": 22.1, "role": "penetrating"}], "water_pct": 49.4}, 15.0, "10.1016/j.cryobiol.2018.04.006"),
        ("DP6 + 17.1% Sucrose (Wowk 2018)", True, {"penetrating_cpa_smiles": "CS(C)=O", "penetrating_cpa_pct": 22.8, "extracellular_sugar_smiles": SMILES_MAP["Sucrose"], "extracellular_sugar_pct": 15.8, "extra_solutes": [{"name": "Propylene glycol", "smiles": "CC(O)CO", "pct": 22.1, "role": "penetrating"}], "water_pct": 39.3}, 1.0, "10.1016/j.cryobiol.2018.04.006"),
        # Unfitted multi-solute additives/cocktails (MUST still gate honestly to None)
        ("DP6 + 6% (2R,3R)-2,3-BD (Wowk 2018)", False, {"penetrating_cpa_smiles": "CS(C)=O", "penetrating_cpa_pct": 22.8, "extra_solutes": [{"name": "Propylene glycol", "smiles": "CC(O)CO", "pct": 22.1, "role": "penetrating"}, {"name": "2,3-BD", "smiles": SMILES_MAP["2,3-Butanediol (2R,3R)"], "pct": 5.8, "role": "penetrating"}], "water_pct": 49.3}, 5.0, "10.1016/j.cryobiol.2018.04.006"),
        ("DP6 + 6% 1,3-CHD (Wowk 2018)", False, {"penetrating_cpa_smiles": "CS(C)=O", "penetrating_cpa_pct": 22.8, "extra_solutes": [{"name": "Propylene glycol", "smiles": "CC(O)CO", "pct": 22.1, "role": "penetrating"}, {"name": "1,3-CHD", "smiles": SMILES_MAP["1,3-Cyclohexanediol"], "pct": 5.8, "role": "penetrating"}], "water_pct": 49.3}, 1.0, "10.1016/j.cryobiol.2018.04.006"),
        ("DP6 + 12% PEG 400 (Wowk 2018)", False, {"penetrating_cpa_smiles": "CS(C)=O", "penetrating_cpa_pct": 22.8, "extra_solutes": [{"name": "Propylene glycol", "smiles": "CC(O)CO", "pct": 22.1, "role": "penetrating"}, {"name": "PEG 400", "smiles": SMILES_MAP["PEG 400"], "pct": 11.4, "role": "sugar"}], "water_pct": 43.7}, 1.0, "10.1016/j.cryobiol.2018.04.006"),
        ("M22 100% small-molecule core (Han 2022)", False, {"penetrating_cpa_smiles": "CS(C)=O", "penetrating_cpa_pct": 22.3, "amide_modulator_smiles": "NC=O", "amide_modulator_pct": 12.86, "extra_solutes": [{"name": "Ethylene glycol", "smiles": "OCCO", "pct": 16.84, "role": "penetrating"}, {"name": "NMF", "smiles": "CNC=O", "pct": 3.0, "role": "amide"}, {"name": "3-MPD", "smiles": "COCC(O)CO", "pct": 4.0, "role": "penetrating"}], "water_pct": 41.0}, 1.0, "10.1016/j.cryobiol.2022.02.005"),
    ]
    cwr_audit_rows: list[dict[str, Any]] = []
    for lbl, expect_cal, row_d, obs_cwr, doi in cwr_audit_specs:
        pred_cwr, risk, note = estimate_critical_warming_rate(row_d)
        fold_err = (
            round(max(float(pred_cwr) / obs_cwr, obs_cwr / float(pred_cwr)), 3)
            if (pred_cwr is not None and float(pred_cwr) > 0.0 and obs_cwr > 0.0)
            else None
        )
        cwr_audit_rows.append(
            {
                "formulation": lbl,
                "expected_calibrated": expect_cal,
                "obs_cwr_c_min": round(obs_cwr, 1),
                "vcw_pred_cwr_c_min": pred_cwr,
                "fold_error": fold_err,
                "vcw_risk_tier": risk,
                "properly_gated_to_none": (pred_cwr is None) if not expect_cal else False,
                "doi": doi,
            }
        )
    cal_cwr_rows = [r for r in cwr_audit_rows if r["expected_calibrated"]]
    unfit_cwr_rows = [r for r in cwr_audit_rows if not r["expected_calibrated"]]

    # --- 3. Build Expanded Real Binary + Multi-Solute Experimental Vitrification Dataset ---
    # Strictly verbatim verified; ZERO synthetic sample_96well_upload.csv rows!
    exp_rows: list[dict[str, Any]] = []

    def _add_vit(
        rec_id: str,
        label: str,
        components: list[tuple[str, str, float]],  # (role: penetrating/amide/sugar, sol_name, wt_pct)
        state: str,
        cr_c_min: float,
        source: str,
        doi: str,
        cwr_c_min: float | None = None,
    ) -> None:
        tot_s = sum(p for _, _, p in components)
        wat_pct = round(100.0 - tot_s, 4)
        comps_smi = [(role, SMILES_MAP[sn], float(p)) for role, sn, p in components]
        # Build canonical composition group key so identical compositions at different CRs never leak across folds
        comp_sig = "|".join(f"{sn}:{round(p, 1)}" for _, sn, p in sorted(components, key=lambda x: x[1]))
        exp_rows.append(
            {
                "record_id": rec_id,
                "label": label,
                "n_solutes": len(components),
                "is_multisolute": len(components) >= 2,
                "composition_group": comp_sig,
                "components": comps_smi,
                "components_str": "; ".join(f"{sn} {p:.1f}%" for _, sn, p in components),
                "water_pct": wat_pct,
                "total_solute_wt_pct": round(tot_s, 2),
                "state": state,
                "cooling_rate_c_min": round(cr_c_min, 2),
                "cwr_c_min": cwr_c_min,
                "source": source,
                "doi": doi,
            }
        )

    # (a) All 49 verbatim Hopkins et al. (2012) rows (DMSO, EG, Glycerol, Sucrose, PEG 200) from hopkins2012_cwr_benchmark.csv
    hop_raw, _ = parse_formulation_csv(
        (VCW_DATA_DIR / "hopkins2012_cwr_benchmark.csv").read_text(encoding="utf-8"),
        origin=DataOrigin.uploaded_assay,
    )
    for idx_h, hr in enumerate(hop_raw, 1):
        comps_h: list[tuple[str, str, float]] = []
        if float(hr["penetrating_cpa_pct"]) > 1e-6:
            nm = "DMSO" if hr["penetrating_cpa_name"] == "DMSO" else hr["penetrating_cpa_name"]
            comps_h.append(("penetrating", nm, float(hr["penetrating_cpa_pct"])))
        if float(hr["extracellular_sugar_pct"]) > 1e-6:
            comps_h.append(("sugar", hr["extracellular_sugar_name"], float(hr["extracellular_sugar_pct"])))
        _add_vit(
            f"HOP_{idx_h:02d}",
            f"{comps_h[0][1]} {comps_h[0][2]:.0f}% (Hopkins 2012)",
            comps_h,
            str(hr["state"]),
            float(hr["cooling_rate_c_min"]),
            "Hopkins et al. (2012)",
            "10.1016/j.cryobiol.2012.05.010",
            cwr_c_min=float(hr["critical_warming_rate_c_min"]) if hr.get("critical_warming_rate_c_min") is not None else None,
        )

    # (c) 49 verbatim Zobrist et al. (2008) Table A1 binary emulsion/bulk DSC outcomes at 10.0 C/min (0.167 K/s)
    zobrist_sets: list[tuple[str, str, list[float], list[float]]] = [
        ("penetrating", "1,4-Butanediol", [10.1, 19.9, 30.4, 39.6], [49.9, 60.4, 70.0, 79.9, 89.0]),
        ("penetrating", "2,5-Hexanediol", [10.0, 19.9, 30.1], [40.3, 50.1, 58.9, 71.2, 78.7, 89.4]),
        ("penetrating", "1,2,6-Hexanetriol", [9.6, 19.9, 30.2, 39.4], [48.9, 60.6, 67.2, 79.4, 89.7]),
        ("sugar", "D-Glucose", [10.0, 19.7, 29.7, 39.8, 50.0], [59.9, 64.9, 76.0, 76.1, 78.9, 84.9, 90.7, 95.0]),
        ("sugar", "Raffinose", [10.1, 20.1, 40.0, 51.4], [59.9, 60.7, 70.4, 77.2, 84.9]),
    ]
    z_idx = 0
    for role, sn, ice_wts, glass_wts in zobrist_sets:
        for w in ice_wts:
            z_idx += 1
            _add_vit(f"ZOB_{z_idx:02d}", f"{sn} {w:.1f}% DSC 10 C/min", [(role, sn, w)], "ice", 10.0, "Zobrist et al. (2008)", "10.5194/acp-8-5221-2008")
        for w in glass_wts:
            z_idx += 1
            _add_vit(f"ZOB_{z_idx:02d}", f"{sn} {w:.1f}% DSC 10 C/min", [(role, sn, w)], "glass", 10.0, "Zobrist et al. (2008)", "10.5194/acp-8-5221-2008")

    # (d) Real multi-solute experimental cocktails (Han 2022, Han 2024, Wowk 2018, Sampaio-Pinto 2021)
    # 1. Han et al. (2022) DP6 dilutions (EC carrier noted) + Sampaio-Pinto (2021) DP6 CCR = 40 C/min
    for idx_d, dil in enumerate([0.25, 0.50, 0.75], 1):
        rho_d = 1.0 + dil * (46.27 / 44.9 - 1.0)
        tot_wt = (dil * 46.27) / rho_d
        _add_vit(f"MS_DP6_I{idx_d}", f"DP6 {int(dil*100)}% DSC 10 C/min (Han 2022)", [("penetrating", "DMSO", tot_wt * dp6_r), ("penetrating", "Propylene glycol", tot_wt * (1.0 - dp6_r))], "ice", 10.0, "Han et al. (2022)", "10.1016/j.cryobiol.2022.02.005")
    # 100% EC-DP6: freezes at 10 C/min (CCR = 40 C/min in Sampaio-Pinto 2021), vitrifies at 40 C/min
    _add_vit("MS_DP6_100_I", "DP6 100% EC @ 10 C/min (< CCR 40)", [("penetrating", "DMSO", 22.8), ("penetrating", "Propylene glycol", 22.1)], "ice", 10.0, "Sampaio-Pinto et al. (2021)", "10.1002/adma.202008517")
    _add_vit("MS_DP6_100_G", "DP6 100% EC @ CCR 40 C/min", [("penetrating", "DMSO", 22.8), ("penetrating", "Propylene glycol", 22.1)], "glass", 40.0, "Sampaio-Pinto et al. (2021)", "10.1002/adma.202008517")

    # 2. Han et al. (2022/2024) VS55 dilutions (DMSO + PG + Formamide)
    for idx_v, (dil, st, cr_v, src_v, doi_v, cwr_v) in enumerate([
        (0.25, "ice", 10.0, "Han et al. (2022)", "10.1016/j.cryobiol.2022.02.005", None),
        (0.50, "ice", 10.0, "Han et al. (2022)", "10.1016/j.cryobiol.2022.02.005", None),
        (0.75, "ice", 10.0, "Han et al. (2022/2024)", "10.1016/j.cryobiol.2024.104977", 150000.0),
        (0.75, "glass", 175.0, "Han et al. (2024)", "10.1016/j.cryobiol.2024.104977", 150000.0),
        (0.85, "glass", 10.0, "Han et al. (2022)", "10.1016/j.cryobiol.2022.02.005", None),
        (0.90, "ice", 2.5, "Han et al. (2024)", "10.1016/j.cryobiol.2024.104977", 92.0),
        (0.90, "glass", 30.0, "Han et al. (2024)", "10.1016/j.cryobiol.2024.104977", 92.0),
        (0.95, "glass", 10.0, "Han et al. (2022)", "10.1016/j.cryobiol.2022.02.005", None),
        (1.00, "glass", 2.5, "Han et al. (2024)", "10.1016/j.cryobiol.2024.104977", 50.0),
    ], 1):
        rho_v = 1.0 + dil * (55.00 / 52.62 - 1.0)
        tot_wt = (dil * vs55_sum_wv) / rho_v
        _add_vit(
            f"MS_VS55_{idx_v:02d}",
            f"VS55 {int(dil*100)}% @ {cr_v:g} C/min",
            [("penetrating", "DMSO", tot_wt * 24.22 / vs55_sum_wv), ("penetrating", "Propylene glycol", tot_wt * 16.74 / vs55_sum_wv), ("amide", "Formamide", tot_wt * 13.96 / vs55_sum_wv)],
            st, cr_v, src_v, doi_v, cwr_c_min=cwr_v,
        )

    # 3. Han et al. (2024) VMP dilutions (DMSO + EG + Formamide core; omits 2% w/v X-1000/Z-1000 & LM5)
    vmp_core_wv = 22.31 + 16.84 + 12.86
    for idx_m, (dil, st, cr_v, cwr_v) in enumerate([
        (0.92, "ice", 5.4, 36626.0),
        (0.92, "glass", 16.4, 36626.0),
        (0.96, "ice", 5.4, 2300.0),
        (0.96, "glass", 9.9, 2300.0),
        (1.00, "glass", 5.4, 190.0),
    ], 1):
        rho_m = 1.0 + dil * (54.00 / 51.84 - 1.0)
        tot_wt = (dil * vmp_core_wv) / rho_m
        _add_vit(
            f"MS_VMP_{idx_m:02d}",
            f"VMP {int(dil*100)}% @ {cr_v:g} C/min (Han 2024)",
            [("penetrating", "DMSO", tot_wt * 22.31 / vmp_core_wv), ("penetrating", "Ethylene glycol", tot_wt * 16.84 / vmp_core_wv), ("amide", "Formamide", tot_wt * 12.86 / vmp_core_wv)],
            st, cr_v, "Han et al. (2024)", "10.1016/j.cryobiol.2024.104977", cwr_c_min=cwr_v,
        )

    # 4. Han et al. (2022) M22 dilutions (0.25, 0.50, 0.75 ice @ 10 C/min; 0.80, 0.85, 0.90, 0.95, 1.00 glass @ 10 C/min)
    for idx_m2, (dil, st) in enumerate([(0.25, "ice"), (0.50, "ice"), (0.75, "ice"), (0.80, "glass"), (0.85, "glass"), (0.90, "glass"), (0.95, "glass"), (1.00, "glass")], 1):
        rho_m = 1.0 + dil * (64.81 / 63.2 - 1.0)
        sc = dil * (1.02547 / rho_m)
        _add_vit(
            f"MS_M22_{idx_m2:02d}",
            f"M22 {int(dil*100)}% core DSC 10 C/min (Han 2022)",
            [("penetrating", "DMSO", 22.3 * sc), ("amide", "Formamide", 12.86 * sc), ("penetrating", "Ethylene glycol", 16.84 * sc), ("amide", "N-Methylformamide", 3.0 * sc), ("penetrating", "3-Methoxy-1,2-propanediol", 4.0 * sc)],
            st, 10.0, "Han et al. (2022)", "10.1016/j.cryobiol.2022.02.005",
        )

    # 5. Wowk et al. (2018) DP6 + additives (UCV carrier) & Sampaio-Pinto (2021) VS4
    _add_vit("MS_WOWK_1", "DP6 + 6% (2R,3R)-2,3-BD (Wowk 2018)", [("penetrating", "DMSO", 22.8), ("penetrating", "Propylene glycol", 22.1), ("penetrating", "2,3-Butanediol (2R,3R)", 5.8)], "glass", 1.0, "Wowk et al. (2018)", "10.1016/j.cryobiol.2018.04.006", cwr_c_min=5.0)
    _add_vit("MS_WOWK_2", "DP6 + 6% 1,3-CHD (Wowk 2018)", [("penetrating", "DMSO", 22.8), ("penetrating", "Propylene glycol", 22.1), ("penetrating", "1,3-Cyclohexanediol", 5.8)], "glass", 1.0, "Wowk et al. (2018)", "10.1016/j.cryobiol.2018.04.006", cwr_c_min=1.0)
    _add_vit("MS_WOWK_3", "DP6 + 12% PEG 400 (Wowk 2018)", [("penetrating", "DMSO", 22.8), ("penetrating", "Propylene glycol", 22.1), ("penetrating", "PEG 400", 11.4)], "glass", 1.0, "Wowk et al. (2018)", "10.1016/j.cryobiol.2018.04.006", cwr_c_min=1.0)
    _add_vit("MS_WOWK_4", "DP6 + 6% Sucrose (Wowk 2018)", [("penetrating", "DMSO", 22.8), ("penetrating", "Propylene glycol", 22.1), ("sugar", "Sucrose", 5.7)], "glass", 1.0, "Wowk et al. (2018)", "10.1016/j.cryobiol.2018.04.006", cwr_c_min=15.0)
    _add_vit("MS_WOWK_5", "DP6 + 17.1% Sucrose (Wowk 2018)", [("penetrating", "DMSO", 22.8), ("penetrating", "Propylene glycol", 22.1), ("sugar", "Sucrose", 15.8)], "glass", 1.0, "Wowk et al. (2018)", "10.1016/j.cryobiol.2018.04.006", cwr_c_min=1.0)
    _add_vit("MS_VS4_I", "VS4 @ 2.5 C/min (< CCR 14.3)", [("penetrating", "DMSO", 20.7), ("penetrating", "Propylene glycol", 14.5), ("amide", "Formamide", 12.0)], "ice", 2.5, "Sampaio-Pinto et al. (2021)", "10.1002/adma.202008517")
    _add_vit("MS_VS4_G", "VS4 @ CCR 14.3 C/min", [("penetrating", "DMSO", 20.7), ("penetrating", "Propylene glycol", 14.5), ("amide", "Formamide", 12.0)], "glass", 14.3, "Sampaio-Pinto et al. (2021)", "10.1002/adma.202008517")

    # Serialize ALL 132 binary + multi-solute clinical rows into VCW v1.9.4 native multi-solute CSV format
    # and parse + featurize natively with vcw.pipeline_al.parse_formulation_csv and vcw.pipeline_al._featurize_rows!
    import csv as _csv_mod
    import io as _io_mod

    csv_out_buf = _io_mod.StringIO()
    csv_cols = [
        "well_id",
        "penetrating_cpa_name",
        "penetrating_cpa_smiles",
        "penetrating_cpa_pct",
        "amide_modulator_name",
        "amide_modulator_smiles",
        "amide_modulator_pct",
        "extracellular_sugar_name",
        "extracellular_sugar_smiles",
        "extracellular_sugar_pct",
        "extra_solutes",
        "water_pct",
        "state",
        "cooling_rate_c_min",
    ]
    cw = _csv_mod.DictWriter(csv_out_buf, fieldnames=csv_cols)
    cw.writeheader()
    for er in exp_rows:
        pen_primary = ("None", "", 0.0)
        am_primary = ("None", "", 0.0)
        sug_primary = ("None", "", 0.0)
        extras_list: list[dict[str, Any]] = []
        for idx_c, (role_c, smi_c, pct_c) in enumerate(er["components"]):
            nm_c = er["components_str"].split("; ")[idx_c].rsplit(" ", 1)[0]
            if role_c == "penetrating" and pen_primary[2] <= 0.0:
                pen_primary = (nm_c, smi_c, pct_c)
            elif role_c == "amide" and am_primary[2] <= 0.0:
                am_primary = (nm_c, smi_c, pct_c)
            elif role_c == "sugar" and sug_primary[2] <= 0.0:
                sug_primary = (nm_c, smi_c, pct_c)
            else:
                extras_list.append({"name": nm_c, "smiles": smi_c, "pct": float(pct_c), "role": role_c})
        cw.writerow(
            {
                "well_id": er["record_id"],
                "penetrating_cpa_name": pen_primary[0],
                "penetrating_cpa_smiles": pen_primary[1],
                "penetrating_cpa_pct": repr(float(pen_primary[2])),
                "amide_modulator_name": am_primary[0],
                "amide_modulator_smiles": am_primary[1],
                "amide_modulator_pct": repr(float(am_primary[2])),
                "extracellular_sugar_name": sug_primary[0],
                "extracellular_sugar_smiles": sug_primary[1],
                "extracellular_sugar_pct": repr(float(sug_primary[2])),
                "extra_solutes": json.dumps(extras_list) if extras_list else "",
                "water_pct": repr(float(er["water_pct"])),
                "state": er["state"],
                "cooling_rate_c_min": repr(float(er["cooling_rate_c_min"])),
            }
        )
    native_parsed_rows, native_masked = parse_formulation_csv(csv_out_buf.getvalue(), origin=DataOrigin.uploaded_assay)
    assert native_masked == 0 and len(native_parsed_rows) == len(exp_rows)
    X_vcw_native = np.hstack(
        [
            _featurize_rows(native_parsed_rows),
            np.log10([float(r["cooling_rate_c_min"]) for r in native_parsed_rows]).reshape(-1, 1),
        ]
    )
    X_gen_check = _featurize_generalized(exp_rows)
    featurizer_parity_max_diff = float(np.max(np.abs(X_vcw_native - X_gen_check)))
    assert featurizer_parity_max_diff < 1e-10, f"VCW native multi-solute featurizer mismatch: {featurizer_parity_max_diff}"

    # Use VCW v1.9.4 native multi-solute feature matrix directly for all downstream ML and AL benchmarks
    X = X_vcw_native
    y_bin = np.array([1 if r["state"] == "glass" else 0 for r in exp_rows], dtype=int)
    y_cont = y_bin.astype(float)
    groups = np.array([r["composition_group"] for r in exp_rows])
    is_multi = np.array([bool(r["is_multisolute"]) for r in exp_rows], dtype=bool)
    mono_vec = _glass_monotone_vector(X.shape[1], True)
    base_cols = [4, 10]

    # Monotonicity concentration sweep (10..60 wt% binary DMSO, EG, Glycerol @ 1062 C/min)
    sweep_Xs: list[np.ndarray] = []
    for sn in ("DMSO", "Ethylene glycol", "Glycerol"):
        s_rows = [
            {"components": [("penetrating", SMILES_MAP[sn], float(wt))], "water_pct": float(100.0 - wt), "cooling_rate_c_min": 1062.0}
            for wt in range(10, 61)
        ]
        sweep_Xs.append(_featurize_generalized(s_rows))

    sweep_cat = np.vstack(sweep_Xs)
    sweep_lens = [len(Xs) for Xs in sweep_Xs]

    def _check_mono(pred_fn: Callable[[np.ndarray], np.ndarray]) -> float:
        preds_all = np.asarray(pred_fn(sweep_cat), dtype=float)
        tot_s, viol, off = 0, 0, 0
        for ln in sweep_lens:
            d = np.diff(preds_all[off : off + ln])
            off += ln
            tot_s += len(d)
            viol += int(np.sum(d < -1e-6))
        return round(viol / max(tot_s, 1), 4)

    # Identical 10-model roster from Exp 4
    def _fp_lgbm_def(Xtr, yb, yc, gtr, Xva, cfg, fseed):
        return _fit_bagged_lgbm(Xtr, yc, Xva, monotone_vec=mono_vec, fold_seed=fseed)

    def _fp_lgbm_tun(Xtr, yb, yc, gtr, Xva, cfg, fseed):
        return _fit_bagged_lgbm(Xtr, yc, Xva, monotone_vec=mono_vec, n_estimators=cfg["n_estimators"], learning_rate=cfg["learning_rate"], reg_lambda=cfg["reg_lambda"], ensemble_size=5, fold_seed=fseed)

    def _fp_lgbm_unc(Xtr, yb, yc, gtr, Xva, cfg, fseed):
        return _fit_bagged_lgbm(Xtr, yc, Xva, monotone_vec=None, fold_seed=fseed)

    def _fp_lr2(Xtr, yb, yc, gtr, Xva, cfg, fseed):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
        clf.fit(Xtr[:, base_cols], yb)
        return np.clip(clf.predict_proba(Xva[:, base_cols])[:, 1], 0.0, 1.0)

    def _fp_lrf(Xtr, yb, yc, gtr, Xva, cfg, fseed):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=cfg["C"], l1_ratio=cfg["l1_ratio"], solver="saga", max_iter=3000, random_state=GLOBAL_SEED))
            clf.fit(Xtr, yb)
        return np.clip(clf.predict_proba(Xva)[:, 1], 0.0, 1.0)

    def _fp_krr(Xtr, yb, yc, gtr, Xva, cfg, fseed):
        mdl = ClosedFormRBFKernelRidge(gamma=cfg["gamma"], lam=cfg["lam"])
        mdl.fit(Xtr, yc)
        return mdl.predict(Xva)

    def _fp_rf(Xtr, yb, yc, gtr, Xva, cfg, fseed):
        clf = RandomForestClassifier(n_estimators=200, max_depth=cfg["max_depth"], min_samples_leaf=cfg["min_samples_leaf"], random_state=GLOBAL_SEED, n_jobs=1)
        clf.fit(Xtr, yb)
        return np.clip(clf.predict_proba(Xva)[:, 1], 0.0, 1.0)

    def _fp_gb(Xtr, yb, yc, gtr, Xva, cfg, fseed):
        clf = GradientBoostingClassifier(n_estimators=cfg["n_estimators"], learning_rate=cfg["learning_rate"], max_depth=cfg["max_depth"], random_state=GLOBAL_SEED)
        clf.fit(Xtr, yb)
        return np.clip(clf.predict_proba(Xva)[:, 1], 0.0, 1.0)

    def _fp_svc(Xtr, yb, yc, gtr, Xva, cfg, fseed):
        pos_g = len(set(gtr[yb == 1].tolist()))
        neg_g = len(set(gtr[yb == 0].tolist()))
        cv_k = min(3, pos_g, neg_g)
        cal_cv: Any = list(StratifiedGroupKFold(n_splits=cv_k, shuffle=True, random_state=GLOBAL_SEED).split(Xtr, yb, gtr)) if cv_k >= 2 else 2
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = make_pipeline(StandardScaler(), CalibratedClassifierCV(SVC(C=cfg["C"], gamma=cfg["gamma"], kernel="rbf", random_state=GLOBAL_SEED), cv=cal_cv, ensemble=False))
            clf.fit(Xtr, yb)
        return np.clip(clf.predict_proba(Xva)[:, 1], 0.0, 1.0)

    def _fp_mlp(Xtr, yb, yc, gtr, Xva, cfg, fseed):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=cfg["hidden"], alpha=cfg["alpha"], max_iter=1200, random_state=GLOBAL_SEED))
            clf.fit(Xtr, yb)
        return np.clip(clf.predict_proba(Xva)[:, 1], 0.0, 1.0)

    model_specs: list[tuple[str, str, list[dict[str, Any]], Callable]] = [
        ("vcw_monotone_lgbm_default", "VCW Monotone 5-Seed LightGBM (default)", [{}], _fp_lgbm_def),
        ("vcw_monotone_lgbm_tuned", "VCW Monotone 5-Seed LightGBM (tuned)", [{"n_estimators": ne, "learning_rate": lr, "reg_lambda": rl} for ne in (40, 85, 140) for lr in (0.03, 0.05, 0.10) for rl in (0.0, 2.0)], _fp_lgbm_tun),
        ("lgbm_unconstrained_ablation", "Unconstrained 5-Seed LightGBM", [{}], _fp_lgbm_unc),
        ("lr_2feat_vcw_baseline", "Logistic Regression (VCW 2-feature L2)", [{}], _fp_lr2),
        ("lr_full_tuned", "Logistic Regression (full, tuned)", [{"C": c, "l1_ratio": r} for c in (0.1, 0.5, 2.0, 10.0) for r in (0.0, 1.0)], _fp_lrf),
        ("closed_form_rbf_krr_tuned", "Closed-Form RBF-Kernel Ridge (tuned)", [{"gamma": g, "lam": l} for g in (0.02, 0.08, 0.25, 0.8) for l in (0.05, 0.25, 1.0, 4.0)], _fp_krr),
        ("random_forest_tuned", "Random Forest (tuned)", [{"max_depth": md, "min_samples_leaf": msl} for md in (2, 4, None) for msl in (1, 2, 3)], _fp_rf),
        ("gradient_boosting_tuned", "Gradient Boosting (tuned)", [{"n_estimators": ne, "learning_rate": lr, "max_depth": md} for ne in (40, 100) for lr in (0.05, 0.1) for md in (1, 2, 3)], _fp_gb),
        ("svc_rbf_tuned", "SVC RBF (calibrated, tuned)", [{"C": c, "gamma": g} for c in (0.5, 2.0, 10.0) for g in ("scale", 0.1, 0.3)], _fp_svc),
        ("mlp_tuned", "MLP Classifier (tuned)", [{"hidden": h, "alpha": a} for h in ((16,), (32, 16)) for a in (0.01, 0.1, 1.0)], _fp_mlp),
    ]

    # (3a) 5-fold StratifiedGroupKFold Nested CV on FULL expanded real dataset (binary + multi-solute)
    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=GLOBAL_SEED)
    outer_splits = list(outer_cv.split(X, y_bin, groups))

    # (3b) Binary-to-Multi-Solute Zero-Shot Transfer Generalization (train ONLY on n_solutes == 1, test ONLY on n_solutes >= 2)
    bin_idx = np.where(~is_multi)[0]
    mul_idx = np.where(is_multi)[0]

    ml_rows: list[dict[str, Any]] = []
    for m_key, m_label, cfg_grid, fn in model_specs:
        oof = np.zeros(len(exp_rows), dtype=float)
        fold_monos: list[float] = []
        for f_i, (tr_idx, va_idx) in enumerate(outer_splits):
            b_cfg = cfg_grid[0] if len(cfg_grid) == 1 else _inner_cv_select(X[tr_idx], y_bin[tr_idx], y_cont[tr_idx], groups[tr_idx], cfg_grid, fn)
            oof[va_idx] = fn(X[tr_idx], y_bin[tr_idx], y_cont[tr_idx], groups[tr_idx], X[va_idx], b_cfg, 1001 + f_i)
            fold_monos.append(_check_mono(lambda Xs, ti=tr_idx, bc=b_cfg, fs=1001 + f_i: fn(X[ti], y_bin[ti], y_cont[ti], groups[ti], Xs, bc, fs)))

        # Binary -> Multi-Solute Transfer
        tr_cfg = cfg_grid[0] if len(cfg_grid) == 1 else _inner_cv_select(X[bin_idx], y_bin[bin_idx], y_cont[bin_idx], groups[bin_idx], cfg_grid, fn)
        p_mul = fn(X[bin_idx], y_bin[bin_idx], y_cont[bin_idx], groups[bin_idx], X[mul_idx], tr_cfg, 2001)

        oof_pred = (oof >= 0.50).astype(int)
        mul_pred = (p_mul >= 0.50).astype(int)
        oof_mul = oof[mul_idx]
        oof_mul_pred = (oof_mul >= 0.50).astype(int)

        auc_ci = _bootstrap_metric_ci(y_bin, oof, groups, roc_auc_score, n_boot=2000, seed=GLOBAL_SEED)
        brier_ci = _bootstrap_metric_ci(y_bin, oof, groups, brier_score_loss, n_boot=2000, seed=GLOBAL_SEED)

        ml_rows.append(
            {
                "model_key": m_key,
                "model_label": m_label,
                "n_total": len(exp_rows),
                "n_groups": len(set(groups.tolist())),
                "oof_roc_auc": round(float(roc_auc_score(y_bin, oof)), 4),
                "roc_auc_ci95_lo": auc_ci[0],
                "roc_auc_ci95_hi": auc_ci[1],
                "oof_pr_auc": round(float(average_precision_score(y_bin, oof)), 4),
                "oof_brier": round(float(brier_score_loss(y_bin, oof)), 4),
                "brier_ci95_lo": brier_ci[0],
                "brier_ci95_hi": brier_ci[1],
                "oof_accuracy": round(float(accuracy_score(y_bin, oof_pred)), 6),
                "oof_bal_acc": round(float(balanced_accuracy_score(y_bin, oof_pred)), 6),
                "oof_f1": round(float(f1_score(y_bin, oof_pred)), 6),
                "oof_ece_5bin": round(_expected_calibration_error(y_bin, oof, 5), 4),
                "oof_multisolute_subset_auc": round(float(roc_auc_score(y_bin[mul_idx], oof_mul)), 4),
                "oof_multisolute_subset_acc": round(float(accuracy_score(y_bin[mul_idx], oof_mul_pred)), 6),
                "oof_multisolute_subset_brier": round(float(brier_score_loss(y_bin[mul_idx], oof_mul)), 4),
                "transfer_bin2multi_auc": round(float(roc_auc_score(y_bin[mul_idx], p_mul)), 4),
                "transfer_bin2multi_acc": round(float(accuracy_score(y_bin[mul_idx], mul_pred)), 6),
                "transfer_bin2multi_bal_acc": round(float(balanced_accuracy_score(y_bin[mul_idx], mul_pred)), 6),
                "transfer_bin2multi_brier": round(float(brier_score_loss(y_bin[mul_idx], p_mul)), 4),
                "monotonicity_violation_rate": round(float(np.mean(fold_monos)), 4),
            }
        )

    # --- 4. Leak-Free 20-Seed Group-Disjoint Active Learning on Expanded Binary + Multi-Solute Dataset ---
    g2idx: dict[str, list[int]] = {}
    for idx_r, gk in enumerate(groups.tolist()):
        g2idx.setdefault(gk, []).append(idx_r)
    pure_g_bin = sorted(g for g, idxs in g2idx.items() if all(y_bin[i] == 1 and not is_multi[i] for i in idxs))
    pure_i_bin = sorted(g for g, idxs in g2idx.items() if all(y_bin[i] == 0 and not is_multi[i] for i in idxs))
    pure_g_mul = sorted(g for g, idxs in g2idx.items() if all(y_bin[i] == 1 and is_multi[i] for i in idxs))
    pure_i_mul = sorted(g for g, idxs in g2idx.items() if all(y_bin[i] == 0 and is_multi[i] for i in idxs))
    all_groups_sorted = sorted(g2idx.keys())
    X_std = StandardScaler().fit_transform(X)
    comp_coords = X[:, :3]

    policies = ("random", "pure_greedy", "pure_uncertainty", "ucb_only", "vcw_ucb_l2", "vcw_production_tiered")
    n_seeds = 20
    n_rounds = 6
    batch_size = 6
    n_total = len(exp_rows)
    traj: dict[str, dict[int, dict[str, list[float]]]] = {
        pol: {rd: {"cum_glass": [], "cum_multi_glass": [], "fixed_test_brier": [], "fixed_test_auc": [], "coverage_nn_dist": []} for rd in range(n_rounds + 1)}
        for pol in policies
    }
    r0_leaks = 0
    for seed_i in range(n_seeds):
        rng_s = np.random.default_rng(17000 + seed_i)
        # Fixed held-out test set: 10 binary glass + 8 binary ice + 4 multi-solute glass + 2 multi-solute ice = 24 groups
        te_g = set(
            rng_s.choice(pure_g_bin, size=10, replace=False).tolist()
            + rng_s.choice(pure_i_bin, size=8, replace=False).tolist()
            + rng_s.choice(pure_g_mul, size=4, replace=False).tolist()
            + rng_s.choice(pure_i_mul, size=2, replace=False).tolist()
        )
        te_idx = sorted(i for g in te_g for i in g2idx[g])
        rem_gb = [g for g in pure_g_bin if g not in te_g]
        rem_ib = [g for g in pure_i_bin if g not in te_g]
        # Round 0 seed: 4 binary glass + 4 binary ice = 8 labeled formulations (0 multi-solute in Round 0!)
        init_g = set(rng_s.choice(rem_gb, size=4, replace=False).tolist() + rng_s.choice(rem_ib, size=4, replace=False).tolist())
        init_obs = sorted(g2idx[g][0] for g in init_g)
        pool_idx = sorted(i for g in all_groups_sorted if g not in te_g and g not in init_g for i in g2idx[g])
        if ({groups[i] for i in init_obs} & {groups[i] for i in pool_idx}) or ({groups[i] for i in init_obs} & {groups[i] for i in te_idx}):
            r0_leaks += 1

        for pol in policies:
            pol_rng = np.random.default_rng(19000 + seed_i)
            observed = list(init_obs)
            avail = list(pool_idx)
            for rd in range(n_rounds + 1):
                obs_set = set(observed)
                unlab = [i for i in avail if i not in obs_set]
                X_obs = X[observed]
                y_obs = y_cont[observed]
                boot_rng = np.random.default_rng(3001 + rd * 19 + seed_i)
                boot_p = np.zeros((5, n_total), dtype=float)
                min_leaf = max(2, min(5, len(X_obs) // 5))
                num_leaves = max(4, min(15, (len(X_obs) // min_leaf) + 1))
                for b_i in range(5):
                    b_idx = boot_rng.choice(len(X_obs), size=len(X_obs), replace=True)
                    if np.std(y_obs[b_idx]) < 1e-6:
                        b_idx = np.arange(len(X_obs))
                    mdl = lgb.LGBMRegressor(
                        n_estimators=85, learning_rate=0.05, num_leaves=num_leaves,
                        min_child_samples=min_leaf, subsample_for_bin=max(20, len(X_obs)),
                        monotone_constraints=mono_vec, random_state=200 + b_i, n_jobs=1, verbose=-1,
                    )
                    mdl.fit(X_obs[b_idx], y_obs[b_idx])
                    boot_p[b_i] = np.clip(mdl.predict(X), 0.0, 1.0)
                mean_p = np.mean(boot_p, axis=0)
                std_p = np.std(boot_p, axis=0)

                traj[pol][rd]["cum_glass"].append(float(np.sum(y_bin[observed])))
                traj[pol][rd]["cum_multi_glass"].append(float(np.sum((y_bin[observed] == 1) & is_multi[observed])))
                traj[pol][rd]["fixed_test_brier"].append(float(brier_score_loss(y_bin[te_idx], mean_p[te_idx])))
                traj[pol][rd]["fixed_test_auc"].append(float(roc_auc_score(y_bin[te_idx], mean_p[te_idx])))
                cov_t = sorted(set(unlab) | set(te_idx))
                dmat = np.linalg.norm(X_std[cov_t][:, None, :] - X_std[observed][None, :, :], axis=2)
                traj[pol][rd]["coverage_nn_dist"].append(float(np.mean(np.min(dmat, axis=1))))

                if rd == n_rounds or not unlab:
                    break
                k_take = min(batch_size, len(unlab))
                if pol == "random":
                    picks = pol_rng.choice(unlab, size=k_take, replace=False).tolist()
                elif pol == "pure_greedy":
                    picks = sorted(unlab, key=lambda idx: float(mean_p[idx]), reverse=True)[:k_take]
                elif pol == "pure_uncertainty":
                    picks = sorted(unlab, key=lambda idx: float(std_p[idx]), reverse=True)[:k_take]
                elif pol == "ucb_only":
                    picks = sorted(unlab, key=lambda idx: float(mean_p[idx] + 0.65 * std_p[idx]), reverse=True)[:k_take]
                elif pol == "vcw_ucb_l2":
                    rem = list(unlab)
                    picks = []
                    for _ in range(k_take):
                        best_i, best_sc = rem[0], -1e9
                        for idx_c in rem:
                            sc = float(mean_p[idx_c] + 0.65 * std_p[idx_c])
                            if picks:
                                max_prox = max(math.exp(-float(np.linalg.norm(comp_coords[idx_c] - comp_coords[p_i])) / 5.5) for p_i in picks)
                                sc -= 0.30 * max_prox
                            if sc > best_sc:
                                best_sc, best_i = sc, idx_c
                        picks.append(best_i)
                        rem.remove(best_i)
                else:  # vcw_production_tiered (mirroring pipeline_al.py: +1.50 glass tier, +0.60 non-binary, L2 diversity)
                    rem = list(unlab)
                    picks = []
                    for _ in range(k_take):
                        best_i, best_sc = rem[0], -1e9
                        for idx_c in rem:
                            sc = float(mean_p[idx_c] + 0.65 * std_p[idx_c])
                            if mean_p[idx_c] >= 0.65:
                                sc += 1.50
                            if is_multi[idx_c]:
                                sc += 0.60
                            if picks:
                                max_prox = max(
                                    (1.0 if exp_rows[idx_c]["components_str"].split()[0] == exp_rows[p_i]["components_str"].split()[0] else 0.35)
                                    * math.exp(-float(np.linalg.norm(comp_coords[idx_c] - comp_coords[p_i])) / 5.5)
                                    for p_i in picks
                                )
                                sc -= 0.30 * max_prox
                            if sc > best_sc:
                                best_sc, best_i = sc, idx_c
                        picks.append(best_i)
                        rem.remove(best_i)
                observed.extend(picks)

    al_traj_rows: list[dict[str, Any]] = []
    for pol in policies:
        for rd in range(n_rounds + 1):
            d = traj[pol][rd]
            al_traj_rows.append(
                {
                    "policy": pol,
                    "round": rd,
                    "n_labeled": 8 + rd * batch_size,
                    "cum_glass_mean": round(float(np.mean(d["cum_glass"])), 3),
                    "cum_glass_se": round(float(np.std(d["cum_glass"], ddof=1) / math.sqrt(n_seeds)), 3),
                    "cum_multi_glass_mean": round(float(np.mean(d["cum_multi_glass"])), 3),
                    "cum_multi_glass_se": round(float(np.std(d["cum_multi_glass"], ddof=1) / math.sqrt(n_seeds)), 3),
                    "fixed_test_auc_mean": round(float(np.mean(d["fixed_test_auc"])), 4),
                    "fixed_test_auc_se": round(float(np.std(d["fixed_test_auc"], ddof=1) / math.sqrt(n_seeds)), 4),
                    "fixed_test_brier_mean": round(float(np.mean(d["fixed_test_brier"])), 4),
                    "fixed_test_brier_se": round(float(np.std(d["fixed_test_brier"], ddof=1) / math.sqrt(n_seeds)), 4),
                    "coverage_nn_dist_mean": round(float(np.mean(d["coverage_nn_dist"])), 4),
                    "coverage_nn_dist_se": round(float(np.std(d["coverage_nn_dist"], ddof=1) / math.sqrt(n_seeds)), 4),
                }
            )

    paired_tests = {}
    for pol in ("vcw_ucb_l2", "vcw_production_tiered"):
        paired_tests[f"{pol}_vs_ucb_only"] = {
            f"round_{rd}": {
                "cum_glass": _paired_p_values(traj[pol][rd]["cum_glass"], traj["ucb_only"][rd]["cum_glass"]),
                "cum_multi_glass": _paired_p_values(traj[pol][rd]["cum_multi_glass"], traj["ucb_only"][rd]["cum_multi_glass"]),
                "fixed_test_brier": _paired_p_values(traj[pol][rd]["fixed_test_brier"], traj["ucb_only"][rd]["fixed_test_brier"]),
                "coverage_nn_dist": _paired_p_values(traj[pol][rd]["coverage_nn_dist"], traj["ucb_only"][rd]["coverage_nn_dist"]),
            }
            for rd in range(1, n_rounds + 1)
        }

    # Save CSVs (stripping internal tuple list from vitrification CSV)
    vit_csv_rows = [
        {k: v for k, v in r.items() if k != "components"}
        for r in exp_rows
    ]
    write_csv(RESULTS_DIR / "exp6c_expanded_tg_validation.csv", list(tg_specs[0].keys()), tg_specs)
    write_csv(RESULTS_DIR / "exp6c_multisolute_cwr_audit.csv", list(cwr_audit_rows[0].keys()), cwr_audit_rows)
    write_csv(RESULTS_DIR / "exp6c_expanded_vitrification_dataset.csv", list(vit_csv_rows[0].keys()), vit_csv_rows)
    write_csv(RESULTS_DIR / "exp6c_expanded_ml_surrogates.csv", list(ml_rows[0].keys()), ml_rows)
    write_csv(RESULTS_DIR / "exp6c_expanded_al_trajectories.csv", list(al_traj_rows[0].keys()), al_traj_rows)

    return {
        "expanded_tg_benchmark": {
            "n_total": len(tg_specs),
            "all_combined": _tg_grp_stats(tg_specs),
            "in_sample_trehalose": _tg_grp_stats([r for r in tg_specs if r["benchmark_group"] == "in_sample_trehalose"]),
            "oos_all_combined": _tg_grp_stats(tg_oos_all),
            "oos_binary_sugars_zobrist2008": _tg_grp_stats(tg_oos_sug),
            "oos_binary_diol_zobrist2008": _tg_grp_stats(tg_oos_diol),
            "oos_multisolute_cocktails": _tg_grp_stats(tg_oos_ck),
            "rows": tg_specs,
        },
        "multisolute_and_peg200_cwr_gating_audit": {
            "n_probed": len(cwr_audit_rows),
            "n_calibrated_probed": len(cal_cwr_rows),
            "n_calibrated_predicted": sum(1 for r in cal_cwr_rows if r["vcw_pred_cwr_c_min"] is not None),
            "calibrated_median_fold_err": round(float(statistics.median([r["fold_error"] for r in cal_cwr_rows if r["fold_error"] is not None])), 3),
            "calibrated_max_fold_err": round(float(max(r["fold_error"] for r in cal_cwr_rows if r["fold_error"] is not None)), 3),
            "n_unfitted_probed": len(unfit_cwr_rows),
            "all_unfitted_properly_gated_to_none": all(r["properly_gated_to_none"] for r in unfit_cwr_rows),
            "rows": cwr_audit_rows,
        },
        "expanded_vitrification_dataset_summary": {
            "n_total_rows": len(exp_rows),
            "n_binary_rows": int(np.sum(~is_multi)),
            "n_multisolute_rows": int(np.sum(is_multi)),
            "n_glass": int(np.sum(y_bin == 1)),
            "n_ice": int(np.sum(y_bin == 0)),
            "n_multisolute_glass": int(np.sum((y_bin == 1) & is_multi)),
            "n_multisolute_ice": int(np.sum((y_bin == 0) & is_multi)),
            "n_unique_compositions_native_parsed": len(native_parsed_rows),
            "n_unique_composition_groups": len(set(groups.tolist())),
            "native_vcw_multisolute_ingestion": True,
            "featurizer_parity_max_abs_diff_vs_vcw": round(featurizer_parity_max_diff, 12),
            "synthetic_mock_rows_included": 0,
        },
        "expanded_surrogate_models": ml_rows,
        "expanded_active_learning": {
            "n_seeds": n_seeds,
            "n_rounds": n_rounds,
            "batch_size": batch_size,
            "initial_labeled": 8,
            "fixed_test_groups_per_seed": 24,
            "group_disjoint_round0_leaks": r0_leaks,
            "cwr_prior_disabled": True,
            "trajectories": al_traj_rows,
            "paired_tests_vs_ucb_only": paired_tests,
        },
    }


def run_experiment_6() -> dict[str, Any]:
    ensure_vcw_on_path()
    ensure_output_dirs()
    t0 = time.perf_counter()

    print("  [Exp 6A] Running Stage 2 experimental a_w and ice T_m validation ...")
    t6a = time.perf_counter()
    res_6a = _run_exp6a_stage2_thermodynamics()
    print(f"  [Exp 6A] Done in {time.perf_counter() - t6a:.1f} s ({res_6a['n_aw_rows']} a_w + {res_6a['n_tm_rows']} T_m rows)")

    print("  [Exp 6B] Running Stage 3 viscometry benchmark + 4 x 100 ps 253.15 K TIP4P/Ice NPT MD ...")
    t6b = time.perf_counter()
    res_6b = _run_exp6b_stage3_viscometry_and_100ps_md()
    print(f"  [Exp 6B] Done in {time.perf_counter() - t6b:.1f} s ({res_6b['n_viscosity_rows']} viscosity rows + 4 x 100 ps NPT boxes)")

    print("  [Exp 6C] Running expanded 40-pt Tg, multi-solute CWR, 10-model ML + transfer, and 20-seed AL ...")
    t6c = time.perf_counter()
    res_6c = _run_exp6c_expanded_tg_cwr_ml_al()
    print(f"  [Exp 6C] Done in {time.perf_counter() - t6c:.1f} s ({res_6c['expanded_vitrification_dataset_summary']['n_total_rows']} real rows)")

    payload = {
        "experiment": "exp6_experimental_ground_truth",
        "total_wall_time_s": round(time.perf_counter() - t0, 2),
        "exp6a_stage2_thermodynamics": res_6a,
        "exp6b_stage3_viscometry_and_md": res_6b,
        "exp6c_stage4_expanded_real_benchmarks": res_6c,
    }
    write_json(RESULTS_DIR / "exp6_experimental_ground_truth.json", payload)
    return payload


if __name__ == "__main__":
    out = run_experiment_6()
    s6a = out["exp6a_stage2_thermodynamics"]
    s6b = out["exp6b_stage3_viscometry_and_md"]
    s6c = out["exp6c_stage4_expanded_real_benchmarks"]
    print(
        f"Exp 6 complete in {out['total_wall_time_s']:.1f} s | "
        f"6A a_w MAE (SAC={s6a['isothermal_aw_summary']['head_to_head_both_engines']['cosmo_sac']['mae']}, "
        f"ORCA={s6a['isothermal_aw_summary']['head_to_head_both_engines']['orca_cpcm']['mae']}, "
        f"Raoult={s6a['isothermal_aw_summary']['head_to_head_both_engines']['ideal_raoult']['mae']}) | "
        f"6B 100ps boxes={len(s6b['gromacs_100ps_npt_boxes'])} | "
        f"6C Tg OOS n={s6c['expanded_tg_benchmark']['oos_all_combined']['n']}, "
        f"ML real n={s6c['expanded_vitrification_dataset_summary']['n_total_rows']}"
    )
