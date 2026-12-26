# Copyright 2026 Sujal Gupta
# SPDX-License-Identifier: AGPL-3.0-only (see LICENSE)

"""Stage 3 3D solvation, rheology/Tg, live GROMACS energy minimization, and multi-solute cocktail MD."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, Descriptors3D, rdMolDescriptors
from scipy.interpolate import PchipInterpolator

from vcw.schemas import DataOrigin, Stage3ConformerRecord, validate_mass_balance_wt_pct

RDLogger.DisableLog("rdApp.*")

WATER_VISCOSITY_298K_MPAS: float = 0.890
WATER_TG_CELSIUS: float = -137.15
WATER_TG_KELVIN: float = 136.0

# Published pure/aqueous rheology (25 C / 298.15 K, mPa.s) and Gordon-Taylor Tg constants:
# (pure_state, pure_eta_298_mpas, aq40_eta_298_mpas, aq50_eta_298_mpas, end_eta_298_mpas, tg_pure_c, k_gt, source)
_RAW_SOLUTE_RHEOLOGY_REF: dict[str, tuple[str, float | None, float, float, float, float, float, str]] = {
    "O": ("liquid", 0.890, 0.890, 0.890, 0.890, -137.15, 1.00, "CRC Handbook; Dehaoui et al., PNAS 2015"),
    "CS(C)=O": (
        "liquid",
        2.00,
        2.25,
        2.86,
        2.00,
        -122.0,
        1.15,
        "Grande et al., J. Chem. Thermodyn. 2007, 39:1049-1056 (25 C viscometry; peak 3.74 mPa.s at x_DMSO = 0.3638, 71.3 wt%); Rasmussen & MacKenzie 1968",
    ),
    "OCCO": (
        "liquid",
        16.10,
        2.45,
        3.35,
        16.10,
        -121.0,
        1.25,
        "MEGlobal / ASHRAE aqueous glycol data; Angell, Chem. Rev. 2002 (Tg 152 K); Luyet & Rasmussen 1968",
    ),
    "CC(O)CO": (
        "liquid",
        43.40,
        3.55,
        5.40,
        43.40,
        -104.0,
        1.45,
        "CRC Handbook; Angell, Chem. Rev. 2002 (Tg 169 K); Boutron, Cryobiology 1984",
    ),
    "OCCCO": (
        "liquid",
        40.10,
        3.40,
        5.10,
        40.10,
        -118.0,
        1.38,
        "CRC Handbook; George & Sastry, J. Chem. Eng. Data 2003 (Tg: unreferenced empirical Gordon-Taylor default)",
    ),
    "OCC(O)CO": (
        "liquid",
        934.0,
        3.18,
        5.00,
        934.0,
        -83.0,
        1.65,
        "Segur & Oberstar, Ind. Eng. Chem. 1951 (25 C log-interpolated from 20/30 C: 40 wt% = 3.18, 80 wt% = 45.14 mPa.s); Angell, Chem. Rev. 2002 (Tg 190 K)",
    ),
    "CC(O)C(C)O": (
        "liquid",
        84.50,
        4.40,
        7.20,
        84.50,
        -98.0,
        1.55,
        "Boutron, Cryobiology 1993 (Tg: unreferenced empirical Gordon-Taylor default)",
    ),
    "C[C@@H](O)[C@@H](C)O": (
        "liquid",
        84.50,
        4.40,
        7.20,
        84.50,
        -98.0,
        1.55,
        "Boutron, Cryobiology 1993 (Tg: unreferenced empirical Gordon-Taylor default)",
    ),
    "C[C@H](O)[C@H](C)O": (
        "liquid",
        84.50,
        4.40,
        7.20,
        84.50,
        -98.0,
        1.55,
        "Boutron, Cryobiology 1993 (Tg: unreferenced empirical Gordon-Taylor default)",
    ),
    "CCC(O)CO": ("liquid", 62.00, 4.05, 6.40, 62.00, -104.0, 1.48, "CRC Handbook (Tg: unreferenced empirical Gordon-Taylor default)"),
    "COCC(O)CO": (
        "liquid",
        54.00,
        3.90,
        6.15,
        54.00,
        -109.0,
        1.50,
        "Wowk et al., Cryobiology 1999 (3-methoxy-1,2-propanediol; Tg: unreferenced empirical Gordon-Taylor default)",
    ),
    "OCCOCCO": ("liquid", 30.20, 3.10, 4.55, 30.20, -116.0, 1.36, "CRC Handbook (Tg: unreferenced empirical Gordon-Taylor default)"),
    "OCCOCCOCCO": ("liquid", 39.10, 3.50, 5.30, 39.10, -111.0, 1.44, "CRC Handbook (Tg: unreferenced empirical Gordon-Taylor default)"),
    "OCCOCCOCCOCCO": (
        "liquid",
        44.90,
        3.95,
        6.10,
        44.90,
        -93.0,
        1.52,
        "CRC Handbook / Fisher SDS (pure tetraethylene glycol / PEG 200, 44.9 mPa.s at 25 C; aq40/aq50/Tg: unreferenced empirical Gordon-Taylor default)",
    ),
    "COCCO": ("liquid", 1.54, 2.05, 2.35, 1.54, -135.0, 1.18, "CRC Handbook (Tg: unreferenced empirical Gordon-Taylor default)"),
    "NC=O": (
        "liquid",
        3.30,
        1.34,
        1.55,
        3.30,
        -113.0,
        1.05,
        "CRC Handbook; Fahy et al., Cryobiology 1987 (amide viscosity reducer; Tg: unreferenced empirical Gordon-Taylor default)",
    ),
    "CNC=O": ("liquid", 1.65, 1.52, 1.68, 1.65, -135.0, 1.12, "Riddick, Bunger & Sakano, Organic Solvents 1986 (Tg: unreferenced empirical Gordon-Taylor default)"),
    "CN(C)C=O": ("liquid", 0.80, 1.85, 2.15, 0.80, -144.0, 1.20, "CRC Handbook (Tg: unreferenced empirical Gordon-Taylor default)"),
    "CC(N)=O": (
        "crystalline_solid",
        None,
        2.10,
        2.78,
        14.50,
        -73.0,
        1.32,
        "CRC Handbook (mp 80 C); Fahy et al., Cryobiology 1987 (Tg: unreferenced empirical Gordon-Taylor default)",
    ),
    "CC(=O)N(C)C": ("liquid", 0.92, 2.10, 2.55, 0.92, -138.0, 1.24, "CRC Handbook (Tg: unreferenced empirical Gordon-Taylor default)"),
    "NC(N)=O": (
        "crystalline_solid",
        None,
        1.36,
        1.63,
        6.50,
        -68.0,
        1.15,
        "Kawahara & Tanford, J. Biol. Chem. 1966 (aqueous urea viscometry; Tg: unreferenced empirical Gordon-Taylor default)",
    ),
    "O=C1CCCN1": ("liquid", 13.30, 2.40, 3.25, 13.30, -101.0, 1.38, "CRC Handbook (Tg: unreferenced empirical Gordon-Taylor default)"),
    "CN1CCCC1=O": ("liquid", 1.67, 2.35, 3.05, 1.67, -124.0, 1.30, "CRC Handbook (Tg: unreferenced empirical Gordon-Taylor default)"),
    "O=S1(=O)CCCC1": ("crystalline_solid", None, 2.15, 2.85, 10.30, -96.0, 1.28, "CRC Handbook (solid at 25 C, mp 27.5 C; Tg: unreferenced empirical Gordon-Taylor default)"),
    "CO": ("liquid", 0.54, 1.48, 1.42, 0.54, -170.0, 0.92, "CRC Handbook; Sugisaki, Suga & Seki, Bull. Chem. Soc. Jpn. 1968, 41:2586-2591 (Tg 103 K)"),
    "CCO": ("liquid", 1.07, 2.35, 2.38, 1.07, -176.0, 0.98, "CRC Handbook; Haida, Suga & Seki, J. Chem. Thermodyn. 1977, 9:1133-1148 (Tg 97 K)"),
    "OC[C@@H](O)[C@@H](O)[C@H](O)[C@@H](O)CO": (
        "crystalline_solid",
        None,
        4.15,
        8.40,
        1800.0,
        -3.0,
        3.10,
        "Angell, Chem. Rev. 2002 (D-sorbitol)",
    ),
    "OC[C@H]1O[C@H](O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O": (
        "crystalline_solid",
        None,
        5.45,
        13.10,
        9500.0,
        106.0,
        5.20,
        "Chen, Fowler & Toner, Cryobiology 2000; Crowe et al. 1998 (D-trehalose)",
    ),
    "OC[C@H]1O[C@H](O[C@]2(CO)O[C@H](CO)[C@@H](O)[C@@H]2O)[C@H](O)[C@@H](O)[C@@H]1O": (
        "crystalline_solid",
        None,
        5.05,
        11.85,
        6500.0,
        65.0,
        4.70,
        "NBS Circular 440; Roe & Labuza 2005 (sucrose)",
    ),
    "OC[C@H]1O[C@H](OC[C@H]2O[C@H](O[C@]3(CO)O[C@H](CO)[C@@H](O)[C@@H]3O)[C@H](O)[C@@H](O)[C@@H]2O)[C@H](O)[C@@H](O)[C@H]1O": (
        "crystalline_solid",
        None,
        6.40,
        16.80,
        14000.0,
        104.0,
        5.55,
        "Saleki-Gerhardt et al., J. Pharm. Sci. 1995 (D-raffinose)",
    ),
}

_SOLUTE_RHEOLOGY_REF: dict[str, tuple[str, float | None, float, float, float, float, float, str]] = {}
for _raw_k, _raw_v in _RAW_SOLUTE_RHEOLOGY_REF.items():
    _m_ref = Chem.MolFromSmiles(_raw_k)
    if _m_ref is not None:
        _SOLUTE_RHEOLOGY_REF[Chem.MolToSmiles(_m_ref, canonical=True)] = _raw_v
    _SOLUTE_RHEOLOGY_REF[_raw_k] = _raw_v

# Verified intermediate 298.15 K viscometry knots beyond (0, 40, 50, 100 wt%)
_RAW_BINARY_AQ_VISCOSITY_EXTRA_KNOTS: dict[str, tuple[tuple[float, float], ...]] = {
    "CS(C)=O": ((0.7126, 3.74),),  # Grande et al. (2007) binary maximum at x_DMSO = 0.3638 (71.26 wt%)
    "OCC(O)CO": ((0.80, 45.14),),  # Segur & Oberstar (1951) 80 wt% 25 C log-interpolated from 60.1 (20 C) & 33.9 (30 C) cP
}
_BINARY_AQ_VISCOSITY_EXTRA_KNOTS: dict[str, tuple[tuple[float, float], ...]] = {}
for _ek_raw, _ek_val in _RAW_BINARY_AQ_VISCOSITY_EXTRA_KNOTS.items():
    _m_ek = Chem.MolFromSmiles(_ek_raw)
    if _m_ek is not None:
        _BINARY_AQ_VISCOSITY_EXTRA_KNOTS[Chem.MolToSmiles(_m_ek, canonical=True)] = _ek_val
    _BINARY_AQ_VISCOSITY_EXTRA_KNOTS[_ek_raw] = _ek_val


@lru_cache(maxsize=512)
def _canonical_rheology_smiles(smiles: str) -> str:
    """Return dipolar-normalized canonical RDKit SMILES for rheology table lookups."""
    from vcw.stage1_curation import normalize_dipolar_sulfoxides

    clean = str(smiles or "").strip()
    if not clean:
        return "O"
    mol = Chem.MolFromSmiles(clean)
    if mol is None:
        return clean
    mol = normalize_dipolar_sulfoxides(mol)
    return Chem.MolToSmiles(mol, canonical=True)


@lru_cache(maxsize=512)
def _solute_rheology_params(smiles: str) -> tuple[str, float | None, float, float, float, float, float, str]:
    """Return calibrated rheology and Gordon-Taylor parameters, or a deterministic RDKit structure estimate."""
    from vcw.stage1_curation import normalize_dipolar_sulfoxides

    clean = str(smiles or "").strip()
    if not clean:
        return _SOLUTE_RHEOLOGY_REF["O"]
    mol = Chem.MolFromSmiles(clean)
    if mol is not None:
        mol = normalize_dipolar_sulfoxides(mol)
    can = Chem.MolToSmiles(mol, canonical=True) if mol is not None else clean
    if can in _SOLUTE_RHEOLOGY_REF:
        return _SOLUTE_RHEOLOGY_REF[can]
    if mol is None:
        return ("liquid", 12.0, 2.6, 3.8, 12.0, -115.0, 1.35, "Fallback continuum estimate (model_prediction)")

    mw = float(Descriptors.MolWt(mol))
    hbd = int(rdMolDescriptors.CalcNumHBD(mol))
    hba = int(rdMolDescriptors.CalcNumHBA(mol))
    tpsa = float(Descriptors.TPSA(mol))
    rings = int(rdMolDescriptors.CalcNumRings(mol))

    is_solid = mw >= 165.0 or (hbd >= 4 and mw >= 120.0) or (hbd >= 2 and tpsa >= 75.0 and mw >= 90.0)
    tg_k = min(max(118.0 + 0.42 * mw + 11.5 * hbd + 2.2 * hba + 14.0 * rings, 105.0), 410.0)
    tg_c = round(tg_k - 273.15, 1)
    k_gt = round(min(max(0.85 + 0.011 * mw + 0.16 * hbd, 0.90), 5.80), 2)

    ln_pure = -0.35 + 0.014 * mw + 0.82 * hbd + 0.08 * hba + 0.35 * rings
    end_eta = float(np.clip(math.exp(min(max(ln_pure, -5.0), 9.5)), 0.75, 12000.0))
    pure_eta = None if is_solid else round(min(end_eta, 1800.0), 2)
    aq40 = round(float(np.clip(1.25 + 0.0085 * mw + 0.34 * hbd + 0.04 * hba, 1.20, 7.50)), 2)
    aq50 = round(float(np.clip(aq40 * (1.18 + 0.11 * hbd + 0.0022 * mw), aq40 + 0.2, 22.0)), 2)
    return (
        "crystalline_solid" if is_solid else "liquid",
        pure_eta,
        aq40,
        aq50,
        max(end_eta, aq50 * 1.6),
        tg_c,
        k_gt,
        "RDKit H-bond/MW VFT & Gordon-Taylor structure estimate (model_prediction)",
    )


def _binary_aq_viscosity_298k(smiles: str, mass_frac: float) -> float:
    """Evaluate binary solute-in-water viscosity (mPa.s) at 298.15 K via monotone PCHIP in ln(eta/eta_w)."""
    w = min(max(float(mass_frac), 0.0), 1.0)
    if w <= 1e-6:
        return WATER_VISCOSITY_298K_MPAS
    _, _, e40, e50, e100, _, _, _ = _solute_rheology_params(smiles)
    can = _canonical_rheology_smiles(smiles)
    knot_map: dict[float, float] = {
        0.0: WATER_VISCOSITY_298K_MPAS,
        0.40: float(e40),
        0.50: float(e50),
        1.00: float(e100),
    }
    for wk, etak in _BINARY_AQ_VISCOSITY_EXTRA_KNOTS.get(can, ()):
        knot_map[float(wk)] = float(etak)
    sorted_knots = sorted(knot_map.items())
    w_pts = np.array([k[0] for k in sorted_knots], dtype=float)
    y_pts = np.log(np.array([k[1] for k in sorted_knots], dtype=float) / WATER_VISCOSITY_298K_MPAS)
    ln_ratio = float(PchipInterpolator(w_pts, y_pts)(w))
    return float(WATER_VISCOSITY_298K_MPAS * math.exp(min(max(ln_ratio, -1.5), 11.5)))


def _subzero_vft_viscosity(eta_298k_mpas: float, tg_mix_k: float, temp_k: float = 253.15) -> float:
    """Scale 298.15 K dynamic viscosity to sub-zero temp_k using Tg-anchored Vogel-Fulcher-Tammann fragility."""
    t_ref = 298.15
    t_req = float(temp_k)
    # Factored VFT identity: 1/(T - T0) - 1/(T_ref - T0) = (T_ref - T) / ((T - T0)*(T_ref - T0)).
    # Kauzmann temperature T0 = 0.77 * Tg with B_0 = 1010 K reproduces supercooled water eta(253.15 K) = 4.33 mPa.s
    # (Dehaoui, Issenmann & Caupin, PNAS 2015) and Segur & Oberstar (1951) sub-zero aqueous polyol viscometry,
    # while positive denominator floors preserve global monotonicity in Tg and prevent pole singularities as T -> T0.
    t0 = max(0.77 * float(tg_mix_k), 92.0)
    delta_t = t_ref - t_req
    d_req = max(t_req - t0, 12.0)
    d_ref = max(t_ref - t0, 12.0 + max(delta_t, 0.0))
    b_vft = 1010.0 + 1.80 * max(float(tg_mix_k) - WATER_TG_KELVIN, 0.0)
    exponent = b_vft * delta_t / (d_req * d_ref)
    return float(eta_298k_mpas * math.exp(min(max(exponent, -3.0), 16.0)))


def classify_chemical_viscosity_tier(
    pure_eta_298k: float | None,
    aq50_eta_298k: float,
    peak_aq_eta_298k: float | None = None,
) -> str:
    """Classify an individual cryoprotectant's handling and glass-forming viscosity character."""
    aq_ref = max(float(aq50_eta_298k), float(peak_aq_eta_298k or 0.0))
    eff = max(float(pure_eta_298k or 0.0), aq_ref * 4.2)
    if eff < 12.0:
        return "low"
    if eff < 38.0:
        return "moderate"
    if eff < 250.0:
        return "high"
    return "very_high"


def classify_mixture_viscosity_tier(eta_298k_mpas: float) -> tuple[str, str]:
    """Classify a formulated 100 wt% aqueous recipe's 25 C loading and pipetting viscosity."""
    val = float(eta_298k_mpas)
    if val < 2.6:
        return "low", "Low viscosity (< 2.6 mPa.s at 25 C): fast membrane loading and standard robotic air-displacement pipetting."
    if val < 4.5:
        return "moderate", "Moderate viscosity (2.6 to 4.5 mPa.s at 25 C): standard vitrification cocktail; normal robotic aspirate speed."
    if val < 12.0:
        return "high", "High viscosity (4.5 to 12.0 mPa.s at 25 C): viscous polyol/sugar mix; use slow robotic aspirate and stepwise loading."
    return "very_high", "Very high viscosity (>= 12.0 mPa.s at 25 C): thick glassy syrup; positive-displacement tips required."


def compute_mixture_rheology_and_tg(
    solute_slots: Sequence[tuple[str, float]],
    water_wt_pct: float,
) -> dict[str, Any]:
    """Compute multi-component Gordon-Taylor Tg (deg C) and dynamic viscosity (mPa.s) at 298.15 K and 253.15 K."""
    active: list[tuple[str, float]] = []
    tot_solute_pct = 0.0
    for smi, pct in solute_slots:
        p_val = float(pct or 0.0)
        if p_val > 1e-6 and str(smi or "").strip():
            active.append((str(smi).strip(), p_val))
            tot_solute_pct += p_val

    w_water = max(float(water_wt_pct or 0.0), 0.0) / 100.0
    w_solute_tot = min(max(tot_solute_pct / 100.0, 0.0), 1.0)
    norm_sum = w_water + w_solute_tot
    if norm_sum > 1e-9:
        w_water /= norm_sum
        w_solute_tot /= norm_sum
    else:
        w_water, w_solute_tot = 1.0, 0.0

    if not active or w_solute_tot <= 1e-6:
        eta_298 = WATER_VISCOSITY_298K_MPAS
        eta_253 = round(_subzero_vft_viscosity(eta_298, WATER_TG_KELVIN, 253.15), 2)
        tier, note = classify_mixture_viscosity_tier(eta_298)
        return {
            "est_tg_c": round(WATER_TG_CELSIUS, 1),
            "est_viscosity_298k_mpas": round(eta_298, 2),
            "est_viscosity_253k_mpas": eta_253,
            "viscosity_tier": tier,
            "pipetting_note": note,
        }

    # 1. Multi-component Gordon-Taylor / Couchman-Karasz glass transition temperature
    # Published k_i = K_{water/solute} > 1 denotes water plasticization of solute i, so solute weight is wi / k_i.
    gt_num = w_water * WATER_TG_KELVIN
    gt_den = w_water
    ln_eta_298 = 0.0
    for smi, pct in active:
        wi = (pct / 100.0) / max(norm_sum, 1e-9)
        _, _, _, _, _, tg_c_i, k_i, _ = _solute_rheology_params(smi)
        tg_k_i = tg_c_i + 273.15
        inv_k = 1.0 / max(float(k_i), 0.15)
        gt_num += inv_k * wi * tg_k_i
        gt_den += inv_k * wi
        # Grunberg-Nissan / Kendall-Monroe logarithmic mixing along total solute loading W
        eta_branch = _binary_aq_viscosity_298k(smi, w_solute_tot)
        ln_eta_298 += (wi / max(w_solute_tot, 1e-9)) * math.log(max(eta_branch, 0.05))

    tg_mix_k = gt_num / max(gt_den, 1e-9)
    eta_298 = float(math.exp(ln_eta_298))
    eta_253 = _subzero_vft_viscosity(eta_298, tg_mix_k, 253.15)
    tier, note = classify_mixture_viscosity_tier(eta_298)
    return {
        "est_tg_c": round(tg_mix_k - 273.15, 1),
        "est_viscosity_298k_mpas": round(eta_298, 2),
        "est_viscosity_253k_mpas": round(eta_253, 2),
        "viscosity_tier": tier,
        "pipetting_note": note,
    }


def compute_solute_rheology_and_tg(smiles: str) -> dict[str, Any]:
    """Return pure and standardized 40 wt% aqueous viscosity (25 C and -20 C) plus Gordon-Taylor Tg for one solute."""
    pure_state, pure_eta, aq40_298, aq50_298, _, tg_pure_c, k_gt, src = _solute_rheology_params(smiles)
    can = _canonical_rheology_smiles(smiles)
    extra_knots = _BINARY_AQ_VISCOSITY_EXTRA_KNOTS.get(can, ())
    peak_aq = max([float(aq50_298), *(float(etak) for _, etak in extra_knots)])
    mix_40 = compute_mixture_rheology_and_tg([(smiles, 40.0)], water_wt_pct=60.0)
    tier = classify_chemical_viscosity_tier(pure_eta, aq50_298, peak_aq_eta_298k=peak_aq)
    return {
        "pure_state_298k": pure_state,
        "pure_viscosity_298k_mpas": pure_eta,
        "aq_viscosity_40wt_298k_mpas": round(float(aq40_298), 2),
        "aq_viscosity_50wt_298k_mpas": round(float(aq50_298), 2),
        "aq_viscosity_40wt_253k_mpas": mix_40["est_viscosity_253k_mpas"],
        "viscosity_tier": tier,
        "tg_pure_c": round(float(tg_pure_c), 1),
        "tg_40wt_c": mix_40["est_tg_c"],
        "k_gordon_taylor": k_gt,
        "rheology_source": src,
    }


def _sanitize_gmx_log(raw_text: str, extra_paths: Sequence[Path | str] = ()) -> str:
    """Strip host filesystem paths, temporary directories, and username prefixes from GROMACS logs."""
    cleaned = str(raw_text or "")
    for p in extra_paths:
        if p:
            p_str = str(p)
            for candidate in (p_str, p_str.replace("\\", "/")):
                cleaned = cleaned.replace(candidate, "<gmx_sandbox>")
            try:
                resolved_str = str(Path(p_str).resolve())
                for candidate in (resolved_str, resolved_str.replace("\\", "/")):
                    cleaned = cleaned.replace(candidate, "<gmx_sandbox>")
            except OSError:
                pass
    home_str = str(Path.home())
    if home_str and len(home_str) > 3:
        for candidate in (home_str, home_str.replace("\\", "/")):
            cleaned = cleaned.replace(candidate, "<user_home>")
    cleaned = re.sub(
        r"[A-Za-z]:[\\/](?:[^\r\n:'\"]*?[\\/])?(?:AppData[\\/]Local[\\/]Temp|Temp)[\\/][^\s:'\"]+",
        "<gmx_sandbox>",
        cleaned,
    )
    cleaned = re.sub(
        r"[A-Za-z]:[\\/](?:Users|Documents and Settings)[\\/][^\\/\r\n:'\"]+(?=[\\/])",
        "<user_home>",
        cleaned,
    )
    cleaned = re.sub(
        r"[A-Za-z]:[\\/](?:Users|Documents and Settings)[\\/][^\s:'\"\\/]+",
        "<user_home>",
        cleaned,
    )
    cleaned = re.sub(r"/(?:Users|home)/[^\s:/]+", "<user_home>", cleaned)
    cleaned = re.sub(r"/(?:private/)?var/folders/[^\s:'\"]+", "<gmx_sandbox>", cleaned)
    cleaned = re.sub(r"/(?:private/)?tmp/[^\s:'\"]+", "<gmx_sandbox>", cleaned)
    cleaned = re.sub(r"/(?:opt/homebrew|usr/local)[^\s]*/bin/gmx", "gmx", cleaned)
    cleaned = re.sub(
        r"[A-Za-z]:[\\/](?:Program Files(?: \(x86\))?[\\/][^\r\n:'\"]*?|[^\s:'\"]*?)[\\/]gmx(?:_mpi)?(?:\.exe)?",
        "gmx",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"Data prefix:\s+[^\n]+", "Data prefix:  <gromacs_install>", cleaned)
    cleaned = re.sub(r"Working dir:\s+[^\n]+", "Working dir:  <gmx_sandbox>", cleaned)
    cleaned = re.sub(r"Executable:\s+[^\n]+", "Executable:   gmx", cleaned)
    cleaned = re.sub(r"(Hardware detected on host)\s+[^\n:]+", r"\1 <redacted_host>", cleaned)
    return cleaned.strip()


def _find_gmx_binary() -> str | None:
    """Locate a local GROMACS gmx or gmx_mpi executable across PATH, Conda, and install roots."""
    for cmd_name in ("gmx", "gmx_mpi"):
        found = shutil.which(cmd_name)
        if found:
            return found
    home = Path.home()
    conda_prefix = os.environ.get("CONDA_PREFIX", "").strip()
    fallbacks: list[Path] = []
    if conda_prefix:
        fallbacks.extend(
            [
                Path(conda_prefix) / "bin" / "gmx",
                Path(conda_prefix) / "bin" / "gmx_mpi",
                Path(conda_prefix) / "Library" / "bin" / "gmx.exe",
            ]
        )
    fallbacks.extend(
        [
            Path("/opt/homebrew/bin/gmx"),
            Path("/opt/homebrew/bin/gmx_mpi"),
            Path("/usr/local/bin/gmx"),
            Path("/usr/local/gromacs/bin/gmx"),
            Path("/usr/bin/gmx"),
            Path("/usr/bin/gmx_mpi"),
            home / "miniforge3" / "bin" / "gmx",
            home / "miniconda3" / "bin" / "gmx",
        ]
    )
    apps_dir = Path("/Applications")
    if apps_dir.is_dir():
        for app_gmx in sorted(apps_dir.glob("GROMACS*"), reverse=True):
            fallbacks.append(app_gmx / "bin" / "gmx")
    win_roots: list[Path] = []
    for env_key in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"):
        env_val = os.environ.get(env_key, "").strip()
        if env_val:
            win_roots.append(Path(env_val))
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app:
        win_roots.append(Path(local_app) / "Programs")
    win_roots.append(home / "AppData" / "Local" / "Programs")
    if os.name == "nt":
        win_roots.extend([Path("C:/Program Files"), Path("C:/Program Files (x86)"), Path("C:/")])
    seen_roots: set[str] = set()
    for win_root in win_roots:
        r_key = str(win_root)
        if r_key not in seen_roots and win_root.is_dir():
            seen_roots.add(r_key)
            for win_gmx in sorted(win_root.glob("GROMACS*"), reverse=True):
                fallbacks.extend([win_gmx / "bin" / "gmx.exe", win_gmx / "gmx.exe"])
    for fallback in fallbacks:
        if fallback.is_file():
            return str(fallback)
    return None


def _gmx_mdrun_thread_flags(gmx_bin: str, max_threads: int) -> list[str]:
    """Build mdrun thread flags capped to logical CPU cores and compatible with gmx and gmx_mpi."""
    n_cores = os.cpu_count() or 1
    n_threads = max(1, min(int(max_threads), int(n_cores)))
    if Path(gmx_bin).stem.lower().startswith("gmx_mpi"):
        return ["-ntomp", str(n_threads)]
    return ["-nt", str(n_threads)]


def _clean_residue_tag(residue_tag: str) -> str:
    res_name = re.sub(r"[^A-Za-z0-9]", "", residue_tag.upper())[:5] or "CPA"
    if res_name in {"SOL", "WAT", "HOH", "ICE"}:
        res_name = f"L{res_name}"[:5]
    return res_name


def _format_solute_gro(mol_3d: Chem.Mol, residue_tag: str, box_nm: float) -> str:
    """Format centered RDKit Angstrom coordinates into a GROMACS .gro box in nanometers."""
    conf = mol_3d.GetConformer()
    n_atoms = mol_3d.GetNumAtoms()
    res_name = _clean_residue_tag(residue_tag)
    half_box_nm = box_nm / 2.0
    lines = [
        f"VCW 3D structure {res_name} prepared by RDKit",
        f"{n_atoms:5d}",
    ]
    for idx in range(n_atoms):
        atom = mol_3d.GetAtomWithIdx(idx)
        pos = conf.GetAtomPosition(idx)
        x_nm = (pos.x / 10.0) + half_box_nm
        y_nm = (pos.y / 10.0) + half_box_nm
        z_nm = (pos.z / 10.0) + half_box_nm
        atom_label = f"{atom.GetSymbol()}{idx + 1}"[:5]
        lines.append(f"{1:5d}{res_name:<5s}{atom_label:>5s}{idx + 1:5d}{x_nm:8.3f}{y_nm:8.3f}{z_nm:8.3f}")
    lines.append(f"{box_nm:10.5f}{box_nm:10.5f}{box_nm:10.5f}")
    return "\n".join(lines) + "\n"


def _unwrap_molecule_pbc_nm(
    pts_nm: np.ndarray,
    bonds: Sequence[Sequence[int]],
    box_nm: float,
) -> np.ndarray:
    """Unwrap intramolecular coordinates across periodic boundaries by walking the covalent bond graph."""
    n_pts = len(pts_nm)
    if n_pts <= 1 or box_nm <= 0.5:
        return pts_nm
    out = pts_nm.copy()
    adj: list[list[int]] = [[] for _ in range(n_pts)]
    for b in bonds:
        i, j = int(b[0]), int(b[1])
        if 0 <= i < n_pts and 0 <= j < n_pts and i != j:
            adj[i].append(j)
            adj[j].append(i)
    visited = [False] * n_pts
    for root in range(n_pts):
        if visited[root]:
            continue
        if root > 0:
            delta_r = out[root] - out[0]
            out[root] = out[0] + (delta_r - np.round(delta_r / box_nm) * box_nm)
        visited[root] = True
        queue = [root]
        q_i = 0
        while q_i < len(queue):
            curr = queue[q_i]
            q_i += 1
            for nbr in adj[curr]:
                if not visited[nbr]:
                    visited[nbr] = True
                    delta = out[nbr] - out[curr]
                    out[nbr] = out[curr] + (delta - np.round(delta / box_nm) * box_nm)
                    queue.append(nbr)
    centroid_shift = np.floor(out.mean(axis=0) / box_nm) * box_nm
    return out - centroid_shift


def _build_equilibration_mdp(chemical_name: str, ref_temp_k: float = 253.15, rcut_nm: float = 1.0) -> str:
    """Create a GROMACS NPT equilibration .mdp parameter file for sub-zero TIP4P/Ice aqueous mixtures."""
    safe_name = re.sub(r"[\r\n]+", " ", str(chemical_name)).strip()
    rc_fmt = f"{min(max(float(rcut_nm), 0.70), 1.20):.2f}"
    return "\n".join(
        [
            f"; Virtual Cryoprotectant Workspace - GROMACS NPT Equilibration ({safe_name}, TIP4P/Ice)",
            "integrator              = md",
            "dt                      = 0.002",
            "nsteps                  = 50000",
            "nstxout-compressed      = 1000",
            "nstenergy               = 500",
            "continuation            = no",
            "constraint_algorithm    = lincs",
            "constraints             = h-bonds",
            "cutoff-scheme           = Verlet",
            "nstlist                 = 20",
            f"rcoulomb                = {rc_fmt}",
            f"rvdw                    = {rc_fmt}",
            "DispCorr                = EnerPres",
            "coulombtype             = PME",
            "tcoupl                  = V-rescale",
            "tc-grps                 = System",
            "tau_t                   = 0.5",
            f"ref_t                   = {ref_temp_k:.2f}",
            "pcoupl                  = C-rescale",
            "pcoupltype              = isotropic",
            "tau_p                   = 2.0",
            "ref_p                   = 1.0",
            "compressibility         = 4.5e-5",
            "pbc                     = xyz",
            "gen_vel                 = yes",
            f"gen_temp                = {ref_temp_k:.2f}",
            "gen_seed                = 42",
            "",
        ]
    )


# Fallback Lennard-Jones parameters (R_star in Angstrom, eps in kcal/mol) when UFF is used instead of MMFF94
_UFF_LJ_FALLBACK: dict[str, tuple[float, float]] = {
    "H": (2.886, 0.044),
    "B": (4.083, 0.180),
    "C": (3.851, 0.105),
    "N": (3.660, 0.069),
    "O": (3.500, 0.060),
    "F": (3.364, 0.050),
    "P": (4.147, 0.305),
    "S": (4.035, 0.274),
    "Cl": (3.947, 0.227),
    "Br": (4.189, 0.251),
    "I": (4.500, 0.339),
}
_TIP4P_ICE_VSITE_WEIGHT = 0.13458369  # d_OM / (2 * r_OH * cos(theta_HOH / 2)) for Abascal et al. 2005


def _build_ligand_gromacs_topology(
    mol_3d: Chem.Mol,
    coords_a: np.ndarray,
    mmff_props: Any | None,
    residue_tag: str,
    chemical_name: str,
    itp_filename: str,
    water_count: int,
) -> tuple[str, str, str]:
    """Generate GROMACS ligand .itp and TIP4P/Ice system .top files ready for gmx grompp."""
    kcal_to_kj = 4.184
    two_sixth = 2.0 ** (1.0 / 6.0)
    n_atoms = mol_3d.GetNumAtoms()
    res_name = _clean_residue_tag(residue_tag)
    chemical_name = re.sub(r"[\r\n]+", " ", str(chemical_name)).strip()

    if mmff_props is not None:
        charges = np.array([float(mmff_props.GetMMFFPartialCharge(i)) for i in range(n_atoms)], dtype=float)
        charge_method = "MMFF94"
    else:
        gmol = Chem.Mol(mol_3d)
        AllChem.ComputeGasteigerCharges(gmol)
        raw_q = []
        for i in range(n_atoms):
            q_val = float(gmol.GetAtomWithIdx(i).GetProp("_GasteigerCharge"))
            raw_q.append(q_val if math.isfinite(q_val) else 0.0)
        charges = np.array(raw_q, dtype=float)
        charge_method = "Gasteiger-UFF"

    net_formal_q = float(Chem.GetFormalCharge(mol_3d))
    charges -= (float(charges.sum()) - net_formal_q) / max(n_atoms, 1)
    charges = np.round(charges, 6)
    charges[-1] = round(float(charges[-1] + (net_formal_q - float(charges.sum()))), 6)

    atomtypes: dict[str, tuple[int, float, float, float]] = {}
    atom_rows: list[tuple[int, str, int, str, str, int, float, float]] = []
    for i in range(n_atoms):
        atom = mol_3d.GetAtomWithIdx(i)
        sym = atom.GetSymbol()
        z_num = int(atom.GetAtomicNum())
        mass = float(atom.GetMass())
        is_polar_h = sym == "H" and any(n.GetSymbol() in {"O", "N", "S"} for n in atom.GetNeighbors())
        h_tag = "hp" if is_polar_h else sym.lower()
        if mmff_props is not None:
            mtype = int(mmff_props.GetMMFFAtomType(i))
            atype = f"m_{h_tag}_{mtype}"
            vdw = mmff_props.GetMMFFVdWParams(i, i)
            r_star_a = float(vdw[2]) if (vdw and float(vdw[2]) > 0.0) else _UFF_LJ_FALLBACK.get(sym, (3.6, 0.08))[0]
            eps_kcal = float(vdw[3]) if (vdw and float(vdw[3]) >= 0.0) else _UFF_LJ_FALLBACK.get(sym, (3.6, 0.08))[1]
        else:
            atype = f"u_{h_tag}_{atom.GetDegree()}"
            r_star_a, eps_kcal = _UFF_LJ_FALLBACK.get(sym, (3.6, 0.08))
        if is_polar_h:
            # Ad hoc 12-6 LJ polar-H core (sigma=0.0800 nm, eps=0.0657 kJ/mol; not GAFF) to prevent
            # unconstrained Steepest-Descent 1/r fusion while allowing polar H-bond approach.
            sigma_nm = 0.0800
            eps_kj = 0.0656888
        else:
            sigma_nm = (r_star_a / two_sixth) * 0.1
            eps_kj = eps_kcal * kcal_to_kj
        atomtypes[atype] = (z_num, mass, sigma_nm, eps_kj)
        atom_label = f"{sym}{i + 1}"[:5]
        atom_rows.append((i + 1, atype, 1, res_name, atom_label, i + 1, float(charges[i]), mass))

    bond_rows: list[tuple[int, int, float, float]] = []
    for bond in mol_3d.GetBonds():
        i, j = int(bond.GetBeginAtomIdx()), int(bond.GetEndAtomIdx())
        bp = mmff_props.GetMMFFBondStretchParams(mol_3d, i, j) if mmff_props is not None else None
        if bp and float(bp[2]) > 0.0:
            r0_nm = float(bp[2]) * 0.1
            kb_kj_nm2 = max(float(bp[1]) * 143.9325 * kcal_to_kj * 100.0, 50000.0)
        else:
            r0_nm = max(float(np.linalg.norm(coords_a[i] - coords_a[j])) * 0.1, 0.09)
            kb_kj_nm2 = 250000.0
        bond_rows.append((i + 1, j + 1, r0_nm, kb_kj_nm2))

    dmat = Chem.GetDistanceMatrix(mol_3d)
    pair_rows = [
        (i + 1, j + 1)
        for i in range(n_atoms)
        for j in range(i + 1, n_atoms)
        if int(round(float(dmat[i, j]))) == 3
    ]

    angle_rows: list[tuple[int, int, int, float, float]] = []
    for j in range(n_atoms):
        nbrs = [int(a.GetIdx()) for a in mol_3d.GetAtomWithIdx(j).GetNeighbors()]
        for a_pos in range(len(nbrs)):
            for c_pos in range(a_pos + 1, len(nbrs)):
                i, k = nbrs[a_pos], nbrs[c_pos]
                ap = mmff_props.GetMMFFAngleBendParams(mol_3d, i, j, k) if mmff_props is not None else None
                if ap and float(ap[2]) > 0.0:
                    th0_deg = float(ap[2])
                    kt_kj_rad2 = max(float(ap[1]) * 143.9325 * kcal_to_kj, 40.0)
                else:
                    v1 = coords_a[i] - coords_a[j]
                    v2 = coords_a[k] - coords_a[j]
                    cos_ang = float(np.dot(v1, v2) / max(float(np.linalg.norm(v1) * np.linalg.norm(v2)), 1e-8))
                    th0_deg = math.degrees(math.acos(max(-1.0, min(1.0, cos_ang))))
                    kt_kj_rad2 = 420.0
                angle_rows.append((i + 1, j + 1, k + 1, th0_deg, kt_kj_rad2))

    dihed_rows: list[tuple[int, int, int, int, float, float, float, float, float, float]] = []
    if mmff_props is not None:
        for bond in mol_3d.GetBonds():
            j, k = int(bond.GetBeginAtomIdx()), int(bond.GetEndAtomIdx())
            j_nbrs = [int(a.GetIdx()) for a in mol_3d.GetAtomWithIdx(j).GetNeighbors() if int(a.GetIdx()) != k]
            k_nbrs = [int(a.GetIdx()) for a in mol_3d.GetAtomWithIdx(k).GetNeighbors() if int(a.GetIdx()) != j]
            for i in j_nbrs:
                for l_idx in k_nbrs:
                    if i == l_idx:
                        continue
                    tp = mmff_props.GetMMFFTorsionParams(mol_3d, i, j, k, l_idx)
                    if tp:
                        v1 = float(tp[1]) * kcal_to_kj
                        v2 = float(tp[2]) * kcal_to_kj
                        v3 = float(tp[3]) * kcal_to_kj
                        c0 = 0.5 * v1 + v2 + 0.5 * v3
                        c1 = -0.5 * v1 + 1.5 * v3
                        c2 = -v2
                        c3 = -2.0 * v3
                        if any(abs(val) > 1e-6 for val in (c0, c1, c2, c3)):
                            dihed_rows.append((i + 1, j + 1, k + 1, l_idx + 1, c0, c1, c2, c3, 0.0, 0.0))

    ff_disclosure = (
        "MMFF94-derived 12-6 approximation (LB mixing, AMBER 1-4 scaling; stretch-bend and out-of-plane terms omitted)"
        if charge_method == "MMFF94"
        else "UFF-derived 12-6 approximation (LB mixing, AMBER 1-4 scaling; Gasteiger charges)"
    )
    itp_lines = [
        f"; Virtual Cryoprotectant Workspace - Ligand topology for {chemical_name} ({charge_method})",
        f"; {ff_disclosure}",
        "; Paired with 4-site TIP4P/Ice water (Abascal et al., J. Chem. Phys. 2005, 122, 234511; Tm = 272.2 K)",
        "[ atomtypes ]",
        "; name          at.num     mass     charge  ptype  sigma(nm)    epsilon(kJ/mol)",
    ]
    for at, (zn, mass, sig, eps) in sorted(atomtypes.items()):
        itp_lines.append(f"  {at:<13s} {zn:3d} {mass:10.5f}   0.000000   A   {sig:11.6e}   {eps:11.6e}")
    itp_lines.extend(
        [
            "  OW_ice          8   15.99940   0.000000   A   3.166800e-01   8.821640e-01",
            "  HW_ice          1    1.00800   0.000000   A   0.000000e+00   0.000000e+00",
            "  MW_ice          0    0.00000   0.000000   D   0.000000e+00   0.000000e+00",
            "",
            "[ moleculetype ]",
            "; Name   nrexcl",
            f"{res_name:<8s} 3",
            "",
            "[ atoms ]",
            ";   nr  type          resnr  residu  atom   cgnr      charge        mass",
        ]
    )
    for nr, at, rnr, rnm, anm, cgnr, q_val, mass in atom_rows:
        itp_lines.append(f"{nr:6d}  {at:<13s} {rnr:5d}  {rnm:<6s}  {anm:<5s} {cgnr:5d} {q_val:11.6f} {mass:11.5f}")

    if bond_rows:
        itp_lines.extend(["", "[ bonds ]", ";   ai    aj  funct    r0(nm)     kb(kJ/mol/nm^2)"])
        for i, j, r0, kb in bond_rows:
            itp_lines.append(f"{i:6d} {j:5d}     1   {r0:9.5f}   {kb:13.2f}")
    if pair_rows:
        itp_lines.extend(["", "[ pairs ]", ";   ai    aj  funct"])
        for i, j in pair_rows:
            itp_lines.append(f"{i:6d} {j:5d}     1")
    if angle_rows:
        itp_lines.extend(["", "[ angles ]", ";   ai    aj    ak  funct   theta0(deg)  ktheta(kJ/mol/rad^2)"])
        for i, j, k, th0, kt in angle_rows:
            itp_lines.append(f"{i:6d} {j:5d} {k:5d}     1    {th0:10.3f}    {kt:12.3f}")
    if dihed_rows:
        itp_lines.extend(["", "[ dihedrals ]", ";   ai    aj    ak    al  funct     C0        C1        C2        C3        C4        C5"])
        for i, j, k, l_idx, c0, c1, c2, c3, c4, c5 in dihed_rows:
            itp_lines.append(
                f"{i:6d} {j:5d} {k:5d} {l_idx:5d}     3  {c0:9.4f} {c1:9.4f} {c2:9.4f} {c3:9.4f} {c4:9.4f} {c5:9.4f}"
            )
    itp_text = "\n".join(itp_lines) + "\n"

    mol_section = [f"{res_name:<8s} 1"]
    if water_count > 0:
        mol_section.append(f"SOL      {water_count}")

    top_lines = [
        f"; Virtual Cryoprotectant Workspace - System topology ({chemical_name} in TIP4P/Ice)",
        "[ defaults ]",
        "; nbfunc  comb-rule  gen-pairs  fudgeLJ  fudgeQQ",
        "       1          2        yes      0.5   0.8333",
        "",
        f'#include "{itp_filename}"',
        "",
        "; 4-site TIP4P/Ice cryogenic water model (Abascal et al., J. Chem. Phys. 2005, 122, 234511)",
        "[ moleculetype ]",
        "SOL      2",
        "",
        "[ atoms ]",
        "     1  OW_ice      1  SOL    OW      1    0.000000    15.99940",
        "     2  HW_ice      1  SOL    HW1     1    0.589700     1.00800",
        "     3  HW_ice      1  SOL    HW2     1    0.589700     1.00800",
        "     4  MW_ice      1  SOL    MW      1   -1.179400     0.00000",
        "",
        "[ settles ]",
        "     1     1   0.09572   0.15139",
        "",
        "[ virtual_sites3 ]",
        f"     4     1     2     3     1   {_TIP4P_ICE_VSITE_WEIGHT:.8f}   {_TIP4P_ICE_VSITE_WEIGHT:.8f}",
        "",
        "[ exclusions ]",
        "     1     2     3     4",
        "     2     1     3     4",
        "     3     1     2     4",
        "     4     1     2     3",
        "",
        "[ system ]",
        f"{chemical_name} in TIP4P/Ice sub-zero box",
        "",
        "[ molecules ]",
        *mol_section,
        "",
    ]
    return itp_text, "\n".join(top_lines), charge_method


def _deterministic_hydration_shell(
    solute_coords_a: np.ndarray,
    solute_symbols: list[str],
    max_shell_a: float = 7.2,
    max_waters: int = 72,
) -> list[list[Any]]:
    """Place a fixed, non-overlapping set of display waters around the solute for pre-MD inspection.

    This is static geometry for checking steric clearance and polar contact sites before MD.
    It is not a trajectory output and carries the provenance label display_placement_not_md.
    """
    oh_len = 0.9572
    half_angle = math.radians(104.52 / 2.0)

    heavy_mask = np.array([s != "H" for s in solute_symbols], dtype=bool)
    heavy_coords = solute_coords_a[heavy_mask] if np.any(heavy_mask) else solute_coords_a

    radii_shells = (2.78, 3.65, 4.75, 5.95, 7.05)
    placed_oxygens: list[np.ndarray] = []
    shell_waters: list[list[Any]] = []

    for shell_idx, shell_r in enumerate(radii_shells):
        n_pts = 26 + shell_idx * 14
        idx_arr = np.arange(n_pts, dtype=float) + 0.5
        phi = np.arccos(1.0 - 2.0 * idx_arr / n_pts)
        theta = math.pi * (1.0 + 5.0**0.5) * idx_arr + 0.37 * shell_idx
        dirs = np.column_stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)])

        for anchor_idx, anchor in enumerate(heavy_coords):
            if shell_idx >= 2 and (anchor_idx % 2 == 1):
                continue
            for uvec in dirs[:: max(1, len(heavy_coords) // 2)]:
                cand_o = anchor + shell_r * uvec
                dists_all = np.linalg.norm(solute_coords_a - cand_o, axis=1)
                dists_heavy = np.linalg.norm(heavy_coords - cand_o, axis=1)
                min_heavy_dist = float(np.min(dists_heavy))
                min_atom_dist = float(np.min(dists_all))

                if min_heavy_dist < 2.68 or min_atom_dist < 1.85 or min_heavy_dist > max_shell_a:
                    continue

                if placed_oxygens:
                    o_dists = np.linalg.norm(np.array(placed_oxygens) - cand_o, axis=1)
                    if float(np.min(o_dists)) < 2.76:
                        continue

                nearest_idx = int(np.argmin(dists_all))
                nearest_sym = solute_symbols[nearest_idx]
                to_solute = solute_coords_a[nearest_idx] - cand_o
                norm_ts = float(np.linalg.norm(to_solute))
                axis = to_solute / norm_ts if norm_ts > 1e-8 else np.array([1.0, 0.0, 0.0])

                ref = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.85 else np.array([0.0, 1.0, 0.0])
                perp = np.cross(axis, ref)
                perp /= max(float(np.linalg.norm(perp)), 1e-8)

                bisector = axis if nearest_sym in ("O", "N") else -axis
                h1 = cand_o + oh_len * (math.cos(half_angle) * bisector + math.sin(half_angle) * perp)
                h2 = cand_o + oh_len * (math.cos(half_angle) * bisector - math.sin(half_angle) * perp)

                placed_oxygens.append(cand_o)
                shell_waters.append(
                    [
                        round(min_atom_dist, 3),
                        [round(float(cand_o[0]), 4), round(float(cand_o[1]), 4), round(float(cand_o[2]), 4)],
                        [round(float(h1[0]), 4), round(float(h1[1]), 4), round(float(h1[2]), 4)],
                        [round(float(h2[0]), 4), round(float(h2[1]), 4), round(float(h2[2]), 4)],
                    ]
                )
                if len(shell_waters) >= max_waters:
                    break
            if len(shell_waters) >= max_waters:
                break
        if len(shell_waters) >= max_waters:
            break

    shell_waters.sort(key=lambda item: item[0])
    return shell_waters


def _count_hydration_contacts(
    solute_coords_a: np.ndarray,
    solute_symbols: Sequence[str],
    solute_bonds: Sequence[Sequence[int]],
    shell_waters: Sequence[Sequence[Any]],
) -> tuple[int, int]:
    """Count polar hydrogen-bond contacts (< 2.9 A) and first-shell water oxygens (< 3.6 A to heavy atoms)."""
    n_atoms = len(solute_symbols)
    polar_mask = [sym in {"O", "N", "F", "S"} for sym in solute_symbols]
    for b in solute_bonds:
        i, j = int(b[0]), int(b[1])
        if 0 <= i < n_atoms and 0 <= j < n_atoms:
            si, sj = solute_symbols[i], solute_symbols[j]
            if si == "H" and sj in {"O", "N", "S"}:
                polar_mask[i] = True
            if sj == "H" and si in {"O", "N", "S"}:
                polar_mask[j] = True

    heavy_idx = [i for i, sym in enumerate(solute_symbols) if sym != "H"]
    heavy_coords = solute_coords_a[heavy_idx] if heavy_idx else solute_coords_a

    hbonds = 0
    first_shell = 0
    for w_entry in shell_waters:
        if len(w_entry) < 4:
            continue
        ow = np.asarray(w_entry[1], dtype=float)
        hw1 = np.asarray(w_entry[2], dtype=float)
        hw2 = np.asarray(w_entry[3], dtype=float)
        if float(np.min(np.linalg.norm(heavy_coords - ow, axis=1))) <= 3.60:
            first_shell += 1
        for idx_s in range(n_atoms):
            if not polar_mask[idx_s]:
                continue
            sa = solute_coords_a[idx_s]
            targets = (ow,) if solute_symbols[idx_s] == "H" else (ow, hw1, hw2)
            if any(1.35 <= float(np.linalg.norm(sa - t)) < 2.90 for t in targets):
                hbonds += 1
    return hbonds, first_shell


def _solvate_with_gromacs_detailed(
    gmx_bin: str,
    solute_gro_text: str,
    n_solute_atoms: int,
    solute_coords_a: np.ndarray,
    box_nm: float,
    max_shell_a: float = 7.5,
    max_viewer_waters: int = 84,
) -> tuple[str, int, list[list[Any]], str, float | None]:
    """Run gmx solvate in an isolated sandbox and return 4-site TIP4P/Ice .gro, water count, viewer waters, log, and density."""
    half_box_nm = box_nm / 2.0
    sites_per_water = 4
    with tempfile.TemporaryDirectory(prefix="vcw_gmx_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        in_gro = tmp_path / "solute.gro"
        out_gro = tmp_path / "solvated.gro"
        in_gro.write_text(solute_gro_text, encoding="utf-8")

        try:
            active_run = subprocess.run(
                [gmx_bin, "solvate", "-cp", str(in_gro), "-cs", "tip4p.gro", "-o", str(out_gro)],
                check=False,
                capture_output=True,
                text=True,
                timeout=25,
            )
            if active_run.returncode != 0 or not out_gro.is_file():
                sites_per_water = 3
                active_run = subprocess.run(
                    [gmx_bin, "solvate", "-cp", str(in_gro), "-cs", "spc216.gro", "-o", str(out_gro)],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=25,
                )
        except subprocess.SubprocessError as exc:
            raise RuntimeError(_sanitize_gmx_log(f"GROMACS solvate failed: {exc}", (tmp_path, gmx_bin))) from exc
        raw_lines = out_gro.read_text(encoding="utf-8").splitlines()
        raw_log = f"=== gmx solvate ===\n{(active_run.stdout or '')}\n{(active_run.stderr or '')}"
        clean_log = _sanitize_gmx_log(raw_log, (tmp_path, gmx_bin))

    dens_match = re.search(r"Density\s*:\s*([0-9.+-eE]+)\s*\(g/l\)", clean_log, flags=re.IGNORECASE)
    density_g_l = round(float(dens_match.group(1)), 2) if dens_match else None

    if len(raw_lines) < 3 + n_solute_atoms:
        raise RuntimeError("GROMACS solvate output file was truncated.")

    title_line = raw_lines[0]
    atom_lines = raw_lines[2:-1]
    box_line = raw_lines[-1]

    solute_lines = atom_lines[:n_solute_atoms]
    water_lines = atom_lines[n_solute_atoms:]

    kept_water_quads: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    idx = 0
    while idx + (sites_per_water - 1) < len(water_lines):
        block = water_lines[idx : idx + sites_per_water]
        idx += sites_per_water
        coords_nm = [
            [float(wline[20:28]), float(wline[28:36]), float(wline[36:44])]
            for wline in block[:3]
        ]
        ow_nm, hw1_nm, hw2_nm = (np.array(c, dtype=float) for c in coords_nm)
        mw_nm = ow_nm + _TIP4P_ICE_VSITE_WEIGHT * ((hw1_nm - ow_nm) + (hw2_nm - ow_nm))
        mol_coords_nm = np.vstack([ow_nm, hw1_nm, hw2_nm, mw_nm])

        shift_nm = np.floor(ow_nm / box_nm) * box_nm
        mol_coords_nm = mol_coords_nm - shift_nm
        kept_water_quads.append((mol_coords_nm[0], mol_coords_nm[1], mol_coords_nm[2], mol_coords_nm[3]))

    total_atoms = n_solute_atoms + 4 * len(kept_water_quads)
    rebuilt_lines = [title_line, f"{total_atoms:5d}", *solute_lines]
    atom_counter = n_solute_atoms
    res_counter = 2
    shell_candidates: list[list[Any]] = []

    for ow_nm, hw1_nm, hw2_nm, mw_nm in kept_water_quads:
        for atom_name, pos_nm in (("OW", ow_nm), ("HW1", hw1_nm), ("HW2", hw2_nm), ("MW", mw_nm)):
            atom_counter = (atom_counter % 99999) + 1
            rebuilt_lines.append(
                f"{res_counter % 100000:5d}{'SOL':<5s}{atom_name:>5s}{atom_counter:5d}"
                f"{pos_nm[0]:8.3f}{pos_nm[1]:8.3f}{pos_nm[2]:8.3f}"
            )
        res_counter += 1

        ow_a = (ow_nm - half_box_nm) * 10.0
        hw1_a = (hw1_nm - half_box_nm) * 10.0
        hw2_a = (hw2_nm - half_box_nm) * 10.0
        min_dist_a = float(np.min(np.linalg.norm(solute_coords_a - ow_a, axis=1)))
        if min_dist_a <= max_shell_a:
            shell_candidates.append(
                [
                    round(min_dist_a, 3),
                    [round(float(ow_a[0]), 4), round(float(ow_a[1]), 4), round(float(ow_a[2]), 4)],
                    [round(float(hw1_a[0]), 4), round(float(hw1_a[1]), 4), round(float(hw1_a[2]), 4)],
                    [round(float(hw2_a[0]), 4), round(float(hw2_a[1]), 4), round(float(hw2_a[2]), 4)],
                ]
            )

    rebuilt_lines.append(box_line)
    shell_candidates.sort(key=lambda item: item[0])
    return (
        "\n".join(rebuilt_lines) + "\n",
        len(kept_water_quads),
        shell_candidates[:max_viewer_waters],
        clean_log,
        density_g_l,
    )


def _solvate_with_gromacs(
    gmx_bin: str,
    solute_gro_text: str,
    n_solute_atoms: int,
    solute_coords_a: np.ndarray,
    box_nm: float,
    max_shell_a: float = 7.5,
    max_viewer_waters: int = 84,
) -> tuple[str, int, list[list[Any]]]:
    """Run gmx solvate in an isolated temporary directory and build 4-site TIP4P/Ice water coordinates."""
    gro_out, w_count, shell_w, _, _ = _solvate_with_gromacs_detailed(
        gmx_bin=gmx_bin,
        solute_gro_text=solute_gro_text,
        n_solute_atoms=n_solute_atoms,
        solute_coords_a=solute_coords_a,
        box_nm=box_nm,
        max_shell_a=max_shell_a,
        max_viewer_waters=max_viewer_waters,
    )
    return gro_out, w_count, shell_w


def _parse_last_xvg_row(xvg_text: str) -> list[float] | None:
    for line in reversed(xvg_text.splitlines()):
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("@"):
            continue
        parts = s.split()
        try:
            return [float(x) for x in parts]
        except ValueError:
            continue
    return None


def _parse_xvg_last_by_legend(xvg_text: str) -> dict[str, float]:
    """Map GROMACS .xvg @ sN legend names to their final-frame float values."""
    legends: dict[int, str] = {}
    for line in xvg_text.splitlines():
        m = re.match(r'@\s+s(\d+)\s+legend\s+"([^"]+)"', line.strip())
        if m:
            legends[int(m.group(1))] = m.group(2).strip()
    last_row = _parse_last_xvg_row(xvg_text)
    if not last_row:
        return {}
    out: dict[str, float] = {}
    for idx_s, name in legends.items():
        col = idx_s + 1
        if col < len(last_row) and math.isfinite(last_row[col]):
            out[name] = float(last_row[col])
    return out


def _extract_viewer_from_4site_gro(
    gro_text: str,
    n_solute_atoms: int,
    symbols: Sequence[str],
    box_nm: float,
    max_shell_a: float = 7.5,
    max_viewer_waters: int = 84,
    bonds: Sequence[Sequence[int]] = (),
) -> tuple[np.ndarray, list[list[Any]], list[list[Any]]]:
    """Parse minimized solute and 4-site TIP4P/Ice water coordinates from a GROMACS .gro string."""
    lines = gro_text.splitlines()
    atom_lines = lines[2:-1]
    sol_lines = atom_lines[:n_solute_atoms]
    wat_lines = atom_lines[n_solute_atoms:]

    sol_nm = np.array(
        [[float(l[20:28]), float(l[28:36]), float(l[36:44])] for l in sol_lines],
        dtype=float,
    )
    if len(sol_nm) > 1 and bonds:
        sol_nm = _unwrap_molecule_pbc_nm(sol_nm, bonds, box_nm)
    center_nm = sol_nm.mean(axis=0)
    sol_a = (sol_nm - center_nm) * 10.0

    solute_atoms = [
        [
            symbols[i],
            round(float(sol_a[i, 0]), 4),
            round(float(sol_a[i, 1]), 4),
            round(float(sol_a[i, 2]), 4),
            f"{symbols[i]}{i + 1}",
        ]
        for i in range(n_solute_atoms)
    ]

    shell_candidates: list[list[Any]] = []
    idx = 0
    while idx + 3 < len(wat_lines):
        blk = wat_lines[idx : idx + 4]
        idx += 4
        ow_nm, hw1_nm, hw2_nm = (
            np.array([float(l[20:28]), float(l[28:36]), float(l[36:44])], dtype=float)
            for l in blk[:3]
        )
        # Minimum-image wrap relative to solute center so boundary-crossing H-bonds stay intact
        delta_nm = ow_nm - center_nm
        shift_nm = np.round(delta_nm / box_nm) * box_nm
        ow_a = (ow_nm - shift_nm - center_nm) * 10.0
        hw1_a = (hw1_nm - shift_nm - center_nm) * 10.0
        hw2_a = (hw2_nm - shift_nm - center_nm) * 10.0
        min_dist_a = float(np.min(np.linalg.norm(sol_a - ow_a, axis=1)))
        if min_dist_a <= max_shell_a:
            shell_candidates.append(
                [
                    round(min_dist_a, 3),
                    [round(float(ow_a[0]), 4), round(float(ow_a[1]), 4), round(float(ow_a[2]), 4)],
                    [round(float(hw1_a[0]), 4), round(float(hw1_a[1]), 4), round(float(hw1_a[2]), 4)],
                    [round(float(hw2_a[0]), 4), round(float(hw2_a[1]), 4), round(float(hw2_a[2]), 4)],
                ]
            )
    shell_candidates.sort(key=lambda item: item[0])
    return sol_a, solute_atoms, shell_candidates[:max_viewer_waters]


def _run_gmx_em_and_interaction(
    gmx_bin: str,
    gro_filename: str,
    gro_content: str,
    itp_filename: str,
    itp_content: str,
    top_filename: str,
    top_content: str,
    res_name: str,
    n_solute_atoms: int,
    symbols: Sequence[str],
    solute_bonds: Sequence[Sequence[int]],
    box_nm: float,
    solvate_log: str,
) -> dict[str, Any]:
    """Run GROMACS steepest-descent energy minimization and extract PME solute-water Coulomb + LJ interaction energies."""
    with tempfile.TemporaryDirectory(prefix="vcw_em_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        (tmp_path / gro_filename).write_text(gro_content, encoding="utf-8")
        (tmp_path / itp_filename).write_text(itp_content, encoding="utf-8")
        (tmp_path / top_filename).write_text(top_content, encoding="utf-8")
        rcut_em = min(1.0, round(0.45 * float(box_nm), 2))
        em_mdp = "\n".join(
            [
                "integrator      = steep",
                "emtol           = 1000.0",
                "emstep          = 0.01",
                "nsteps          = 350",
                "cutoff-scheme   = Verlet",
                "coulombtype     = PME",
                f"rcoulomb        = {rcut_em:.2f}",
                f"rvdw            = {rcut_em:.2f}",
                "pbc             = xyz",
                f"energygrps      = {res_name} SOL",
                "",
            ]
        )
        (tmp_path / "em.mdp").write_text(em_mdp, encoding="utf-8")

        grompp = subprocess.run(
            [gmx_bin, "grompp", "-f", "em.mdp", "-c", gro_filename, "-p", top_filename, "-o", "em.tpr"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if grompp.returncode != 0 or not (tmp_path / "em.tpr").is_file():
            err_log = _sanitize_gmx_log(
                f"{solvate_log}\n\n=== gmx grompp (EM) ===\n{grompp.stdout}\n{grompp.stderr}",
                (tmp_path, gmx_bin),
            )
            return {"gmx_em_executed": False, "gmx_terminal_log": err_log}

        mdrun = subprocess.run(
            [gmx_bin, "mdrun", "-deffnm", "em", *_gmx_mdrun_thread_flags(gmx_bin, 2)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=40,
            check=False,
        )
        if mdrun.returncode != 0 or not (tmp_path / "em.gro").is_file():
            err_log = _sanitize_gmx_log(
                f"{solvate_log}\n\n=== gmx mdrun (EM) ===\n{mdrun.stdout}\n{mdrun.stderr}",
                (tmp_path, gmx_bin),
            )
            return {"gmx_em_executed": False, "gmx_terminal_log": err_log}

        em_gro_text = (tmp_path / "em.gro").read_text(encoding="utf-8")
        em_log_text = (tmp_path / "em.log").read_text(encoding="utf-8", errors="replace") if (tmp_path / "em.log").is_file() else ""

        pot_kj: float | None = None
        fmax_val: float | None = None
        em_steps: int | None = None
        converged = "Steepest Descents converged" in (mdrun.stderr + "\n" + em_log_text)
        m_pot = re.search(r"Potential Energy\s*=\s*([0-9.+-eE]+)", mdrun.stderr + "\n" + em_log_text)
        if m_pot:
            pot_kj = round(float(m_pot.group(1)), 2)
        m_fmax = re.search(r"Maximum force\s*=\s*([0-9.+-eE]+)", mdrun.stderr + "\n" + em_log_text)
        if m_fmax:
            fmax_val = round(float(m_fmax.group(1)), 2)
        m_step = re.search(r"in\s+(\d+)\s+steps", mdrun.stderr + "\n" + em_log_text)
        if m_step:
            em_steps = int(m_step.group(1))

        coul_kj: float | None = None
        lj_kj: float | None = None
        en_out_summary = ""
        if (tmp_path / "em.edr").is_file():
            en_proc = subprocess.run(
                [gmx_bin, "energy", "-f", "em.edr", "-o", "em_terms.xvg"],
                input=f"Potential\nCoul-SR:{res_name}-SOL\nLJ-SR:{res_name}-SOL\n\n",
                cwd=tmp_path,
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            en_out_summary = en_proc.stdout or ""
            if (tmp_path / "em_terms.xvg").is_file():
                xvg_map = _parse_xvg_last_by_legend(
                    (tmp_path / "em_terms.xvg").read_text(encoding="utf-8", errors="replace")
                )
                coul_key = f"Coul-SR:{res_name}-SOL"
                coul_alt = f"Coul-SR:SOL-{res_name}"
                lj_key = f"LJ-SR:{res_name}-SOL"
                lj_alt = f"LJ-SR:SOL-{res_name}"
                res_low = res_name.lower()
                if "Potential" in xvg_map:
                    pot_kj = round(float(xvg_map["Potential"]), 2)
                if coul_key in xvg_map:
                    coul_kj = round(float(xvg_map[coul_key]), 2)
                elif coul_alt in xvg_map:
                    coul_kj = round(float(xvg_map[coul_alt]), 2)
                else:
                    for lg_k, lg_v in xvg_map.items():
                        lg_low = lg_k.lower()
                        if lg_low.startswith("coul-sr:") and res_low in lg_low and "sol" in lg_low:
                            coul_kj = round(float(lg_v), 2)
                            break
                if lj_key in xvg_map:
                    lj_kj = round(float(xvg_map[lj_key]), 2)
                elif lj_alt in xvg_map:
                    lj_kj = round(float(xvg_map[lj_alt]), 2)
                else:
                    for lg_k, lg_v in xvg_map.items():
                        lg_low = lg_k.lower()
                        if lg_low.startswith("lj-sr:") and res_low in lg_low and "sol" in lg_low:
                            lj_kj = round(float(lg_v), 2)
                            break

        em_tail = "\n".join(em_log_text.splitlines()[-28:])
        combined_log = _sanitize_gmx_log(
            "\n\n".join(
                [
                    solvate_log,
                    f"=== gmx grompp (Steepest-Descent PME Energy Minimization, {res_name} + TIP4P/Ice) ===\n"
                    + "\n".join((grompp.stderr or "").splitlines()[-14:]),
                    "=== gmx mdrun -deffnm em (PME force relaxation) ===\n" + em_tail,
                    "=== gmx energy (EM-snapshot solute-water real-space terms; single minimized frame; PME reciprocal part excluded; not a hydration energy) ===\n"
                    + (
                        f"Final frame Potential      = {pot_kj} kJ/mol\n"
                        f"Final frame Coul-SR({res_name}-SOL) = {coul_kj} kJ/mol\n"
                        f"Final frame LJ-SR({res_name}-SOL)   = {lj_kj} kJ/mol"
                    ),
                ]
            ),
            (tmp_path, gmx_bin),
        )

    sol_a, sol_atoms_em, shell_em = _extract_viewer_from_4site_gro(
        em_gro_text, n_solute_atoms, symbols, box_nm=box_nm, bonds=solute_bonds
    )
    hb_cnt, fs_cnt = _count_hydration_contacts(sol_a, symbols, solute_bonds, shell_em)
    tot_int = round((coul_kj or 0.0) + (lj_kj or 0.0), 2) if (coul_kj is not None and lj_kj is not None) else None
    return {
        "gmx_em_executed": True,
        "gmx_em_steps": em_steps,
        "gmx_em_converged": converged,
        "gmx_em_potential_kj_mol": pot_kj,
        "gmx_em_fmax_kj_mol_nm": fmax_val,
        "gmx_solute_water_coul_kj_mol": coul_kj,
        "gmx_solute_water_lj_kj_mol": lj_kj,
        "gmx_solute_water_interaction_kj_mol": tot_int,
        "gmx_em_snapshot_solute_water_sr_kj_mol": tot_int,
        "gmx_terminal_log": combined_log,
        "gro_content_relaxed": em_gro_text,
        "solute_atoms": sol_atoms_em,
        "shell_waters": shell_em,
        "hbond_contacts_2p9a": hb_cnt,
        "first_shell_waters_3p6a": fs_cnt,
    }


def prepare_3d_solvation_stage(
    candidates: list[dict[str, Any]],
    run_gmx_solvate: bool = False,
    box_nm: float = 3.0,
    run_gmx_em: bool = True,
) -> dict[str, Any]:
    """Embed 2D SMILES to 3D conformers, compute rheology/Tg, pack TIP4P/Ice boxes, and run live GROMACS EM."""
    box_nm = float(box_nm)
    if not math.isfinite(box_nm) or not (2.0 <= box_nm <= 8.0):
        raise ValueError(f"Box size {box_nm} nm must lie between 2.0 and 8.0 nm.")
    gmx_bin = _find_gmx_binary()
    gmx_available = gmx_bin is not None
    gmx_executed_any = False

    pending_em_jobs: list[tuple[int, str]] = []
    draft_records: list[dict[str, Any]] = []
    used_slugs: set[str] = set()

    from vcw.stage1_curation import _ALLOWED_ATOMIC_NUMS, validate_neutral_organic_mol

    # Permit neutral covalent boron (Z=5, e.g. boric acid) in single-solute 3D prep so the UFF/Gasteiger
    # fallback path remains reachable while still rejecting all metals, salts, ions, and radicals.
    stage3_allowed_z = _ALLOWED_ATOMIC_NUMS | frozenset({5})

    for idx, cand in enumerate(candidates):
        cat_id = str(cand.get("catalog_id") or f"CAND_{idx + 1:03d}")
        chem_name = re.sub(r"[\r\n]+", " ", str(cand.get("chemical_name") or cat_id)).strip()
        raw_smi = str(cand.get("canonical_smiles") or cand.get("smiles") or "").strip()
        if len(raw_smi) > 500:
            raise ValueError(f"SMILES length exceeds 500 characters for {cat_id}.")
        if any(ch.isspace() for ch in raw_smi):
            raise ValueError(f"SMILES for {cat_id} contains internal whitespace or multiple tokens.")

        mol_2d = Chem.MolFromSmiles(raw_smi)
        if mol_2d is None or mol_2d.GetNumAtoms() == 0:
            raise ValueError(f"Cannot build 3D conformer for invalid SMILES '{raw_smi}' ({cat_id}).")
        mol_2d = validate_neutral_organic_mol(mol_2d, cat_id, allowed_atomic_nums=stage3_allowed_z)

        canonical_smiles = Chem.MolToSmiles(mol_2d, canonical=True)
        mol_3d = Chem.AddHs(mol_2d)

        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        embed_status = AllChem.EmbedMolecule(mol_3d, params)
        if embed_status != 0:
            fallback_params = AllChem.ETKDGv3()
            fallback_params.randomSeed = 42
            fallback_params.useRandomCoords = True
            if AllChem.EmbedMolecule(mol_3d, fallback_params) != 0:
                raise RuntimeError(f"RDKit 3D embedding failed for {chem_name} ({canonical_smiles}).")

        mmff_props = AllChem.MMFFGetMoleculeProperties(mol_3d, mmffVariant="MMFF94")
        ff = AllChem.MMFFGetMoleculeForceField(mol_3d, mmff_props) if mmff_props is not None else None
        ff_name: str = "MMFF94"
        if ff is None:
            ff = AllChem.UFFGetMoleculeForceField(mol_3d)
            ff_name = "UFF"
        if ff is None:
            raise ValueError(f"MMFF94 and UFF force-field parameters unavailable for {chem_name} ({canonical_smiles}).")

        energy_initial = float(ff.CalcEnergy())
        ff.Minimize(maxIts=500)
        energy_minimized = float(ff.CalcEnergy())
        if energy_minimized > energy_initial:
            ff.Minimize(maxIts=1000)
            energy_minimized = min(energy_initial, float(ff.CalcEnergy()))

        conf = mol_3d.GetConformer()
        n_atoms = mol_3d.GetNumAtoms()
        coords_a = np.array([list(conf.GetAtomPosition(i)) for i in range(n_atoms)], dtype=float)
        coords_a -= coords_a.mean(axis=0)
        for i in range(n_atoms):
            conf.SetAtomPosition(i, coords_a[i].tolist())

        rg_a = float(Descriptors3D.RadiusOfGyration(mol_3d))
        symbols = [mol_3d.GetAtomWithIdx(i).GetSymbol() for i in range(n_atoms)]

        solute_atoms = [
            [
                symbols[i],
                round(float(coords_a[i, 0]), 4),
                round(float(coords_a[i, 1]), 4),
                round(float(coords_a[i, 2]), 4),
                f"{symbols[i]}{i + 1}",
            ]
            for i in range(n_atoms)
        ]

        kekule_mol = Chem.Mol(mol_3d)
        try:
            Chem.Kekulize(kekule_mol, clearAromaticFlags=True)
        except Exception:
            kekule_mol = mol_3d

        solute_bonds: list[list[int]] = []
        for bond in kekule_mol.GetBonds():
            b_order = int(round(bond.GetBondTypeAsDouble()))
            b_order = max(1, min(3, b_order))
            solute_bonds.append([int(bond.GetBeginAtomIdx()), int(bond.GetEndAtomIdx()), b_order])

        base_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", cat_id.strip()).strip("_").lower() or f"cand_{idx + 1}"
        safe_slug = base_slug
        if safe_slug in used_slugs:
            dup_suffix = 2
            while f"{base_slug}_{dup_suffix}" in used_slugs:
                dup_suffix += 1
            safe_slug = f"{base_slug}_{dup_suffix}"
        used_slugs.add(safe_slug)
        res_name = _clean_residue_tag(cat_id)
        solute_gro = _format_solute_gro(mol_3d, cat_id, box_nm=box_nm)
        mdp_text = _build_equilibration_mdp(chem_name, rcut_nm=min(1.0, round(0.45 * box_nm, 2)))
        rheo = compute_solute_rheology_and_tg(canonical_smiles)

        gmx_solvated = False
        water_count = 0
        gro_output = solute_gro
        solvate_log = ""
        density_g_l: float | None = None

        box_tag = f"{int(box_nm)}nm" if float(box_nm).is_integer() else f"{box_nm:g}nm".replace(".", "p")
        if run_gmx_solvate and gmx_bin is not None:
            gro_output, water_count, shell_waters, solvate_log, density_g_l = _solvate_with_gromacs_detailed(
                gmx_bin=gmx_bin,
                solute_gro_text=solute_gro,
                n_solute_atoms=n_atoms,
                solute_coords_a=coords_a,
                box_nm=box_nm,
            )
            gmx_solvated = True
            gmx_executed_any = True
            gro_filename = f"{safe_slug}_tip4p_ice_{box_tag}.gro"
            shell_provenance = "gromacs_solvate"
        else:
            shell_waters = _deterministic_hydration_shell(coords_a, symbols)
            water_count = 0
            gro_filename = f"{safe_slug}_box_{box_tag}.gro"
            shell_provenance = "display_placement_not_md"
            solvate_log = (
                f"=== RDKit ETKDGv3 + {ff_name} pre-MD conformer ({chem_name}) ===\n"
                f"Atoms (with explicit H): {n_atoms} | Radius of gyration: {rg_a:.3f} A\n"
                f"Intramolecular strain relaxation: {energy_initial:.3f} -> {energy_minimized:.3f} kcal/mol\n"
                f"Periodic box: {box_nm:.2f} x {box_nm:.2f} x {box_nm:.2f} nm ({box_nm**3:.2f} nm^3)\n"
                "Explicit GROMACS solvation was not requested or gmx is not installed; exported .itp/.top/.gro/.mdp are ready for gmx solvate and gmx mdrun."
            )

        hb_cnt, fs_cnt = _count_hydration_contacts(coords_a, symbols, solute_bonds, shell_waters)
        itp_filename = f"{safe_slug}.itp"
        top_filename = f"{safe_slug}_topol.top"
        itp_text, top_text, charge_method = _build_ligand_gromacs_topology(
            mol_3d=mol_3d,
            coords_a=coords_a,
            mmff_props=mmff_props if ff_name == "MMFF94" else None,
            residue_tag=cat_id,
            chemical_name=chem_name,
            itp_filename=itp_filename,
            water_count=water_count,
        )

        draft = {
            "catalog_id": cat_id,
            "chemical_name": chem_name,
            "canonical_smiles": canonical_smiles,
            "atom_count_with_h": n_atoms,
            "force_field": ff_name,
            "energy_initial": round(energy_initial, 4),
            "energy_minimized": round(energy_minimized, 4),
            "energy_initial_kcal_mol": round(energy_initial, 4),
            "energy_minimized_kcal_mol": round(energy_minimized, 4),
            "energy_delta_kcal_mol": round(energy_minimized - energy_initial, 4),
            "radius_of_gyration_a": round(rg_a, 4),
            "box_nm": box_nm,
            "gmx_solvated": gmx_solvated,
            "water_molecules_in_box": water_count,
            "shell_provenance": shell_provenance,
            "shell_waters_provenance": shell_provenance,
            "gmx_em_executed": False,
            "gmx_em_steps": None,
            "gmx_em_converged": None,
            "gmx_em_potential_kj_mol": None,
            "gmx_em_fmax_kj_mol_nm": None,
            "gmx_solute_water_coul_kj_mol": None,
            "gmx_solute_water_lj_kj_mol": None,
            "gmx_solute_water_interaction_kj_mol": None,
            "gmx_em_snapshot_solute_water_sr_kj_mol": None,
            "gmx_box_density_g_l": density_g_l,
            "gmx_terminal_log": solvate_log,
            "hbond_contacts_2p9a": hb_cnt,
            "first_shell_waters_3p6a": fs_cnt,
            "pure_state_298k": rheo["pure_state_298k"],
            "pure_viscosity_298k_mpas": rheo["pure_viscosity_298k_mpas"],
            "aq_viscosity_40wt_298k_mpas": rheo["aq_viscosity_40wt_298k_mpas"],
            "aq_viscosity_40wt_253k_mpas": rheo["aq_viscosity_40wt_253k_mpas"],
            "viscosity_tier": rheo["viscosity_tier"],
            "tg_pure_c": rheo["tg_pure_c"],
            "tg_40wt_c": rheo["tg_40wt_c"],
            "rheology_source": rheo["rheology_source"],
            "gro_filename": gro_filename,
            "gro_content": gro_output,
            "mdp_filename": f"{safe_slug}_npt_253k.mdp",
            "mdp_content": mdp_text,
            "itp_filename": itp_filename,
            "itp_content": itp_text,
            "top_filename": top_filename,
            "top_content": top_text,
            "water_model": "TIP4P/Ice (Abascal 2005)",
            "ligand_charge_method": charge_method,
            "force_field_note": (
                "MMFF94-derived 12-6 approximation (LB mixing, AMBER 1-4 scaling; stretch-bend and out-of-plane terms omitted)"
                if ff_name == "MMFF94"
                else "UFF-derived 12-6 approximation (LB mixing, AMBER 1-4 scaling; Gasteiger charges)"
            ),
            "viewer_3d": {
                "solute_atoms": solute_atoms,
                "solute_bonds": solute_bonds,
                "shell_waters": shell_waters,
                "shell_provenance": shell_provenance,
                "shell_waters_provenance": shell_provenance,
            },
            "data_origin": DataOrigin.computed_rdkit,
            "_symbols": symbols,
            "_res_name": res_name,
        }
        draft_records.append(draft)
        if gmx_solvated and run_gmx_em and gmx_bin is not None:
            pending_em_jobs.append((idx, gmx_bin))

    if pending_em_jobs:
        def _exec_em_job(job: tuple[int, str]) -> tuple[int, dict[str, Any]]:
            r_idx, g_bin = job
            d = draft_records[r_idx]
            em_res = _run_gmx_em_and_interaction(
                gmx_bin=g_bin,
                gro_filename=d["gro_filename"],
                gro_content=d["gro_content"],
                itp_filename=d["itp_filename"],
                itp_content=d["itp_content"],
                top_filename=d["top_filename"],
                top_content=d["top_content"],
                res_name=d["_res_name"],
                n_solute_atoms=d["atom_count_with_h"],
                symbols=d["_symbols"],
                solute_bonds=d["viewer_3d"]["solute_bonds"],
                box_nm=box_nm,
                solvate_log=d["gmx_terminal_log"],
            )
            return r_idx, em_res

        max_w = min(4, len(pending_em_jobs))
        with ThreadPoolExecutor(max_workers=max_w) as pool:
            for r_idx, em_res in pool.map(_exec_em_job, pending_em_jobs):
                d = draft_records[r_idx]
                d["gmx_terminal_log"] = em_res.get("gmx_terminal_log", d["gmx_terminal_log"])
                if em_res.get("gmx_em_executed"):
                    d["gmx_em_executed"] = True
                    d["gmx_em_steps"] = em_res.get("gmx_em_steps")
                    d["gmx_em_converged"] = em_res.get("gmx_em_converged")
                    d["gmx_em_potential_kj_mol"] = em_res.get("gmx_em_potential_kj_mol")
                    d["gmx_em_fmax_kj_mol_nm"] = em_res.get("gmx_em_fmax_kj_mol_nm")
                    d["gmx_solute_water_coul_kj_mol"] = em_res.get("gmx_solute_water_coul_kj_mol")
                    d["gmx_solute_water_lj_kj_mol"] = em_res.get("gmx_solute_water_lj_kj_mol")
                    d["gmx_solute_water_interaction_kj_mol"] = em_res.get("gmx_solute_water_interaction_kj_mol")
                    d["gmx_em_snapshot_solute_water_sr_kj_mol"] = em_res.get("gmx_em_snapshot_solute_water_sr_kj_mol")
                    d["gro_content"] = em_res["gro_content_relaxed"]
                    d["hbond_contacts_2p9a"] = em_res["hbond_contacts_2p9a"]
                    d["first_shell_waters_3p6a"] = em_res["first_shell_waters_3p6a"]
                    d["viewer_3d"]["solute_atoms"] = em_res["solute_atoms"]
                    d["viewer_3d"]["shell_waters"] = em_res["shell_waters"]

    records: list[dict[str, Any]] = []
    for d in draft_records:
        d.pop("_symbols", None)
        d.pop("_res_name", None)
        rec = Stage3ConformerRecord(**d)
        records.append(rec.model_dump(mode="json"))

    return {
        "gmx_available": gmx_available,
        "gmx_executed": gmx_executed_any,
        "box_nm": box_nm,
        "records": records,
        "candidates": records,
        "summary": {
            "total_prepared": len(records),
            "gmx_available": gmx_available,
            "gmx_solvated_count": sum(1 for r in records if r["gmx_solvated"]),
            "gmx_em_count": sum(1 for r in records if r["gmx_em_executed"]),
        },
    }


def _embed_and_relax_ligand(smiles: str, name: str) -> tuple[Chem.Mol, np.ndarray, Any | None, str, list[str], list[list[int]]]:
    mol_2d = Chem.MolFromSmiles(smiles)
    if mol_2d is None or mol_2d.GetNumAtoms() == 0:
        raise ValueError(f"Invalid SMILES {smiles!r} for cocktail component {name!r}.")
    mol_3d = Chem.AddHs(mol_2d)
    p = AllChem.ETKDGv3()
    p.randomSeed = 42
    if AllChem.EmbedMolecule(mol_3d, p) != 0:
        p.useRandomCoords = True
        if AllChem.EmbedMolecule(mol_3d, p) != 0:
            raise RuntimeError(f"RDKit 3D embedding failed for {name} ({smiles}).")
    mmff_props = AllChem.MMFFGetMoleculeProperties(mol_3d, mmffVariant="MMFF94")
    ff = AllChem.MMFFGetMoleculeForceField(mol_3d, mmff_props) if mmff_props is not None else None
    ff_name = "MMFF94"
    if ff is None:
        ff = AllChem.UFFGetMoleculeForceField(mol_3d)
        ff_name = "UFF"
    if ff is not None:
        ff.Minimize(maxIts=400)
    conf = mol_3d.GetConformer()
    n_atoms = mol_3d.GetNumAtoms()
    coords_a = np.array([list(conf.GetAtomPosition(i)) for i in range(n_atoms)], dtype=float)
    coords_a -= coords_a.mean(axis=0)
    for i in range(n_atoms):
        conf.SetAtomPosition(i, coords_a[i].tolist())
    symbols = [mol_3d.GetAtomWithIdx(i).GetSymbol() for i in range(n_atoms)]
    kek = Chem.Mol(mol_3d)
    try:
        Chem.Kekulize(kek, clearAromaticFlags=True)
    except Exception:
        kek = mol_3d
    bonds = [
        [int(b.GetBeginAtomIdx()), int(b.GetEndAtomIdx()), max(1, min(3, int(round(b.GetBondTypeAsDouble()))))]
        for b in kek.GetBonds()
    ]
    return mol_3d, coords_a, (mmff_props if ff_name == "MMFF94" else None), ff_name, symbols, bonds


def simulate_cocktail_md_box(
    penetrating_cpa_name: str = "Dimethyl sulfoxide",
    penetrating_cpa_smiles: str = "",
    penetrating_cpa_pct: float = 24.0,
    amide_modulator_name: str = "Formamide",
    amide_modulator_smiles: str = "",
    amide_modulator_pct: float = 14.0,
    extracellular_sugar_name: str = "None",
    extracellular_sugar_smiles: str = "",
    extracellular_sugar_pct: float = 0.0,
    water_pct: float | None = None,
    extra_solutes: Sequence[Mapping[str, Any]] | None = None,
    box_nm: float = 2.4,
    temp_k: float = 253.15,
    npt_steps: int = 100,
    run_gmx_md: bool = True,
    candidates: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Pack a stoichiometric 100.0 wt% multi-solute periodic box and run live GROMACS EM + 253.15 K NPT MD."""
    known_name_to_smiles: dict[str, str] = {
        "dmso": "CS(C)=O",
        "dimethyl sulfoxide": "CS(C)=O",
        "ethylene glycol": "OCCO",
        "1,2-ethanediol": "OCCO",
        "1-2-ethanediol": "OCCO",
        "propylene glycol": "CC(O)CO",
        "glycerol": "OCC(O)CO",
        "3-methoxy-1,2-propanediol": "COCC(O)CO",
        "3-methoxy-1-2-propanediol": "COCC(O)CO",
        "1,3-propanediol": "OCCCO",
        "1-3-propanediol": "OCCCO",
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
    }
    if candidates:
        for cand in candidates:
            cnm = str(cand.get("chemical_name") or cand.get("catalog_id") or "").strip().lower()
            csmi = str(cand.get("canonical_smiles") or cand.get("smiles") or "").strip()
            if cnm and csmi:
                known_name_to_smiles.setdefault(cnm, csmi)
    box_nm = float(box_nm)
    if not math.isfinite(box_nm) or not (2.0 <= box_nm <= 4.5):
        raise ValueError(f"Cocktail box_nm ({box_nm}) must lie between 2.0 and 4.5 nm.")
    temp_k = float(temp_k)
    if not math.isfinite(temp_k) or not (180.0 <= temp_k <= 340.0):
        raise ValueError(f"Cocktail temperature ({temp_k} K) must lie between 180 and 340 K.")
    npt_steps = int(npt_steps)
    if not (0 <= npt_steps <= 2500):
        raise ValueError("npt_steps must lie between 0 and 2500.")

    pen_pct = round(max(0.0, float(penetrating_cpa_pct or 0.0)), 2)
    am_pct = round(max(0.0, float(amide_modulator_pct or 0.0)), 2)
    sug_pct = round(max(0.0, float(extracellular_sugar_pct or 0.0)), 2)

    role_map_extra = {
        "penetrating": "penetrating_cpa",
        "penetrating_cpa": "penetrating_cpa",
        "amide": "amide_modulator",
        "amide_modulator": "amide_modulator",
        "sugar": "extracellular_sugar",
        "extracellular_sugar": "extracellular_sugar",
    }
    parsed_extras: list[tuple[str, str, str, str, float]] = []
    extra_pct_sum = 0.0
    if extra_solutes:
        if len(extra_solutes) > 12:
            raise ValueError("Cocktail simulation supports at most 12 extra_solutes.")
        for ex_i, item in enumerate(extra_solutes, start=1):
            if hasattr(item, "model_dump"):
                item_dict = item.model_dump()
            elif isinstance(item, Mapping):
                item_dict = dict(item)
            else:
                raise ValueError(f"Invalid extra_solutes entry at index {ex_i - 1}.")
            raw_ex_pct = item_dict.get("pct")
            ex_pct_f = float(0.0 if raw_ex_pct is None else raw_ex_pct)
            if not math.isfinite(ex_pct_f) or ex_pct_f < 0.0 or ex_pct_f > 100.0:
                raise ValueError(f"extra_solutes[{ex_i - 1}] pct ({raw_ex_pct!r}) must lie between 0.0 and 100.0.")
            ex_pct = round(ex_pct_f, 2)
            if ex_pct <= 1e-6:
                continue
            ex_name = str(item_dict.get("name") or "").strip()
            ex_smi = str(item_dict.get("smiles") or "").strip()
            ex_role_raw = str(item_dict.get("role") or "penetrating").strip().lower()
            if ex_role_raw not in role_map_extra:
                raise ValueError(
                    f"extra_solutes[{ex_i - 1}] role ({ex_role_raw!r}) must be one of penetrating, amide, or sugar."
                )
            ex_role = role_map_extra[ex_role_raw]
            parsed_extras.append((f"EX{ex_i + 3}", ex_role, ex_name, ex_smi, ex_pct))
            extra_pct_sum = round(extra_pct_sum + ex_pct, 4)

    solute_sum = round(pen_pct + am_pct + sug_pct + extra_pct_sum, 4)
    wat_pct = round(100.0 - solute_sum, 2) if water_pct is None else round(float(water_pct), 2)
    mb_components: dict[str, float] = {
        "penetrating_cpa_pct": pen_pct,
        "amide_modulator_pct": am_pct,
        "extracellular_sugar_pct": sug_pct,
        "water_pct": wat_pct,
    }
    for idx_mb, (_, _, _, _, ex_p) in enumerate(parsed_extras, start=1):
        mb_components[f"extra_solute_{idx_mb}_pct"] = ex_p
    validate_mass_balance_wt_pct(mb_components)

    raw_slots = [
        ("CPA1", "penetrating_cpa", penetrating_cpa_name, penetrating_cpa_smiles, pen_pct),
        ("AMD2", "amide_modulator", amide_modulator_name, amide_modulator_smiles, am_pct),
        ("SUG3", "extracellular_sugar", extracellular_sugar_name, extracellular_sugar_smiles, sug_pct),
        *parsed_extras,
    ]
    active_specs: list[dict[str, Any]] = []
    seen_smiles: set[str] = set()
    used_display_names: set[str] = {"TIP4P/Ice H2O"}
    for res_tag, slot_role, raw_nm, raw_smi, pct_val in raw_slots:
        if pct_val <= 1e-6:
            continue
        smi_clean = str(raw_smi or "").strip()
        if not smi_clean and str(raw_nm or "").strip():
            smi_clean = known_name_to_smiles.get(str(raw_nm).strip().lower(), "")
        if not smi_clean:
            raise ValueError(f"Supply a valid SMILES for active cocktail component {raw_nm!r} ({slot_role}).")
        if len(smi_clean) > 500:
            raise ValueError(f"SMILES length exceeds 500 characters for {slot_role}.")
        if any(ch.isspace() for ch in smi_clean):
            raise ValueError(f"SMILES for {slot_role} contains internal whitespace or multiple tokens.")
        from vcw.stage1_curation import validate_neutral_organic_mol

        mol_chk = Chem.MolFromSmiles(smi_clean)
        if mol_chk is None or mol_chk.GetNumAtoms() == 0:
            raise ValueError(f"Invalid SMILES {smi_clean!r} for {slot_role}.")
        mol_chk = validate_neutral_organic_mol(mol_chk, str(raw_nm or slot_role))
        can_smi = Chem.MolToSmiles(mol_chk, canonical=True)
        if can_smi in seen_smiles:
            raise ValueError(f"Duplicate active solute {raw_nm!r} ({can_smi}); combine duplicate wt% into one slot.")
        seen_smiles.add(can_smi)
        clean_disp_name = re.sub(r"[\r\n]+", " ", str(raw_nm or can_smi)).strip() or can_smi
        if clean_disp_name in used_display_names:
            clean_disp_name = f"{clean_disp_name} ({res_tag})"
        used_display_names.add(clean_disp_name)
        mol_3d, coords_a, mmff_p, ff_nm, syms, bnds = _embed_and_relax_ligand(can_smi, clean_disp_name)
        mw = float(Descriptors.MolWt(mol_chk))
        active_specs.append(
            {
                "res_tag": res_tag,
                "role": slot_role,
                "name": clean_disp_name,
                "smiles": can_smi,
                "wt_pct": pct_val,
                "mw": mw,
                "mol_3d": mol_3d,
                "coords_a": coords_a,
                "mmff_props": mmff_p,
                "ff_name": ff_nm,
                "symbols": syms,
                "bonds": bnds,
            }
        )

    if not active_specs:
        raise ValueError("At least one non-water cryoprotectant solute (> 0 wt%) is required for cocktail simulation.")
    if wat_pct < 2.0:
        raise ValueError("Cocktail simulation requires at least 2.0 wt% aqueous solvent.")

    rheo_mix = compute_mixture_rheology_and_tg(
        [(sp["smiles"], sp["wt_pct"]) for sp in active_specs],
        water_wt_pct=wat_pct,
    )

    # Harmonic partial-specific-volume liquid density estimate (kg/m^3) for stoichiometric box sizing
    solute_rho_ref: dict[str, float] = {
        "CS(C)=O": 1100.0,
        "OCCO": 1113.0,
        "CC(O)CO": 1036.0,
        "OCCCO": 1053.0,
        "OCC(O)CO": 1261.0,
        "OCCOCCOCCOCCO": 1124.0,
        "NC=O": 1133.0,
        "CNC=O": 1000.0,
        "CN(C)C=O": 948.0,
        "CC(N)=O": 1159.0,
        "NC(N)=O": 1320.0,
    }

    def _est_solute_rho(sp_item: Mapping[str, Any]) -> float:
        smi_k = str(sp_item["smiles"])
        if smi_k in solute_rho_ref:
            return solute_rho_ref[smi_k]
        mw_v = float(sp_item["mw"])
        n_oxy = sum(1 for sym_c in sp_item["symbols"] if sym_c == "O")
        if mw_v >= 175.0 and n_oxy >= 5:
            return 1480.0
        return min(max(980.0 + 20.0 * n_oxy + 0.30 * mw_v, 960.0), 1400.0)

    inv_mix_rho = (wat_pct / 100.0) / 998.0 + sum(
        (sp["wt_pct"] / 100.0) / _est_solute_rho(sp) for sp in active_specs
    )
    rho_est_kg_m3 = min(max(1.0 / max(inv_mix_rho, 1e-9), 995.0), 1190.0)
    da_per_nm3 = rho_est_kg_m3 / 1.66053906660
    target_box_mass_da = da_per_nm3 * (box_nm**3)
    raw_counts = [(sp["wt_pct"] / 100.0) * target_box_mass_da / max(sp["mw"], 18.0) for sp in active_specs]
    # Scale all solutes uniformly when high-concentration low-MW species exceed interactive molecule caps,
    # or gently expand small boxes for 4+ component cocktails so minor heavy solutes avoid >2x integer rounding inflation.
    max_cap_scale = min(60.0 / max(max(raw_counts), 1e-6), 100.0 / max(sum(raw_counts), 1e-6))
    cap_scale = min(1.0, max_cap_scale)
    if len(active_specs) >= 4 and min(raw_counts) < 0.75 and max_cap_scale > cap_scale:
        needed_scale = 0.85 / max(min(raw_counts), 1e-6)
        box_vol_cap = (3.40**3) / max(box_nm**3, 1.0)
        cap_scale = min(needed_scale, max_cap_scale, box_vol_cap)
    min_cutoff_mass_da = da_per_nm3 * (min(box_nm, 2.05) ** 3)
    target_box_mass_da = max(min_cutoff_mass_da, target_box_mass_da * cap_scale)
    for sp in active_specs:
        raw_n = (sp["wt_pct"] / 100.0) * target_box_mass_da / max(sp["mw"], 18.0)
        sp["target_molecules"] = max(1, int(round(raw_n)))
    est_solute_da = sum(sp["target_molecules"] * sp["mw"] for sp in active_specs)
    max_box_waters = max(8, int(round(max(0.0, (da_per_nm3 * (4.50**3) - est_solute_da)) / 18.01528)))
    raw_target_waters = max(8, int(round(est_solute_da * (wat_pct / max(solute_sum, 1e-6)) / 18.01528)))
    target_waters = min(raw_target_waters, max_box_waters)
    work_box_nm = round(min(4.50, max(2.00, ((est_solute_da + target_waters * 18.01528) / da_per_nm3) ** (1.0 / 3.0))), 3)

    gmx_bin = _find_gmx_binary()
    gmx_md_executed = False
    em_converged: bool | None = None
    em_steps: int | None = None
    em_pot_kj: float | None = None
    em_fmax: float | None = None
    npt_pot_kj: float | None = None
    npt_temperature_k: float | None = None
    npt_temp_k: float | None = None
    npt_pressure_bar: float | None = None
    npt_density_kg_m3: float | None = None
    npt_density_drift_kg_m3: float | None = None
    npt_duration_ps: float = 0.0
    npt_steps_run: int = 0
    gmx_log = ""

    atomtype_lines: dict[str, str] = {}
    moltype_blocks: list[str] = []
    for sp in active_specs:
        itp_txt, _, _ = _build_ligand_gromacs_topology(
            sp["mol_3d"],
            sp["coords_a"],
            sp["mmff_props"],
            sp["res_tag"],
            sp["name"],
            f"{sp['res_tag'].lower()}.itp",
            0,
        )
        in_at = False
        body_lines: list[str] = []
        for ln in itp_txt.splitlines():
            s = ln.strip()
            if s == "[ atomtypes ]":
                in_at = True
                continue
            if s.startswith("[") and s.endswith("]"):
                in_at = False
            if in_at:
                if s and not s.startswith(";"):
                    atomtype_lines[s.split()[0]] = ln
            elif not s.startswith("; Virtual") and not s.startswith("; Paired"):
                body_lines.append(ln)
        moltype_blocks.append("\n".join(body_lines).strip())

    if "OW_ice" not in atomtype_lines:
        atomtype_lines["OW_ice"] = "  OW_ice          8   15.99940   0.000000   A   3.166800e-01   8.821640e-01"
        atomtype_lines["HW_ice"] = "  HW_ice          1    1.00800   0.000000   A   0.000000e+00   0.000000e+00"
        atomtype_lines["MW_ice"] = "  MW_ice          0    0.00000   0.000000   D   0.000000e+00   0.000000e+00"

    inserted_counts: list[tuple[dict[str, Any], int]] = []
    final_gro_text = ""
    water_count = 0

    if run_gmx_md and gmx_bin is not None:
        tmp_path_ref: Path | None = None
        try:
            with tempfile.TemporaryDirectory(prefix="vcw_cocktail_") as tmp_dir:
                tmp_path = Path(tmp_dir)
                tmp_path_ref = tmp_path
                log_chunks: list[str] = []
                cur_gro: Path | None = None
                total_solute_atoms = 0

                # Insert largest/heaviest solutes (disaccharides/trisaccharides) first so small diols and amides
                # pack into interstitial voids without crowding out bulky extracellular sugars.
                packing_order = sorted(active_specs, key=lambda item: (item["mw"], len(item["symbols"])), reverse=True)
                for idx, sp in enumerate(packing_order, start=1):
                    sgro = tmp_path / f"{sp['res_tag']}.gro"
                    sgro.write_text(_format_solute_gro(sp["mol_3d"], sp["res_tag"], box_nm=work_box_nm), encoding="utf-8")
                    nxt_gro = tmp_path / f"pack_{idx}.gro"
                    base_flags = [
                        "-ci",
                        str(sgro),
                        "-nmol",
                        str(sp["target_molecules"]),
                        "-try",
                        "400",
                        "-scale",
                        "0.50",
                        "-o",
                        str(nxt_gro),
                    ]
                    if cur_gro is None:
                        ins_cmd = [
                            gmx_bin,
                            "insert-molecules",
                            *base_flags,
                            "-box",
                            f"{work_box_nm:.3f}",
                            f"{work_box_nm:.3f}",
                            f"{work_box_nm:.3f}",
                            "-seed",
                            "42",
                        ]
                    else:
                        ins_cmd = [
                            gmx_bin,
                            "insert-molecules",
                            "-f",
                            str(cur_gro),
                            *base_flags,
                            "-seed",
                            str(42 + idx),
                        ]
                    ins_run = subprocess.run(ins_cmd, cwd=tmp_path, capture_output=True, text=True, timeout=25, check=False)
                    if ins_run.returncode == 0 and nxt_gro.is_file():
                        cur_gro = nxt_gro
                        n_now = int(cur_gro.read_text(encoding="utf-8").splitlines()[1].strip())
                        n_per = sp["mol_3d"].GetNumAtoms()
                        added = max(0, (n_now - total_solute_atoms) // n_per)
                        total_solute_atoms = n_now
                        if added > 0:
                            inserted_counts.append((sp, added))
                        log_chunks.append(
                            f"=== gmx insert-molecules ({sp['name']}, target={sp['target_molecules']}, inserted={added}) ===\n"
                            + "\n".join((ins_run.stderr or "").splitlines()[-8:])
                        )

                if not inserted_counts or cur_gro is None:
                    raise RuntimeError("GROMACS insert-molecules could not pack any solute molecules into the periodic box.")

                # Scale water cap stoichiometrically to the actual packed solute mass so boxes match target wt%
                actual_solute_mass_da = sum(cnt * sp["mw"] for sp, cnt in inserted_counts)
                max_stoich_waters = max(8, int(round(max(0.0, (da_per_nm3 * (4.50**3) - actual_solute_mass_da)) / 18.01528)))
                stoich_waters = min(
                    max_stoich_waters,
                    max(
                        8,
                        int(round(actual_solute_mass_da * (wat_pct / max(solute_sum, 1e-6)) / 18.01528)),
                    ),
                )

                solv_raw = tmp_path / "solv_raw.gro"
                sites_per_w = 4
                solv_run = subprocess.run(
                    [
                        gmx_bin,
                        "solvate",
                        "-cp",
                        str(cur_gro),
                        "-cs",
                        "tip4p.gro",
                        "-scale",
                        "0.48",
                        "-maxsol",
                        str(stoich_waters),
                        "-o",
                        str(solv_raw),
                    ],
                    cwd=tmp_path,
                    capture_output=True,
                    text=True,
                    timeout=25,
                    check=False,
                )
                if solv_run.returncode != 0 or not solv_raw.is_file():
                    sites_per_w = 3
                    solv_run = subprocess.run(
                        [
                            gmx_bin,
                            "solvate",
                            "-cp",
                            str(cur_gro),
                            "-cs",
                            "spc216.gro",
                            "-scale",
                            "0.48",
                            "-maxsol",
                            str(stoich_waters),
                            "-o",
                            str(solv_raw),
                        ],
                        cwd=tmp_path,
                        capture_output=True,
                        text=True,
                        timeout=25,
                        check=True,
                    )
                solv_combined = f"{(solv_run.stdout or '')}\n{(solv_run.stderr or '')}".strip()
                log_chunks.append("=== gmx solvate (TIP4P/Ice box packing) ===\n" + solv_combined)

                raw_lines = solv_raw.read_text(encoding="utf-8").splitlines()
                s_lines = raw_lines[2 : 2 + total_solute_atoms]
                w_lines = raw_lines[2 + total_solute_atoms : -1]
                quads: list[np.ndarray] = []
                w_i = 0
                while w_i + (sites_per_w - 1) < len(w_lines):
                    blk = w_lines[w_i : w_i + sites_per_w]
                    w_i += sites_per_w
                    ow, hw1, hw2 = (
                        np.array([float(l[20:28]), float(l[28:36]), float(l[36:44])], dtype=float)
                        for l in blk[:3]
                    )
                    mw = ow + _TIP4P_ICE_VSITE_WEIGHT * ((hw1 - ow) + (hw2 - ow))
                    mc = np.vstack([ow, hw1, hw2, mw]) - np.floor(ow / work_box_nm) * work_box_nm
                    quads.append(mc)

                water_count = len(quads)
                tot_atoms = total_solute_atoms + 4 * water_count
                rebuilt = ["VCW concentrated cryoprotectant cocktail in TIP4P/Ice", f"{tot_atoms:5d}", *s_lines]
                ac = total_solute_atoms
                rc = sum(c for _, c in inserted_counts) + 1
                for q in quads:
                    for anm, pos in (("OW", q[0]), ("HW1", q[1]), ("HW2", q[2]), ("MW", q[3])):
                        ac = (ac % 99999) + 1
                        rebuilt.append(
                            f"{rc % 100000:5d}{'SOL':<5s}{anm:>5s}{ac:5d}{pos[0]:8.3f}{pos[1]:8.3f}{pos[2]:8.3f}"
                        )
                    rc += 1
                rebuilt.append(raw_lines[-1])
                final_gro_text = "\n".join(rebuilt) + "\n"
                (tmp_path / "cocktail.gro").write_text(final_gro_text, encoding="utf-8")

                mol_sec = [f"{sp['res_tag']:<8s} {cnt}" for sp, cnt in inserted_counts]
                if water_count > 0:
                    mol_sec.append(f"SOL      {water_count}")
                top_text = "\n".join(
                    [
                        "; Virtual Cryoprotectant Workspace - Concentrated Cocktail System Topology (TIP4P/Ice)",
                        "[ defaults ]",
                        "       1          2        yes      0.5   0.8333",
                        "",
                        "[ atomtypes ]",
                        *atomtype_lines.values(),
                        "",
                        *moltype_blocks,
                        "",
                        "[ moleculetype ]",
                        "SOL      2",
                        "[ atoms ]",
                        "     1  OW_ice      1  SOL    OW      1    0.000000    15.99940",
                        "     2  HW_ice      1  SOL    HW1     1    0.589700     1.00800",
                        "     3  HW_ice      1  SOL    HW2     1    0.589700     1.00800",
                        "     4  MW_ice      1  SOL    MW      1   -1.179400     0.00000",
                        "[ settles ]",
                        "     1     1   0.09572   0.15139",
                        "[ virtual_sites3 ]",
                        f"     4     1     2     3     1   {_TIP4P_ICE_VSITE_WEIGHT:.8f}   {_TIP4P_ICE_VSITE_WEIGHT:.8f}",
                        "[ exclusions ]",
                        "     1     2     3     4",
                        "     2     1     3     4",
                        "     3     1     2     4",
                        "     4     1     2     3",
                        "[ system ]",
                        "Concentrated Cryoprotectant Cocktail in TIP4P/Ice",
                        "[ molecules ]",
                        *mol_sec,
                        "",
                    ]
                )
                (tmp_path / "cocktail.top").write_text(top_text, encoding="utf-8")

                rcut_nm = min(0.95, round(0.45 * work_box_nm, 2))
                em_mdp = "\n".join(
                    [
                        "integrator      = steep",
                        "emtol           = 250.0",
                        "emstep          = 0.01",
                        "nsteps          = 5000",
                        "cutoff-scheme   = Verlet",
                        "coulombtype     = PME",
                        f"rcoulomb        = {rcut_nm:.2f}",
                        f"rvdw            = {rcut_nm:.2f}",
                        "DispCorr        = EnerPres",
                        "pbc             = xyz",
                        "",
                    ]
                )
                (tmp_path / "em.mdp").write_text(em_mdp, encoding="utf-8")
                g_em = subprocess.run(
                    [gmx_bin, "grompp", "-f", "em.mdp", "-c", "cocktail.gro", "-p", "cocktail.top", "-o", "em.tpr"],
                    cwd=tmp_path,
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                if g_em.returncode == 0 and (tmp_path / "em.tpr").is_file():
                    m_em = subprocess.run(
                        [gmx_bin, "mdrun", "-deffnm", "em", *_gmx_mdrun_thread_flags(gmx_bin, 4)],
                        cwd=tmp_path,
                        capture_output=True,
                        text=True,
                        timeout=120,
                        check=False,
                    )
                    if m_em.returncode == 0 and (tmp_path / "em.gro").is_file():
                        gmx_md_executed = True
                        final_gro_text = (tmp_path / "em.gro").read_text(encoding="utf-8")
                        em_log_s = (tmp_path / "em.log").read_text(encoding="utf-8", errors="replace") if (tmp_path / "em.log").is_file() else ""
                        em_combined = m_em.stderr + "\n" + em_log_s
                        em_converged = "Steepest Descents converged" in em_combined
                        mp = re.search(r"Potential Energy\s*=\s*([0-9.+-eE]+)", em_combined)
                        mf = re.search(r"Maximum force\s*=\s*([0-9.+-eE]+)", em_combined)
                        ms = re.search(r"in\s+(\d+)\s+steps", em_combined)
                        if mp:
                            em_pot_kj = round(float(mp.group(1)), 1)
                        if mf:
                            em_fmax = round(float(mf.group(1)), 1)
                        if ms:
                            em_steps = int(ms.group(1))
                        log_chunks.append("=== gmx mdrun -deffnm em (Steepest-Descent relaxation) ===\n" + "\n".join(em_log_s.splitlines()[-18:]))

                        if npt_steps > 0:
                            # Stage A: constant-volume NVT V-rescale pre-thermalization absorbs H-bond rearrangement heat
                            # before isotropic C-rescale NPT equilibration.
                            nvt_steps_base = max(120, npt_steps)
                            npt_start_gro = "em.gro"
                            npt_cpt_args: list[str] = []
                            for nvt_dt, nvt_steps in ((0.002, nvt_steps_base), (0.001, nvt_steps_base * 2)):
                                nvt_mdp = "\n".join(
                                    [
                                        f"; VCW constant-volume NVT pre-thermalization ({temp_k:.2f} K)",
                                        "integrator              = md",
                                        f"dt                      = {nvt_dt:.3f}",
                                        f"nsteps                  = {nvt_steps}",
                                        "nstenergy               = 20",
                                        "continuation            = no",
                                        "constraint_algorithm    = lincs",
                                        "constraints             = h-bonds",
                                        "cutoff-scheme           = Verlet",
                                        "nstlist                 = 20",
                                        f"rcoulomb                = {rcut_nm:.2f}",
                                        f"rvdw                    = {rcut_nm:.2f}",
                                        "DispCorr                = EnerPres",
                                        "coulombtype             = PME",
                                        "tcoupl                  = V-rescale",
                                        "tc-grps                 = System",
                                        "tau_t                   = 0.1",
                                        f"ref_t                   = {temp_k:.2f}",
                                        "pcoupl                  = no",
                                        "pbc                     = xyz",
                                        "gen_vel                 = yes",
                                        f"gen_temp                = {temp_k:.2f}",
                                        "gen_seed                = 42",
                                        "",
                                    ]
                                )
                                (tmp_path / "nvt.mdp").write_text(nvt_mdp, encoding="utf-8")
                                g_nvt = subprocess.run(
                                    [gmx_bin, "grompp", "-f", "nvt.mdp", "-c", "em.gro", "-p", "cocktail.top", "-o", "nvt.tpr"],
                                    cwd=tmp_path,
                                    capture_output=True,
                                    text=True,
                                    timeout=30,
                                    check=False,
                                )
                                if g_nvt.returncode == 0 and (tmp_path / "nvt.tpr").is_file():
                                    m_nvt = subprocess.run(
                                        [gmx_bin, "mdrun", "-deffnm", "nvt", *_gmx_mdrun_thread_flags(gmx_bin, 4)],
                                        cwd=tmp_path,
                                        capture_output=True,
                                        text=True,
                                        timeout=60,
                                        check=False,
                                    )
                                    if m_nvt.returncode == 0 and (tmp_path / "nvt.gro").is_file():
                                        npt_start_gro = "nvt.gro"
                                        final_gro_text = (tmp_path / "nvt.gro").read_text(encoding="utf-8")
                                        if (tmp_path / "nvt.cpt").is_file():
                                            npt_cpt_args = ["-t", "nvt.cpt"]
                                        nvt_half_ps = round((nvt_steps * nvt_dt) * 0.5, 3)
                                        en_nvt = subprocess.run(
                                            [gmx_bin, "energy", "-f", "nvt.edr", "-b", str(nvt_half_ps), "-o", "nvt_e.xvg"],
                                            input="Potential\nTemperature\nPressure\n\n",
                                            cwd=tmp_path,
                                            capture_output=True,
                                            text=True,
                                            timeout=20,
                                            check=False,
                                        )
                                        nvt_keep = [
                                            l
                                            for l in (en_nvt.stdout or "").splitlines()
                                            if any(k in l for k in ("Energy", "---", "Potential", "Temperature", "Pressure"))
                                        ]
                                        log_chunks.append(
                                            f"=== gmx mdrun -deffnm nvt ({nvt_steps} steps = {nvt_steps * nvt_dt:.2f} ps constant-volume V-rescale pre-thermalization at {temp_k:.2f} K) ===\n"
                                            + "\n".join(nvt_keep)
                                        )
                                        break

                            npt_base = _build_equilibration_mdp("Concentrated Cocktail", ref_temp_k=temp_k, rcut_nm=rcut_nm)
                            last_npt_err = ""
                            for npt_dt, cur_npt_steps in ((0.002, npt_steps), (0.001, npt_steps * 2)):
                                npt_mdp = (
                                    npt_base.replace("dt                      = 0.002", f"dt                      = {npt_dt:.3f}")
                                    .replace("nsteps                  = 50000", f"nsteps                  = {cur_npt_steps}")
                                    .replace("nstenergy               = 500", "nstenergy               = 20")
                                    .replace("tau_t                   = 0.5", "tau_t                   = 0.1")
                                    .replace("tau_p                   = 2.0", "tau_p                   = 1.2")
                                )
                                if npt_cpt_args:
                                    npt_mdp = (
                                        npt_mdp.replace("continuation            = no", "continuation            = yes")
                                        .replace("gen_vel                 = yes", "gen_vel                 = no")
                                    )
                                (tmp_path / "npt.mdp").write_text(npt_mdp, encoding="utf-8")
                                g_npt = subprocess.run(
                                    [gmx_bin, "grompp", "-f", "npt.mdp", "-c", npt_start_gro, *npt_cpt_args, "-p", "cocktail.top", "-o", "npt.tpr"],
                                    cwd=tmp_path,
                                    capture_output=True,
                                    text=True,
                                    timeout=30,
                                    check=False,
                                )
                                if g_npt.returncode == 0 and (tmp_path / "npt.tpr").is_file():
                                    m_npt = subprocess.run(
                                        [gmx_bin, "mdrun", "-deffnm", "npt", *_gmx_mdrun_thread_flags(gmx_bin, 4)],
                                        cwd=tmp_path,
                                        capture_output=True,
                                        text=True,
                                        timeout=90,
                                        check=False,
                                    )
                                    if m_npt.returncode == 0 and (tmp_path / "npt.gro").is_file():
                                        final_gro_text = (tmp_path / "npt.gro").read_text(encoding="utf-8")
                                        npt_steps_run = cur_npt_steps
                                        npt_duration_ps = round(cur_npt_steps * npt_dt, 3)
                                        half_ps = round(npt_duration_ps * 0.5, 3)
                                        en_npt = subprocess.run(
                                            [gmx_bin, "energy", "-f", "npt.edr", "-b", str(half_ps), "-o", "npt_e.xvg"],
                                            input="Potential\nTemperature\nPressure\nDensity\n\n",
                                            cwd=tmp_path,
                                            capture_output=True,
                                            text=True,
                                            timeout=20,
                                            check=False,
                                        )
                                        for eln in (en_npt.stdout or "").splitlines():
                                            pts = eln.split()
                                            if len(pts) >= 2 and pts[0] == "Potential":
                                                npt_pot_kj = round(float(pts[1]), 1)
                                            elif len(pts) >= 2 and pts[0] == "Temperature":
                                                npt_temperature_k = round(float(pts[1]), 2)
                                            elif len(pts) >= 2 and pts[0] == "Pressure":
                                                npt_pressure_bar = round(float(pts[1]), 1)
                                            elif len(pts) >= 2 and pts[0] == "Density":
                                                npt_density_kg_m3 = round(float(pts[1]), 1)
                                                if len(pts) >= 5:
                                                    try:
                                                        drift_v = float(pts[4])
                                                        if math.isfinite(drift_v):
                                                            npt_density_drift_kg_m3 = round(drift_v, 2)
                                                    except ValueError:
                                                        pass
                                        if (tmp_path / "npt_e.xvg").is_file():
                                            xvg_last = _parse_xvg_last_by_legend(
                                                (tmp_path / "npt_e.xvg").read_text(encoding="utf-8", errors="replace")
                                            )
                                            if "Temperature" in xvg_last:
                                                npt_temp_k = round(xvg_last["Temperature"], 2)
                                        if npt_temp_k is None:
                                            npt_temp_k = npt_temperature_k
                                        en_keep = [
                                            l
                                            for l in (en_npt.stdout or "").splitlines()
                                            if any(k in l for k in ("Energy", "---", "Potential", "Temperature", "Pressure", "Density"))
                                        ]
                                        log_chunks.append(
                                            f"=== gmx mdrun -deffnm npt ({cur_npt_steps} steps = {npt_duration_ps:.2f} ps at {temp_k:.2f} K, V-rescale + C-rescale; short relaxation, not equilibrated) ===\n"
                                            + "\n".join(en_keep)
                                        )
                                        last_npt_err = ""
                                        break
                                    last_npt_err = "\n".join(((m_npt.stderr or "") + "\n" + (m_npt.stdout or "")).splitlines()[-12:])
                                else:
                                    last_npt_err = "\n".join(((g_npt.stderr or "") + "\n" + (g_npt.stdout or "")).splitlines()[-12:])
                            if npt_steps_run == 0 and last_npt_err:
                                log_chunks.append("=== gmx NPT diagnostic (fell back to EM/NVT coordinates) ===\n" + last_npt_err)
                    else:
                        log_chunks.append(
                            "=== gmx mdrun -deffnm em failed ===\n"
                            + "\n".join(((m_em.stderr or "") + "\n" + (m_em.stdout or "")).splitlines()[-16:])
                        )
                else:
                    log_chunks.append(
                        "=== gmx grompp (EM) failed ===\n"
                        + "\n".join(((g_em.stderr or "") + "\n" + (g_em.stdout or "")).splitlines()[-16:])
                    )
                gmx_log = _sanitize_gmx_log("\n\n".join(log_chunks), (tmp_path, gmx_bin))
        except subprocess.SubprocessError as exc:
            extra = (tmp_path_ref, gmx_bin) if tmp_path_ref is not None else (gmx_bin,)
            raise RuntimeError(_sanitize_gmx_log(f"GROMACS cocktail simulation failed: {exc}", extra)) from exc
    else:
        # Deterministic non-overlapping 3D lattice packing when gmx is absent or run_gmx_md=False
        total_req_mols = sum(sp["target_molecules"] for sp in active_specs)
        grid_n = max(4, int(math.ceil(max(total_req_mols, 1) ** (1.0 / 3.0))))
        spacing_nm = (work_box_nm - 0.5) / max(grid_n - 1, 1)
        lattice_pts = [
            np.array([0.25 + ix * spacing_nm, 0.25 + iy * spacing_nm, 0.25 + iz * spacing_nm], dtype=float)
            for ix in range(grid_n)
            for iy in range(grid_n)
            for iz in range(grid_n)
        ]
        slot_cursor = 0
        sol_gro_lines: list[str] = []
        atom_nr = 0
        res_nr = 0
        for sp in active_specs:
            remaining_slots = len(lattice_pts) - slot_cursor
            n_copy = min(sp["target_molecules"], remaining_slots)
            if n_copy <= 0:
                continue
            placed = 0
            for _ in range(n_copy):
                if slot_cursor >= len(lattice_pts):
                    break
                center_nm = lattice_pts[slot_cursor]
                slot_cursor += 1
                res_nr += 1
                placed += 1
                for a_i, sym in enumerate(sp["symbols"]):
                    atom_nr += 1
                    pos_nm = np.clip(center_nm + sp["coords_a"][a_i] * 0.1, 0.04, work_box_nm - 0.04)
                    albl = f"{sym}{a_i + 1}"[:5]
                    sol_gro_lines.append(
                        f"{res_nr:5d}{sp['res_tag']:<5s}{albl:>5s}{atom_nr:5d}{pos_nm[0]:8.3f}{pos_nm[1]:8.3f}{pos_nm[2]:8.3f}"
                    )
            if placed > 0:
                inserted_counts.append((sp, placed))
        water_count = 0
        final_gro_text = "\n".join(
            [
                "VCW pre-MD multi-solute cocktail placement (static lattice)",
                f"{atom_nr:5d}",
                *sol_gro_lines,
                f"{work_box_nm:10.5f}{work_box_nm:10.5f}{work_box_nm:10.5f}",
            ]
        ) + "\n"
        mol_sec = [f"{sp['res_tag']:<8s} {cnt}" for sp, cnt in inserted_counts]
        top_text = "\n".join(
            [
                "; Virtual Cryoprotectant Workspace - Concentrated Cocktail System Topology (TIP4P/Ice)",
                "[ defaults ]",
                "       1          2        yes      0.5   0.8333",
                "",
                "[ atomtypes ]",
                *atomtype_lines.values(),
                "",
                *moltype_blocks,
                "",
                "[ system ]",
                "Concentrated Cryoprotectant Cocktail (pre-solvate)",
                "[ molecules ]",
                *mol_sec,
                "",
            ]
        )
        gmx_log = (
            "=== Deterministic multi-solute lattice box (pre-MD export) ===\n"
            f"Box vectors: {work_box_nm:.2f} x {work_box_nm:.2f} x {work_box_nm:.2f} nm ({work_box_nm**3:.2f} nm^3)\n"
            + "\n".join(f"Packed {cnt} x {sp['name']} ({sp['wt_pct']:.1f} wt%)" for sp, cnt in inserted_counts)
            + "\nInstall GROMACS locally (or run on localhost) to execute live TIP4P/Ice solvation, PME energy minimization, and 253.15 K NPT thermalization."
        )

    # Build multi-solute 3D viewer geometry from final_gro_text
    gro_lines = final_gro_text.splitlines()
    atom_lines = gro_lines[2:-1] if len(gro_lines) >= 3 else []
    box_vec_parts = gro_lines[-1].split() if gro_lines else []
    eff_box_nm = float(box_vec_parts[0]) if box_vec_parts else box_nm
    half_b = eff_box_nm * 0.5

    viewer_atoms: list[list[Any]] = []
    viewer_bonds: list[list[int]] = []
    sol_cursor = 0
    species_mols: list[list[tuple[dict[str, Any], int, np.ndarray]]] = []
    for sp, cnt in inserted_counts:
        n_per = len(sp["symbols"])
        sp_list: list[tuple[dict[str, Any], int, np.ndarray]] = []
        for copy_i in range(cnt):
            if sol_cursor + n_per > len(atom_lines):
                break
            mol_blk = atom_lines[sol_cursor : sol_cursor + n_per]
            sol_cursor += n_per
            pts_nm = np.array([[float(l[20:28]), float(l[28:36]), float(l[36:44])] for l in mol_blk], dtype=float)
            if len(pts_nm) > 1 and eff_box_nm > 0.5:
                pts_nm = _unwrap_molecule_pbc_nm(pts_nm, sp["bonds"], eff_box_nm)
            pts_a = (pts_nm - half_b) * 10.0
            sp_list.append((sp, copy_i, pts_a))
        if sp_list:
            species_mols.append(sp_list)

    # Sample round-robin across all active solute species so every component (CPA, amide, sugar) is visible in 3D
    max_viewer_solute_atoms = 560
    round_idx = 0
    while species_mols:
        added_in_round = False
        for sp_list in species_mols:
            if round_idx >= len(sp_list):
                continue
            sp, copy_i, pts_a = sp_list[round_idx]
            n_per = len(sp["symbols"])
            if round_idx > 0 and len(viewer_atoms) + n_per > max_viewer_solute_atoms:
                continue
            base_idx = len(viewer_atoms)
            for a_i, sym in enumerate(sp["symbols"]):
                viewer_atoms.append(
                    [
                        sym,
                        round(float(pts_a[a_i, 0]), 4),
                        round(float(pts_a[a_i, 1]), 4),
                        round(float(pts_a[a_i, 2]), 4),
                        f"{sp['res_tag']}_{copy_i + 1}_{sym}{a_i + 1}",
                        sp["role"],
                    ]
                )
            for b0, b1, bord in sp["bonds"]:
                viewer_bonds.append([base_idx + b0, base_idx + b1, bord])
            added_in_round = True
        if not added_in_round:
            break
        round_idx += 1

    viewer_waters: list[list[Any]] = []
    wat_rem = atom_lines[sol_cursor:]
    w_idx = 0
    sol_xyz = np.array([[a[1], a[2], a[3]] for a in viewer_atoms], dtype=float) if viewer_atoms else np.zeros((1, 3))
    while w_idx + 3 < len(wat_rem):
        wblk = wat_rem[w_idx : w_idx + 4]
        w_idx += 4
        ow_nm, hw1_nm, hw2_nm = (
            np.array([float(l[20:28]), float(l[28:36]), float(l[36:44])], dtype=float)
            for l in wblk[:3]
        )
        if eff_box_nm > 0.5:
            hw1_nm = ow_nm + (hw1_nm - ow_nm - np.round((hw1_nm - ow_nm) / eff_box_nm) * eff_box_nm)
            hw2_nm = ow_nm + (hw2_nm - ow_nm - np.round((hw2_nm - ow_nm) / eff_box_nm) * eff_box_nm)
        ow_a = (ow_nm - half_b) * 10.0
        hw1_a = (hw1_nm - half_b) * 10.0
        hw2_a = (hw2_nm - half_b) * 10.0
        d_min = float(np.min(np.linalg.norm(sol_xyz - ow_a, axis=1)))
        if d_min <= 6.5:
            viewer_waters.append(
                [
                    round(d_min, 3),
                    [round(float(ow_a[0]), 4), round(float(ow_a[1]), 4), round(float(ow_a[2]), 4)],
                    [round(float(hw1_a[0]), 4), round(float(hw1_a[1]), 4), round(float(hw1_a[2]), 4)],
                    [round(float(hw2_a[0]), 4), round(float(hw2_a[1]), 4), round(float(hw2_a[2]), 4)],
                ]
            )
    viewer_waters.sort(key=lambda it: it[0])
    viewer_waters = viewer_waters[:110]
    v_syms = [str(a[0]) for a in viewer_atoms]
    hb_tot, fs_tot = (
        _count_hydration_contacts(sol_xyz, v_syms, viewer_bonds, viewer_waters)
        if viewer_atoms and viewer_waters
        else (0, 0)
    )

    uses_uff_any = any(sp.get("ff_name") == "UFF" for sp in active_specs)
    ff_header_note = (
        "MMFF94/UFF-derived 12-6 approximation (UFF + Gasteiger fallback active on >=1 solute; LB mixing, AMBER 1-4 scaling; stretch-bend/out-of-plane omitted)"
        if uses_uff_any
        else "MMFF94-derived 12-6 approximation (LB mixing, AMBER 1-4 scaling; stretch-bend and out-of-plane terms omitted)"
    )
    itp_export = "\n".join(
        [
            "; Virtual Cryoprotectant Workspace - Multi-solute Cocktail Force-Field Parameters",
            f"; {ff_header_note}",
            "[ atomtypes ]",
            *atomtype_lines.values(),
            "",
            *moltype_blocks,
            "",
        ]
    )
    export_rcut_nm = min(0.95, round(0.45 * min(work_box_nm, eff_box_nm), 2))
    mdp_export = _build_equilibration_mdp("Concentrated Cryoprotectant Cocktail", ref_temp_k=temp_k, rcut_nm=export_rcut_nm)
    prov = "gromacs_solvate" if (gmx_md_executed or water_count > 0) else "display_placement_not_md"

    inserted_by_tag = {sp["res_tag"]: cnt for sp, cnt in inserted_counts}
    packed_solute_da = sum(cnt * sp["mw"] for sp, cnt in inserted_counts)
    packed_water_da = water_count * 18.01528
    packed_total_da = max(packed_solute_da + packed_water_da, 1e-9)
    actual_box_wt_pct: dict[str, float] = {
        sp["name"]: round(100.0 * (inserted_by_tag.get(sp["res_tag"], 0) * sp["mw"]) / packed_total_da, 1)
        for sp in active_specs
    }
    if water_count > 0:
        actual_box_wt_pct["TIP4P/Ice H2O"] = round(100.0 * packed_water_da / packed_total_da, 1)

    if gmx_md_executed:
        if npt_steps > 0 and npt_steps_run == 0:
            ck_status = "gmx_em_only_npt_failed"
        else:
            ck_status = "gmx_md_completed" if em_converged else "gmx_md_completed_em_not_converged"
    else:
        ck_status = "pre_md_box_prepared"
    density_note = (
        "Box density after short NPT (<= 5 ps, not equilibrated; not a material property; "
        "runs are not bit-reproducible across machines/threads)"
    )
    force_field_note = ff_header_note

    return {
        "status": ck_status,
        "gmx_available": gmx_bin is not None,
        "gmx_md_executed": gmx_md_executed,
        "temperature_k": temp_k,
        "npt_steps": npt_steps_run if gmx_md_executed else 0,
        "npt_duration_ps": npt_duration_ps if gmx_md_executed else 0.0,
        "box_nm": round(eff_box_nm, 3),
        "composition_wt_pct": {
            "penetrating_cpa_name": penetrating_cpa_name if pen_pct > 0 else "None",
            "penetrating_cpa_pct": pen_pct,
            "amide_modulator_name": amide_modulator_name if am_pct > 0 else "None",
            "amide_modulator_pct": am_pct,
            "extracellular_sugar_name": extracellular_sugar_name if sug_pct > 0 else "None",
            "extracellular_sugar_pct": sug_pct,
            "extra_solutes": [
                {"name": sp["name"], "smiles": sp["smiles"], "pct": sp["wt_pct"], "role": sp["role"]}
                for sp in active_specs
                if sp["res_tag"].startswith("EX")
            ],
            "water_pct": wat_pct,
        },
        "target_molecule_counts": {
            **{sp["name"]: sp["target_molecules"] for sp in active_specs},
            "TIP4P/Ice H2O": target_waters,
        },
        "molecule_counts": {
            **{sp["name"]: inserted_by_tag.get(sp["res_tag"], 0) for sp in active_specs},
            "TIP4P/Ice H2O": water_count,
        },
        "actual_box_wt_pct": actual_box_wt_pct,
        "total_solute_molecules": sum(cnt for _, cnt in inserted_counts),
        "water_molecules_in_box": water_count,
        "em_converged": em_converged,
        "em_steps": em_steps,
        "em_potential_kj_mol": em_pot_kj,
        "em_fmax_kj_mol_nm": em_fmax,
        "npt_potential_kj_mol": npt_pot_kj,
        "npt_temperature_k": npt_temperature_k,
        "npt_temp_k": npt_temp_k,
        "npt_pressure_bar": npt_pressure_bar,
        "npt_density_kg_m3": npt_density_kg_m3,
        "npt_density_drift_kg_m3": npt_density_drift_kg_m3,
        "density_note": density_note,
        "force_field_note": force_field_note,
        "hbond_contacts_2p9a": hb_tot,
        "first_shell_waters_3p6a": fs_tot,
        "est_tg_c": rheo_mix["est_tg_c"],
        "est_viscosity_298k_mpas": rheo_mix["est_viscosity_298k_mpas"],
        "est_viscosity_253k_mpas": rheo_mix["est_viscosity_253k_mpas"],
        "viscosity_tier": rheo_mix["viscosity_tier"],
        "pipetting_note": rheo_mix["pipetting_note"],
        "gmx_terminal_log": gmx_log,
        "gro_filename": f"vcw_cocktail_{int(round(temp_k))}k.gro",
        "gro_content": final_gro_text,
        "itp_filename": "vcw_cocktail_solutes.itp",
        "itp_content": itp_export,
        "top_filename": "vcw_cocktail_topol.top",
        "top_content": top_text,
        "mdp_filename": f"vcw_cocktail_npt_{int(round(temp_k))}k.mdp",
        "mdp_content": mdp_export,
        "viewer_3d": {
            "solute_atoms": viewer_atoms,
            "solute_bonds": viewer_bonds,
            "shell_waters": viewer_waters,
            "shell_provenance": prov,
            "shell_waters_provenance": prov,
            "is_cocktail": True,
        },
    }


def _main(argv: list[str] | None = None) -> int:
    import argparse
    import json
    from vcw.stage1_curation import DATA_DIR, curate_catalog_csv as _curate

    parser = argparse.ArgumentParser(description="Run Stage 3 3D conformer, rheology/Tg, and TIP4P/Ice GROMACS simulation.")
    parser.add_argument(
        "csv_path",
        nargs="?",
        default=str(DATA_DIR / "pubchem_cryo_benchmark.csv"),
        help="Path to input catalog CSV.",
    )
    parser.add_argument("--solvate", action="store_true", help="Pack 4-site TIP4P/Ice waters and run GROMACS EM.")
    parser.add_argument("--limit", type=int, default=0, help="Optional max candidates to prepare (0 = all).")
    parser.add_argument("--json", action="store_true", help="Print JSON summary.")
    args = parser.parse_args(argv)

    cands = _curate(Path(args.csv_path).read_text(encoding="utf-8"))["candidates"]
    if args.limit > 0:
        cands = cands[: args.limit]
    out = prepare_3d_solvation_stage(cands, run_gmx_solvate=args.solvate)
    if args.json:
        slim = [
            {
                "catalog_id": r["catalog_id"],
                "chemical_name": r["chemical_name"],
                "force_field": r["force_field"],
                "viscosity_tier": r["viscosity_tier"],
                "aq_viscosity_40wt_298k_mpas": r["aq_viscosity_40wt_298k_mpas"],
                "tg_pure_c": r["tg_pure_c"],
                "gmx_solute_water_interaction_kj_mol": r["gmx_solute_water_interaction_kj_mol"],
                "water_molecules_in_box": r["water_molecules_in_box"],
            }
            for r in out["records"]
        ]
        print(json.dumps({"summary": out["summary"], "records": slim}, indent=2))
    else:
        s = out["summary"]
        print(
            f"Stage 3 complete: {s['total_prepared']} conformers prepared "
            f"(gmx_solvated={s['gmx_solvated_count']}, gmx_em={s['gmx_em_count']})."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
