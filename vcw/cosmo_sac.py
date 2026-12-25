# Copyright 2026 Sujal Gupta
# SPDX-License-Identifier: AGPL-3.0-only (see LICENSE)
#
# This module is an independent Python implementation of the COSMO-SAC model
# (Lin and Sandler, Ind. Eng. Chem. Res. 2002, 41, 899-913) with the parameter
# set of the VT-2005 sigma-profile database (Mullins, Oldland, Liu, Wang,
# Sandler, Chen, Zwolak, and Seavey, Ind. Eng. Chem. Res. 2006, 45, 4389-4415).
#
# Equations and constants follow the NIST COSMO-SAC reference code
# (COSMO-PurePython.ipynb and include/COSMO_SAC/COSMO.hpp, class COSMO1) by
# Ian Bell and coworkers, released under this notice:
#
#   Copyright 2018* United States Secretary of Commerce, NIST.
#   Permission is hereby granted, free of charge, to any person obtaining a
#   copy of this software and associated documentation files (the "Software"),
#   to deal in the Software without restriction, including without limitation
#   the rights to use, copy, modify, merge, publish, distribute, sublicense,
#   and/or sell copies of the Software, and to permit persons to whom the
#   Software is furnished to do so, subject to the following conditions:
#   The above copyright notice and this permission notice shall be included in
#   all copies or substantial portions of the Software.
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.
#
# VT-2005 sigma-profile data files are NOT distributed with this repository.
# They carry separate academic, non-commercial use terms (NIST/BioVia) and are
# read at runtime only when the user points VCW_VT2005_DIR at a local copy,
# keeps a sibling ../COSMOSAC/profiles/VT2005 checkout, or uploads a profile.

"""COSMO-SAC (2002) activity coefficients on external or uploaded VT-2005 sigma profiles."""

from __future__ import annotations

import csv
import json
import math
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_USER_VT2005_DIR = Path.home() / ".vcw_local" / "COSMOSAC" / "profiles" / "VT2005"
DEFAULT_SANDBOX_VT2005_DIR = PACKAGE_ROOT.parent / "COSMOSAC" / "profiles" / "VT2005"
VT2005_LICENSE_NOTE = "VT-2005 profiles: academic non-commercial use (NIST/BioVia)"

# The VT-2005 profiles use 51 points from -0.025 to +0.025 e/A^2 in steps of 0.001
SIGMA_GRID = np.round(np.linspace(-0.025, 0.025, 51), 6)

# Canonical RDKit SMILES -> CAS number in the VT-2005 database
SMILES_TO_CAS: dict[str, str] = {
    "O": "7732-18-5",
    "CS(C)=O": "67-68-5",
    "C[S+](C)[O-]": "67-68-5",
    "OCCO": "107-21-1",
    "CC(O)CO": "57-55-6",
    "OCCCO": "504-63-2",
    "OCC(O)CO": "56-81-5",
    # VT-2005 #569 (CAS 6982-25-8) DMol3 coordinates (569.car) are (2R,3S) meso-butane-2,3-diol
    # (OWBTYPJTUOEWEK-ZXZARUISSA-N). Map meso first (so CAS_TO_SMILES['6982-25-8'] and ['5341-95-7']
    # resolve to meso) plus stereo-unspecified PC_004 (flat CC(O)C(C)O, CAS 513-85-9) while blocking
    # chiral (2R,3R) and (2S,3S) diastereomers from matching meso #569.
    "C[C@H](O)[C@@H](C)O": "6982-25-8",
    "C[C@@H](O)[C@H](C)O": "6982-25-8",
    "CC(O)C(C)O": "6982-25-8",
    "CCC(O)CO": "584-03-2",
    "CC(O)CCO": "107-88-0",
    "OCCCCO": "110-63-4",
    "OCCCCCO": "111-29-5",
    "OCCCCCCO": "629-11-8",
    "OCCOCCO": "111-46-6",
    "OCCOCCOCCO": "112-27-6",
    "OCCOCCOCCOCCO": "112-60-7",
    "COCCO": "109-86-4",
    "COCCOCCO": "111-77-3",
    "COCCOCCOCCO": "112-35-6",
    "COC(C)CO": "1589-47-5",
    "CCOCCO": "110-80-5",
    "COCCOC": "110-71-4",
    "NC=O": "75-12-7",
    "CNC=O": "123-39-7",
    "CN(C)C=O": "68-12-2",
    "CC(N)=O": "60-35-5",
    "CNC(C)=O": "79-16-3",
    "CC(=O)N(C)C": "127-19-5",
    "O=C1CCCN1": "616-45-5",
    "CN1CCCC1=O": "872-50-4",
    "O=S1(=O)CCCC1": "126-33-0",
    "OC[C@@H](O)[C@@H](O)[C@H](O)[C@@H](O)CO": "50-70-4",
    "OC[C@@H](O)[C@H](O)[C@@H](O)[C@@H](O)CO": "50-70-4",
    "OCC(CO)(CO)CO": "115-77-5",
    "NCCO": "141-43-5",
    "OCCNCCO": "111-42-2",
    "OCCN(CCO)CCO": "102-71-6",
    "C1COCCO1": "123-91-1",
    "CCCCCCCCO": "111-87-5",
    "c1ccccc1": "71-43-2",
    "CCO": "64-17-5",
    "CO": "67-56-1",
    "CCCO": "71-23-8",
    "CC(C)O": "67-63-0",
    "CCCCO": "71-36-3",
    "CC(C)=O": "67-64-1",
    "C1CCCCC1": "110-82-7",
    "CC(=O)O": "64-19-7",
}
CAS_SYNONYM_TO_VT2005: dict[str, str] = {
    "513-85-9": "6982-25-8",
    "5341-95-7": "6982-25-8",
}
CAS_TO_SMILES: dict[str, str] = {}
CAS_TO_ALLOWED_SMILES: dict[str, set[str]] = {}
for _smi_key, _cas_val in SMILES_TO_CAS.items():
    CAS_TO_SMILES.setdefault(_cas_val, _smi_key)
    CAS_TO_ALLOWED_SMILES.setdefault(_cas_val, set()).add(_smi_key)
for _syn_cas, _vt_cas in CAS_SYNONYM_TO_VT2005.items():
    if _vt_cas in CAS_TO_SMILES:
        CAS_TO_SMILES.setdefault(_syn_cas, CAS_TO_SMILES[_vt_cas])
CAS_TO_SMILES["513-85-9"] = "CC(O)C(C)O"
WATER_CAS = "7732-18-5"

_INDEX_FILENAMES = (
    "Sigma_Profile_Database_Index_v2.txt",
    "Sigma_Profile_Database_Index_v2_subset.txt",
)
_VCOSMO_COMMENT_RE = re.compile(r"#\s*(?:v_?cosmo(?:_a3)?|volume_a3)\s*[:=]\s*([0-9+-.eE]+)", re.IGNORECASE)


@dataclass(frozen=True)
class VT2005Constants:
    """Model constants as used by Mullins et al. 2006 and NIST class COSMO1."""

    q0_a2: float = 79.53  # standard area for the Staverman-Guggenheim term
    r0_a3: float = 66.69  # standard volume for the Staverman-Guggenheim term
    z_coordination: float = 10.0
    c_hb: float = 85580.0  # kcal A^4 / (mol e^2)
    sigma_hb: float = 0.0084  # e / A^2
    alpha_prime: float = 16466.72  # kcal A^4 / (mol e^2)
    aeff_a2: float = 7.5  # effective contact segment area
    r_gas: float = 0.001987  # kcal / (mol K), truncated value used by the VT-2005 code


VT2005 = VT2005Constants()


@dataclass(frozen=True)
class SigmaProfile:
    """One VT-2005 or UD-2017 sigma profile: area per sigma bin plus the COSMO cavity volume."""

    name: str
    cas: str
    vt2005_index: int
    formula: str
    v_cosmo_a3: float
    sigma: np.ndarray  # shape (51,), e/A^2
    area_a2: np.ndarray  # shape (51,), p(sigma) * A in A^2
    profile_source: str = ""
    database: str = "vt2005"

    @property
    def total_area_a2(self) -> float:
        return float(self.area_a2.sum())

    @property
    def psigma(self) -> np.ndarray:
        return self.area_a2 / self.total_area_a2


def _find_index_file(folder: Path) -> Path | None:
    if not folder.is_dir():
        return None
    for fname in _INDEX_FILENAMES:
        candidate = folder / fname
        if candidate.is_file():
            return candidate
    return None


def _find_profile_file(folder: Path, vt_index: int) -> Path | None:
    fname = f"VT2005-{vt_index:04d}-PROF.txt"
    for candidate in (folder / "Sigma_Profiles_v2" / fname, folder / fname):
        if candidate.is_file():
            return candidate
    return None


def _has_any_profile_file(folder: Path) -> bool:
    if not folder.is_dir():
        return False
    sub = folder / "Sigma_Profiles_v2"
    if sub.is_dir() and ((sub / "VT2005-0001-PROF.txt").is_file() or any(sub.glob("VT2005-*-PROF.txt"))):
        return True
    return (folder / "VT2005-0001-PROF.txt").is_file() or any(folder.glob("VT2005-*-PROF.txt"))


def resolve_vt2005_dir(vt2005_dir: Path | str | None = None) -> Path | None:
    """Locate an external VT-2005 folder from explicit argument, VCW_VT2005_DIR, or local cache."""
    if vt2005_dir is not None:
        explicit = Path(vt2005_dir)
        return explicit.resolve() if (_find_index_file(explicit) is not None and _has_any_profile_file(explicit)) else None

    env_raw = os.environ.get("VCW_VT2005_DIR")
    if env_raw is not None:
        cleaned = env_raw.strip()
        if not cleaned or cleaned.lower() in {"none", "off", "false", "0"}:
            return None
        candidate = Path(cleaned)
        return candidate.resolve() if (_find_index_file(candidate) is not None and _has_any_profile_file(candidate)) else None

    if os.environ.get("VCW_DISABLE_VT2005_AUTODETECT") == "1":
        return None

    if _find_index_file(DEFAULT_USER_VT2005_DIR) is not None and _has_any_profile_file(DEFAULT_USER_VT2005_DIR):
        return DEFAULT_USER_VT2005_DIR.resolve()
    if _find_index_file(DEFAULT_SANDBOX_VT2005_DIR) is not None and _has_any_profile_file(DEFAULT_SANDBOX_VT2005_DIR):
        return DEFAULT_SANDBOX_VT2005_DIR.resolve()
    return None


@lru_cache(maxsize=8)
def _load_index_from_file(index_file_str: str, mtime_ns: int = 0, file_size: int = 0) -> dict[str, dict[str, object]]:
    _ = (mtime_ns, file_size)
    rows: dict[str, dict[str, object]] = {}
    with Path(index_file_str).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for raw in reader:
            cas = raw["CAS #"].strip()
            rows[cas] = {
                "index": int(raw["Index No."]),
                "formula": raw["Chemical Formula"].strip(),
                "name": raw["Compound Name"].strip(),
                "v_cosmo_a3": float(raw["Vcosmo, A3"]),
                "n_segments": int(raw["COSMO Segments"]),
            }
    return rows


def load_vt2005_index(vt2005_dir: Path | str | None = None) -> dict[str, dict[str, object]]:
    """Read the tab-separated VT-2005 index into {cas: row} from an external folder."""
    if vt2005_dir is not None and Path(vt2005_dir).is_file():
        idx_path = Path(vt2005_dir).resolve()
        st = idx_path.stat()
        return _load_index_from_file(str(idx_path), st.st_mtime_ns, st.st_size)
    base = resolve_vt2005_dir(vt2005_dir)
    if base is None:
        raise FileNotFoundError(
            "No VT-2005 directory found. Set VCW_VT2005_DIR to a folder containing Sigma_Profile_Database_Index_v2.txt."
        )
    index_file = _find_index_file(base)
    if index_file is None:
        raise FileNotFoundError(f"VT-2005 index file missing in {base}")
    st = index_file.stat()
    return _load_index_from_file(str(index_file), st.st_mtime_ns, st.st_size)


def extract_header_vcosmo_a3(text: str) -> float | None:
    """Read an optional '# v_cosmo_a3: <float>' or UD-2017 '# meta: {\"volume [A^3]\": ...}' comment header."""
    for line in text.splitlines()[:16]:
        stripped = line.strip()
        if stripped.startswith("# meta:"):
            try:
                meta_obj = json.loads(stripped.split("# meta:", 1)[1].strip())
                if isinstance(meta_obj, dict) and meta_obj.get("volume [A^3]") is not None:
                    vol_val = float(meta_obj["volume [A^3]"])
                    if math.isfinite(vol_val) and vol_val > 0.0:
                        return vol_val
            except (ValueError, TypeError, json.JSONDecodeError):
                pass
        match = _VCOSMO_COMMENT_RE.match(stripped)
        if match:
            val = float(match.group(1))
            if math.isfinite(val) and val > 0.0:
                return val
    return None


def parse_vt2005_profile_text(text: str) -> tuple[np.ndarray, np.ndarray]:
    """Parse a two-column VT-2005 profile file (sigma, p(sigma)*A), ignoring '#' comments."""
    sigmas: list[float] = []
    areas: list[float] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        if len(parts) != 2:
            raise ValueError(f"Expected 2 columns in VT-2005 profile line, got {line!r}")
        sigmas.append(float(parts[0]))
        areas.append(float(parts[1]))
    sigma_arr = np.array(sigmas, dtype=float)
    area_arr = np.array(areas, dtype=float)
    if sigma_arr.shape != SIGMA_GRID.shape or not np.allclose(sigma_arr, SIGMA_GRID, atol=1e-9):
        raise ValueError("VT-2005 profile does not use the standard 51-point sigma grid.")
    if np.any(~np.isfinite(area_arr)) or np.any(area_arr < 0.0) or area_arr.sum() <= 0.0:
        raise ValueError("VT-2005 profile has negative, non-finite, or zero total area.")
    return sigma_arr, area_arr


@lru_cache(maxsize=128)
def _parse_profile_file_cached(
    prof_path_str: str,
    mtime_ns: int,
    name: str,
    cas: str,
    vt_index: int,
    formula: str,
    v_cosmo_a3: float,
) -> SigmaProfile:
    _ = mtime_ns
    prof_path = Path(prof_path_str)
    sigma, area = parse_vt2005_profile_text(prof_path.read_text(encoding="utf-8"))
    return SigmaProfile(
        name=name,
        cas=cas,
        vt2005_index=vt_index,
        formula=formula,
        v_cosmo_a3=v_cosmo_a3,
        sigma=sigma,
        area_a2=area,
        profile_source=prof_path.name,
    )


def _load_profile_cached(base_dir_str: str, cas: str) -> SigmaProfile:
    base = Path(base_dir_str)
    index = load_vt2005_index(base)
    if cas not in index:
        raise KeyError(f"CAS {cas} is not in the VT-2005 index at {base}.")
    row = index[cas]
    prof_path = _find_profile_file(base, int(row["index"]))
    if prof_path is None:
        raise FileNotFoundError(f"VT-2005 profile file for CAS {cas} (#{row['index']}) is missing under {base}.")
    st = prof_path.stat()
    return _parse_profile_file_cached(
        str(prof_path),
        st.st_mtime_ns,
        str(row["name"]),
        cas,
        int(row["index"]),
        str(row["formula"]),
        float(row["v_cosmo_a3"]),
    )


def load_vt2005_profile(cas: str, vt2005_dir: Path | str | None = None) -> SigmaProfile:
    """Load one VT-2005 profile by CAS number from the configured external directory."""
    base = resolve_vt2005_dir(vt2005_dir)
    if base is None:
        raise FileNotFoundError(
            "No VT-2005 profile directory available (set VCW_VT2005_DIR or place ../COSMOSAC/profiles/VT2005)."
        )
    clean_cas = cas.strip()
    resolved_cas = CAS_SYNONYM_TO_VT2005.get(clean_cas, clean_cas)
    return _load_profile_cached(str(base), resolved_cas)


def profile_for_smiles(
    canonical_smiles: str,
    vt2005_dir: Path | str | None = None,
    cas_hint: str | None = None,
) -> SigmaProfile | None:
    """Return the external VT-2005 profile for a canonical SMILES (or validated CAS hint), or None when unavailable."""
    from vcw.schemas import is_valid_cas_number

    cas = SMILES_TO_CAS.get(canonical_smiles)
    if not cas and cas_hint:
        cleaned_cas = str(cas_hint).strip()
        if is_valid_cas_number(cleaned_cas):
            resolved_cas = CAS_SYNONYM_TO_VT2005.get(cleaned_cas, cleaned_cas)
            allowed_smis = CAS_TO_ALLOWED_SMILES.get(resolved_cas)
            if allowed_smis and canonical_smiles and canonical_smiles not in allowed_smis:
                return None
            cas = resolved_cas
    if not cas:
        return None
    base = resolve_vt2005_dir(vt2005_dir)
    if base is None:
        return None
    try:
        return _load_profile_cached(str(base), cas)
    except (KeyError, FileNotFoundError, ValueError):
        return None


def resolve_ud_sigma_dir(vt2005_dir: Path | str | None = None) -> Path | None:
    """Locate a sibling University of Delaware (Fingerhut et al. 2017) Mullins-averaged UD/sigma folder."""
    base = resolve_vt2005_dir(vt2005_dir)
    if base is None:
        return None
    candidate = base.parent / "UD" / "sigma"
    if candidate.is_dir() and any(candidate.glob("*.sigma")):
        return candidate.resolve()
    return None


@lru_cache(maxsize=8)
def _ud_first_block_index(ud_dir_str: str) -> dict[str, tuple[str, ...]]:
    """Index UD-2017 .sigma filenames by 14-character InChIKey connectivity block."""
    by_block: dict[str, list[str]] = {}
    ud_path = Path(ud_dir_str)
    for sigma_file in sorted(ud_path.glob("*.sigma")):
        stem = sigma_file.stem.upper()
        if re.match(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$", stem):
            block = stem.split("-", 1)[0]
            by_block.setdefault(block, []).append(sigma_file.name)
    return {k: tuple(v) for k, v in by_block.items()}


def count_ud_profiles(vt2005_dir: Path | str | None = None) -> int:
    """Return the exact count of .sigma files in the sibling UD/sigma directory (2,260 in standard UD-2017)."""
    ud_dir = resolve_ud_sigma_dir(vt2005_dir)
    if ud_dir is None:
        return 2260
    return sum(len(v) for v in _ud_first_block_index(str(ud_dir)).values())


@lru_cache(maxsize=256)
def _parse_ud_sigma_file_cached(
    sigma_path_str: str,
    mtime_ns: int,
    inchikey: str,
    name_hint: str,
    cas_hint: str,
    formula_hint: str,
    stereo_agnostic: bool = False,
) -> SigmaProfile:
    _ = mtime_ns
    sigma_path = Path(sigma_path_str)
    text = sigma_path.read_text(encoding="utf-8")
    meta_name = name_hint or inchikey
    v_cosmo: float | None = None
    for line in text.splitlines()[:6]:
        stripped = line.strip()
        if stripped.startswith("# meta:"):
            raw_json = stripped.split("# meta:", 1)[1].strip()
            meta_obj = json.loads(raw_json)
            if isinstance(meta_obj, dict):
                if meta_obj.get("name"):
                    meta_name = str(meta_obj["name"])
                vol_raw = meta_obj.get("volume [A^3]")
                if vol_raw is not None and math.isfinite(float(vol_raw)) and float(vol_raw) > 0.0:
                    v_cosmo = float(vol_raw)
            break
    if v_cosmo is None:
        v_cosmo = extract_header_vcosmo_a3(text)
    if v_cosmo is None:
        raise ValueError(f"UD sigma profile {sigma_path.name} is missing cavity volume metadata.")
    sigma_arr, area_arr = parse_vt2005_profile_text(text)
    src_label = (
        f"{sigma_path.name} (UD-2017, stereo-agnostic match)"
        if stereo_agnostic
        else f"{sigma_path.name} (UD-2017)"
    )
    return SigmaProfile(
        name=meta_name,
        cas=cas_hint or inchikey,
        vt2005_index=0,
        formula=formula_hint,
        v_cosmo_a3=v_cosmo,
        sigma=sigma_arr,
        area_a2=area_arr,
        profile_source=src_label,
        database="ud_2017",
    )


def ud_profile_for_inchikey(
    inchikey: str,
    vt2005_dir: Path | str | None = None,
    *,
    name_hint: str = "",
    cas_hint: str = "",
    formula_hint: str = "",
    enantiomer_inchikey: str = "",
    allow_flat_fallback: bool | None = None,
) -> SigmaProfile | None:
    """Resolve a Mullins-averaged 51-point DMol3 sigma profile by InChIKey from sibling profiles/UD/sigma."""
    clean_ik = str(inchikey or "").strip().upper()
    if not re.match(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$", clean_ik):
        return None
    ud_dir = resolve_ud_sigma_dir(vt2005_dir)
    if ud_dir is None:
        return None
    ik_parts = clean_ik.split("-")
    block, mid_block, prot_flag = ik_parts[0], ik_parts[1], ik_parts[2]
    target = ud_dir / f"{clean_ik}.sigma"
    stereo_agnostic = False
    if not target.is_file():
        clean_enant = str(enantiomer_inchikey or "").strip().upper()
        if (
            clean_enant
            and clean_enant != clean_ik
            and re.match(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$", clean_enant)
            and clean_enant.endswith(f"-{prot_flag}")
            and (ud_dir / f"{clean_enant}.sigma").is_file()
        ):
            target = ud_dir / f"{clean_enant}.sigma"
            stereo_agnostic = True
        else:
            flat_permitted = (mid_block == "UHFFFAOYSA") if allow_flat_fallback is None else (
                bool(allow_flat_fallback) and mid_block == "UHFFFAOYSA"
            )
            if not flat_permitted:
                return None
            block_matches = [
                fname
                for fname in _ud_first_block_index(str(ud_dir)).get(block, ())
                if Path(fname).stem.upper().endswith(f"-{prot_flag}")
            ]
            if len(block_matches) == 1:
                target = ud_dir / block_matches[0]
                stereo_agnostic = True
            else:
                return None
    try:
        st = target.stat()
        return _parse_ud_sigma_file_cached(
            str(target),
            st.st_mtime_ns,
            clean_ik,
            name_hint,
            cas_hint,
            formula_hint,
            stereo_agnostic,
        )
    except (OSError, ValueError, json.JSONDecodeError):
        return None


@lru_cache(maxsize=16)
def _delta_w(constants: VT2005Constants) -> np.ndarray:
    """Misfit plus hydrogen-bond exchange energy matrix, shape (51, 51), kcal/mol."""
    sigma_m = SIGMA_GRID[None, :]
    sigma_n = SIGMA_GRID[:, None]
    sigma_acc = np.maximum(sigma_m, sigma_n)
    sigma_don = np.minimum(sigma_m, sigma_n)
    misfit = (constants.alpha_prime / 2.0) * (sigma_m + sigma_n) ** 2
    hbond = (
        constants.c_hb
        * np.maximum(0.0, sigma_acc - constants.sigma_hb)
        * np.minimum(0.0, sigma_don + constants.sigma_hb)
    )
    out = misfit + hbond
    out.setflags(write=False)
    return out


@lru_cache(maxsize=128)
def _boltz_kernel(temperature_k: float, constants: VT2005Constants) -> np.ndarray:
    """Cached Boltzmann exchange matrix exp(-DeltaW / RT), shape (51, 51)."""
    out = np.exp(-_delta_w(constants) / (constants.r_gas * float(temperature_k)))
    out.setflags(write=False)
    return out


@lru_cache(maxsize=512)
def _pure_segment_ln_gamma_cached(
    psigma_bytes: bytes,
    temperature_k: float,
    constants: VT2005Constants,
    tol: float,
    max_iter: int,
) -> np.ndarray:
    psigma = np.frombuffer(psigma_bytes, dtype=np.float64)
    boltz = _boltz_kernel(temperature_k, constants) * psigma[None, :]
    gamma = np.ones_like(psigma)
    for _ in range(max_iter):
        gamma_new = 1.0 / (boltz @ gamma)
        rel_change = np.max(np.abs((gamma - gamma_new) / gamma))
        gamma = 0.5 * (gamma + gamma_new)
        if rel_change < tol:
            out = np.log(gamma)
            out.setflags(write=False)
            return out
    raise RuntimeError(f"Segment activity iteration did not converge at T={temperature_k} K.")


def segment_ln_gamma(
    psigma: np.ndarray,
    temperature_k: float,
    constants: VT2005Constants = VT2005,
    tol: float = 1e-12,
    max_iter: int = 20000,
) -> np.ndarray:
    """Solve the damped self-consistent segment activity equation and return ln(Gamma)."""
    psigma_arr = np.ascontiguousarray(psigma, dtype=np.float64)
    boltz = _boltz_kernel(float(temperature_k), constants) * psigma_arr[None, :]
    gamma = np.ones_like(psigma_arr)
    for _ in range(max_iter):
        gamma_new = 1.0 / (boltz @ gamma)
        rel_change = np.max(np.abs((gamma - gamma_new) / gamma))
        gamma = 0.5 * (gamma + gamma_new)
        if rel_change < tol:
            return np.log(gamma)
    raise RuntimeError(f"Segment activity iteration did not converge at T={temperature_k} K.")


def ln_gamma_parts(
    temperature_k: float,
    mole_fractions: Sequence[float],
    profiles: Sequence[SigmaProfile],
    constants: VT2005Constants = VT2005,
) -> dict[str, np.ndarray]:
    """Return combinatorial, residual and total ln(gamma) for every component."""
    if not (150.0 <= float(temperature_k) <= 650.0):
        raise ValueError(f"Temperature {temperature_k} K is outside 150..650 K.")
    x = np.asarray(mole_fractions, dtype=float)
    if len(profiles) < 2 or x.shape != (len(profiles),):
        raise ValueError("Need one mole fraction per profile and at least two components.")
    if np.any(~np.isfinite(x)) or np.any(x < 0.0) or abs(float(x.sum()) - 1.0) > 1e-9:
        raise ValueError("Mole fractions must be finite, non-negative and sum to 1.")

    areas = np.array([p.total_area_a2 for p in profiles])
    volumes = np.array([p.v_cosmo_a3 for p in profiles])

    # Residual part: segment activity in the mixture versus the pure liquid
    t_k = float(temperature_k)
    psigma_mix = sum(x[i] * profiles[i].area_a2 for i in range(len(profiles))) / float(np.dot(x, areas))
    ln_big_gamma_mix = segment_ln_gamma(psigma_mix, t_k, constants)
    resid = np.array(
        [
            areas[i]
            / constants.aeff_a2
            * float(
                np.sum(
                    p.psigma
                    * (
                        ln_big_gamma_mix
                        - _pure_segment_ln_gamma_cached(
                            np.ascontiguousarray(p.psigma, dtype=np.float64).tobytes(),
                            t_k,
                            constants,
                            1e-12,
                            20000,
                        )
                    )
                )
            )
            for i, p in enumerate(profiles)
        ]
    )

    # Staverman-Guggenheim combinatorial part, written so x_i = 0 stays finite
    q = areas / constants.q0_a2
    r = volumes / constants.r0_a3
    ell = constants.z_coordination / 2.0 * (r - q) - (r - 1.0)
    phi_over_x = r / float(np.dot(x, r))
    theta_over_phi = (q / float(np.dot(x, q))) / phi_over_x
    comb = (
        np.log(phi_over_x)
        + constants.z_coordination / 2.0 * q * np.log(theta_over_phi)
        + ell
        - phi_over_x * float(np.dot(x, ell))
    )
    return {"combinatorial": comb, "residual": resid, "total": comb + resid}


def ln_gamma(
    temperature_k: float,
    mole_fractions: Sequence[float],
    profiles: Sequence[SigmaProfile],
    constants: VT2005Constants = VT2005,
) -> np.ndarray:
    """Total ln(gamma) for every component of the mixture."""
    return ln_gamma_parts(temperature_k, mole_fractions, profiles, constants)["total"]
