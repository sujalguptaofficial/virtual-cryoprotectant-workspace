# Copyright 2026 Sujal Gupta
# SPDX-License-Identifier: AGPL-3.0-only (see LICENSE)

"""Stage 2 solvation script: sigma profiles, COSMO-SAC (VT-2005), openCOSMO-RS, and ORCA 6 .inp decks."""

from __future__ import annotations

import importlib
import importlib.util
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

from vcw import cosmo_sac
from vcw.schemas import DataOrigin, SolvationRecord, TernaryCocktailRecord
from vcw.system_preflight import resolve_data_dir

RDLogger.DisableLog("rdApp.*")

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = resolve_data_dir(PACKAGE_ROOT)
DEFAULT_USER_ORCACOSMO_DIR = Path.home() / ".vcw_local" / "openCOSMO-RS_py" / "tests" / "COSMO_ORCA"
DEFAULT_SANDBOX_ORCACOSMO_DIR = PACKAGE_ROOT.parent / "openCOSMO-RS_py" / "tests" / "COSMO_ORCA"
DEFAULT_USER_ORCA_GENERATED_CACHE_DIR = Path.home() / ".vcw_local" / "orca_generated_cache"
_INITIAL_DEFAULT_USER_ORCACOSMO_DIR = DEFAULT_USER_ORCACOSMO_DIR
_INITIAL_DEFAULT_USER_ORCA_GENERATED_CACHE_DIR = DEFAULT_USER_ORCA_GENERATED_CACHE_DIR

# Explicit 27-character InChIKey token embedded in collision-free ORCA cache filenames
_ORCACOSMO_INCHIKEY_TOKEN_RE = re.compile(r"(?:^|[^a-z0-9])([a-z]{14}-[a-z]{10}-[a-z])(?:$|[^a-z0-9])")

# Bohr-to-Angstrom conversion factor (CODATA 2018)
ANGSTROM_PER_BOHR = 0.529177210903


def _can_use_generated_orca_cache(orcacosmo_dir: Path | str | None = None) -> bool:
    """Allow local ~/.vcw_local/orca_generated_cache only in local default mode without isolated overrides."""
    if orcacosmo_dir is not None:
        return False
    if "VCW_ORCACOSMO_DIR" in os.environ:
        return False
    if os.environ.get("VCW_DISABLE_ORCA_AUTODETECT") == "1":
        return False
    if (
        DEFAULT_USER_ORCACOSMO_DIR != _INITIAL_DEFAULT_USER_ORCACOSMO_DIR
        and DEFAULT_USER_ORCA_GENERATED_CACHE_DIR == _INITIAL_DEFAULT_USER_ORCA_GENERATED_CACHE_DIR
    ):
        return False
    return True


def _should_include_generated_orca_cache(orcacosmo_dir: Path | str | None = None) -> bool:
    """Return True when the local ORCA generated cache exists and should be merged in local default mode."""
    return _can_use_generated_orca_cache(orcacosmo_dir) and DEFAULT_USER_ORCA_GENERATED_CACHE_DIR.is_dir()


def _sanitize_stage2_text(raw_text: str) -> str:
    """Scrub host filesystem paths and temporary directories from Stage 2 warnings and error strings."""
    cleaned = str(raw_text or "")
    home_str = str(Path.home())
    if home_str and len(home_str) > 3:
        for cand_h in (home_str, home_str.replace("\\", "/")):
            cleaned = cleaned.replace(cand_h, "<user_home>")
    cleaned = re.sub(
        r"[A-Za-z]:[\\/](?:[^\r\n:'\"]*?[\\/])?(?:AppData[\\/]Local[\\/]Temp|Temp)[\\/][^\s:'\"]+",
        "<orca_sandbox>",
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
    cleaned = re.sub(r"/(?:Users|home)/[^\s:/'\"]+", "<user_home>", cleaned)
    cleaned = re.sub(r"/(?:private/)?var/folders/[^\s:'\"]+", "<orca_sandbox>", cleaned)
    cleaned = re.sub(r"/(?:private/)?tmp/[^\s:'\"]+", "<orca_sandbox>", cleaned)
    return cleaned


def _has_unspecified_multi_stereo(mol: Chem.Mol) -> bool:
    """Return True when a molecule has unspecified diastereomer-capable stereochemistry (2+ tetrahedral centers or E/Z)."""
    try:
        stereo_infos = list(Chem.FindPotentialStereo(mol))
    except Exception:
        return False
    if not stereo_infos:
        return False
    tet_infos = [s for s in stereo_infos if s.type == Chem.StereoType.Atom_Tetrahedral]
    non_tet_infos = [s for s in stereo_infos if s.type != Chem.StereoType.Atom_Tetrahedral]
    has_unspec = any(s.specified != Chem.StereoSpecified.Specified for s in stereo_infos)
    return bool(has_unspec and (len(tet_infos) > 1 or bool(non_tet_infos)))

# Bin edges centred on the 51 VT-2005 sigma points
_SIGMA_EDGES = np.linspace(-0.0255, 0.0255, 52)


def _find_orca_binary() -> str | None:
    """Locate an ORCA executable across VCW_ORCA_BIN, PATH, Conda environments, and workstation directories."""
    env_orca = os.environ.get("VCW_ORCA_BIN", "").strip()
    if env_orca:
        env_p = Path(env_orca).expanduser()
        if env_p.is_file():
            return str(env_p)
        for sub in (env_p / "orca", env_p / "bin" / "orca", env_p / "orca.exe", env_p / "bin" / "orca.exe"):
            if sub.is_file():
                return str(sub)
    found = shutil.which("orca")
    if found:
        return found
    home = Path.home()
    conda_prefix = os.environ.get("CONDA_PREFIX", "").strip()
    candidates: list[Path] = []
    if conda_prefix:
        candidates.extend([Path(conda_prefix) / "bin" / "orca", Path(conda_prefix) / "Scripts" / "orca.exe"])
    candidates.extend(
        [
            Path("/opt/homebrew/bin/orca"),
            Path("/usr/local/bin/orca"),
            Path("/opt/orca/orca"),
            home / "orca" / "orca",
            home / "Library" / "orca" / "orca",
            home / "miniforge3" / "bin" / "orca",
            home / "miniconda3" / "bin" / "orca",
        ]
    )
    for path in candidates:
        if path.is_file():
            return str(path)
    for search_root in (Path("/Applications"), Path("/opt"), home / "Library", home / ".vcw_local", home, home / "Downloads"):
        if search_root.is_dir():
            for orca_dir in sorted(search_root.glob("ORCA*"), reverse=True) + sorted(search_root.glob("orca*"), reverse=True):
                if orca_dir.is_dir():
                    for candidate in (orca_dir / "orca", orca_dir / "bin" / "orca"):
                        if candidate.is_file():
                            return str(candidate)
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
            for win_orca in sorted(win_root.glob("ORCA*"), reverse=True) + sorted(win_root.glob("orca*"), reverse=True):
                for candidate in (win_orca / "orca.exe", win_orca / "bin" / "orca.exe"):
                    if candidate.is_file():
                        return str(candidate)
    return None


def _parse_orcacosmo_text(text: str) -> dict[str, Any]:
    """Read atoms, surface segments and screening charges from ORCA .orcacosmo text."""
    lines = text.splitlines()
    n_lines = len(lines)
    atoms: list[tuple[str, float, float, float]] = []
    seg_pos_bohr: list[list[float]] = []
    seg_area_bohr2: list[float] = []
    seg_charge: list[float] = []
    seg_charge_corr: list[float] = []
    method = lines[0].split(":", 1)[1].strip() if lines and ":" in lines[0] else ""
    body_qc_level = ""

    idx = 0
    while idx < n_lines:
        stripped = lines[idx].strip()
        upper_line = stripped.upper()
        if not body_qc_level:
            if stripped == "#CPCM_corrected" or "CPCM DIELECTRIC" in upper_line:
                body_qc_level = "CPCM"
            elif stripped == "#COSMO_corrected" or "COSMO DIELECTRIC" in upper_line:
                body_qc_level = "COSMO"
        if stripped == "#XYZ_FILE":
            if idx + 2 >= n_lines or not lines[idx + 1].split():
                raise ValueError("Truncated #XYZ_FILE header in .orcacosmo file.")
            n_atoms = int(lines[idx + 1].split()[0])
            if n_atoms < 1 or n_atoms > 1000 or idx + 3 + n_atoms > n_lines:
                raise ValueError(f"Invalid #XYZ_FILE atom count ({n_atoms}) in .orcacosmo file.")
            for atom_line in lines[idx + 3 : idx + 3 + n_atoms]:
                parts = atom_line.split()
                if len(parts) < 4 or parts[0].startswith("#") or parts[0].upper() == "SURFACE":
                    raise ValueError("Malformed atom coordinate line inside #XYZ_FILE block.")
                atoms.append((parts[0].title(), float(parts[1]), float(parts[2]), float(parts[3])))
            idx += 3 + n_atoms
            continue
        if "SURFACE POINTS (A.U.)" in stripped:
            idx += 3
            while idx < n_lines and lines[idx].strip():
                parts = lines[idx].split()
                if len(parts) < 6:
                    raise ValueError("Malformed SURFACE POINTS segment row in .orcacosmo file.")
                seg_pos_bohr.append([float(parts[0]), float(parts[1]), float(parts[2])])
                seg_area_bohr2.append(float(parts[3]))
                seg_charge.append(float(parts[5]))
                idx += 1
            continue
        if stripped in ("#COSMO_corrected", "#CPCM_corrected"):
            if stripped == "#CPCM_corrected":
                body_qc_level = "CPCM"
            else:
                body_qc_level = "COSMO"
            idx += 4
            while idx < n_lines and lines[idx].strip():
                seg_charge_corr.append(float(lines[idx].split()[0]))
                idx += 1
            continue
        idx += 1

    if not atoms or not seg_area_bohr2:
        raise ValueError("File does not contain #XYZ_FILE atoms and SURFACE POINTS segments.")
    charges = np.array(seg_charge_corr if len(seg_charge_corr) == len(seg_charge) else seg_charge, dtype=float)
    areas_a2 = np.array(seg_area_bohr2, dtype=float) * ANGSTROM_PER_BOHR**2
    if np.any(areas_a2 <= 0.0) or not np.all(np.isfinite(charges)):
        raise ValueError("Surface segment areas must be positive and charges finite.")
    return {
        "method": method,
        "body_qc_level": body_qc_level,
        "atoms": atoms,
        "seg_pos_a": np.array(seg_pos_bohr, dtype=float) * ANGSTROM_PER_BOHR,
        "seg_area_a2": areas_a2,
        "seg_sigma_raw": charges / areas_a2,
        "charge_set": "corrected" if len(seg_charge_corr) == len(seg_charge) else "uncorrected",
    }


def _smiles_from_orcacosmo_atoms(atoms: Sequence[tuple[str, float, float, float]]) -> str | None:
    """Perceive bonds from the ORCA geometry and return canonical SMILES, or None when that fails."""
    from rdkit.Chem import rdDetermineBonds
    from vcw.stage1_curation import normalize_dipolar_sulfoxides

    xyz_block = f"{len(atoms)}\n\n" + "\n".join(f"{el} {x:.8f} {y:.8f} {z:.8f}" for el, x, y, z in atoms)
    mol = Chem.MolFromXYZBlock(xyz_block)
    if mol is None:
        return None
    try:
        rdDetermineBonds.DetermineBonds(mol, charge=0)
        mol_no_h = normalize_dipolar_sulfoxides(Chem.RemoveHs(mol))
        return Chem.MolToSmiles(mol_no_h, canonical=True)
    except Exception:
        return None


def _ud_stereo_lookup_flags(mol: Chem.Mol) -> tuple[str, bool]:
    """Compute (enantiomer_inchikey, allow_flat_fallback) so diastereomers and isotopologues never cross-match."""
    if any(int(a.GetIsotope()) != 0 for a in mol.GetAtoms()):
        return "", False
    try:
        stereo_infos = list(Chem.FindPotentialStereo(mol))
    except Exception:
        return "", False
    tet_infos = [s for s in stereo_infos if s.type == Chem.StereoType.Atom_Tetrahedral]
    other_infos = [s for s in stereo_infos if s.type != Chem.StereoType.Atom_Tetrahedral]
    allow_flat = (len(other_infos) == 0) and (len(tet_infos) <= 1)
    enant_ik = ""
    if (
        tet_infos
        and not other_infos
        and all(s.specified == Chem.StereoSpecified.Specified for s in tet_infos)
    ):
        try:
            inv = Chem.Mol(mol)
            for s in tet_infos:
                atom = inv.GetAtomWithIdx(int(s.centeredOn))
                tag = atom.GetChiralTag()
                if tag == Chem.ChiralType.CHI_TETRAHEDRAL_CW:
                    atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
                elif tag == Chem.ChiralType.CHI_TETRAHEDRAL_CCW:
                    atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
            Chem.SanitizeMol(inv)
            enant_ik = Chem.MolToInchiKey(inv) or ""
        except Exception:
            enant_ik = ""
    return enant_ik, allow_flat


def _orca_geometry_matches_key(geom_smiles: str, key_mol: Chem.Mol) -> bool:
    """Verify an uploaded .orcacosmo 3D geometry matches the declared solute SMILES (allowing stereo-unspecified keys)."""
    from vcw.stage1_curation import normalize_dipolar_sulfoxides

    geom_mol = Chem.MolFromSmiles(geom_smiles)
    if geom_mol is None:
        return False
    norm_key = normalize_dipolar_sulfoxides(Chem.Mol(key_mol))
    norm_geom = normalize_dipolar_sulfoxides(geom_mol)
    key_iso = Chem.MolToSmiles(norm_key, canonical=True, isomericSmiles=True)
    geom_iso = Chem.MolToSmiles(norm_geom, canonical=True, isomericSmiles=True)
    if key_iso == geom_iso:
        return True
    key_flat = Chem.MolToSmiles(norm_key, canonical=True, isomericSmiles=False)
    geom_flat = Chem.MolToSmiles(norm_geom, canonical=True, isomericSmiles=False)
    if key_iso == key_flat and key_flat == geom_flat:
        return True
    if key_flat == geom_flat and _has_unspecified_multi_stereo(norm_key):
        if (
            norm_geom.GetNumAtoms() == norm_key.GetNumAtoms()
            and norm_geom.GetNumBonds() == norm_key.GetNumBonds()
            and norm_geom.HasSubstructMatch(norm_key, useChirality=True)
        ):
            return True
    enant_ik, _ = _ud_stereo_lookup_flags(norm_key)
    geom_ik = Chem.MolToInchiKey(norm_geom) or ""
    if enant_ik and geom_ik and enant_ik == geom_ik:
        return True
    return False


def _normalize_orcacosmo_header_for_opencosmors(text: str, fallback_name: str, qc_level: str) -> str:
    """Ensure line 1 has exactly one ':' delimiter as required by opencosmorspy._read_orcasp."""
    lines = text.splitlines()
    if not lines:
        return text
    first = lines[0]
    if first.count(":") == 1:
        left, right = first.split(":", 1)
        if left.strip() and right.strip():
            return text
    if ":" in first:
        left, right = first.split(":", 1)
        safe_left = left.strip() or fallback_name
        safe_right = right.replace(":", "_").strip() or f"DFT_{qc_level}"
    else:
        safe_left = first.strip().replace(":", "_") or fallback_name
        safe_right = f"DFT_{qc_level}"
    lines[0] = f"{safe_left} : {safe_right}"
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")


def _averaged_sigma(seg_pos_a: np.ndarray, seg_area_a2: np.ndarray, sigma_raw: np.ndarray, r_av_a: float = 0.5) -> np.ndarray:
    """Klamt surface averaging of raw segment charge densities over radius r_av."""
    r2 = seg_area_a2 / math.pi
    denom = r2 + r_av_a**2
    prefactor = r2 * r_av_a**2 / denom
    sq_norm = np.sum(seg_pos_a**2, axis=1)
    out = np.empty_like(sigma_raw)
    for start in range(0, len(sigma_raw), 256):
        block = seg_pos_a[start : start + 256]
        d2 = np.maximum(np.sum(block**2, axis=1)[:, None] + sq_norm[None, :] - 2.0 * block @ seg_pos_a.T, 0.0)
        weights = prefactor[None, :] * np.exp(-d2 / denom[None, :])
        out[start : start + 256] = (weights @ sigma_raw) / weights.sum(axis=1)
    return out


def _profile_on_vt2005_grid(sigma: np.ndarray, area_a2: np.ndarray) -> np.ndarray:
    """Bin segment areas onto the 51-point VT-2005 sigma grid (bin width 0.001 e/A^2)."""
    hist, _ = np.histogram(np.clip(sigma, -0.0255, 0.0255), bins=_SIGMA_EDGES, weights=area_a2)
    return hist


def _surface_area_split(sigma: np.ndarray, area_a2: np.ndarray) -> tuple[float, float, float]:
    """Split surface area into donor (sigma < -0.01), nonpolar, and acceptor (sigma > +0.01) parts."""
    hbd = float(area_a2[sigma < -0.01].sum())
    hba = float(area_a2[sigma > 0.01].sum())
    return hbd, float(area_a2.sum()) - hbd - hba, hba


_ORCACOSMO_DIR_CACHE: dict[str, tuple[tuple[tuple[str, int], ...], dict[str, list[dict[str, Any]]]]] = {}


def _extract_qc_level(method: str, body_qc_level: str = "") -> str:
    """Classify the solvation QC level token from line 1 or body markers of an .orcacosmo file (CPCM vs COSMO)."""
    upper = str(method or "").upper()
    if "CPCM" in upper:
        return "CPCM"
    if "COSMO" in upper:
        return "COSMO"
    body_up = str(body_qc_level or "").upper()
    if body_up in {"CPCM", "COSMO"}:
        return body_up
    return "UNKNOWN"


def _orca_entry_sort_key(entry: dict[str, Any]) -> tuple[int, int, int, int, str]:
    """Prefer uploaded > corrected charges > CPCM over COSMO > shallower non-cpp_reference path."""
    return (
        0 if entry.get("uploaded") else 1,
        0 if entry.get("charge_set") == "corrected" else 1,
        0 if entry.get("qc_level") == "CPCM" else (1 if entry.get("qc_level") == "COSMO" else 2),
        int(entry.get("depth", 0)),
        str(entry.get("label", "")),
    )


def _select_matching_orca_pair(
    solute_entries: Sequence[dict[str, Any]],
    water_entries: Sequence[dict[str, Any]],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str | None]:
    """Select solute and water .orcacosmo profiles with identical QC level (COSMO vs CPCM)."""
    if not solute_entries:
        return None, None, "No real ORCA .orcacosmo profile for this structure."
    if not water_entries:
        return None, None, "No real ORCA .orcacosmo profile for water, which is needed as the solvent."
    matched: list[tuple[tuple[Any, ...], dict[str, Any], dict[str, Any]]] = []
    for sol in solute_entries:
        for wat in water_entries:
            if sol["qc_level"] != "UNKNOWN" and sol["qc_level"] == wat["qc_level"]:
                pair_rank = (
                    0 if (sol.get("uploaded") or wat.get("uploaded")) else 1,
                    1 if (sol.get("from_gen_cache") or wat.get("from_gen_cache")) else 0,
                    0 if (sol.get("charge_set") == "corrected" and wat.get("charge_set") == "corrected") else 1,
                    _orca_entry_sort_key(sol),
                    _orca_entry_sort_key(wat),
                )
                matched.append((pair_rank, sol, wat))
    if matched:
        matched.sort(key=lambda item: item[0])
        return matched[0][1], matched[0][2], None
    sol_lvls = sorted({str(e["qc_level"]) for e in solute_entries})
    wat_lvls = sorted({str(e["qc_level"]) for e in water_entries})
    return (
        None,
        None,
        f"solute/water QC level mismatch (COSMO vs CPCM): solute={'/'.join(sol_lvls)}, water={'/'.join(wat_lvls)}.",
    )


def _select_matching_orca_ternary(
    cpa_entries: Sequence[dict[str, Any]],
    amide_entries: Sequence[dict[str, Any]],
    water_entries: Sequence[dict[str, Any]],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any] | None]:
    """Select CPA, amide, and water .orcacosmo files that share the same QC level (COSMO vs CPCM)."""
    if not cpa_entries or not amide_entries or not water_entries:
        return None, None, None
    matched: list[tuple[tuple[Any, ...], dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    for cpa in cpa_entries:
        for am in amide_entries:
            if cpa["qc_level"] == "UNKNOWN" or cpa["qc_level"] != am["qc_level"]:
                continue
            for wat in water_entries:
                if wat["qc_level"] != cpa["qc_level"]:
                    continue
                rank = (
                    0
                    if (
                        cpa.get("charge_set") == "corrected"
                        and am.get("charge_set") == "corrected"
                        and wat.get("charge_set") == "corrected"
                    )
                    else 1,
                    _orca_entry_sort_key(cpa),
                    _orca_entry_sort_key(am),
                    _orca_entry_sort_key(wat),
                )
                matched.append((rank, cpa, am, wat))
    if not matched:
        return None, None, None
    matched.sort(key=lambda item: item[0])
    return matched[0][1], matched[0][2], matched[0][3]


def _scan_orcacosmo_dir_entries(folder: Path, max_files: int = 2000) -> dict[str, list[dict[str, Any]]]:
    """Map canonical SMILES to all parsed .orcacosmo entries with QC level and charge metadata."""
    if not folder.is_dir():
        return {}
    resolved_key = str(folder.resolve())

    candidates: list[tuple[tuple[int, int, str], Path, int]] = []
    for path in folder.rglob("*.orcacosmo"):
        rel_parts = path.relative_to(folder).parts
        dir_parts = rel_parts[:-1]
        if any(part.startswith("OLD_") for part in dir_parts):
            continue
        try:
            mtime_ns = path.stat().st_mtime_ns
        except OSError:
            continue
        is_cpp_ref = 1 if "cpp_reference" in dir_parts else 0
        candidates.append(((is_cpp_ref, len(rel_parts), str(path)), path, mtime_ns))

    candidates.sort(key=lambda item: item[0])
    selected = candidates[:max_files]
    dir_sig = tuple((str(p), mt) for _, p, mt in selected)

    cached_entry = _ORCACOSMO_DIR_CACHE.get(resolved_key)
    if cached_entry is not None and cached_entry[0] == dir_sig:
        return {k: [dict(e) for e in v] for k, v in cached_entry[1].items()}

    found: dict[str, list[dict[str, Any]]] = {}
    flat_candidates: dict[str, list[tuple[str, dict[str, Any]]]] = {}

    def _insert_entry(target_smi: str, ent: dict[str, Any]) -> None:
        bucket = found.setdefault(target_smi, [])
        existing_idx = next(
            (i for i, e in enumerate(bucket) if e["qc_level"] == ent["qc_level"] and e["charge_set"] == ent["charge_set"]),
            None,
        )
        if existing_idx is None:
            bucket.append(dict(ent))
        elif _orca_entry_sort_key(ent) < _orca_entry_sort_key(bucket[existing_idx]):
            bucket[existing_idx] = dict(ent)

    for (_is_cpp, depth, _), path, _ in selected:
        try:
            parsed = _parse_orcacosmo_text(path.read_text(encoding="utf-8", errors="replace"))
        except (ValueError, IndexError, OSError):
            continue
        smiles = _smiles_from_orcacosmo_atoms(parsed["atoms"])
        if not smiles:
            continue
        qc_level = _extract_qc_level(parsed.get("method", ""), parsed.get("body_qc_level", ""))
        entry = {
            "path": path,
            "label": path.name,
            "qc_level": qc_level,
            "method": parsed.get("method", ""),
            "charge_set": parsed.get("charge_set", "uncorrected"),
            "depth": depth,
            "uploaded": False,
            "geometry_smiles": smiles,
        }
        parsed_mol = Chem.MolFromSmiles(smiles)
        req_ik_valid: str | None = None
        req_ik_parts: list[str] = []
        if parsed_mol is not None:
            ik_match = _ORCACOSMO_INCHIKEY_TOKEN_RE.search(path.stem.lower())
            if ik_match is not None:
                req_ik = ik_match.group(1)
                parsed_ik = (Chem.MolToInchiKey(parsed_mol) or "").strip().lower()
                r_parts = req_ik.split("-")
                p_parts = parsed_ik.split("-")
                if (
                    len(r_parts) == 3
                    and len(p_parts) == 3
                    and r_parts[0] == p_parts[0]
                    and r_parts[2] == p_parts[2]
                ):
                    req_ik_valid = req_ik
                    req_ik_parts = r_parts
                    entry["requested_inchikey"] = req_ik

        _insert_entry(smiles, entry)
        if parsed_mol is not None and not any(int(a.GetIsotope()) != 0 for a in parsed_mol.GetAtoms()):
            enant_smi: str | None = None
            allow_auto_flat = False
            try:
                stereo_infos = list(Chem.FindPotentialStereo(parsed_mol))
                tet_infos = [s for s in stereo_infos if s.type == Chem.StereoType.Atom_Tetrahedral]
                db_infos = [s for s in stereo_infos if s.type == Chem.StereoType.Bond_Double]
                other_infos = [
                    s
                    for s in stereo_infos
                    if s.type not in {Chem.StereoType.Atom_Tetrahedral, Chem.StereoType.Bond_Double}
                ]
                allow_auto_flat = len(tet_infos) <= 1 and not db_infos and not other_infos
                if (
                    tet_infos
                    and not other_infos
                    and all(s.specified == Chem.StereoSpecified.Specified for s in stereo_infos)
                ):
                    inv_mol = Chem.Mol(parsed_mol)
                    for s_info in tet_infos:
                        at = inv_mol.GetAtomWithIdx(int(s_info.centeredOn))
                        tag = at.GetChiralTag()
                        if tag == Chem.ChiralType.CHI_TETRAHEDRAL_CW:
                            at.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
                        elif tag == Chem.ChiralType.CHI_TETRAHEDRAL_CCW:
                            at.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
                    Chem.SanitizeMol(inv_mol)
                    cand_enant = Chem.MolToSmiles(inv_mol, canonical=True)
                    if cand_enant and cand_enant != smiles:
                        enant_smi = cand_enant
                        _insert_entry(enant_smi, entry)
            except Exception:
                enant_smi = None
                allow_auto_flat = False

            flat_smi = Chem.MolToSmiles(parsed_mol, canonical=True, isomericSmiles=False)
            if req_ik_valid is not None and not allow_auto_flat and flat_smi != smiles and req_ik_parts[1] == "uhfffaoysa":
                flat_entry = dict(entry)
                flat_entry["requested_flat_inchikey"] = req_ik_valid
                _insert_entry(flat_smi, flat_entry)

            if allow_auto_flat and flat_smi != smiles:
                stereo_class = min(smiles, enant_smi) if enant_smi else smiles
                flat_candidates.setdefault(flat_smi, []).append((stereo_class, entry))

    # Index stereo-unspecified (flat) single-stereocenter SMILES only when all profiles on disk share one enantiomer pair
    for flat_smi, items in flat_candidates.items():
        if flat_smi in found:
            continue
        if len({sc for sc, _ in items}) == 1:
            for _, ent in items:
                _insert_entry(flat_smi, ent)

    for smi in found:
        found[smi].sort(key=_orca_entry_sort_key)

    _ORCACOSMO_DIR_CACHE[resolved_key] = (dir_sig, {k: [dict(e) for e in v] for k, v in found.items()})
    return found


def resolve_orcacosmo_dir(orcacosmo_dir: Path | str | None = None) -> Path | None:
    """Locate an external ORCA .orcacosmo folder from explicit argument, VCW_ORCACOSMO_DIR, or local cache."""
    if orcacosmo_dir is not None:
        explicit = Path(orcacosmo_dir)
        return explicit.resolve() if explicit.is_dir() else None

    if "VCW_ORCACOSMO_DIR" in os.environ:
        raw_val = os.environ["VCW_ORCACOSMO_DIR"].strip()
        if not raw_val or raw_val.lower() in {"none", "off", "false", "0"}:
            return None
        candidate = Path(raw_val)
        return candidate.resolve() if candidate.is_dir() else None

    if os.environ.get("VCW_DISABLE_ORCA_AUTODETECT") == "1":
        return None

    if DEFAULT_USER_ORCACOSMO_DIR.is_dir() and any(DEFAULT_USER_ORCACOSMO_DIR.rglob("*.orcacosmo")):
        return DEFAULT_USER_ORCACOSMO_DIR.resolve()
    if DEFAULT_SANDBOX_ORCACOSMO_DIR.is_dir() and any(DEFAULT_SANDBOX_ORCACOSMO_DIR.rglob("*.orcacosmo")):
        return DEFAULT_SANDBOX_ORCACOSMO_DIR.resolve()
    if _should_include_generated_orca_cache(orcacosmo_dir) and any(
        DEFAULT_USER_ORCA_GENERATED_CACHE_DIR.rglob("*.orcacosmo")
    ):
        return DEFAULT_USER_ORCA_GENERATED_CACHE_DIR.resolve()
    return None


def _scan_orcacosmo_dir(folder: Path, max_files: int = 2000) -> dict[str, Path]:
    """Map canonical SMILES to the preferred .orcacosmo file under a folder, skipping OLD_ directories."""
    entries = _scan_orcacosmo_dir_entries(folder, max_files=max_files)
    return {smi: bucket[0]["path"] for smi, bucket in entries.items() if bucket}


def _lookup_orca_entries(
    orca_profiles: Mapping[str, Sequence[dict[str, Any]]],
    canonical_smiles: str,
    mol: Chem.Mol | None = None,
) -> list[dict[str, Any]]:
    """Resolve ORCA entries by canonical SMILES or exact requested_inchikey for partially specified stereoisomers."""
    direct = list(orca_profiles.get(canonical_smiles, ()))
    if direct:
        return direct
    if mol is None or not _has_unspecified_multi_stereo(mol):
        return []
    req_ik = (Chem.MolToInchiKey(mol) or "").strip().lower()
    if not req_ik:
        return []
    matched: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    for bucket in orca_profiles.values():
        for entry in bucket:
            if str(entry.get("requested_inchikey") or "").strip().lower() != req_ik:
                continue
            geom_smi = str(entry.get("geometry_smiles") or "")
            if not geom_smi or not _orca_geometry_matches_key(geom_smi, mol):
                continue
            p_key = str(entry.get("path") or "")
            if p_key and p_key not in seen_paths:
                seen_paths.add(p_key)
                matched.append(dict(entry))
    matched.sort(key=_orca_entry_sort_key)
    return matched


def probe_orcacosmo_status(orcacosmo_dir: Path | str | None = None) -> dict[str, Any]:
    """Check external .orcacosmo directory and water solvent availability without running COSMO-RS."""
    folder = resolve_orcacosmo_dir(orcacosmo_dir)
    merged: dict[str, list[dict[str, Any]]] = {}
    if folder is not None:
        for k_smi, v_list in _scan_orcacosmo_dir_entries(folder).items():
            merged[k_smi] = list(v_list)
    if _should_include_generated_orca_cache(orcacosmo_dir) and (
        folder is None or folder.resolve() != DEFAULT_USER_ORCA_GENERATED_CACHE_DIR.resolve()
    ):
        for gen_smi, gen_list in _scan_orcacosmo_dir_entries(DEFAULT_USER_ORCA_GENERATED_CACHE_DIR).items():
            if gen_smi not in merged:
                merged[gen_smi] = list(gen_list)
            else:
                merged[gen_smi].extend(gen_list)
                merged[gen_smi].sort(key=_orca_entry_sort_key)
        if folder is None and merged:
            folder = DEFAULT_USER_ORCA_GENERATED_CACHE_DIR.resolve()

    if folder is None or not merged:
        return {
            "orcacosmo_available": False,
            "orcacosmo_dir": str(folder) if folder is not None else None,
            "water_orcacosmo_available": False,
            "water_orcacosmo_path": None,
            "profile_count": 0,
            "available_smiles": [],
        }

    water_entries = merged.get("O", [])
    water_path = water_entries[0]["path"] if water_entries else None
    return {
        "orcacosmo_available": len(merged) > 0,
        "orcacosmo_dir": str(folder),
        "water_orcacosmo_available": water_path is not None,
        "water_orcacosmo_path": str(water_path) if water_path is not None else None,
        "profile_count": len(merged),
        "available_smiles": sorted(merged.keys()),
    }


def _load_opencosmors_engine() -> tuple[Any, Any] | None:
    """Probe opencosmorspy at runtime so newly installed wheels are picked up without server restart."""
    try:
        importlib.invalidate_caches()
        if importlib.util.find_spec("opencosmorspy") is None:
            return None
        cosmors_mod = importlib.import_module("opencosmorspy.cosmors")
        param_mod = importlib.import_module("opencosmorspy.parameterization")
        return cosmors_mod.COSMORS, param_mod.openCOSMORS24a
    except Exception:
        return None


_OPENCOSMORS_BIN_CACHE: dict[tuple[Any, ...], dict[str, float]] = {}
_OPENCOSMORS_MULTI_CACHE: dict[tuple[Any, ...], np.ndarray] = {}
_OPENCOSMORS_CACHE_MAX = 1024


def _orca_file_sig(path: Path) -> tuple[str, int, int] | None:
    """Return an (abs_path, mtime_ns, size) cache signature for an .orcacosmo file."""
    try:
        st = path.stat()
        return (str(path.resolve()), int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return None


def _opencosmors_ln_gamma(
    engine: tuple[Any, Any], solute_path: Path, water_path: Path, temps_k: Sequence[float], x_solute: float
) -> dict[str, float]:
    """openCOSMORS24a ln(gamma) of the solute in water, pure-component reference state."""
    import warnings

    cosmors_cls, param_fn = engine
    sig_sol = _orca_file_sig(solute_path)
    sig_wat = _orca_file_sig(water_path)
    cache_key: tuple[Any, ...] | None = None
    if sig_sol is not None and sig_wat is not None:
        cache_key = (
            id(cosmors_cls),
            id(param_fn),
            sig_sol,
            sig_wat,
            tuple(round(float(t), 4) for t in temps_k),
            round(float(x_solute), 8),
        )
        cached = _OPENCOSMORS_BIN_CACHE.get(cache_key)
        if cached is not None:
            return dict(cached)

    crs = cosmors_cls(param_fn())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        crs.add_molecule([str(solute_path)])
        crs.add_molecule([str(water_path)])
        for temp in temps_k:
            crs.add_job(np.array([x_solute, 1.0 - x_solute]), float(temp), refst="pure_component")
        out = crs.calculate()
    res: dict[str, float] = {}
    for i, t in enumerate(temps_k):
        val = float(out["tot"]["lng"][i, 0])
        if not math.isfinite(val):
            raise ValueError(f"Non-finite openCOSMO-RS ln(gamma) at {float(t):.2f} K.")
        res[f"{float(t):.2f}"] = round(val, 6)
    if cache_key is not None:
        if len(_OPENCOSMORS_BIN_CACHE) >= _OPENCOSMORS_CACHE_MAX:
            _OPENCOSMORS_BIN_CACHE.pop(next(iter(_OPENCOSMORS_BIN_CACHE)))
        _OPENCOSMORS_BIN_CACHE[cache_key] = dict(res)
    return res


def _opencosmors_multicomponent_ln_gamma(
    engine: tuple[Any, Any],
    profile_paths: Sequence[Path],
    mole_fractions: Sequence[float],
    temp_k: float,
) -> np.ndarray:
    """openCOSMORS24a ln(gamma) vector for an arbitrary N-component liquid mixture at temp_k."""
    import warnings

    cosmors_cls, param_fn = engine
    sigs = tuple(_orca_file_sig(p) for p in profile_paths)
    cache_key: tuple[Any, ...] | None = None
    if all(s is not None for s in sigs):
        cache_key = (
            id(cosmors_cls),
            id(param_fn),
            sigs,
            tuple(round(float(x), 8) for x in mole_fractions),
            round(float(temp_k), 4),
        )
        cached = _OPENCOSMORS_MULTI_CACHE.get(cache_key)
        if cached is not None:
            return cached.copy()

    crs = cosmors_cls(param_fn())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for p in profile_paths:
            crs.add_molecule([str(p)])
        crs.add_job(np.asarray(mole_fractions, dtype=float), float(temp_k), refst="pure_component")
        out = crs.calculate()
    arr = np.asarray(out["tot"]["lng"][0], dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite openCOSMO-RS mixture ln(gamma) at {float(temp_k):.2f} K.")
    if cache_key is not None:
        if len(_OPENCOSMORS_MULTI_CACHE) >= _OPENCOSMORS_CACHE_MAX:
            _OPENCOSMORS_MULTI_CACHE.pop(next(iter(_OPENCOSMORS_MULTI_CACHE)))
        _OPENCOSMORS_MULTI_CACHE[cache_key] = arr.copy()
    return arr


_AMIDE_MODULATOR_SMARTS = Chem.MolFromSmarts("[CX3](=O)[NX3]")


def _evaluate_ternary_cocktails(
    candidates: Sequence[dict[str, Any]],
    vt_profiles_by_smiles: dict[str, cosmo_sac.SigmaProfile],
    water_vt: cosmo_sac.SigmaProfile | None,
    orca_profiles: dict[str, list[dict[str, Any]]],
    water_orca_entries: Sequence[dict[str, Any]],
    engine: tuple[Any, Any] | None,
    cpa_wt_pct: float = 30.0,
    amide_wt_pct: float = 20.0,
    temp_k: float = 253.15,
    max_pairs: int | None = None,
    warnings_out: list[str] | None = None,
) -> tuple[list[dict[str, Any]], int, bool]:
    """Evaluate ternary [penetrating CPA + amide modulator + water] thermodynamics at sub-zero cocktail wt%."""
    from vcw.stage1_curation import normalize_dipolar_sulfoxides

    water_wt_pct = round(100.0 - float(cpa_wt_pct) - float(amide_wt_pct), 4)
    if water_wt_pct <= 1.0:
        return [], 0, False

    pen_solutes: list[tuple[str, str, float]] = []
    amide_solutes: list[tuple[str, str, float]] = []
    seen_pen: set[str] = set()
    seen_am: set[str] = set()

    for cand in candidates:
        role = str(cand.get("cryo_role") or "penetrating_solute")
        if role == "extracellular_protectant":
            continue
        raw_smi = str(cand.get("canonical_smiles") or cand.get("smiles") or "").strip()
        name = str(cand.get("chemical_name") or cand.get("catalog_id") or raw_smi).strip()
        mol = Chem.MolFromSmiles(raw_smi) if raw_smi else None
        if mol is None:
            continue
        mol = normalize_dipolar_sulfoxides(mol)
        can_smi = Chem.MolToSmiles(mol, canonical=True)
        mw = float(Descriptors.MolWt(mol))
        if _AMIDE_MODULATOR_SMARTS is not None and mol.HasSubstructMatch(_AMIDE_MODULATOR_SMARTS):
            if can_smi not in seen_am:
                seen_am.add(can_smi)
                amide_solutes.append((name, can_smi, mw))
        else:
            if can_smi not in seen_pen:
                seen_pen.add(can_smi)
                pen_solutes.append((name, can_smi, mw))

    if not pen_solutes or not amide_solutes:
        return [], 0, False

    candidate_pairs: list[tuple[int, tuple[str, str, float], tuple[str, str, float]]] = []
    for pen_item in pen_solutes:
        for am_item in amide_solutes:
            has_vt = (
                water_vt is not None
                and pen_item[1] in vt_profiles_by_smiles
                and am_item[1] in vt_profiles_by_smiles
            )
            ocrs_match = (
                _select_matching_orca_ternary(
                    orca_profiles.get(pen_item[1], ()),
                    orca_profiles.get(am_item[1], ()),
                    water_orca_entries,
                )
                if engine is not None
                else (None, None, None)
            )
            has_orca = ocrs_match[0] is not None
            priority = 0 if (has_vt and has_orca) else (1 if has_vt else (2 if has_orca else 3))
            candidate_pairs.append((priority, pen_item, am_item))
    candidate_pairs.sort(key=lambda item: item[0])

    total_possible = len(candidate_pairs)
    eval_slice = candidate_pairs[:max_pairs] if max_pairs is not None else candidate_pairs
    truncated = len(eval_slice) < total_possible

    water_mw = 18.01528
    # Batch openCOSMO-RS ternary + reference binary evaluations per QC level so each .orcacosmo file parses once
    crs_ternary_results: dict[int, tuple[float, float, float, float, float, float]] = {}
    if engine is not None:
        import warnings

        crs_groups: dict[str, list[tuple[int, str, str, Path, Path, Path, np.ndarray, np.ndarray]]] = {}
        for pair_idx, (_prio, (c_nm, cpa_smi, cpa_mw), (a_nm, am_smi, am_mw)) in enumerate(eval_slice, start=1):
            cpa_mol = Chem.MolFromSmiles(cpa_smi)
            am_mol = Chem.MolFromSmiles(am_smi)
            m_cpa, m_am, m_wat = _select_matching_orca_ternary(
                _lookup_orca_entries(orca_profiles, cpa_smi, cpa_mol),
                _lookup_orca_entries(orca_profiles, am_smi, am_mol),
                water_orca_entries,
            )
            if m_cpa is None or m_am is None or m_wat is None:
                continue
            n_vec = np.array([cpa_wt_pct / cpa_mw, amide_wt_pct / am_mw, water_wt_pct / water_mw], dtype=float)
            x_vec = n_vec / float(n_vec.sum())
            n_bin = np.array([cpa_wt_pct / cpa_mw, water_wt_pct / water_mw], dtype=float)
            x_bin = n_bin / float(n_bin.sum())
            qc_key = str(m_cpa.get("qc_level") or "UNKNOWN")
            crs_groups.setdefault(qc_key, []).append(
                (pair_idx, c_nm, a_nm, Path(m_cpa["path"]), Path(m_am["path"]), Path(m_wat["path"]), x_vec, x_bin)
            )

        cosmors_cls, param_fn = engine
        for _qc_key, items in crs_groups.items():
            uncached_items: list[tuple[int, str, str, Path, Path, Path, np.ndarray, np.ndarray]] = []
            for item in items:
                pair_idx, _cn, _an, p_cpa, p_am, p_wat, x_vec, x_bin = item
                t_sigs = (_orca_file_sig(p_cpa), _orca_file_sig(p_am), _orca_file_sig(p_wat))
                b_sigs = (t_sigs[0], t_sigs[2])
                t_ck = (
                    (id(cosmors_cls), id(param_fn), t_sigs, tuple(round(float(x), 8) for x in x_vec), round(float(temp_k), 4))
                    if all(s is not None for s in t_sigs)
                    else None
                )
                b_ck = (
                    (id(cosmors_cls), id(param_fn), b_sigs, tuple(round(float(x), 8) for x in x_bin), round(float(temp_k), 4))
                    if all(s is not None for s in b_sigs)
                    else None
                )
                t_hit = _OPENCOSMORS_MULTI_CACHE.get(t_ck) if t_ck is not None else None
                b_hit = _OPENCOSMORS_MULTI_CACHE.get(b_ck) if b_ck is not None else None
                if t_hit is not None and b_hit is not None:
                    lt_cpa, lt_am, lt_w = float(t_hit[0]), float(t_hit[1]), float(t_hit[2])
                    lb_cpa = float(b_hit[0])
                    crs_ternary_results[pair_idx] = (
                        round(lt_cpa, 6),
                        round(lt_am, 6),
                        round(lt_w, 6),
                        round(float(x_vec[2] * math.exp(lt_w)), 6),
                        round(float(x_vec[0] * lt_cpa + x_vec[1] * lt_am + x_vec[2] * lt_w), 6),
                        round(lt_cpa - lb_cpa, 6),
                    )
                else:
                    uncached_items.append(item)

            if not uncached_items:
                continue

            unique_paths: list[Path] = []
            path_to_idx: dict[str, int] = {}
            for _, _cn, _an, p_cpa, p_am, p_wat, _, _ in uncached_items:
                for p in (p_cpa, p_am, p_wat):
                    p_str = str(p)
                    if p_str not in path_to_idx:
                        path_to_idx[p_str] = len(unique_paths)
                        unique_paths.append(p)
            n_mol = len(unique_paths)
            try:
                crs = cosmors_cls(param_fn())
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    for p in unique_paths:
                        crs.add_molecule([str(p)])
                    tern_job_meta: list[
                        tuple[int, int, int, int, Path, Path, Path, np.ndarray, np.ndarray, tuple[str, str, float]]
                    ] = []
                    bin_job_idx: dict[tuple[str, str, float], int] = {}
                    job_counter = 0
                    for pair_idx, _cn, _an, p_cpa, p_am, p_wat, x_vec, x_bin in uncached_items:
                        i_cpa = path_to_idx[str(p_cpa)]
                        i_am = path_to_idx[str(p_am)]
                        i_wat = path_to_idx[str(p_wat)]
                        x_t_pad = np.zeros(n_mol, dtype=float)
                        x_t_pad[i_cpa] += float(x_vec[0])
                        x_t_pad[i_am] += float(x_vec[1])
                        x_t_pad[i_wat] += float(x_vec[2])
                        crs.add_job(x_t_pad, float(temp_k), refst="pure_component")
                        t_job_i = job_counter
                        job_counter += 1

                        b_key = (str(p_cpa), str(p_wat), round(float(x_bin[0]), 10))
                        if b_key not in bin_job_idx:
                            x_b_pad = np.zeros(n_mol, dtype=float)
                            x_b_pad[i_cpa] += float(x_bin[0])
                            x_b_pad[i_wat] += float(x_bin[1])
                            crs.add_job(x_b_pad, float(temp_k), refst="pure_component")
                            bin_job_idx[b_key] = job_counter
                            job_counter += 1
                        tern_job_meta.append(
                            (pair_idx, t_job_i, i_cpa, i_am, p_cpa, p_am, p_wat, x_vec, x_bin, b_key)
                        )
                    out = crs.calculate()
                lng_mat = np.asarray(out["tot"]["lng"], dtype=float)
                for pair_idx, t_job_i, i_cpa, i_am, p_cpa, p_am, p_wat, x_vec, x_bin, b_key in tern_job_meta:
                    i_wat = path_to_idx[b_key[1]]
                    b_job_i = bin_job_idx[b_key]
                    lt_cpa = float(lng_mat[t_job_i, i_cpa])
                    lt_am = float(lng_mat[t_job_i, i_am])
                    lt_w = float(lng_mat[t_job_i, i_wat])
                    lb_cpa = float(lng_mat[b_job_i, i_cpa])
                    lb_w = float(lng_mat[b_job_i, i_wat])
                    if not (
                        math.isfinite(lt_cpa)
                        and math.isfinite(lt_am)
                        and math.isfinite(lt_w)
                        and math.isfinite(lb_cpa)
                        and math.isfinite(lb_w)
                    ):
                        raise ValueError("Non-finite openCOSMO-RS ternary activity coefficient.")
                    t_sigs = (_orca_file_sig(p_cpa), _orca_file_sig(p_am), _orca_file_sig(p_wat))
                    if all(s is not None for s in t_sigs):
                        t_ck = (
                            id(cosmors_cls),
                            id(param_fn),
                            t_sigs,
                            tuple(round(float(x), 8) for x in x_vec),
                            round(float(temp_k), 4),
                        )
                        if len(_OPENCOSMORS_MULTI_CACHE) >= _OPENCOSMORS_CACHE_MAX:
                            _OPENCOSMORS_MULTI_CACHE.pop(next(iter(_OPENCOSMORS_MULTI_CACHE)))
                        _OPENCOSMORS_MULTI_CACHE[t_ck] = np.array([lt_cpa, lt_am, lt_w], dtype=float)
                        b_ck = (
                            id(cosmors_cls),
                            id(param_fn),
                            (t_sigs[0], t_sigs[2]),
                            tuple(round(float(x), 8) for x in x_bin),
                            round(float(temp_k), 4),
                        )
                        if len(_OPENCOSMORS_MULTI_CACHE) >= _OPENCOSMORS_CACHE_MAX:
                            _OPENCOSMORS_MULTI_CACHE.pop(next(iter(_OPENCOSMORS_MULTI_CACHE)))
                        _OPENCOSMORS_MULTI_CACHE[b_ck] = np.array([lb_cpa, lb_w], dtype=float)
                    crs_ternary_results[pair_idx] = (
                        round(lt_cpa, 6),
                        round(lt_am, 6),
                        round(lt_w, 6),
                        round(float(x_vec[2] * math.exp(lt_w)), 6),
                        round(float(x_vec[0] * lt_cpa + x_vec[1] * lt_am + x_vec[2] * lt_w), 6),
                        round(lt_cpa - lb_cpa, 6),
                    )
            except Exception:
                for pair_idx, c_nm, a_nm, p_cpa, p_am, p_wat, x_vec, x_bin in uncached_items:
                    try:
                        lng_t_crs = _opencosmors_multicomponent_ln_gamma(engine, [p_cpa, p_am, p_wat], x_vec, temp_k)
                        lng_b_crs = _opencosmors_multicomponent_ln_gamma(engine, [p_cpa, p_wat], x_bin, temp_k)
                        crs_ternary_results[pair_idx] = (
                            round(float(lng_t_crs[0]), 6),
                            round(float(lng_t_crs[1]), 6),
                            round(float(lng_t_crs[2]), 6),
                            round(float(x_vec[2] * math.exp(float(lng_t_crs[2]))), 6),
                            round(float(np.dot(x_vec, lng_t_crs)), 6),
                            round(float(lng_t_crs[0] - lng_b_crs[0]), 6),
                        )
                    except Exception as exc:
                        if warnings_out is not None:
                            warnings_out.append(
                                f"openCOSMO-RS ternary calculation failed for {c_nm} + {a_nm}: "
                                f"{_sanitize_stage2_text(str(exc))}"
                            )
                        continue

    results: list[dict[str, Any]] = []

    for pair_idx, (_prio, (cpa_name, cpa_smi, cpa_mw), (am_name, am_smi, am_mw)) in enumerate(
        eval_slice, start=1
    ):
        n_vec = np.array([cpa_wt_pct / cpa_mw, amide_wt_pct / am_mw, water_wt_pct / water_mw], dtype=float)
        x_vec = n_vec / float(n_vec.sum())

        # Reference binary: amide-free solution at the same CPA:water molar ratio
        n_bin = np.array([cpa_wt_pct / cpa_mw, water_wt_pct / water_mw], dtype=float)
        x_bin = n_bin / float(n_bin.sum())

        sac_cpa = vt_profiles_by_smiles.get(cpa_smi)
        sac_am = vt_profiles_by_smiles.get(am_smi)
        sac_lng_cpa = sac_lng_am = sac_lng_w = sac_aw = sac_ge = sac_delta = None
        sac_engine_tag: str | None = None
        if sac_cpa is not None and sac_am is not None and water_vt is not None:
            lng_t = cosmo_sac.ln_gamma(temp_k, x_vec, [sac_cpa, sac_am, water_vt])
            lng_b = cosmo_sac.ln_gamma(temp_k, x_bin, [sac_cpa, water_vt])
            sac_lng_cpa = round(float(lng_t[0]), 6)
            sac_lng_am = round(float(lng_t[1]), 6)
            sac_lng_w = round(float(lng_t[2]), 6)
            sac_aw = round(float(x_vec[2] * math.exp(float(lng_t[2]))), 6)
            sac_ge = round(float(np.dot(x_vec, lng_t)), 6)
            sac_delta = round(float(lng_t[0] - lng_b[0]), 6)
            uses_ud = sac_cpa.database == "ud_2017" or sac_am.database == "ud_2017"
            sac_engine_tag = "cosmo_sac_ud2017" if uses_ud else "cosmo_sac_vt2005"

        crs_lng_cpa = crs_lng_am = crs_lng_w = crs_aw = crs_ge = crs_delta = None
        if pair_idx in crs_ternary_results:
            crs_lng_cpa, crs_lng_am, crs_lng_w, crs_aw, crs_ge, crs_delta = crs_ternary_results[pair_idx]

        # Keep ternary rankings on one consistent engine (COSMO-SAC primary, openCOSMO-RS when COSMO-SAC absent)
        if sac_lng_cpa is not None and sac_engine_tag is not None:
            status = sac_engine_tag
            row_engine: str | None = sac_engine_tag
            h_cpa, h_am, h_w, h_aw, h_ge, h_delta = (
                sac_lng_cpa,
                sac_lng_am,
                sac_lng_w,
                sac_aw,
                sac_ge,
                sac_delta,
            )
            reason = None
        elif crs_lng_cpa is not None:
            status = "opencosmors_orca"
            row_engine = "opencosmors_orca"
            h_cpa, h_am, h_w, h_aw, h_ge, h_delta = (
                crs_lng_cpa,
                crs_lng_am,
                crs_lng_w,
                crs_aw,
                crs_ge,
                crs_delta,
            )
            reason = None
        else:
            status = "pending_external_qc"
            row_engine = None
            h_cpa = h_am = h_w = h_aw = h_ge = h_delta = None
            reason = "Ternary activity coefficients require QC-consistent quantum sigma profiles for CPA, amide, and water."

        rec = TernaryCocktailRecord(
            cocktail_id=f"TERN_{pair_idx:03d}",
            penetrating_cpa_name=cpa_name,
            penetrating_cpa_smiles=cpa_smi,
            amide_modulator_name=am_name,
            amide_modulator_smiles=am_smi,
            penetrating_cpa_wt_pct=round(float(cpa_wt_pct), 1),
            amide_modulator_wt_pct=round(float(amide_wt_pct), 1),
            water_wt_pct=round(water_wt_pct, 1),
            mole_fractions=[round(float(v), 5) for v in x_vec],
            status=status,  # type: ignore[arg-type]
            provenance=status,  # type: ignore[arg-type]
            engine=row_engine,  # type: ignore[arg-type]
            ln_gamma_cpa_253k=h_cpa,
            ln_gamma_amide_253k=h_am,
            ln_gamma_water_253k=h_w,
            water_activity_253k=h_aw,
            excess_gibbs_ge_rt_253k=h_ge,
            synergy_delta_lng_cpa_253k=h_delta,
            cosmo_sac_ln_gamma_cpa_253k=sac_lng_cpa,
            cosmo_sac_ln_gamma_amide_253k=sac_lng_am,
            cosmo_sac_water_activity_253k=sac_aw,
            cosmo_sac_ge_rt_253k=sac_ge,
            cosmo_sac_synergy_delta_lng_cpa_253k=sac_delta,
            opencosmors_ln_gamma_cpa_253k=crs_lng_cpa,
            opencosmors_ln_gamma_amide_253k=crs_lng_am,
            opencosmors_water_activity_253k=crs_aw,
            opencosmors_ge_rt_253k=crs_ge,
            opencosmors_synergy_delta_lng_cpa_253k=crs_delta,
            reason=reason,
        )
        results.append(rec.model_dump(mode="json"))

    engine_order = {"cosmo_sac_vt2005": 0, "cosmo_sac_ud2017": 0, "opencosmors_orca": 1, "pending_external_qc": 2}
    results.sort(
        key=lambda item: (
            engine_order.get(str(item["status"]), 2),
            float(item["excess_gibbs_ge_rt_253k"]) if item["excess_gibbs_ge_rt_253k"] is not None else 999.0,
        )
    )
    return results, total_possible, truncated


# Standard openCOSMO-RS (openCOSMORS24a / TUHH ConformerGenerator cpcm_radii.inp) atomic CPCM radii in Angstrom
_OPENCOSMORS_CPCM_RADII_A: dict[int, float] = {
    1: 1.30,
    5: 2.048,
    6: 2.00,
    7: 1.83,
    8: 1.72,
    9: 1.72,
    14: 2.20,
    15: 2.106,
    16: 2.16,
    17: 2.05,
    35: 2.16,
    53: 2.32,
}
# 0.01 A^2 segment cutoff area converted to Bohr^2 (matches TUHH water.orcacosmo reference)
_OPENCOSMORS_CUT_AREA_BOHR2 = 0.035710648


def build_orca_command(orca_binary: str, input_filename: str) -> list[str]:
    """Argument list for an ORCA run (no shell; the input file sits in the working directory)."""
    return [str(orca_binary), str(input_filename)]


def _assemble_orcacosmo_from_orca_run(
    stem: str,
    inp_text: str,
    log_text: str,
    cpcm_path: Path,
    cpcm_corr_path: Path | None = None,
) -> str | None:
    """Assemble a TUHH openCOSMO-RS .orcacosmo file from native ORCA 6 stdout and .cpcm output.

    ORCA 6 executes a single-point BP86/def2-TZVPD CPCM TightSCF calculation on an RDKit
    ETKDGv3 conformer minimized with MMFF94 (or UFF fallback), without a DFT geometry
    optimization step. Line 1 writes the DFT_CPCM_BP86_def2-TZVP+def2-TZVPD_SP header token
    required by opencosmorspy's openCOSMORS24a parameterization parser.
    """
    from rdkit.Chem import rdDetermineBonds

    if "****ORCA TERMINATED NORMALLY****" not in log_text:
        return None
    energy_line = ""
    dipole_xyz: str | None = None
    au_dipole: tuple[float, float, float] | None = None
    for line in log_text.splitlines():
        if re.search(r"FINAL\s+SINGLE\s+POINT\s+ENERGY\s+[-+]?\d", line):
            energy_line = line.strip()
        stripped = line.strip()
        if stripped.startswith("x,y,z [Debye]:"):
            toks = stripped.split()
            if len(toks) >= 3:
                dipole_xyz = " ".join(toks[-3:])
        elif stripped.startswith("Total Dipole Moment") and ":" in stripped:
            toks = stripped.split(":", 1)[1].split()
            if len(toks) >= 3:
                try:
                    au_dipole = (float(toks[0]), float(toks[1]), float(toks[2]))
                except ValueError:
                    pass
    if not energy_line:
        return None
    if dipole_xyz is None and au_dipole is not None:
        debye_per_au = 2.541746473
        dipole_xyz = f"{au_dipole[0] * debye_per_au:.6f} {au_dipole[1] * debye_per_au:.6f} {au_dipole[2] * debye_per_au:.6f}"

    xyz_atoms: list[tuple[str, float, float, float]] = []
    net_charge = 0
    in_xyz = False
    for raw_line in inp_text.splitlines():
        s = raw_line.strip()
        if s.startswith("* xyz "):
            hdr = s.split()
            if len(hdr) >= 3:
                try:
                    net_charge = int(hdr[2])
                except ValueError:
                    net_charge = 0
            in_xyz = True
            continue
        if in_xyz:
            if s == "*":
                break
            parts = s.split()
            if len(parts) >= 4:
                xyz_atoms.append((parts[0], float(parts[1]), float(parts[2]), float(parts[3])))
    if not xyz_atoms or not cpcm_path.is_file():
        return None

    cpcm_text = cpcm_path.read_text(encoding="utf-8", errors="replace").strip()
    if "SURFACE POINTS" not in cpcm_text:
        return None

    sep = "#" * 50
    # ORCA 6 ran single-point BP86/def2-TZVPD CPCM TightSCF on an MMFF94/UFF-minimized ETKDGv3 conformer;
    # write the DFT_CPCM_BP86_def2-TZVP+def2-TZVPD_SP method header required by openCOSMORS24a.
    blocks: list[str] = [
        f"{stem} : DFT_CPCM_BP86_def2-TZVP+def2-TZVPD_SP",
        "",
        sep,
        "#ENERGY",
        energy_line,
    ]
    if dipole_xyz is not None:
        blocks.extend(["", sep, "#DIPOLE MOMENT (Debye)", dipole_xyz])

    blocks.extend(["", sep, "#XYZ_FILE", str(len(xyz_atoms)), "energy: 0.0000000000000000"])
    for sym, x_val, y_val, z_val in xyz_atoms:
        blocks.append(f"{sym}  {x_val:.16f}  {y_val:.16f}  {z_val:.16f}")

    blocks.extend(["", sep, "#COSMO", cpcm_text])
    if cpcm_corr_path is not None and cpcm_corr_path.is_file():
        corr_text = cpcm_corr_path.read_text(encoding="utf-8", errors="replace").strip()
        if corr_text:
            blocks.extend(["", sep, "#CPCM_corrected", corr_text])

    xyz_block = f"{len(xyz_atoms)}\n\n" + "\n".join(
        f"{el} {x_v:.8f} {y_v:.8f} {z_v:.8f}" for el, x_v, y_v, z_v in xyz_atoms
    )
    mol_3d = Chem.MolFromXYZBlock(xyz_block)
    if mol_3d is not None:
        try:
            rdDetermineBonds.DetermineBonds(mol_3d, charge=net_charge)
        except Exception:
            pt = Chem.GetPeriodicTable()
            dmat = Chem.Get3DDistanceMatrix(mol_3d)
            rw = Chem.RWMol(mol_3d)
            for i_at in range(rw.GetNumAtoms()):
                rc_i = pt.GetRcovalent(rw.GetAtomWithIdx(i_at).GetAtomicNum()) * 1.3
                for j_at in range(i_at + 1, rw.GetNumAtoms()):
                    rc_j = pt.GetRcovalent(rw.GetAtomWithIdx(j_at).GetAtomicNum()) * 1.3
                    if dmat[i_at, j_at] <= rc_i + rc_j and rw.GetBondBetweenAtoms(i_at, j_at) is None:
                        rw.AddBond(i_at, j_at, Chem.BondType.SINGLE)
            mol_3d = rw.GetMol()
        adj = Chem.rdmolops.GetAdjacencyMatrix(mol_3d, useBO=True)
        blocks.extend(["", sep, "#ADJACENCY_MATRIX"])
        for row_idx in range(adj.shape[0]):
            blocks.append("".join(f"{int(v):4d}" for v in adj[row_idx, :]))

    return "\n".join(blocks) + "\n"


def _run_orca_for_profile(orca_binary: str, inp_filename: str, inp_text: str, out_dir: Path, timeout_s: int = 3600) -> Path | None:
    """Run local ORCA 6 on an exported CPCM deck and assemble the resulting .orcacosmo file."""
    with tempfile.TemporaryDirectory(prefix="vcw_orca_") as tmp:
        tmp_path = Path(tmp)
        (tmp_path / inp_filename).write_text(inp_text, encoding="utf-8")
        completed = subprocess.run(
            build_orca_command(orca_binary, inp_filename),
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            shell=False,
        )
        if completed.returncode != 0:
            return None
        produced = sorted(tmp_path.glob("*.orcacosmo"))
        if not produced:
            stem = Path(inp_filename).stem
            cpcm_candidates = [tmp_path / f"{stem}.cpcm", *sorted(tmp_path.glob("*.cpcm"))]
            cpcm_file = next((p for p in cpcm_candidates if p.is_file()), None)
            if cpcm_file is not None:
                corr_file = cpcm_file.with_suffix(".cpcm_corr")
                assembled = _assemble_orcacosmo_from_orca_run(
                    stem=stem,
                    inp_text=inp_text,
                    log_text=f"{completed.stdout}\n{completed.stderr}",
                    cpcm_path=cpcm_file,
                    cpcm_corr_path=corr_file if corr_file.is_file() else None,
                )
                if assembled is not None:
                    out_orca = tmp_path / f"{stem}.orcacosmo"
                    out_orca.write_text(assembled, encoding="utf-8")
                    produced = [out_orca]
        if not produced:
            return None
        target = out_dir / produced[0].name
        shutil.copyfile(produced[0], target)
        return target


def _build_orca6_cpcm_input(catalog_id: str, chemical_name: str, canonical_smiles: str) -> tuple[str, str]:
    """Build an ORCA 6 single-point BP86/def2-TZVPD CPCM TightSCF deck on an MMFF94/UFF-minimized ETKDGv3 conformer.

    The filename embeds the lowercase 27-character InChIKey alongside the sanitized catalog slug so
    different catalogs sharing generic IDs (such as ROW_0001 or CAND_001) never collide in the local
    ORCA cache. Assembled .orcacosmo outputs write the DFT_CPCM_BP86_def2-TZVP+def2-TZVPD_SP header
    required by openCOSMORS24a.
    """
    from vcw.stage1_curation import normalize_dipolar_sulfoxides

    safe_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", catalog_id.strip()).strip("_").lower() or "solute"

    mol = Chem.MolFromSmiles(canonical_smiles)
    if mol is not None:
        mol = normalize_dipolar_sulfoxides(mol)
    ik_token = (Chem.MolToInchiKey(mol) or "").strip().lower() if mol is not None else ""
    filename = (
        f"{safe_slug}_{ik_token}_orca6_cpcm.inp"
        if re.fullmatch(r"[a-z]{14}-[a-z]{10}-[a-z]", ik_token)
        else f"{safe_slug}_orca6_cpcm.inp"
    )
    coord_lines: list[str] = []
    radii_lines: list[str] = []
    net_charge = 0
    multiplicity = 1
    if mol is not None:
        net_charge = int(Chem.GetFormalCharge(mol))
        multiplicity = sum(int(a.GetNumRadicalElectrons()) for a in mol.GetAtoms()) + 1
        mol_3d = Chem.AddHs(mol)
        present_z = sorted({int(a.GetAtomicNum()) for a in mol_3d.GetAtoms()})
        for z_num in present_z:
            if z_num in _OPENCOSMORS_CPCM_RADII_A:
                radii_lines.append(f"  radius[{z_num}]  {_OPENCOSMORS_CPCM_RADII_A[z_num]}")
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        if AllChem.EmbedMolecule(mol_3d, params) != 0:
            params.useRandomCoords = True
            AllChem.EmbedMolecule(mol_3d, params)
        props = AllChem.MMFFGetMoleculeProperties(mol_3d, mmffVariant="MMFF94")
        ff = AllChem.MMFFGetMoleculeForceField(mol_3d, props) if props is not None else AllChem.UFFGetMoleculeForceField(mol_3d)
        if ff is not None:
            ff.Minimize(maxIts=300)
        conf = mol_3d.GetConformer()
        for atom_idx in range(mol_3d.GetNumAtoms()):
            sym = mol_3d.GetAtomWithIdx(atom_idx).GetSymbol()
            pos = conf.GetAtomPosition(atom_idx)
            coord_lines.append(f"  {sym:<2s}  {pos.x:12.6f}  {pos.y:12.6f}  {pos.z:12.6f}")

    deck = "\n".join(
        [
            "# Virtual Cryoprotectant Workspace: ORCA 6 CPCM input (openCOSMORS24a radii)",
            f"# Compound: {chemical_name} ({catalog_id}) | Canonical SMILES: {canonical_smiles}",
            "# Geometry: RDKit ETKDGv3 + MMFF94. '! CPCM' without a solvent name uses an ideal conductor (epsilon = infinity).",
            "! DFT BP86 def2-TZVPD CPCM TightSCF",
            "%cpcm",
            "  smd false",
            *radii_lines,
            f"  cut_area {_OPENCOSMORS_CUT_AREA_BOHR2:.9f}",
            "end",
            f"* xyz {net_charge} {multiplicity}",
            *coord_lines,
            "*",
            "",
        ]
    )
    return filename, deck


def validate_single_orca_solute(
    catalog_id: str,
    chemical_name: str,
    canonical_smiles: str,
) -> tuple[str, str, str]:
    """Validate and canonicalize a single neutral organic solute before queuing an ORCA 6 run."""
    from vcw.stage1_curation import _ALLOWED_ATOMIC_NUMS, normalize_dipolar_sulfoxides

    cat_id = re.sub(r"[\r\n]+", " ", str(catalog_id or "CAND_001")).strip() or "CAND_001"
    chem_name = re.sub(r"[\r\n]+", " ", str(chemical_name or cat_id)).strip() or cat_id
    raw_smi = str(canonical_smiles or "").strip()
    if not raw_smi or len(raw_smi) > 500 or any(ch.isspace() for ch in raw_smi):
        raise ValueError(f"Invalid or multi-token SMILES for {cat_id}.")
    mol = Chem.MolFromSmiles(raw_smi)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Cannot parse SMILES '{raw_smi}' ({cat_id}).")
    heavy_atoms = int(mol.GetNumHeavyAtoms())
    if heavy_atoms < 1 or heavy_atoms > 100:
        raise ValueError(f"Molecule {cat_id} heavy-atom count ({heavy_atoms}) must lie between 1 and 100.")
    mol = normalize_dipolar_sulfoxides(mol)
    if len(Chem.GetMolFrags(mol)) > 1:
        raise ValueError(f"Molecule {cat_id} is a disconnected salt or mixture; submit single neutral solutes.")
    if Chem.GetFormalCharge(mol) != 0 or any(a.GetNumRadicalElectrons() > 0 for a in mol.GetAtoms()):
        raise ValueError(f"Molecule {cat_id} carries a net ionic charge or radical electron.")
    bad_el = sorted({a.GetSymbol() for a in mol.GetAtoms() if int(a.GetAtomicNum()) not in _ALLOWED_ATOMIC_NUMS})
    if bad_el:
        raise ValueError(f"Molecule {cat_id} contains unsupported element(s): {', '.join(bad_el)}.")
    return cat_id, chem_name, Chem.MolToSmiles(mol, canonical=True)


def run_single_orca_profile(
    catalog_id: str,
    chemical_name: str,
    canonical_smiles: str,
    timeout_s: int = 3600,
) -> dict[str, Any]:
    """Run or reuse one local ORCA 6 CPCM quantum surface profile for step-by-step UI progress."""
    import time

    cat_id, chem_name, can_smi = validate_single_orca_solute(catalog_id, chemical_name, canonical_smiles)

    orca_bin = _find_orca_binary()
    if not orca_bin:
        raise RuntimeError("Local ORCA 6 binary was not detected on this computer.")

    t0 = time.monotonic()
    env_dir = resolve_orcacosmo_dir()
    use_gen_cache = _can_use_generated_orca_cache()
    existing_map: dict[str, list[dict[str, Any]]] = {}
    if env_dir is not None:
        for k_smi, v_list in _scan_orcacosmo_dir_entries(env_dir).items():
            existing_map.setdefault(k_smi, []).extend(v_list)
    if use_gen_cache and DEFAULT_USER_ORCA_GENERATED_CACHE_DIR.is_dir():
        for k_smi, v_list in _scan_orcacosmo_dir_entries(DEFAULT_USER_ORCA_GENERATED_CACHE_DIR).items():
            existing_map.setdefault(k_smi, []).extend(v_list)

    def _persist_generated_orca(produced_file: Path) -> None:
        if use_gen_cache:
            DEFAULT_USER_ORCA_GENERATED_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cached_target = DEFAULT_USER_ORCA_GENERATED_CACHE_DIR / produced_file.name
            shutil.copyfile(produced_file, cached_target)
            _ORCACOSMO_DIR_CACHE.pop(str(DEFAULT_USER_ORCA_GENERATED_CACHE_DIR.resolve()), None)
        elif env_dir is not None and env_dir.is_dir():
            cached_target = env_dir / produced_file.name
            shutil.copyfile(produced_file, cached_target)
            _ORCACOSMO_DIR_CACHE.pop(str(env_dir.resolve()), None)

    has_cpcm_water = any(e.get("qc_level") == "CPCM" for e in existing_map.get("O", ()))
    if can_smi != "O" and not has_cpcm_water and (use_gen_cache or (env_dir is not None and env_dir.is_dir())):
        w_fn, w_deck = _build_orca6_cpcm_input("H2O_SOLVENT", "Water", "O")
        with tempfile.TemporaryDirectory(prefix="vcw_orca_wat_") as wat_tmp:
            wat_prod = _run_orca_for_profile(orca_bin, w_fn, w_deck, Path(wat_tmp), timeout_s=timeout_s)
            if wat_prod is not None:
                _persist_generated_orca(wat_prod)

    sol_mol = Chem.MolFromSmiles(can_smi)
    existing_entries = _lookup_orca_entries(existing_map, can_smi, sol_mol)
    cpcm_hit = next((e for e in existing_entries if e.get("qc_level") == "CPCM"), None)
    unspec_multi = _has_unspecified_multi_stereo(sol_mol) if sol_mol is not None else False
    if cpcm_hit is not None:
        out_cached: dict[str, Any] = {
            "catalog_id": cat_id,
            "chemical_name": chem_name,
            "canonical_smiles": can_smi,
            "cached": True,
            "orcacosmo_filename": str(cpcm_hit.get("label") or Path(cpcm_hit["path"]).name),
            "elapsed_s": round(time.monotonic() - t0, 3),
        }
        if unspec_multi:
            geom_lbl = str(cpcm_hit.get("geometry_smiles") or can_smi)
            out_cached["warning"] = (
                f"Stereo-unspecified multi-stereocenter solute {chem_name} ({can_smi}) resolved deterministic "
                f"ETKDGv3(seed=42) stereoisomer {geom_lbl}."
            )
        return out_cached

    orca_filename, orca_deck = _build_orca6_cpcm_input(cat_id, chem_name, can_smi)
    geom_prod_smi: str | None = None
    with tempfile.TemporaryDirectory(prefix="vcw_orca_one_") as out_tmp:
        produced = _run_orca_for_profile(orca_bin, orca_filename, orca_deck, Path(out_tmp), timeout_s=timeout_s)
        if produced is None:
            raise RuntimeError(f"ORCA 6 calculation for {chem_name} ({cat_id}) did not produce a valid CPCM surface.")
        try:
            p_done = _parse_orcacosmo_text(produced.read_text(encoding="utf-8", errors="replace"))
            geom_prod_smi = _smiles_from_orcacosmo_atoms(p_done["atoms"])
        except Exception:
            geom_prod_smi = None
        _persist_generated_orca(produced)
        out_name = produced.name

    out_new: dict[str, Any] = {
        "catalog_id": cat_id,
        "chemical_name": chem_name,
        "canonical_smiles": can_smi,
        "cached": False,
        "orcacosmo_filename": out_name,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    if unspec_multi:
        geom_lbl = geom_prod_smi or can_smi
        out_new["warning"] = (
            f"Stereo-unspecified multi-stereocenter solute {chem_name} ({can_smi}) ran ORCA 6 CPCM on deterministic "
            f"ETKDGv3(seed=42) stereoisomer {geom_lbl}."
        )
    return out_new


def _compute_rdkit_cavity_volume_a3(canonical_smiles: str) -> float:
    """Compute a 3D molecular cavity volume in A^3 from an RDKit MMFF94 conformer when an uploaded profile omits Vcosmo."""
    mol = Chem.MolFromSmiles(canonical_smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES for cavity volume calculation: {canonical_smiles!r}")
    mol_3d = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    if AllChem.EmbedMolecule(mol_3d, params) != 0:
        params.useRandomCoords = True
        AllChem.EmbedMolecule(mol_3d, params)
    props = AllChem.MMFFGetMoleculeProperties(mol_3d, mmffVariant="MMFF94")
    ff = AllChem.MMFFGetMoleculeForceField(mol_3d, props) if props is not None else AllChem.UFFGetMoleculeForceField(mol_3d)
    if ff is not None:
        ff.Minimize(maxIts=300)
    vdw_vol = float(AllChem.ComputeMolVolume(mol_3d, gridSpacing=0.2, boxMargin=2.0))
    return round(vdw_vol * 1.25, 5)


def _parse_uploaded_vt2005_map(
    raw_uploads: dict[str, str] | None,
    vt2005_dir: Path | None,
    warnings_out: list[str],
) -> dict[str, cosmo_sac.SigmaProfile]:
    """Parse uploaded two-column VT-2005 / .sigma files keyed by canonical SMILES or CAS."""
    out: dict[str, cosmo_sac.SigmaProfile] = {}
    if not raw_uploads:
        return out
    vt_index: dict[str, dict[str, object]] = {}
    if vt2005_dir is not None:
        try:
            vt_index = cosmo_sac.load_vt2005_index(vt2005_dir)
        except Exception:
            vt_index = {}

    from vcw.schemas import is_valid_cas_number
    from vcw.stage1_curation import normalize_dipolar_sulfoxides

    for idx, (raw_key, file_text) in enumerate(raw_uploads.items()):
        key_str = str(raw_key or "").strip()
        can_smi: str | None = None
        cas_val = ""
        if is_valid_cas_number(key_str):
            cas_val = key_str
            can_smi = cosmo_sac.CAS_TO_SMILES.get(cas_val)
        elif not any(ch.isspace() for ch in key_str):
            mol = Chem.MolFromSmiles(key_str)
            if mol is not None and mol.GetNumAtoms() > 0:
                mol = normalize_dipolar_sulfoxides(mol)
                can_smi = Chem.MolToSmiles(mol, canonical=True)
                cas_val = cosmo_sac.SMILES_TO_CAS.get(can_smi, "")
        if not can_smi:
            warnings_out.append(f"Uploaded VT-2005 profile {idx + 1}: key {raw_key!r} could not be mapped to SMILES; ignored.")
            continue

        try:
            sigma_arr, area_arr = cosmo_sac.parse_vt2005_profile_text(str(file_text))
        except ValueError as exc:
            warnings_out.append(f"Uploaded VT-2005 profile for {can_smi}: {exc}; ignored.")
            continue

        header_v = cosmo_sac.extract_header_vcosmo_a3(str(file_text))
        if header_v is not None:
            v_cosmo = header_v
        elif cas_val and cas_val in vt_index:
            v_cosmo = float(vt_index[cas_val]["v_cosmo_a3"])
        else:
            v_cosmo = _compute_rdkit_cavity_volume_a3(can_smi)
            warnings_out.append(
                f"Uploaded sigma profile for {can_smi} had no Vcosmo header; "
                f"approximated cavity volume as 1.25 x RDKit vdW volume ({v_cosmo:.2f} A^3)."
            )

        out[can_smi] = cosmo_sac.SigmaProfile(
            name=can_smi,
            cas=cas_val or "uploaded",
            vt2005_index=0,
            formula="",
            v_cosmo_a3=v_cosmo,
            sigma=sigma_arr,
            area_a2=area_arr,
            profile_source="uploaded",
            database="uploaded",
        )
    return out


def evaluate_solvation_stage(
    candidates: list[dict[str, Any]],
    temps_k: list[float] = [298.15, 253.15],
    uploaded_orcacosmo: dict[str, str] | None = None,
    run_orca: bool = False,
    solute_mole_fraction: float = 0.20,
    uploaded_vt2005: dict[str, str] | None = None,
    uploaded_sigma_profiles: dict[str, str] | None = None,
    ternary_cpa_wt_pct: float = 30.0,
    ternary_amide_wt_pct: float = 20.0,
) -> dict[str, Any]:
    """Sigma profiles and ln(gamma) of each candidate in water from real surface data only."""
    raw_temps = [float(t) for t in (temps_k or [298.15, 253.15])]
    for temp in raw_temps:
        if not math.isfinite(temp) or not (150.0 <= temp <= 450.0):
            raise ValueError(f"Temperature {temp} K is outside 150..450 K.")
    temps_list = list(dict.fromkeys(round(temp, 2) for temp in raw_temps))
    if not (0.0 < float(solute_mole_fraction) < 1.0):
        raise ValueError("solute_mole_fraction must lie strictly between 0 and 1.")
    cpa_wt_val = float(ternary_cpa_wt_pct)
    am_wt_val = float(ternary_amide_wt_pct)
    if (
        not math.isfinite(cpa_wt_val)
        or not math.isfinite(am_wt_val)
        or cpa_wt_val <= 0.0
        or am_wt_val <= 0.0
        or (cpa_wt_val + am_wt_val) > 100.0
    ):
        raise ValueError(
            "ternary_cpa_wt_pct and ternary_amide_wt_pct must be positive and sum to at most 100.0 wt%."
        )
    x_solute = float(solute_mole_fraction)
    eval_temps = list(dict.fromkeys([*temps_list, 298.15, 253.15]))

    warnings_out: list[str] = []
    vt2005_dir = cosmo_sac.resolve_vt2005_dir()

    merged_vt_uploads: dict[str, str] = {}
    if uploaded_sigma_profiles:
        merged_vt_uploads.update(uploaded_sigma_profiles)
    if uploaded_vt2005:
        merged_vt_uploads.update(uploaded_vt2005)
    vt_uploaded_profiles = _parse_uploaded_vt2005_map(merged_vt_uploads, vt2005_dir, warnings_out)

    engine = _load_opencosmors_engine()
    orca_bin = _find_orca_binary()
    env_dir = resolve_orcacosmo_dir()
    work_dir_ctx = tempfile.TemporaryDirectory(prefix="vcw_profiles_")
    work_dir = Path(work_dir_ctx.name)

    orca_profiles: dict[str, list[dict[str, Any]]] = {}
    if env_dir is not None:
        orca_profiles = _scan_orcacosmo_dir_entries(env_dir)
    persist_gen_orca_cache = bool(run_orca and _can_use_generated_orca_cache())
    merge_gen_orca_cache = bool(
        _should_include_generated_orca_cache()
        and (env_dir is None or env_dir.resolve() != DEFAULT_USER_ORCA_GENERATED_CACHE_DIR.resolve())
    )
    if merge_gen_orca_cache:
        mark_gen_fallback = bool(env_dir is not None and not run_orca)
        for gen_smi, gen_entries in _scan_orcacosmo_dir_entries(DEFAULT_USER_ORCA_GENERATED_CACHE_DIR).items():
            tagged_gen = [
                ({**ent, "from_gen_cache": True} if mark_gen_fallback else dict(ent))
                for ent in gen_entries
            ]
            if gen_smi not in orca_profiles:
                orca_profiles[gen_smi] = tagged_gen
            else:
                orca_profiles[gen_smi].extend(tagged_gen)
                orca_profiles[gen_smi].sort(key=_orca_entry_sort_key)

    from vcw.stage1_curation import _ALLOWED_ATOMIC_NUMS, normalize_dipolar_sulfoxides

    uploaded_orca_smiles: set[str] = set()
    for idx, (key_smiles, file_text) in enumerate((uploaded_orcacosmo or {}).items()):
        raw_key_smi = str(key_smiles or "").strip()
        key_mol = None if any(ch.isspace() for ch in raw_key_smi) else Chem.MolFromSmiles(raw_key_smi)
        if key_mol is None or key_mol.GetNumAtoms() == 0:
            warnings_out.append(f"Uploaded profile {idx + 1}: key {key_smiles!r} is not valid SMILES; ignored.")
            continue
        key_mol = normalize_dipolar_sulfoxides(key_mol)
        key_can = Chem.MolToSmiles(key_mol, canonical=True)
        text_str = str(file_text)
        if "#XYZ_FILE" not in text_str and "SURFACE POINTS" not in text_str:
            try:
                extra_vt = _parse_uploaded_vt2005_map({key_can: text_str}, vt2005_dir, warnings_out)
                if key_can in extra_vt:
                    vt_uploaded_profiles[key_can] = extra_vt[key_can]
                    continue
            except Exception:
                pass
        try:
            parsed_up = _parse_orcacosmo_text(text_str)
        except (ValueError, IndexError) as exc:
            warnings_out.append(f"Uploaded profile for {key_can}: could not be parsed ({exc}); ignored.")
            continue
        geom_smiles = _smiles_from_orcacosmo_atoms(parsed_up["atoms"])
        if geom_smiles is not None and not _orca_geometry_matches_key(geom_smiles, key_mol):
            warnings_out.append(
                f"Uploaded profile for {key_can}: geometry in the file is {geom_smiles}; ignored."
            )
            continue
        up_qc = _extract_qc_level(parsed_up.get("method", ""), parsed_up.get("body_qc_level", ""))
        target = work_dir / f"upload_{idx:02d}.orcacosmo"
        norm_text = _normalize_orcacosmo_header_for_opencosmors(text_str, f"solute_{idx:02d}", up_qc)
        target.write_text(norm_text, encoding="utf-8")
        up_entry = {
            "path": target,
            "label": "uploaded",
            "qc_level": up_qc,
            "method": parsed_up.get("method", ""),
            "charge_set": parsed_up.get("charge_set", "uncorrected"),
            "depth": 0,
            "uploaded": True,
            "geometry_smiles": geom_smiles or key_can,
        }
        if key_can not in uploaded_orca_smiles:
            orca_profiles[key_can] = [up_entry]
            uploaded_orca_smiles.add(key_can)
        else:
            orca_profiles[key_can].append(up_entry)
            orca_profiles[key_can].sort(key=_orca_entry_sort_key)

    water_orca_entries = orca_profiles.get("O", [])
    water_orca = water_orca_entries[0] if water_orca_entries else None
    water_vt = vt_uploaded_profiles.get("O") or cosmo_sac.profile_for_smiles("O", vt2005_dir)
    ud_profile_count = cosmo_sac.count_ud_profiles(vt2005_dir)

    water_sigma_profile: list[float] | None = None
    water_sigma_source: str | None = None
    water_areas_dict: dict[str, float] | None = None
    if water_vt is not None:
        w_hbd, w_np, w_hba = _surface_area_split(water_vt.sigma, water_vt.area_a2)
        water_sigma_profile = [round(float(v), 6) for v in water_vt.area_a2]
        water_sigma_source = water_vt.profile_source
        water_areas_dict = {
            "total_area_a2": round(water_vt.total_area_a2, 3),
            "hbd_area_a2": round(w_hbd, 3),
            "nonpolar_area_a2": round(w_np, 3),
            "hba_area_a2": round(w_hba, 3),
        }
    elif water_orca is not None:
        try:
            w_parsed = _parse_orcacosmo_text(water_orca["path"].read_text(encoding="utf-8", errors="replace"))
            w_sig_avg = _averaged_sigma(w_parsed["seg_pos_a"], w_parsed["seg_area_a2"], w_parsed["seg_sigma_raw"])
            w_prof = _profile_on_vt2005_grid(w_sig_avg, w_parsed["seg_area_a2"])
            w_hbd, w_np, w_hba = _surface_area_split(w_sig_avg, w_parsed["seg_area_a2"])
            water_sigma_profile = [round(float(v), 6) for v in w_prof]
            water_sigma_source = water_orca["label"]
            water_areas_dict = {
                "total_area_a2": round(float(w_parsed["seg_area_a2"].sum()), 3),
                "hbd_area_a2": round(w_hbd, 3),
                "nonpolar_area_a2": round(w_np, 3),
                "hba_area_a2": round(w_hba, 3),
            }
        except (ValueError, IndexError, OSError) as exc:
            warnings_out.append(f"Water ORCA sigma profile could not be parsed: {_sanitize_stage2_text(str(exc))}")

    records: list[dict[str, Any]] = []
    resolved_vt_by_smiles: dict[str, cosmo_sac.SigmaProfile] = {}
    counts = {
        "cosmo_sac_vt2005": 0,
        "cosmo_sac_ud2017": 0,
        "opencosmors_orca": 0,
        "pending_external_qc": 0,
    }
    used_orca_sigma_histogram = False
    try:
        if run_orca and orca_bin and not any(e.get("qc_level") == "CPCM" for e in water_orca_entries):
            w_fn, w_deck = _build_orca6_cpcm_input("H2O_SOLVENT", "Water", "O")
            try:
                wat_prod = _run_orca_for_profile(orca_bin, w_fn, w_deck, work_dir)
            except (subprocess.TimeoutExpired, OSError) as exc:
                wat_prod = None
                warnings_out.append(f"ORCA run for water solvent failed: {_sanitize_stage2_text(str(exc))}")
            if wat_prod is not None:
                try:
                    p_wat = _parse_orcacosmo_text(wat_prod.read_text(encoding="utf-8", errors="replace"))
                except (ValueError, IndexError, OSError) as exc:
                    p_wat = None
                    warnings_out.append(f"ORCA water profile could not be parsed: {_sanitize_stage2_text(str(exc))}")
                if p_wat is not None:
                    if persist_gen_orca_cache:
                        try:
                            DEFAULT_USER_ORCA_GENERATED_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(wat_prod, DEFAULT_USER_ORCA_GENERATED_CACHE_DIR / wat_prod.name)
                            _ORCACOSMO_DIR_CACHE.pop(str(DEFAULT_USER_ORCA_GENERATED_CACHE_DIR.resolve()), None)
                        except OSError:
                            pass
                    wat_qc = _extract_qc_level(p_wat.get("method", ""), p_wat.get("body_qc_level", ""))
                    wat_chg = p_wat.get("charge_set", "uncorrected")
                    wat_entry = {
                        "path": wat_prod,
                        "label": wat_prod.name,
                        "qc_level": wat_qc,
                        "charge_set": wat_chg,
                        "depth": 0,
                        "uploaded": True,
                    }
                    water_bucket = orca_profiles.setdefault("O", [])
                    water_bucket.append(wat_entry)
                    water_bucket.sort(key=_orca_entry_sort_key)
                    water_orca_entries = water_bucket
                    water_orca = water_orca_entries[0] if water_orca_entries else None
                    if water_vt is None and water_orca is not None:
                        w_sig_avg = _averaged_sigma(p_wat["seg_pos_a"], p_wat["seg_area_a2"], p_wat["seg_sigma_raw"])
                        w_prof = _profile_on_vt2005_grid(w_sig_avg, p_wat["seg_area_a2"])
                        w_hbd, w_np, w_hba = _surface_area_split(w_sig_avg, p_wat["seg_area_a2"])
                        water_sigma_profile = [round(float(v), 6) for v in w_prof]
                        water_sigma_source = water_orca["label"]
                        water_areas_dict = {
                            "total_area_a2": round(float(p_wat["seg_area_a2"].sum()), 3),
                            "hbd_area_a2": round(w_hbd, 3),
                            "nonpolar_area_a2": round(w_np, 3),
                            "hba_area_a2": round(w_hba, 3),
                        }

        for idx, cand in enumerate(candidates):
            cat_id = str(cand.get("catalog_id") or f"CAND_{idx + 1:03d}")
            chem_name = re.sub(r"[\r\n]+", " ", str(cand.get("chemical_name") or cat_id)).strip()
            raw_smi = str(cand.get("canonical_smiles") or cand.get("smiles") or "").strip()
            if len(raw_smi) > 500:
                raise ValueError(f"SMILES length exceeds 500 characters for {cat_id}.")
            if any(ch.isspace() for ch in raw_smi):
                raise ValueError(f"SMILES for {cat_id} contains internal whitespace or multiple tokens.")
            cas_hint = str(cand.get("cas_number") or cand.get("cas") or "").strip() or None
            role = str(cand.get("cryo_role") or "penetrating_solute")
            mol = Chem.MolFromSmiles(raw_smi) if raw_smi else None
            if mol is None or mol.GetNumAtoms() == 0:
                raise ValueError(f"Cannot evaluate solvation for invalid SMILES '{raw_smi}' ({cat_id}).")
            heavy_atoms = int(mol.GetNumHeavyAtoms())
            if heavy_atoms < 1:
                raise ValueError(f"Molecule {cat_id} contains no heavy atoms.")
            if heavy_atoms > 100:
                raise ValueError(f"Molecule {cat_id} has {heavy_atoms} heavy atoms (limit is 100).")
            mol = normalize_dipolar_sulfoxides(mol)
            if len(Chem.GetMolFrags(mol)) > 1:
                raise ValueError(f"Molecule {cat_id} is a disconnected salt or mixture; submit single neutral solutes.")
            if Chem.GetFormalCharge(mol) != 0 or any(a.GetNumRadicalElectrons() > 0 for a in mol.GetAtoms()):
                raise ValueError(f"Molecule {cat_id} carries a net ionic charge or radical electron; submit neutral closed-shell solutes.")
            if any(int(a.GetAtomicNum()) not in _ALLOWED_ATOMIC_NUMS for a in mol.GetAtoms()):
                raise ValueError(f"Molecule {cat_id} contains disallowed inorganic/metal elements outside {{H,C,N,O,S,P,F,Cl,Br,I}}.")
            canonical_smiles = Chem.MolToSmiles(mol, canonical=True)
            mol_ik = Chem.MolToInchiKey(mol) or ""
            enant_ik, allow_flat_ud = _ud_stereo_lookup_flags(mol)
            orca_filename, orca_deck = _build_orca6_cpcm_input(cat_id, chem_name, canonical_smiles)

            # Resolution order: (1) uploaded profile, (2) exact SMILES -> VT-2005, (3) structure-exact UD-2017 InChIKey,
            # (4) CAS hint ONLY when CAS_TO_SMILES[cas] matches the candidate InChIKey.
            vt_prof = vt_uploaded_profiles.get(canonical_smiles) or cosmo_sac.profile_for_smiles(
                canonical_smiles, vt2005_dir, cas_hint=None
            )
            if vt_prof is None and vt2005_dir is not None and mol_ik:
                vt_prof = cosmo_sac.ud_profile_for_inchikey(
                    mol_ik,
                    vt2005_dir,
                    name_hint=chem_name,
                    cas_hint=cas_hint or "",
                    formula_hint=rdMolDescriptors.CalcMolFormula(mol),
                    enantiomer_inchikey=enant_ik,
                    allow_flat_fallback=allow_flat_ud,
                )
            if vt_prof is None and cas_hint:
                cleaned_cas = cosmo_sac.CAS_SYNONYM_TO_VT2005.get(cas_hint.strip(), cas_hint.strip())
                mapped_smi = cosmo_sac.CAS_TO_SMILES.get(cleaned_cas)
                mapped_mol = Chem.MolFromSmiles(mapped_smi) if mapped_smi else None
                if mapped_mol is not None:
                    mapped_mol = normalize_dipolar_sulfoxides(mapped_mol)
                mapped_ik = Chem.MolToInchiKey(mapped_mol) if mapped_mol is not None else ""
                if mapped_ik and mol_ik and mapped_ik == mol_ik:
                    vt_prof = cosmo_sac.profile_for_smiles(canonical_smiles, vt2005_dir, cas_hint=cleaned_cas)
                else:
                    warnings_out.append(
                        f"Ignored CAS hint {cas_hint!r} for {chem_name} ({canonical_smiles}): "
                        "CAS does not map to a matching InChIKey in VT-2005."
                    )

            if vt_prof is not None:
                resolved_vt_by_smiles[canonical_smiles] = vt_prof
            sac_block: dict[str, Any] = {
                "available": False,
                "ln_gamma_298k": None,
                "ln_gamma_253k": None,
                "ln_gamma_by_temp_k": {f"{t:.2f}": None for t in temps_list},
            }
            if vt_prof is not None and water_vt is not None:
                sac_vals = {
                    f"{t:.2f}": round(float(cosmo_sac.ln_gamma(t, [x_solute, 1.0 - x_solute], [vt_prof, water_vt])[0]), 6)
                    for t in eval_temps
                }
                sac_engine_name = "cosmo_sac_ud2017" if vt_prof.database == "ud_2017" else "cosmo_sac_vt2005"
                sac_model_label = (
                    "COSMO-SAC (Lin and Sandler 2002), UD-2017 DMol3 sigma profile"
                    if vt_prof.database == "ud_2017"
                    else "COSMO-SAC (Lin and Sandler 2002), VT-2005 constants"
                )
                sac_block = {
                    "available": True,
                    "engine": sac_engine_name,
                    "model": sac_model_label,
                    "profile_source": vt_prof.profile_source,
                    "license_note": cosmo_sac.VT2005_LICENSE_NOTE,
                    "ln_gamma_by_temp_k": {f"{t:.2f}": sac_vals[f"{t:.2f}"] for t in temps_list},
                    "ln_gamma_298k": sac_vals["298.15"],
                    "ln_gamma_253k": sac_vals["253.15"],
                    "reason": None,
                }
            elif vt2005_dir is None and not vt_uploaded_profiles:
                sac_block["reason"] = (
                    "No VT-2005 profile directory found (set VCW_VT2005_DIR or upload a sigma profile)."
                )
            elif water_vt is None:
                sac_block["reason"] = "No VT-2005 water sigma profile is available as the solvent."
            else:
                sac_block["reason"] = (
                    f"Absent from NIST VT-2005 (1,432 compounds) and UD-2017 ({ud_profile_count:,} compounds) DMol3 databases "
                    "(common for non-volatile disaccharides and specialty cryoprotectant ether-diols; export the ORCA 6 .inp deck to compute its quantum surface)."
                )

            pre_orca_entries = _lookup_orca_entries(orca_profiles, canonical_smiles, mol)
            has_cpcm_orca = any(
                e.get("qc_level") == "CPCM" for e in pre_orca_entries
            )
            unspec_multi_stereo = _has_unspecified_multi_stereo(mol)
            ran_orca_geom: str | None = None
            if run_orca and orca_bin and not has_cpcm_orca:
                try:
                    produced = _run_orca_for_profile(orca_bin, orca_filename, orca_deck, work_dir)
                except (subprocess.TimeoutExpired, OSError) as exc:
                    produced = None
                    warnings_out.append(f"ORCA run for {cat_id} failed: {_sanitize_stage2_text(str(exc))}")
                if produced is not None:
                    try:
                        p_prod = _parse_orcacosmo_text(produced.read_text(encoding="utf-8", errors="replace"))
                    except (ValueError, IndexError, OSError) as exc:
                        p_prod = None
                        warnings_out.append(f"ORCA profile for {cat_id} could not be parsed: {_sanitize_stage2_text(str(exc))}")
                    if p_prod is not None:
                        if persist_gen_orca_cache:
                            try:
                                DEFAULT_USER_ORCA_GENERATED_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                                cached_target = DEFAULT_USER_ORCA_GENERATED_CACHE_DIR / produced.name
                                shutil.copyfile(produced, cached_target)
                                _ORCACOSMO_DIR_CACHE.pop(str(DEFAULT_USER_ORCA_GENERATED_CACHE_DIR.resolve()), None)
                            except OSError:
                                pass
                        prod_qc = _extract_qc_level(p_prod.get("method", ""), p_prod.get("body_qc_level", ""))
                        prod_chg = p_prod.get("charge_set", "uncorrected")
                        ran_orca_geom = _smiles_from_orcacosmo_atoms(p_prod["atoms"]) or canonical_smiles
                        new_orca_entry = {
                            "path": produced,
                            "label": produced.name,
                            "qc_level": prod_qc,
                            "charge_set": prod_chg,
                            "depth": 0,
                            "uploaded": True,
                            "geometry_smiles": ran_orca_geom,
                        }
                        bucket = orca_profiles.setdefault(canonical_smiles, [])
                        bucket.append(new_orca_entry)
                        bucket.sort(key=_orca_entry_sort_key)
                else:
                    warnings_out.append(f"ORCA run for {cat_id} produced no .orcacosmo file.")

            solute_orca_entries = _lookup_orca_entries(orca_profiles, canonical_smiles, mol)
            has_cpcm_profile = any(e.get("qc_level") == "CPCM" for e in solute_orca_entries)
            crs_block: dict[str, Any] = {
                "available": False,
                "has_cpcm_profile": has_cpcm_profile,
                "ln_gamma_298k": None,
                "ln_gamma_253k": None,
                "ln_gamma_by_temp_k": {f"{t:.2f}": None for t in temps_list},
            }
            matched_sol, matched_wat, match_err = _select_matching_orca_pair(solute_orca_entries, water_orca_entries)
            if engine is None and matched_sol is not None:
                crs_block["reason"] = "opencosmorspy is not installed (optional, pip install opencosmorspy)."
            elif matched_sol is None or matched_wat is None:
                crs_block["reason"] = match_err or "No real ORCA .orcacosmo profile for this structure."
            else:
                try:
                    crs_vals = _opencosmors_ln_gamma(engine, matched_sol["path"], matched_wat["path"], eval_temps, x_solute)
                    crs_block = {
                        "available": True,
                        "has_cpcm_profile": has_cpcm_profile,
                        "engine": "opencosmors_orca",
                        "model": f"openCOSMO-RS, parameter set openCOSMORS24a ({matched_sol['qc_level']})",
                        "qc_level": matched_sol["qc_level"],
                        "profile_source": matched_sol["label"],
                        "water_profile_source": matched_wat["label"],
                        "ln_gamma_by_temp_k": {f"{t:.2f}": crs_vals[f"{t:.2f}"] for t in temps_list},
                        "ln_gamma_298k": crs_vals["298.15"],
                        "ln_gamma_253k": crs_vals["253.15"],
                        "reason": None,
                    }
                except Exception as exc:
                    safe_exc = _sanitize_stage2_text(str(exc))
                    crs_block["reason"] = f"openCOSMO-RS calculation failed: {type(exc).__name__}"
                    warnings_out.append(
                        f"openCOSMO-RS calculation failed for {chem_name} ({cat_id}): {safe_exc}"
                    )

            if unspec_multi_stereo and (ran_orca_geom is not None or (crs_block["available"] and matched_sol is not None)):
                geom_label = (
                    str(matched_sol.get("geometry_smiles") or "")
                    if matched_sol is not None
                    else ""
                ) or ran_orca_geom or canonical_smiles
                if matched_sol is not None and matched_sol.get("uploaded") and ran_orca_geom is None:
                    warnings_out.append(
                        f"Stereo-unspecified multi-stereocenter solute {chem_name} ({canonical_smiles}): "
                        f"uploaded ORCA profile resolves 3D stereoisomer ({geom_label}); "
                        "supply explicit stereochemical SMILES to evaluate a specific diastereomer."
                    )
                else:
                    warnings_out.append(
                        f"Stereo-unspecified multi-stereocenter solute {chem_name} ({canonical_smiles}): "
                        f"ORCA profile uses the deterministic ETKDGv3(seed=42) stereoisomer ({geom_label}); "
                        "supply explicit stereochemical SMILES to evaluate a different diastereomer."
                    )

            sigma_profile = None
            sigma_source = None
            areas: tuple[float, float, float] | None = None
            total_area = None
            if vt_prof is not None:
                sigma_profile = vt_prof.area_a2
                areas = _surface_area_split(vt_prof.sigma, vt_prof.area_a2)
                total_area = vt_prof.total_area_a2
                sigma_source = vt_prof.profile_source
            elif matched_sol is not None and crs_block["available"]:
                try:
                    parsed = _parse_orcacosmo_text(matched_sol["path"].read_text(encoding="utf-8", errors="replace"))
                    sig_avg = _averaged_sigma(parsed["seg_pos_a"], parsed["seg_area_a2"], parsed["seg_sigma_raw"])
                    sigma_profile = _profile_on_vt2005_grid(sig_avg, parsed["seg_area_a2"])
                    areas = _surface_area_split(sig_avg, parsed["seg_area_a2"])
                    total_area = float(parsed["seg_area_a2"].sum())
                    sigma_source = f"{matched_sol['label']} (ORCA Klamt r_av=0.50 A)"
                    used_orca_sigma_histogram = True
                except (ValueError, IndexError, OSError) as exc:
                    warnings_out.append(
                        f"ORCA sigma profile histogram failed for {chem_name} ({cat_id}): {_sanitize_stage2_text(str(exc))}"
                    )

            # Use COSMO-SAC as consistent primary headline when available; otherwise openCOSMO-RS.
            if sac_block["available"]:
                status = str(sac_block["engine"])
                headline = sac_block
                headline_engine: str | None = status
                rec_license_note = cosmo_sac.VT2005_LICENSE_NOTE
                rec_reason = None
            elif crs_block["available"]:
                status, headline = "opencosmors_orca", crs_block
                headline_engine = "opencosmors_orca"
                rec_license_note = None
                rec_reason = None
            else:
                status, headline = "pending_external_qc", None
                headline_engine = None
                rec_license_note = None
                rec_reason = f"{sac_block['reason']} {crs_block['reason']}".strip()
            counts[status] += 1

            rec = SolvationRecord(
                catalog_id=cat_id,
                chemical_name=chem_name,
                canonical_smiles=canonical_smiles,
                cryo_role=role,
                status=status,  # type: ignore[arg-type]
                provenance=status,  # type: ignore[arg-type]
                data_origin=DataOrigin(status),
                headline_engine=headline_engine,  # type: ignore[arg-type]
                ln_gamma_engine=headline["model"] if headline else None,
                profile_source=headline["profile_source"] if headline else None,
                sigma_profile_source=sigma_source if status != "pending_external_qc" else None,
                license_note=rec_license_note,
                reason=rec_reason,
                total_area_a2=round(total_area, 3) if (total_area is not None and status != "pending_external_qc") else None,
                total_volume_a3=round(vt_prof.v_cosmo_a3, 3) if (vt_prof is not None and status in {"cosmo_sac_vt2005", "cosmo_sac_ud2017"}) else None,
                hbd_area_a2=round(areas[0], 3) if (areas is not None and status != "pending_external_qc") else None,
                nonpolar_area_a2=round(areas[1], 3) if (areas is not None and status != "pending_external_qc") else None,
                hba_area_a2=round(areas[2], 3) if (areas is not None and status != "pending_external_qc") else None,
                sigma_profile=(
                    [round(float(v), 6) for v in sigma_profile]
                    if (sigma_profile is not None and status != "pending_external_qc")
                    else None
                ),
                ln_gamma_298k=headline["ln_gamma_298k"] if headline else None,
                ln_gamma_253k=headline["ln_gamma_253k"] if headline else None,
                ln_gamma_by_temp_k=headline["ln_gamma_by_temp_k"] if headline else {f"{t:.2f}": None for t in temps_list},
                cosmo_sac_ln_gamma_298k=sac_block["ln_gamma_298k"],
                cosmo_sac_ln_gamma_253k=sac_block["ln_gamma_253k"],
                cosmo_sac_reason=sac_block.get("reason"),
                opencosmors_ln_gamma_298k=crs_block["ln_gamma_298k"],
                opencosmors_ln_gamma_253k=crs_block["ln_gamma_253k"],
                opencosmors_reason=crs_block.get("reason"),
                cosmo_sac=sac_block,
                opencosmors=crs_block,
                orca_inp_filename=orca_filename,
                orca_inp_content=orca_deck,
            )
            records.append(rec.model_dump(mode="json"))

        ternary_cocktails, ternary_pairs_possible, ternary_pairs_truncated = _evaluate_ternary_cocktails(
            candidates=candidates,
            vt_profiles_by_smiles=resolved_vt_by_smiles,
            water_vt=water_vt,
            orca_profiles=orca_profiles,
            water_orca_entries=water_orca_entries,
            engine=engine,
            cpa_wt_pct=float(ternary_cpa_wt_pct),
            amide_wt_pct=float(ternary_amide_wt_pct),
            temp_k=253.15,
            max_pairs=None,
            warnings_out=warnings_out,
        )
    finally:
        work_dir_ctx.cleanup()

    engine_status = {
        "cosmo_sac": water_vt is not None,
        "cosmo_sac_ready": water_vt is not None,
        "cosmo_sac_available": water_vt is not None,
        "cosmo_sac_vt2005": water_vt is not None,
        "vt2005_found": vt2005_dir is not None,
        "vt2005_dir": str(vt2005_dir) if vt2005_dir is not None else None,
        "vt2005_path": str(vt2005_dir) if vt2005_dir is not None else None,
        "vt2005_license_note": cosmo_sac.VT2005_LICENSE_NOTE,
        "license_note": cosmo_sac.VT2005_LICENSE_NOTE,
        "opencosmors": engine is not None,
        "opencosmors_available": engine is not None,
        "opencosmors_installed": engine is not None,
        "opencosmors_module": engine is not None,
        "orcacosmo_dir": str(env_dir) if env_dir is not None else None,
        "water_orcacosmo": water_orca is not None,
        "water_orcacosmo_found": water_orca is not None,
        "real_water_orcacosmo": water_orca is not None,
        "orca": orca_bin is not None,
        "orca_available": orca_bin is not None,
        "orca_binary_found": orca_bin is not None,
        "orca_binary": orca_bin,
    }

    if counts["cosmo_sac_vt2005"] > 0:
        engine_mode = "cosmo_sac_vt2005"
    elif counts["cosmo_sac_ud2017"] > 0:
        engine_mode = "cosmo_sac_ud2017"
    elif counts["opencosmors_orca"] > 0:
        engine_mode = "opencosmors_orca"
    else:
        engine_mode = "pending_external_qc"

    stage2_notes = [
        "Activity coefficients at 253.15 K use a supercooled-liquid pure-component reference state: "
        "water activity a_w is relative to supercooled liquid water (not ice), and solutes that are solid at 253.15 K use a hypothetical subcooled liquid state."
    ]
    if water_vt is not None and used_orca_sigma_histogram:
        stage2_notes.append(
            "ORCA-only solutes display Klamt-averaged P(sigma) (r_av = 0.50 A), whereas VT-2005 and UD-2017 profiles use Mullins averaging (r_av = 0.8176 A)."
        )

    def _safe_src(raw_src: Any) -> str:
        s = str(raw_src or "").strip()
        if not s:
            return "none"
        return Path(s.replace("\\", "/")).name if ("/" in s or "\\" in s) else s

    temps_str = ", ".join(f"{t:.2f} K" for t in eval_temps)
    console_lines: list[str] = [
        "=== Stage 2: continuum solvation thermodynamics ===",
        (
            f"Engines: COSMO-SAC (Lin & Sandler 2002, NIST VT-2005 / UD-2017)="
            f"{'ready' if water_vt is not None else 'no_profiles'} | "
            f"openCOSMO-RS (openCOSMORS24a)="
            f"{'ready' if (engine is not None and water_orca is not None) else ('solver_only' if engine is not None else 'not_installed')}"
        ),
        f"Grid: 51 bins (-0.0250 to +0.0250 e/A^2) | binary x_solute={x_solute:.3f} | T=[{temps_str}]",
        f"Reference state: {stage2_notes[0]}",
    ]
    if water_areas_dict is not None:
        console_lines.append(
            f"Water reference ({_safe_src(water_sigma_source)}): "
            f"total={water_areas_dict['total_area_a2']:.2f} A^2 "
            f"(HBD={water_areas_dict['hbd_area_a2']:.2f}, "
            f"NP={water_areas_dict['nonpolar_area_a2']:.2f}, "
            f"HBA={water_areas_dict['hba_area_a2']:.2f} A^2)"
        )
    warnings_out = [_sanitize_stage2_text(str(w_msg)) for w_msg in warnings_out]
    for w_msg in warnings_out:
        console_lines.append(f"[WARN] {w_msg}")
    console_lines.append("--- Binary aqueous activity coefficients ln(gamma_solute) ---")
    for r in records:
        st = r["status"]
        if st == "pending_external_qc":
            console_lines.append(
                f"[PENDING] {r['catalog_id']} ({r['chemical_name']} | {r['canonical_smiles']}) -> "
                f"no cached sigma profile; exported ORCA 6 deck {r['orca_inp_filename']}"
            )
        else:
            sac_txt = (
                f"{r['cosmo_sac_ln_gamma_298k']:+.4f} / {r['cosmo_sac_ln_gamma_253k']:+.4f}"
                if r["cosmo_sac_ln_gamma_298k"] is not None and r["cosmo_sac_ln_gamma_253k"] is not None
                else "n/a"
            )
            crs_txt = (
                f"{r['opencosmors_ln_gamma_298k']:+.4f} / {r['opencosmors_ln_gamma_253k']:+.4f}"
                if r["opencosmors_ln_gamma_298k"] is not None and r["opencosmors_ln_gamma_253k"] is not None
                else "n/a"
            )
            console_lines.append(
                f"[SOLVED]  {r['catalog_id']} ({r['chemical_name']}) [{_safe_src(r['profile_source'])}] -> "
                f"areas={r['hbd_area_a2']:.1f}/{r['nonpolar_area_a2']:.1f}/{r['hba_area_a2']:.1f} A^2 | "
                f"COSMO-SAC(298/253 K)={sac_txt} | openCOSMO-RS(298/253 K)={crs_txt}"
            )
    tern_w = round(100.0 - float(ternary_cpa_wt_pct) - float(ternary_amide_wt_pct), 1)
    tern_ver = sum(1 for t in ternary_cocktails if t["status"] != "pending_external_qc")
    console_lines.append(
        f"--- Ternary cocktail solvation ({ternary_cpa_wt_pct:.1f} wt% CPA + "
        f"{ternary_amide_wt_pct:.1f} wt% amide + {tern_w:.1f} wt% water at 253.15 K): "
        f"{tern_ver}/{len(ternary_cocktails)} verified (of {ternary_pairs_possible} possible pairs) ---"
    )
    if ternary_pairs_truncated:
        console_lines.append(
            f"[WARN] {len(ternary_cocktails)} of {ternary_pairs_possible} ternary pairs evaluated (cap applied)."
        )
    for t in ternary_cocktails:
        if t["status"] != "pending_external_qc" and t["ln_gamma_cpa_253k"] is not None:
            console_lines.append(
                f"[{t['cocktail_id']}] {t['penetrating_cpa_name']} + {t['amide_modulator_name']} ({t['status']}) -> "
                f"ln(g_CPA)={t['ln_gamma_cpa_253k']:+.4f}, ln(g_amide)={t['ln_gamma_amide_253k']:+.4f}, "
                f"Delta_ln(g_CPA)_on_amide={t['synergy_delta_lng_cpa_253k']:+.4f}, "
                f"a_w={t['water_activity_253k']:.4f}, G^E/RT={t['excess_gibbs_ge_rt_253k']:+.4f}"
            )
    console_lines.append(
        f"=== Summary: {len(records)} solutes evaluated "
        f"(COSMO-SAC VT-2005={counts['cosmo_sac_vt2005']}, COSMO-SAC UD-2017={counts['cosmo_sac_ud2017']}, "
        f"openCOSMO-RS={counts['opencosmors_orca']}, pending={counts['pending_external_qc']}) ==="
    )

    return {
        "engine_mode": engine_mode,
        "opencosmors_available": engine is not None,
        "vt2005_found": vt2005_dir is not None,
        "vt2005_dir": str(vt2005_dir) if vt2005_dir is not None else None,
        "vt2005_license_note": cosmo_sac.VT2005_LICENSE_NOTE,
        "engines": engine_status,
        "engine_status": engine_status,
        "temps_k": temps_list,
        "solute_mole_fraction": x_solute,
        "sigma_grid": [round(float(s), 4) for s in cosmo_sac.SIGMA_GRID],
        "sigma_grid_note": "51 points, -0.025 to +0.025 e/A^2, step 0.001 (VT-2005 grid)",
        "water_sigma_profile": water_sigma_profile,
        "water_sigma_profile_source": water_sigma_source,
        "water_areas_a2": water_areas_dict,
        "notes": stage2_notes,
        "warnings": warnings_out,
        "console_log": "\n".join(console_lines),
        "records": records,
        "candidates": records,
        "ternary_cocktails": ternary_cocktails,
        "ternary_composition_wt_pct": {
            "penetrating_cpa_wt_pct": round(float(ternary_cpa_wt_pct), 1),
            "amide_modulator_wt_pct": round(float(ternary_amide_wt_pct), 1),
            "water_wt_pct": round(100.0 - float(ternary_cpa_wt_pct) - float(ternary_amide_wt_pct), 1),
            "temperature_k": 253.15,
        },
        "summary": {
            "total_evaluated": len(records),
            "cosmo_sac_vt2005_count": counts["cosmo_sac_vt2005"],
            "cosmo_sac_ud2017_count": counts["cosmo_sac_ud2017"],
            "opencosmors_orca_count": counts["opencosmors_orca"],
            "pending_external_qc_count": counts["pending_external_qc"],
            "ternary_cocktails_evaluated": len(ternary_cocktails),
            "ternary_pairs_evaluated": len(ternary_cocktails),
            "ternary_pairs_possible": ternary_pairs_possible,
            "ternary_pairs_truncated": ternary_pairs_truncated,
            "ternary_verified_count": sum(1 for t in ternary_cocktails if t["status"] != "pending_external_qc"),
        },
    }


def _main(argv: Sequence[str] | None = None) -> int:
    import argparse
    import json
    from vcw.stage1_curation import curate_catalog_csv as _curate

    parser = argparse.ArgumentParser(description="Run Stage 2 COSMO-SAC and openCOSMO-RS solvation evaluation.")
    parser.add_argument(
        "csv_path",
        nargs="?",
        default=str(DATA_DIR / "pubchem_cryo_benchmark.csv"),
        help="Path to input catalog CSV.",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON output.")
    args = parser.parse_args(argv)

    cands = _curate(Path(args.csv_path).read_text(encoding="utf-8"))["candidates"]
    out = evaluate_solvation_stage(cands)
    if args.json:
        print(json.dumps({"summary": out["summary"], "records": out["records"], "ternary_cocktails": out["ternary_cocktails"]}, indent=2))
    else:
        s = out["summary"]
        sac_tot = s["cosmo_sac_vt2005_count"] + s["cosmo_sac_ud2017_count"]
        print(
            f"Stage 2 complete: {s['total_evaluated']} solutes "
            f"(COSMO-SAC={sac_tot} [VT-2005={s['cosmo_sac_vt2005_count']}, UD-2017={s['cosmo_sac_ud2017_count']}], "
            f"openCOSMO-RS={s['opencosmors_orca_count']}, "
            f"pending={s['pending_external_qc_count']}); "
            f"ternary cocktails verified={s['ternary_verified_count']}/{s['ternary_cocktails_evaluated']}."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
