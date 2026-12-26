# Copyright 2026 Sujal Gupta
# SPDX-License-Identifier: AGPL-3.0-only

"""Shared paths, determinism helpers, SHA-256 hashing, and environment manifest utilities for VCW benchmarks."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

EXPERIMENTS_DIR = Path(__file__).resolve().parent
REPO_CANDIDATE = EXPERIMENTS_DIR.parent
RESULTS_DIR = EXPERIMENTS_DIR / "results"
FIGURES_DIR = EXPERIMENTS_DIR / "figures"

WORKSPACE_PARENT = REPO_CANDIDATE.parent


def _resolve_first_existing(env_var: str, candidates: Sequence[Path]) -> Path:
    raw = os.environ.get(env_var, "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    for cand in candidates:
        p = cand.expanduser()
        if p.exists():
            return p.resolve()
    return candidates[0].expanduser().resolve()


VCW_REPO_ROOT = _resolve_first_existing(
    "VCW_REPO_ROOT",
    [
        REPO_CANDIDATE if (REPO_CANDIDATE / "vcw").is_dir() else WORKSPACE_PARENT / "virtual-cryoprotectant-workspace",
        WORKSPACE_PARENT / "virtual-cryoprotectant-workspace",
    ],
)
VCW_DATA_DIR = VCW_REPO_ROOT / "data"
CATALOG_1000_PATH = _resolve_first_existing(
    "VCW_CATALOG_1000",
    [
        EXPERIMENTS_DIR / "data" / "1000_compound_catalog.csv",
        VCW_DATA_DIR / "1000_compound_catalog.csv",
        WORKSPACE_PARENT.parent / "1000_compound_catalog.csv",
    ],
)
ORCA_CPCM_ZIP_PATH = _resolve_first_existing(
    "VCW_ORCA_CPCM_ZIP",
    [
        EXPERIMENTS_DIR / "data" / "vcw_orca611_cpcm_26profiles_zenodo.zip",
        REPO_CANDIDATE / "vcw_orca611_cpcm_26profiles_zenodo.zip",
        WORKSPACE_PARENT / "vcw_orca611_cpcm_26profiles_zenodo.zip",
        WORKSPACE_PARENT.parent / "vcw_orca611_cpcm_26profiles_zenodo.zip",
        Path.home() / ".vcw_local" / "vcw_orca611_cpcm_26profiles_zenodo.zip",
    ],
)
ORCA_LOCAL_CACHE_DIR = Path.home() / ".vcw_local" / "orca_generated_cache"
VT2005_DIR_DEFAULT = _resolve_first_existing(
    "VCW_VT2005_DIR",
    [
        WORKSPACE_PARENT / "COSMOSAC" / "profiles" / "VT2005",
        Path.home() / ".vcw_local" / "COSMOSAC" / "profiles" / "VT2005",
    ],
)
TUHH_ORCACOSMO_DIR = _resolve_first_existing(
    "VCW_TUHH_ORCACOSMO_DIR",
    [
        WORKSPACE_PARENT / "openCOSMO-RS_py" / "tests" / "COSMO_ORCA",
        Path.home() / ".vcw_local" / "openCOSMO-RS_py" / "tests" / "COSMO_ORCA",
    ],
)

GLOBAL_SEED = 42


def ensure_vcw_on_path() -> None:
    """Ensure the VCW repository root is importable without altering global site-packages."""
    repo_str = str(VCW_REPO_ROOT)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)


def ensure_output_dirs() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_canonical_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return sha256_bytes(payload)


def write_json(path: Path, payload: Mapping[str, Any] | Sequence[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=False, ensure_ascii=True) + "\n"
    path.write_text(text, encoding="utf-8")


def write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _safe_version(module_name: str) -> str | None:
    try:
        mod = __import__(module_name)
        ver = getattr(mod, "__version__", None)
        if ver:
            return str(ver)
        import importlib.metadata as ilm

        return ilm.version(module_name)
    except Exception:
        return None


def _run_cmd_first_line(cmd: Sequence[str], cwd: Path | None = None) -> str | None:
    try:
        proc = subprocess.run(
            list(cmd),
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode != 0:
            return None
        for line in (proc.stdout or "").splitlines():
            clean = line.strip()
            if clean:
                return clean
    except Exception:
        return None
    return None


def collect_environment_manifest() -> dict[str, Any]:
    """Capture exact OS, CPU, Python, scientific library, GROMACS, ORCA, and VCW git metadata."""
    ensure_vcw_on_path()
    import vcw

    gmx_bin = shutil.which("gmx") or shutil.which("gmx_mpi")
    gmx_ver = None
    if gmx_bin:
        try:
            proc = subprocess.run(
                [gmx_bin, "--version"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            for line in (proc.stdout or "").splitlines():
                if "GROMACS version:" in line:
                    gmx_ver = line.split(":", 1)[1].strip()
                    break
        except Exception:
            gmx_ver = None

    cpu_brand = _run_cmd_first_line(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor() or "unknown"
    git_commit = _run_cmd_first_line(["git", "rev-parse", "HEAD"], cwd=VCW_REPO_ROOT)
    git_status_dirty = bool(
        git_commit
        and _run_cmd_first_line(["git", "status", "--porcelain", "--untracked-files=no"], cwd=VCW_REPO_ROOT)
    )

    input_hashes: dict[str, str] = {}
    for label, p in (
        ("demo_vendor_catalog.csv", VCW_DATA_DIR / "demo_vendor_catalog.csv"),
        ("pubchem_cryo_benchmark.csv", VCW_DATA_DIR / "pubchem_cryo_benchmark.csv"),
        ("literature_vitrification.csv", VCW_DATA_DIR / "literature_vitrification.csv"),
        ("hopkins2012_cwr_benchmark.csv", VCW_DATA_DIR / "hopkins2012_cwr_benchmark.csv"),
        ("sample_96well_upload.csv", VCW_DATA_DIR / "sample_96well_upload.csv"),
        ("cosmo_sac_reference_lngamma.json", VCW_DATA_DIR / "cosmo_sac_reference_lngamma.json"),
        ("1000_compound_catalog.csv", CATALOG_1000_PATH),
        ("vcw_orca611_cpcm_26profiles_zenodo.zip", ORCA_CPCM_ZIP_PATH),
    ):
        if p.is_file():
            input_hashes[label] = sha256_file(p)

    return {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "global_seed": GLOBAL_SEED,
        "vcw_version": getattr(vcw, "__version__", "unknown"),
        "vcw_git_commit": git_commit,
        "vcw_git_dirty": git_status_dirty,
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_brand": cpu_brand,
            "cpu_count_logical": os.cpu_count(),
        },
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "compiler": platform.python_compiler(),
        },
        "packages": {
            "rdkit": _safe_version("rdkit"),
            "numpy": _safe_version("numpy"),
            "scipy": _safe_version("scipy"),
            "pandas": _safe_version("pandas"),
            "scikit-learn": _safe_version("sklearn"),
            "lightgbm": _safe_version("lightgbm"),
            "fastapi": _safe_version("fastapi"),
            "pydantic": _safe_version("pydantic"),
            "matplotlib": _safe_version("matplotlib"),
            "opencosmorspy": _safe_version("opencosmorspy"),
        },
        "external_engines": {
            "gromacs_version": gmx_ver,
            "gromacs_available": gmx_bin is not None,
            "vt2005_profiles_available": VT2005_DIR_DEFAULT.is_dir(),
            "orca611_cpcm_26profiles_archive_available": ORCA_CPCM_ZIP_PATH.is_file(),
            "tuhh_orcacosmo_reference_available": TUHH_ORCACOSMO_DIR.is_dir(),
        },
        "input_dataset_sha256": input_hashes,
    }


def write_sha256_manifest(base_dir: Path, out_file: Path) -> dict[str, str]:
    """Compute SHA-256 digests for all tracked result JSON/CSV files in results/."""
    checksums: dict[str, str] = {}
    lines: list[str] = []
    for sub in ("results",):
        folder = base_dir / sub
        if not folder.is_dir():
            continue
        for p in sorted(folder.rglob("*")):
            if not p.is_file() or p.resolve() == out_file.resolve() or p.name == ".DS_Store":
                continue
            rel = p.relative_to(base_dir).as_posix()
            digest = sha256_file(p)
            checksums[rel] = digest
            lines.append(f"{digest}  {rel}")
    out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return checksums
