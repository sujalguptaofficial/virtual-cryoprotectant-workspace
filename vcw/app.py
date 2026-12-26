# Copyright 2026 Sujal Gupta
# SPDX-License-Identifier: AGPL-3.0-only (see LICENSE)

"""FastAPI server, four-stage cryobiology routes, system preflight diagnostics, and code workbench."""

from __future__ import annotations

import asyncio
import hashlib
import html
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import math
import os
import platform
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import uuid
from pathlib import Path
from typing import Any, Callable, Literal

from fastapi import Body, FastAPI, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.concurrency import run_in_threadpool

try:
    from vcw import __version__ as VCW_VERSION
except (ModuleNotFoundError, ImportError):
    VCW_VERSION = "1.9.4"

try:
    from vcw.schemas import (
        ExtraSoluteSlot,
        Stage1FilterRequest,
        Stage2OrcaJobStartRequest,
        Stage2OrcaSingleRequest,
        Stage2SolvationRequest,
        Stage3CocktailMDRequest,
        Stage3PrepRequest,
        Stage4ActiveLearningRequest,
        Stage4CustomMixRequest,
    )
except (ModuleNotFoundError, ImportError):

    class ExtraSoluteSlot(BaseModel):  # type: ignore[no-redef]
        model_config = ConfigDict(extra="ignore")
        name: str = Field(..., min_length=1, max_length=120)
        smiles: str = Field(default="", max_length=500)
        pct: float = Field(..., ge=0.0, le=100.0)
        role: Literal["penetrating", "amide", "sugar"] = "penetrating"

    class Stage1FilterRequest(BaseModel):  # type: ignore[no-redef]
        model_config = ConfigDict(extra="ignore")
        csv_text: str | None = Field(default=None, max_length=2_000_000)
        max_penetrating_mw: float = Field(default=180.0, gt=20.0, le=500.0)
        max_penetrating_logp: float = Field(default=0.5, ge=-10.0, le=5.0)
        min_h_bonds: int = Field(default=1, ge=0, le=20)
        max_extracellular_mw: float = Field(default=600.0, gt=100.0, le=2000.0)

        @model_validator(mode="after")
        def _check_mw_bounds(self) -> Stage1FilterRequest:
            if self.max_penetrating_mw > self.max_extracellular_mw:
                raise ValueError("max_penetrating_mw must not exceed max_extracellular_mw.")
            return self

    class Stage2SolvationRequest(BaseModel):  # type: ignore[no-redef]
        model_config = ConfigDict(extra="ignore")
        candidates: list[dict[str, Any]] | None = Field(default=None, max_length=500)
        temps_k: list[float] = Field(default_factory=lambda: [298.15, 253.15])
        solute_mole_fraction: float = Field(default=0.20, gt=0.0, lt=1.0)
        ternary_cpa_wt_pct: float = Field(default=30.0, gt=0.0, lt=90.0)
        ternary_amide_wt_pct: float = Field(default=20.0, gt=0.0, lt=90.0)
        uploaded_orcacosmo: dict[str, str] | None = None
        uploaded_vt2005: dict[str, str] | None = None
        uploaded_sigma_profiles: dict[str, str] | None = None
        run_orca: bool = False

        @model_validator(mode="after")
        def _check_ternary_sum(self) -> Stage2SolvationRequest:
            if self.ternary_cpa_wt_pct + self.ternary_amide_wt_pct > 95.0:
                raise ValueError("ternary_cpa_wt_pct + ternary_amide_wt_pct must not exceed 95.0 wt%.")
            return self

    class Stage2OrcaSingleRequest(BaseModel):  # type: ignore[no-redef]
        model_config = ConfigDict(extra="ignore")
        catalog_id: str = Field(default="CAND_001", min_length=1, max_length=80)
        chemical_name: str = Field(default="Solute", min_length=1, max_length=160)
        canonical_smiles: str = Field(..., min_length=1, max_length=500)

    class Stage2OrcaJobStartRequest(BaseModel):  # type: ignore[no-redef]
        model_config = ConfigDict(extra="ignore")
        candidates: list[dict[str, Any]] = Field(..., min_length=1, max_length=500)
        queue: list[Stage2OrcaSingleRequest] | None = Field(default=None, max_length=500)
        temps_k: list[float] = Field(default_factory=lambda: [298.15, 253.15], min_length=1, max_length=8)
        solute_mole_fraction: float = Field(default=0.20, gt=0.0, lt=1.0)
        ternary_cpa_wt_pct: float = Field(default=30.0, gt=0.0, lt=90.0)
        ternary_amide_wt_pct: float = Field(default=20.0, gt=0.0, lt=90.0)
        uploaded_orcacosmo: dict[str, str] | None = None
        uploaded_vt2005: dict[str, str] | None = None
        uploaded_sigma_profiles: dict[str, str] | None = None
        stage1_run_id: int = Field(default=1, ge=0)
        stage1_snapshot: dict[str, Any] | None = None

        @model_validator(mode="after")
        def _check_job_ternary_sum(self) -> Stage2OrcaJobStartRequest:
            if self.ternary_cpa_wt_pct + self.ternary_amide_wt_pct > 95.0:
                raise ValueError("ternary_cpa_wt_pct + ternary_amide_wt_pct must not exceed 95.0 wt%.")
            return self

    class Stage3PrepRequest(BaseModel):  # type: ignore[no-redef]
        model_config = ConfigDict(extra="ignore")
        candidates: list[dict[str, Any]] | None = Field(default=None, max_length=100)
        run_gmx_solvate: bool = False
        run_gmx_em: bool = True
        box_nm: float = Field(default=3.0, ge=2.0, le=8.0)

    class Stage3CocktailMDRequest(BaseModel):  # type: ignore[no-redef]
        model_config = ConfigDict(extra="ignore")
        penetrating_cpa_name: str = Field(default="Dimethyl sulfoxide", max_length=120)
        penetrating_cpa_smiles: str = Field(default="", max_length=500)
        penetrating_cpa_pct: float = Field(default=24.0, ge=0.0, le=100.0)
        amide_modulator_name: str = Field(default="Formamide", max_length=120)
        amide_modulator_smiles: str = Field(default="", max_length=500)
        amide_modulator_pct: float = Field(default=14.0, ge=0.0, le=100.0)
        extracellular_sugar_name: str = Field(default="D-(+)-Trehalose", max_length=120)
        extracellular_sugar_smiles: str = Field(default="", max_length=500)
        extracellular_sugar_pct: float = Field(default=6.0, ge=0.0, le=100.0)
        water_pct: float | None = Field(default=None, ge=0.0, le=100.0)
        extra_solutes: list[ExtraSoluteSlot] = Field(default_factory=list, max_length=12)
        box_nm: float = Field(default=2.4, ge=2.0, le=4.5)
        temp_k: float = Field(default=253.15, ge=180.0, le=340.0)
        npt_steps: int = Field(default=100, ge=0, le=2500)
        run_gmx_md: bool = True
        candidates: list[dict[str, Any]] | None = Field(default=None, max_length=100)

    class Stage4ActiveLearningRequest(BaseModel):  # type: ignore[no-redef]
        model_config = ConfigDict(extra="ignore")
        candidates: list[dict[str, Any]] | None = Field(default=None, max_length=500)
        solvation_records: list[dict[str, Any]] | None = None
        uploaded_orcacosmo: dict[str, str] | None = None
        uploaded_plate_csv: str | None = Field(default=None, max_length=2_000_000)
        exploration_beta: float = Field(default=1.2, ge=0.0, le=5.0)
        viability_floor_pct: float = Field(default=70.0, ge=0.0, le=100.0)

    class Stage4CustomMixRequest(BaseModel):  # type: ignore[no-redef]
        model_config = ConfigDict(extra="ignore")
        penetrating_cpa_name: str = Field(default="None", max_length=120)
        penetrating_cpa_smiles: str = Field(default="", max_length=500)
        penetrating_cpa_pct: float = Field(default=0.0, ge=0.0, le=100.0)
        amide_modulator_name: str = Field(default="None", max_length=120)
        amide_modulator_smiles: str = Field(default="", max_length=500)
        amide_modulator_pct: float = Field(default=0.0, ge=0.0, le=100.0)
        extracellular_sugar_name: str = Field(default="None", max_length=120)
        extracellular_sugar_smiles: str = Field(default="", max_length=500)
        extracellular_sugar_pct: float = Field(default=0.0, ge=0.0, le=100.0)
        water_pct: float | None = Field(default=None, ge=0.0, le=100.0)
        extra_solutes: list[ExtraSoluteSlot] = Field(default_factory=list, max_length=12)
        candidates: list[dict[str, Any]] | None = Field(default=None, max_length=500)
        solvation_records: list[dict[str, Any]] | None = None
        uploaded_orcacosmo: dict[str, str] | None = None
        uploaded_plate_csv: str | None = Field(default=None, max_length=2_000_000)
        exploration_beta: float = Field(default=1.2, ge=0.0, le=5.0)
        viability_floor_pct: float = Field(default=70.0, ge=0.0, le=100.0)
from vcw.system_preflight import (
    AUTHOR_EMAIL,
    DEFAULT_RUNTIME_DIR,
    WORKSPACE_ROOT,
    PreflightMonitor,
    VCWAPIError,
    _split_host_header,
    build_engine_install_commands,
    build_file_restore_commands,
    is_share_mode,
    is_trusted_local_request,
    resolve_data_dir,
    resolve_workspace_file,
    validate_same_origin_request,
)

DEFAULT_CSP = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
    "font-src 'self' https://fonts.gstatic.com data:; "
    "img-src 'self' data: blob:; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "frame-ancestors 'none'"
)
FALLBACK_503_CSP = (
    "default-src 'none'; "
    "script-src 'unsafe-inline'; "
    "style-src 'unsafe-inline'; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "frame-ancestors 'none'"
)
ALLOWED_LOCAL_HOST_HEADERS = frozenset({"127.0.0.1", "localhost", "::1", "testserver"})

STATIC_DIR = WORKSPACE_ROOT / "vcw" / "static"
DATA_DIR = resolve_data_dir(WORKSPACE_ROOT)

ALLOWED_CODE_MODULES: dict[str, Path] = {
    "stage1": WORKSPACE_ROOT / "vcw" / "stage1_curation.py",
    "stage2": WORKSPACE_ROOT / "vcw" / "stage2_solvation.py",
    "stage3": WORKSPACE_ROOT / "vcw" / "stage3_gromacs.py",
    "stage4": WORKSPACE_ROOT / "vcw" / "pipeline_al.py",
    "pipeline_chem": WORKSPACE_ROOT / "vcw" / "pipeline_chem.py",
    "pipeline_al": WORKSPACE_ROOT / "vcw" / "pipeline_al.py",
    "cosmo_sac": WORKSPACE_ROOT / "vcw" / "cosmo_sac.py",
    "schemas": WORKSPACE_ROOT / "vcw" / "schemas.py",
    "cli": WORKSPACE_ROOT / "vcw" / "cli.py",
    "run_workspace": WORKSPACE_ROOT / "vcw" / "cli.py",
}

DEMO_DATA_FILENAMES: tuple[str, ...] = (
    "demo_vendor_catalog.csv",
    "pubchem_cryo_benchmark.csv",
    "sample_96well_upload.csv",
    "hopkins2012_cwr_benchmark.csv",
    "literature_vitrification.csv",
)

# Upload limits for Stage 2 .orcacosmo files
MAX_ORCACOSMO_FILES = 20
MAX_ORCACOSMO_FILE_BYTES = 2 * 1024 * 1024
MAX_SMILES_LENGTH = 500
# Whole request body cap: 20 files of 2 MB plus room for JSON escaping and candidates
MAX_REQUEST_BODY_BYTES = 48 * 1024 * 1024


class _BodyTooLarge(Exception):
    pass


class BodySizeLimitMiddleware:
    """Reject request bodies above max_bytes, whether or not Content-Length is sent."""

    def __init__(self, app: Any, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def _send_413(self, send: Callable[..., Any]) -> None:
        body = json.dumps(
            {"detail": "REQUEST_TOO_LARGE", "message": f"Request body exceeds {self.max_bytes // (1024 * 1024)} MB."}
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())],
            }
        )
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope: dict[str, Any], receive: Callable[..., Any], send: Callable[..., Any]) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        for name, value in scope.get("headers", []):
            if name == b"content-length":
                try:
                    declared = int(value)
                except ValueError:
                    declared = self.max_bytes + 1
                if declared > self.max_bytes:
                    await self._send_413(send)
                    return

        received = 0
        response_started = False

        async def limited_receive() -> dict[str, Any]:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    raise _BodyTooLarge
            return message

        async def tracking_send(message: dict[str, Any]) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except _BodyTooLarge:
            if not response_started:
                await self._send_413(send)


class OpenTerminalRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    module_name: str = "stage1"
    show_source: bool = False
    dry_run: bool = False
    platform_name: str | None = None
    live_script_source: str | None = None


class ShutdownRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    dry_run: bool = False


class Stage2Request(Stage2SolvationRequest):
    """Stage 2 request plus optional user .orcacosmo / VT-2005 profile files and the ORCA run flag."""

    model_config = ConfigDict(extra="ignore")

    uploaded_orcacosmo: dict[str, str] | None = None
    uploaded_vt2005: dict[str, str] | None = None
    uploaded_sigma_profiles: dict[str, str] | None = None
    run_orca: bool = False


def build_terminal_command(
    target_file: Path,
    platform_name: str = sys.platform,
    *,
    show_source: bool = False,
    launcher_dir: Path | None = None,
    workdir_override: Path | None = None,
) -> list[str]:
    """Argument vector (for shell=False) that opens a terminal in target_file's folder or prints its code."""
    target_resolved = Path(target_file)
    parent_str = str(Path(workdir_override)) if workdir_override is not None else str(target_resolved.parent)
    file_str = str(target_resolved)
    plat = (platform_name or sys.platform).lower()

    if not show_source:
        if plat == "darwin":
            return ["open", "-a", "Terminal", parent_str]

        if plat.startswith("win"):
            escaped_parent = parent_str.replace("'", "''")
            return [
                "cmd.exe",
                "/c",
                "start",
                "powershell",
                "-NoExit",
                "-Command",
                f"Set-Location -LiteralPath '{escaped_parent}'",
            ]

        if plat.startswith("linux"):
            for candidate in ("x-terminal-emulator", "gnome-terminal", "konsole", "xterm"):
                if shutil.which(candidate):
                    return [candidate]
            return ["xdg-open", parent_str]

        raise ValueError(f"Unsupported operating system for terminal launch: {platform_name!r}")

    viewers_root = Path(launcher_dir) if launcher_dir is not None else (DEFAULT_RUNTIME_DIR / "terminal_viewers")
    stem_clean = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in target_resolved.stem) or "module"

    if plat == "darwin":
        viewers_root.mkdir(parents=True, exist_ok=True)
        cmd_file = viewers_root / f"show_{stem_clean}.command"
        q_dir = shlex.quote(parent_str)
        q_file = shlex.quote(file_str)
        q_name = shlex.quote(target_resolved.name)
        line_total = (
            len(target_resolved.read_text(encoding="utf-8", errors="replace").splitlines())
            if target_resolved.is_file()
            else 0
        )
        script_body = (
            "#!/bin/sh\n"
            f"cd {q_dir} || exit 1\n"
            f"printf '\\n=== Virtual Cryoprotectant Workspace: %s (%d lines) ===\\n\\n' {q_name} {line_total}\n"
            f"nl -ba {q_file}\n"
            f"printf '\\n=== End of %s (%d lines printed; interactive shell ready in %s) ===\\n\\n' {q_name} {line_total} {q_dir}\n"
            'exec "${SHELL:-/bin/zsh}" -i\n'
        )
        cmd_file.write_text(script_body, encoding="utf-8")
        os.chmod(cmd_file, 0o700)
        return ["open", "-a", "Terminal", str(cmd_file)]

    if plat.startswith("win"):
        viewers_root.mkdir(parents=True, exist_ok=True)
        bat_file = viewers_root / f"show_{stem_clean}.cmd"
        win_parent = parent_str.replace('"', "").replace("%", "%%")
        win_file = file_str.replace('"', "").replace("%", "%%")
        line_total = (
            len(target_resolved.read_text(encoding="utf-8", errors="replace").splitlines())
            if target_resolved.is_file()
            else 0
        )
        bat_body = (
            "@echo off\r\n"
            "chcp 65001 >nul\r\n"
            "echo.\r\n"
            f"echo === Virtual Cryoprotectant Workspace: {target_resolved.name} ({line_total} lines) ===\r\n"
            "echo.\r\n"
            f'findstr /n "^" "{win_file}"\r\n'
            "echo.\r\n"
            f"echo === End of {target_resolved.name} ({line_total} lines printed) ===\r\n"
            f'cd /d "{win_parent}"\r\n'
        )
        bat_file.write_text(bat_body, encoding="utf-8")
        return [
            "cmd.exe",
            "/c",
            "start",
            "Virtual Cryoprotectant Workspace",
            "/D",
            str(viewers_root),
            "cmd.exe",
            "/d",
            "/k",
            bat_file.name,
        ]

    if plat.startswith("linux"):
        viewers_root.mkdir(parents=True, exist_ok=True)
        sh_file = viewers_root / f"show_{stem_clean}.sh"
        q_dir = shlex.quote(parent_str)
        q_file = shlex.quote(file_str)
        q_name = shlex.quote(target_resolved.name)
        sh_file.write_text(
            "#!/bin/sh\n"
            f"cd {q_dir} || exit 1\n"
            f"printf '\\n=== Virtual Cryoprotectant Workspace: %s ===\\n\\n' {q_name}\n"
            f"nl -ba {q_file}\n"
            'exec "${SHELL:-/bin/bash}" -i\n',
            encoding="utf-8",
        )
        os.chmod(sh_file, 0o700)
        if shutil.which("gnome-terminal"):
            return ["gnome-terminal", "--", str(sh_file)]
        for candidate in ("x-terminal-emulator", "konsole", "xterm"):
            if shutil.which(candidate):
                return [candidate, "-e", str(sh_file)]
        return ["xdg-open", file_str]

    raise ValueError(f"Unsupported operating system for terminal launch: {platform_name!r}")


PACKAGE_DISPLAY_NAMES: dict[str, str] = {
    "sklearn": "scikit-learn",
    "vcw.pipeline_chem": "rdkit",
    "vcw.stage1_curation": "rdkit",
    "vcw.stage2_solvation": "rdkit",
    "vcw.stage3_gromacs": "rdkit",
    "vcw.pipeline_al": "lightgbm",
    "vcw.cosmo_sac": "numpy",
}


def _missing_dependency_error(
    exc: BaseException,
    fallback_module: str = "",
    *,
    localhost: bool = False,
    preflight_report: dict[str, Any] | None = None,
) -> VCWAPIError:
    raw_name = getattr(exc, "name", None) or fallback_module or "scientific-runtime"
    root_name = str(raw_name).split(".")[0] if not str(raw_name).startswith("vcw.") else str(raw_name)
    pkg = PACKAGE_DISPLAY_NAMES.get(str(raw_name), PACKAGE_DISPLAY_NAMES.get(root_name, root_name))
    err_low = str(exc).lower()
    is_openmp_os_err = isinstance(exc, OSError) and any(
        tok in err_low for tok in ("libomp", "libgomp", "vcomp")
    )
    if is_openmp_os_err and pkg == "scientific-runtime":
        pkg = "lightgbm"
    core_cmds = dict(build_engine_install_commands(WORKSPACE_ROOT, localhost)["core"])
    if is_openmp_os_err:
        core_cmds["install_mac"] = f"brew install libomp && {core_cmds['install_mac']}"
        core_cmds["install_linux"] = (
            f"sudo apt-get update && sudo apt-get install -y libgomp1 && {core_cmds['install_linux']}"
        )
    reason_txt = (
        f"Required native OpenMP runtime library for '{pkg}' is missing (install libomp on macOS or libgomp1 on Linux)."
        if is_openmp_os_err
        else f"Required Python package '{pkg}' is missing or was removed from the virtual environment."
    )
    missing_items = (
        preflight_report.get("missing_required")
        if preflight_report and preflight_report.get("missing_required")
        else [
            {
                "kind": "package",
                "name": pkg,
                "status": "deleted_or_removed",
                "reason": reason_txt,
                **core_cmds,
            }
        ]
    )
    msg_txt = (
        f"Native OpenMP runtime library required by '{pkg}' could not be loaded. "
        f"Paste '{core_cmds['install_mac']}' on macOS or '{core_cmds['install_linux']}' on Linux to restore it."
        if is_openmp_os_err
        else (
            f"Required Python package '{pkg}' is missing or was removed from this environment. "
            f"Paste '{core_cmds['install_mac']}' in your terminal (or '{core_cmds['install_windows']}' on Windows) to restore it."
        )
    )
    return VCWAPIError(
        status_code=503,
        detail_code="MISSING_DEPENDENCY",
        message=msg_txt,
        extra={
            "missing_package": pkg,
            "missing_packages": [pkg],
            "deleted_files": preflight_report.get("deleted_files", []) if preflight_report else [],
            "missing_required": missing_items,
            **core_cmds,
        },
    )


def _missing_required_files_error(
    missing_paths: list[str],
    stage_label: str,
    *,
    localhost: bool = False,
    preflight_report: dict[str, Any] | None = None,
    runtime_dir: Path | None = None,
) -> VCWAPIError:
    clean_paths = sorted({p for p in missing_paths if p})
    restore_cmds = build_file_restore_commands(
        clean_paths, WORKSPACE_ROOT, localhost, runtime_dir=runtime_dir
    )
    joined = ", ".join(clean_paths)
    missing_items = (
        preflight_report.get("missing_required")
        if preflight_report and preflight_report.get("missing_required")
        else [
            {
                "kind": "file",
                "name": rel,
                "status": "deleted_or_removed",
                "was_previously_present": True,
                "reason": f"Required workspace file '{rel}' was deleted or removed.",
                **build_file_restore_commands(
                    [rel], WORKSPACE_ROOT, localhost, runtime_dir=runtime_dir
                ),
            }
            for rel in clean_paths
        ]
    )
    return VCWAPIError(
        status_code=503,
        detail_code="MISSING_REQUIRED_FILES",
        message=(
            f"Required workspace files were deleted or removed ({joined}), due to which {stage_label} could not run. "
            f"Paste '{restore_cmds['install_mac']}' in your terminal to restore them."
        ),
        extra={
            "deleted_files": clean_paths,
            "missing_packages": preflight_report.get("missing_packages", []) if preflight_report else [],
            "missing_required": missing_items,
            **restore_cmds,
        },
    )


def _import_or_503(module_name: str, *, localhost: bool = False) -> Any:
    try:
        return importlib.import_module(module_name)
    except (ModuleNotFoundError, ImportError, OSError) as exc:
        raise _missing_dependency_error(exc, fallback_module=module_name, localhost=localhost) from exc


def _require_stage_callable(
    module_name: str,
    func_name: str,
    required_packages: tuple[str, ...],
    *,
    localhost: bool = False,
    monitor: PreflightMonitor | None = None,
) -> Callable[..., Any]:
    module_rel = module_name.replace(".", "/") + ".py"
    module_file = WORKSPACE_ROOT / module_rel
    schemas_file = WORKSPACE_ROOT / "vcw" / "schemas.py"
    missing_mods: list[str] = []
    if not module_file.is_file() or module_file.stat().st_size == 0:
        missing_mods.append(module_rel)
    if not schemas_file.is_file() or schemas_file.stat().st_size == 0:
        missing_mods.append("vcw/schemas.py")
    if missing_mods:
        report = monitor.evaluate(localhost=localhost) if monitor is not None else None
        rt_dir = monitor.runtime_dir if monitor is not None else None
        raise _missing_required_files_error(
            missing_mods, module_name, localhost=localhost, preflight_report=report, runtime_dir=rt_dir
        )

    importlib.invalidate_caches()
    current_target = module_name
    try:
        for pkg in required_packages:
            current_target = pkg
            importlib.import_module(pkg)
        current_target = "vcw.schemas"
        importlib.import_module("vcw.schemas")
        current_target = module_name
        mod = importlib.import_module(module_name)
    except (ModuleNotFoundError, ImportError, OSError) as exc:
        report = monitor.evaluate(localhost=localhost, check_imports=True) if monitor is not None else None
        raise _missing_dependency_error(
            exc, fallback_module=current_target, localhost=localhost, preflight_report=report
        ) from exc

    func = getattr(mod, func_name, None)
    if func is None:
        raise _missing_dependency_error(ImportError(f"Missing {func_name}"), fallback_module=module_name, localhost=localhost)
    return func


def validate_uploaded_orcacosmo(
    files: dict[str, str] | None,
    allow_cas_keys: bool = False,
    *,
    localhost: bool = False,
) -> dict[str, str] | None:
    """Check count, size, and SMILES (or CAS) keys of uploaded profile text. Text is parsed only."""
    if not files:
        return None
    if len(files) > MAX_ORCACOSMO_FILES:
        raise VCWAPIError(
            413, "TOO_MANY_PROFILE_FILES", f"Upload at most {MAX_ORCACOSMO_FILES} profile files per request."
        )

    rdkit_mod = _import_or_503("rdkit", localhost=localhost)
    try:
        from rdkit import Chem, RDLogger
    except (ModuleNotFoundError, ImportError) as exc:
        raise _missing_dependency_error(exc, fallback_module="rdkit", localhost=localhost) from exc
    _ = rdkit_mod

    from vcw.schemas import is_valid_cas_number

    RDLogger.DisableLog("rdApp.*")
    cleaned: dict[str, str] = {}
    for smiles, text in files.items():
        key = (smiles or "").strip()
        is_cas = bool(allow_cas_keys and is_valid_cas_number(key))
        has_ws = any(ch.isspace() for ch in key)
        if not key or len(key) > MAX_SMILES_LENGTH or has_ws or (not is_cas and Chem.MolFromSmiles(key) is None):
            raise VCWAPIError(422, "INVALID_PROFILE_SMILES", f"'{key[:60]}' is not a valid SMILES string.")
        if not isinstance(text, str) or not text.strip():
            raise VCWAPIError(422, "EMPTY_PROFILE_FILE", f"The profile file for '{key[:60]}' is empty.")
        if len(text.encode("utf-8")) > MAX_ORCACOSMO_FILE_BYTES:
            raise VCWAPIError(
                413, "PROFILE_FILE_TOO_LARGE", f"The profile file for '{key[:60]}' is larger than 2 MB."
            )
        if "\x00" in text:
            raise VCWAPIError(422, "BINARY_PROFILE_FILE", f"The file for '{key[:60]}' is not plain text.")
        cleaned[key] = text
    return cleaned


def _windows_install_roots(home_dir: Path) -> list[Path]:
    roots: list[Path] = []
    seen: set[str] = set()
    raw_dirs: list[Path] = []
    for env_key in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"):
        val = os.environ.get(env_key, "").strip()
        if val:
            raw_dirs.append(Path(val))
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app:
        raw_dirs.append(Path(local_app) / "Programs")
    raw_dirs.append(home_dir / "AppData" / "Local" / "Programs")
    if os.name == "nt":
        raw_dirs.extend([Path("C:/Program Files"), Path("C:/Program Files (x86)"), Path("C:/")])
    for root in raw_dirs:
        key = str(root)
        if key not in seen and root.is_dir():
            seen.add(key)
            roots.append(root)
    return roots


def _find_gmx_executable() -> str | None:
    for cmd_name in ("gmx", "gmx_mpi"):
        found = shutil.which(cmd_name)
        if found:
            return found
    home_dir = Path.home()
    conda_prefix = os.environ.get("CONDA_PREFIX", "").strip()
    candidates: list[Path] = []
    if conda_prefix:
        candidates.extend(
            [
                Path(conda_prefix) / "bin" / "gmx",
                Path(conda_prefix) / "bin" / "gmx_mpi",
                Path(conda_prefix) / "Library" / "bin" / "gmx.exe",
            ]
        )
    candidates.extend(
        [
            Path("/opt/homebrew/bin/gmx"),
            Path("/opt/homebrew/bin/gmx_mpi"),
            Path("/usr/local/bin/gmx"),
            Path("/usr/local/gromacs/bin/gmx"),
            Path("/usr/bin/gmx"),
            Path("/usr/bin/gmx_mpi"),
            home_dir / "miniforge3" / "bin" / "gmx",
            home_dir / "miniconda3" / "bin" / "gmx",
        ]
    )
    apps_dir = Path("/Applications")
    if apps_dir.is_dir():
        for app_gmx in sorted(apps_dir.glob("GROMACS*"), reverse=True):
            candidates.append(app_gmx / "bin" / "gmx")
    for win_root in _windows_install_roots(home_dir):
        for win_gmx in sorted(win_root.glob("GROMACS*"), reverse=True):
            candidates.extend([win_gmx / "bin" / "gmx.exe", win_gmx / "gmx.exe"])
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


def _find_orca_executable() -> str | None:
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
    home_dir = Path.home()
    conda_prefix = os.environ.get("CONDA_PREFIX", "").strip()
    candidates: list[Path] = []
    if conda_prefix:
        candidates.extend([Path(conda_prefix) / "bin" / "orca", Path(conda_prefix) / "Scripts" / "orca.exe"])
    candidates.extend(
        [
            Path("/opt/homebrew/bin/orca"),
            Path("/usr/local/bin/orca"),
            Path("/opt/orca/orca"),
            home_dir / "orca" / "orca",
            home_dir / "Library" / "orca" / "orca",
            home_dir / "miniforge3" / "bin" / "orca",
            home_dir / "miniconda3" / "bin" / "orca",
        ]
    )
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    for search_root in (Path("/Applications"), Path("/opt"), home_dir / "Library", home_dir / ".vcw_local", home_dir, home_dir / "Downloads"):
        if search_root.is_dir():
            for app_orca in sorted(search_root.glob("ORCA*"), reverse=True) + sorted(search_root.glob("orca*"), reverse=True):
                if app_orca.is_dir():
                    for cand in (app_orca / "orca", app_orca / "bin" / "orca"):
                        if cand.is_file():
                            return str(cand)
    for win_root in _windows_install_roots(home_dir):
        for win_orca in sorted(win_root.glob("ORCA*"), reverse=True) + sorted(win_root.glob("orca*"), reverse=True):
            for cand in (win_orca / "orca.exe", win_orca / "bin" / "orca.exe"):
                if cand.is_file():
                    return str(cand)
    return None


def _detect_vt2005_dir() -> Path | None:
    try:
        sac_mod = importlib.import_module("vcw.cosmo_sac")
        return sac_mod.resolve_vt2005_dir()
    except Exception:
        return None


def _probe_orcacosmo_status() -> dict[str, Any]:
    """Detect configured or local .orcacosmo directory and water profile without heavy computation."""
    try:
        s2_mod = importlib.import_module("vcw.stage2_solvation")
        probe_fn = getattr(s2_mod, "probe_orcacosmo_status", None)
        if callable(probe_fn):
            info = probe_fn()
            if isinstance(info, dict):
                raw_dir = info.get("orcacosmo_dir")
                return {
                    "orcacosmo_dir": str(raw_dir) if raw_dir else None,
                    "orcacosmo_available": bool(info.get("orcacosmo_available", bool(raw_dir))),
                    "water_orcacosmo_available": bool(info.get("water_orcacosmo_available", False)),
                }
    except Exception:
        pass

    target_dir: Path | None = None
    if "VCW_ORCACOSMO_DIR" in os.environ:
        val = os.environ["VCW_ORCACOSMO_DIR"].strip()
        if val and val.lower() not in {"none", "off", "false", "0"} and Path(val).is_dir():
            target_dir = Path(val).resolve()
    elif os.environ.get("VCW_DISABLE_ORCA_AUTODETECT") != "1":
        user_dir = Path.home() / ".vcw_local" / "openCOSMO-RS_py" / "tests" / "COSMO_ORCA"
        sibling = WORKSPACE_ROOT.parent / "openCOSMO-RS_py" / "tests" / "COSMO_ORCA"
        gen_dir = Path.home() / ".vcw_local" / "orca_generated_cache"
        if user_dir.is_dir() and any(user_dir.rglob("*.orcacosmo")):
            target_dir = user_dir.resolve()
        elif sibling.is_dir() and any(sibling.rglob("*.orcacosmo")):
            target_dir = sibling.resolve()
        elif gen_dir.is_dir() and any(gen_dir.rglob("*.orcacosmo")):
            target_dir = gen_dir.resolve()

    if target_dir is None:
        return {
            "orcacosmo_dir": None,
            "orcacosmo_available": False,
            "water_orcacosmo_available": False,
        }

    any_profile = False
    water_found = False
    for path in target_dir.rglob("*.orcacosmo"):
        rel_parts = path.relative_to(target_dir).parts
        if any(part.startswith("OLD_") for part in rel_parts):
            continue
        any_profile = True
        stem_low = path.stem.lower()
        if stem_low == "water" or "h2o" in stem_low or "water" in stem_low:
            water_found = True
            break

    return {
        "orcacosmo_dir": str(target_dir),
        "orcacosmo_available": any_profile,
        "water_orcacosmo_available": water_found,
    }


def _os_display_label(plat: str) -> str:
    lower = plat.lower()
    if lower == "darwin":
        return "macOS"
    if lower.startswith("win"):
        return "Windows"
    if lower.startswith("linux"):
        return "Linux"
    return plat


def _pkg_info(dist_name: str, module_name: str | None = None) -> tuple[bool, str | None]:
    importlib.invalidate_caches()
    target_mod = module_name or dist_name
    try:
        if importlib.util.find_spec(target_mod) is None:
            return False, None
        if target_mod == "lightgbm":
            importlib.import_module(target_mod)
    except (ModuleNotFoundError, ImportError, ValueError, OSError):
        return False, None
    try:
        return True, importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return True, None


def _require_data_file(
    filename: str,
    stage_label: str,
    *,
    localhost: bool = False,
    monitor: PreflightMonitor | None = None,
) -> str:
    target = DATA_DIR / filename
    rel = f"data/{filename}"
    if not target.is_file() or target.stat().st_size == 0:
        report = monitor.evaluate(localhost=localhost) if monitor is not None else None
        rt_dir = monitor.runtime_dir if monitor is not None else None
        raise _missing_required_files_error(
            [rel], stage_label, localhost=localhost, preflight_report=report, runtime_dir=rt_dir
        )
    return target.read_text(encoding="utf-8")


def _load_default_curated_candidates(localhost: bool = False, monitor: PreflightMonitor | None = None) -> list[dict[str, Any]]:
    curate_catalog_csv = _require_stage_callable(
        "vcw.stage1_curation", "curate_catalog_csv", ("rdkit", "numpy"), localhost=localhost, monitor=monitor
    )
    demo_csv = _require_data_file("demo_vendor_catalog.csv", "Stage 1 catalog curation", localhost=localhost, monitor=monitor)
    return list(curate_catalog_csv(demo_csv).get("candidates", []))


def _sanitize_host_paths(raw_text: str) -> str:
    """Scrub local workstation paths, workspace roots, and temp directories from error strings."""
    cleaned = str(raw_text or "")
    for base_p, token in ((WORKSPACE_ROOT, "<workspace>"), (Path.home(), "<user_home>")):
        for candidate in (str(base_p), str(base_p).replace("\\", "/")):
            if candidate and len(candidate) > 3:
                cleaned = cleaned.replace(candidate, token)
        try:
            res_str = str(base_p.resolve())
            for candidate in (res_str, res_str.replace("\\", "/")):
                if candidate and len(candidate) > 3:
                    cleaned = cleaned.replace(candidate, token)
        except OSError:
            pass
    cleaned = re.sub(
        r"[A-Za-z]:[\\/](?:[^\r\n:'\"]*?[\\/])?(?:AppData[\\/]Local[\\/]Temp|Temp)[\\/][^\s:'\"]+",
        "<temp_sandbox>",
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
    cleaned = re.sub(r"/(?:private/)?var/folders/[^\s:'\"]+", "<temp_sandbox>", cleaned)
    cleaned = re.sub(r"/(?:private/)?tmp/[^\s:'\"]+", "<temp_sandbox>", cleaned)
    return cleaned


def _accepted_kwargs(func: Callable[..., Any], candidates: dict[str, Any]) -> dict[str, Any]:
    params = inspect.signature(func).parameters
    return {k: v for k, v in candidates.items() if k in params}


def create_app(runtime_dir: Path | None = None) -> FastAPI:
    """Build the Virtual Cryoprotectant Workspace FastAPI application."""
    server_boot_id = uuid.uuid4().hex[:16]
    app = FastAPI(
        title="Virtual Cryoprotectant Workspace",
        version=VCW_VERSION,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=MAX_REQUEST_BODY_BYTES)

    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def get_monitor() -> PreflightMonitor:
        effective_dir = (
            Path(runtime_dir)
            if runtime_dir is not None
            else Path(os.environ.get("VCW_RUNTIME_DIR") or DEFAULT_RUNTIME_DIR)
        )
        cached: PreflightMonitor | None = getattr(app.state, "preflight_monitor", None)
        if cached is None or cached.runtime_dir != effective_dir:
            cached = PreflightMonitor(runtime_dir=effective_dir, workspace_root=WORKSPACE_ROOT)
            app.state.preflight_monitor = cached
        return cached

    get_monitor()
    remote_exec_semaphore = asyncio.Semaphore(2)

    def _apply_security_headers(response: Response) -> Response:
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Content-Security-Policy", DEFAULT_CSP)
        return response

    @app.middleware("http")
    async def _enforce_same_origin_on_mutations(request: Request, call_next: Callable[..., Any]) -> Response:
        host_name, host_port = _split_host_header(request.headers.get("host", ""))
        port_ok = host_port is None or host_port.isdigit()
        host_allowed = port_ok and (
            host_name in ALLOWED_LOCAL_HOST_HEADERS
            or (
                is_share_mode()
                and host_name.endswith(".trycloudflare.com")
                and len(host_name) > len(".trycloudflare.com")
            )
        )
        if not host_allowed:
            return _apply_security_headers(JSONResponse(status_code=400, content={"detail": "HOST_NOT_ALLOWED"}))
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            try:
                validate_same_origin_request(request)
            except VCWAPIError as exc:
                return _apply_security_headers(
                    JSONResponse(status_code=exc.status_code, content=exc.payload, headers=exc.headers or None)
                )
        response = await call_next(request)
        if request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return _apply_security_headers(response)

    @app.exception_handler(VCWAPIError)
    async def _handle_vcw_error(_request: Request, exc: VCWAPIError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.payload, headers=exc.headers or None)

    def _scrub_nonfinite_floats(value: Any) -> Any:
        if isinstance(value, float):
            return value if math.isfinite(value) else str(value)
        if isinstance(value, dict):
            return {k: _scrub_nonfinite_floats(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [_scrub_nonfinite_floats(v) for v in value]
        return value

    @app.exception_handler(RequestValidationError)
    async def _handle_request_validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        safe_detail = _scrub_nonfinite_floats(jsonable_encoder(exc.errors()))
        return JSONResponse(status_code=422, content={"detail": safe_detail})

    def _collect_live_engine_probes() -> dict[str, Any]:
        rdkit_ok, rdkit_ver = _pkg_info("rdkit")
        lgb_ok, lgb_ver = _pkg_info("lightgbm")
        cosmors_ok, _ = _pkg_info("opencosmorspy")
        gmx_bin = _find_gmx_executable()
        orca_bin = _find_orca_executable()
        vt2005_dir = _detect_vt2005_dir()
        orca_probe = _probe_orcacosmo_status()
        return {
            "rdkit_ok": rdkit_ok,
            "rdkit_ver": rdkit_ver,
            "lgb_ok": lgb_ok,
            "lgb_ver": lgb_ver,
            "cosmors_ok": cosmors_ok,
            "gmx_bin": gmx_bin,
            "orca_bin": orca_bin,
            "vt2005_dir": vt2005_dir,
            "orca_probe": orca_probe,
            "probe_flags": {
                "vt2005_available": vt2005_dir is not None,
                "opencosmors_available": cosmors_ok,
                "water_orcacosmo_available": bool(orca_probe["water_orcacosmo_available"]),
                "gromacs_available": gmx_bin is not None,
                "orca_available": orca_bin is not None,
            },
        }

    async def execute_diagnosed_stage(
        request: Request,
        stage_label: str,
        required_rel_files: tuple[str, ...],
        func: Callable[..., dict[str, Any]],
        kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        """Validate origin, verify stage files, execute off the event loop, and diagnose file/package deletions."""
        validate_same_origin_request(request)
        localhost = is_trusted_local_request(request)
        monitor = get_monitor()

        checked_rel_files = tuple(dict.fromkeys([*required_rel_files, "vcw/schemas.py"]))
        missing_rel = [
            rel
            for rel in checked_rel_files
            if not resolve_workspace_file(WORKSPACE_ROOT, rel).is_file()
            or resolve_workspace_file(WORKSPACE_ROOT, rel).stat().st_size == 0
        ]
        if missing_rel:
            report = monitor.evaluate(localhost=localhost)
            raise _missing_required_files_error(
                missing_rel,
                stage_label,
                localhost=localhost,
                preflight_report=report,
                runtime_dir=monitor.runtime_dir,
            )

        try:
            if not localhost:
                async with remote_exec_semaphore:
                    return await run_in_threadpool(func, **kwargs)
            return await run_in_threadpool(func, **kwargs)
        except (ModuleNotFoundError, ImportError) as exc:
            report = monitor.evaluate(localhost=localhost, check_imports=True)
            raise _missing_dependency_error(exc, localhost=localhost, preflight_report=report) from exc
        except FileNotFoundError as exc:
            report = monitor.evaluate(localhost=localhost)
            missing_paths = list(report.get("deleted_files") or [])
            if exc.filename:
                with_path = Path(str(exc.filename))
                try:
                    rel_exc = with_path.resolve().relative_to(WORKSPACE_ROOT.resolve()).as_posix()
                    if rel_exc not in missing_paths:
                        missing_paths.append(rel_exc)
                except ValueError:
                    pass
            if missing_paths:
                raise _missing_required_files_error(
                    missing_paths,
                    stage_label,
                    localhost=localhost,
                    preflight_report=report,
                    runtime_dir=monitor.runtime_dir,
                ) from exc
            raise VCWAPIError(422, "FILE_NOT_FOUND", str(exc)) from exc
        except ValueError as exc:
            raise VCWAPIError(422, "VALIDATION_ERROR", str(exc)) from exc
        except VCWAPIError:
            raise
        except Exception as exc:
            report = monitor.evaluate(localhost=localhost, check_imports=True)
            if report.get("deleted_files"):
                raise _missing_required_files_error(
                    list(report["deleted_files"]),
                    stage_label,
                    localhost=localhost,
                    preflight_report=report,
                    runtime_dir=monitor.runtime_dir,
                ) from exc
            if report.get("missing_packages"):
                dep_exc: BaseException = (
                    exc if isinstance(exc, (ImportError, OSError)) else ImportError(report["missing_packages"][0])
                )
                raise _missing_dependency_error(
                    dep_exc,
                    fallback_module=report["missing_packages"][0],
                    localhost=localhost,
                    preflight_report=report,
                ) from exc
            raise

    @app.get("/", response_class=HTMLResponse)
    async def serve_index(request: Request) -> Response:
        static_bundle = (
            ("vcw/static/index.html", STATIC_DIR / "index.html"),
            ("vcw/static/styles.css", STATIC_DIR / "styles.css"),
            ("vcw/static/app.js", STATIC_DIR / "app.js"),
        )
        missing_static = [
            rel for rel, fpath in static_bundle if not fpath.is_file() or fpath.stat().st_size == 0
        ]
        if not missing_static:
            return FileResponse(STATIC_DIR / "index.html", media_type="text/html", headers={"Cache-Control": "no-cache"})
        localhost = is_trusted_local_request(request)
        monitor = get_monitor()
        monitor.evaluate(localhost=localhost)
        restore_cmds = build_file_restore_commands(
            missing_static, WORKSPACE_ROOT, localhost, runtime_dir=monitor.runtime_dir
        )
        escaped_files = ", ".join(f"<code>{html.escape(rel)}</code>" for rel in missing_static)
        mac_cmd = html.escape(restore_cmds["install_mac"])
        win_cmd = html.escape(restore_cmds["install_windows"])
        return HTMLResponse(
            "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            "<title>Virtual Cryoprotectant Workspace | Required UI file missing</title></head>"
            "<body style='font-family:Georgia,serif;background:#fbfaf6;color:#141414;padding:36px;max-width:760px;margin:0 auto;line-height:1.55;'>"
            "<div style='background:#ffffff;border:1px solid #c8c1ae;border-radius:18px;padding:26px 28px;box-shadow:0 12px 32px rgba(20,20,20,0.08);'>"
            "<h1 style='margin:0 0 10px;font-size:1.35rem;'>Required UI file deleted or removed</h1>"
            f"<p style='margin:0 0 16px;color:#45484f;'>The workspace could not load because {escaped_files} was deleted or removed from disk. "
            "Paste the command below into your terminal to restore it, then reload this page.</p>"
            "<p style='margin:0 0 6px;font-weight:600;font-size:0.88rem;'>macOS / Linux:</p>"
            f"<pre id='cmd-posix' style='background:#f5f3ec;border:1px solid #ded9cb;padding:11px 13px;border-radius:9px;overflow-x:auto;margin:0 0 14px;'>{mac_cmd}</pre>"
            "<p style='margin:0 0 6px;font-weight:600;font-size:0.88rem;'>Windows (PowerShell):</p>"
            f"<pre id='cmd-win' style='background:#f5f3ec;border:1px solid #ded9cb;padding:11px 13px;border-radius:9px;overflow-x:auto;margin:0 0 18px;'>{win_cmd}</pre>"
            "<div style='display:flex;gap:10px;flex-wrap:wrap;'>"
            "<button type='button' onclick=\"navigator.clipboard&&navigator.clipboard.writeText(document.getElementById('cmd-posix').textContent)\" "
            "style='padding:8px 15px;border-radius:999px;border:1px solid #141414;background:#ffffff;cursor:pointer;font-family:inherit;'>Copy macOS / Linux command</button>"
            "<button type='button' onclick=\"navigator.clipboard&&navigator.clipboard.writeText(document.getElementById('cmd-win').textContent)\" "
            "style='padding:8px 15px;border-radius:999px;border:1px solid #141414;background:#ffffff;cursor:pointer;font-family:inherit;'>Copy Windows command</button>"
            "<button type='button' onclick='window.location.reload()' "
            "style='padding:8px 16px;border-radius:999px;border:1px solid #141414;background:#141414;color:#ffffff;cursor:pointer;font-family:inherit;'>Reload workspace</button>"
            "</div></div></body></html>",
            status_code=503,
            headers={"Content-Security-Policy": FALLBACK_503_CSP},
        )

    orca_job_lock = threading.Lock()
    orca_job_state: dict[str, Any] = {
        "job_id": 0,
        "status": "idle",
        "percent": 0,
        "current_index": 0,
        "total": 0,
        "current_molecule": "",
        "btn_label": "Run ORCA locally (slow)",
        "headline": "",
        "detail": "",
        "completed_molecules": [],
        "error": None,
        "result": None,
        "stage1_run_id": 0,
        "stage1_snapshot": None,
    }

    def _snapshot_orca_job() -> dict[str, Any]:
        with orca_job_lock:
            snap = dict(orca_job_state)
            snap["completed_molecules"] = list(orca_job_state.get("completed_molecules") or [])
            return snap

    @app.get("/api/system/status")
    async def system_status(request: Request) -> dict[str, Any]:
        monitor = get_monitor()
        localhost = is_trusted_local_request(request)
        live = _collect_live_engine_probes()
        cmds = build_engine_install_commands(WORKSPACE_ROOT, localhost)
        preflight = monitor.evaluate(localhost=localhost, engine_probes=live["probe_flags"])

        orca_probe = live["orca_probe"]
        vt2005_dir = live["vt2005_dir"]
        gmx_bin = live["gmx_bin"]
        orca_bin = live["orca_bin"]
        orca_dir_visible = orca_probe["orcacosmo_dir"] if localhost else None
        orca_mode = "binary_ready" if orca_bin is not None else "inp_deck_export"
        req_pkg_cmds: dict[str, dict[str, str]] = {}
        for item in preflight.get("missing_required", []):
            if item.get("kind") == "package" and isinstance(item.get("name"), str):
                req_pkg_cmds[item["name"].lower()] = {
                    "install_mac": str(item.get("install_mac") or cmds["core"]["install_mac"]),
                    "install_linux": str(item.get("install_linux") or cmds["core"]["install_linux"]),
                    "install_windows": str(item.get("install_windows") or cmds["core"]["install_windows"]),
                }
        rdkit_cmds = req_pkg_cmds.get("rdkit", cmds["core"])
        lgb_cmds = req_pkg_cmds.get("lightgbm", cmds["core"])

        return {
            "status": "ok",
            "server_boot_id": server_boot_id,
            "product": "Virtual Cryoprotectant Workspace",
            "version": VCW_VERSION,
            "license": "AGPL-3.0-only",
            "author": "Sujal Gupta",
            "contact_email": AUTHOR_EMAIL,
            "platform": sys.platform,
            "os_label": _os_display_label(sys.platform),
            "python_version": platform.python_version(),
            "is_localhost": localhost,
            "share_mode": is_share_mode(),
            "rdkit_available": live["rdkit_ok"],
            "rdkit_version": live["rdkit_ver"],
            "lightgbm_available": live["lgb_ok"],
            "lightgbm_version": live["lgb_ver"],
            "opencosmors_available": live["cosmors_ok"],
            "orcacosmo_available": orca_probe["orcacosmo_available"],
            "water_orcacosmo_available": orca_probe["water_orcacosmo_available"],
            "orcacosmo_dir": orca_dir_visible,
            "vt2005_available": vt2005_dir is not None,
            "vt2005_dir": str(vt2005_dir) if (localhost and vt2005_dir is not None) else None,
            "gromacs_available": gmx_bin is not None,
            "orca_available": orca_bin is not None,
            "orca_mode": orca_mode,
            "orca_job": _snapshot_orca_job() if localhost else None,
            "gromacs_path": gmx_bin if localhost else None,
            "engines": {
                "rdkit": {
                    "available": live["rdkit_ok"],
                    "version": live["rdkit_ver"],
                    "required": True,
                    "role": "2D structure curation, SMARTS quarantine, and 3D MMFF94 conformers (Stages 1 to 3)",
                    "install_hint": rdkit_cmds["install_mac"],
                    **rdkit_cmds,
                },
                "lightgbm": {
                    "available": live["lgb_ok"],
                    "version": live["lgb_ver"],
                    "required": True,
                    "role": "Bootstrap active-learning ensemble for 96-well plate design (Stage 4)",
                    "install_hint": lgb_cmds["install_mac"],
                    **lgb_cmds,
                },
                "cosmo_sac_vt2005": {
                    "available": vt2005_dir is not None,
                    "path": str(vt2005_dir) if (localhost and vt2005_dir is not None) else None,
                    "required": False,
                    "role": "Pure-Python COSMO-SAC continuum solvation on NIST VT-2005 sigma profiles (Stage 2)",
                    "install_hint": cmds["cosmo_sac_vt2005"]["install_mac"],
                    **cmds["cosmo_sac_vt2005"],
                },
                "opencosmors": {
                    "available": live["cosmors_ok"],
                    "orcacosmo_available": orca_probe["orcacosmo_available"],
                    "water_orcacosmo_available": orca_probe["water_orcacosmo_available"],
                    "orcacosmo_dir": orca_dir_visible,
                    "required": False,
                    "role": "openCOSMORS24a activity coefficients and TU Hamburg ORCA .orcacosmo profiles (Stage 2)",
                    "install_hint": cmds["opencosmors"]["install_mac"],
                    **cmds["opencosmors"],
                },
                "gromacs": {
                    "available": gmx_bin is not None,
                    "binary": gmx_bin if localhost else None,
                    "required": False,
                    "role": "Explicit 4-site TIP4P/Ice solvation, Steepest-Descent PME minimization, and 253.15 K cocktail NPT (Stage 3)",
                    "install_hint": cmds["gromacs"]["install_mac"],
                    **cmds["gromacs"],
                },
                "orca": {
                    "available": orca_bin is not None,
                    "mode": orca_mode,
                    "run_allowed": localhost,
                    "required": False,
                    "role": "ORCA 6 BP86/def2-TZVPD CPCM .inp deck export or local execution (Stage 2)",
                    "install_hint": cmds["orca"]["install_mac"],
                    **cmds["orca"],
                },
            },
            "preflight": preflight,
            "upload_limits": {
                "max_orcacosmo_files": MAX_ORCACOSMO_FILES,
                "max_orcacosmo_file_bytes": MAX_ORCACOSMO_FILE_BYTES,
            },
        }

    @app.get("/api/system/preflight")
    @app.get("/api/system/diagnose")
    async def system_preflight(request: Request) -> dict[str, Any]:
        monitor = get_monitor()
        localhost = is_trusted_local_request(request)
        live = _collect_live_engine_probes()
        report = monitor.evaluate(localhost=localhost, engine_probes=live["probe_flags"], check_imports=True)
        return {"status": "ok", **report}

    @app.get("/api/demo-data")
    async def get_demo_data(request: Request) -> dict[str, Any]:
        localhost = is_trusted_local_request(request)
        monitor = get_monitor()
        missing = [
            f"data/{fname}"
            for fname in DEMO_DATA_FILENAMES
            if not (DATA_DIR / fname).is_file() or (DATA_DIR / fname).stat().st_size == 0
        ]
        if missing:
            report = monitor.evaluate(localhost=localhost)
            raise _missing_required_files_error(
                missing,
                "loading reference datasets",
                localhost=localhost,
                preflight_report=report,
                runtime_dir=monitor.runtime_dir,
            )

        catalog_csv = (DATA_DIR / "demo_vendor_catalog.csv").read_text(encoding="utf-8")
        pubchem_csv = (DATA_DIR / "pubchem_cryo_benchmark.csv").read_text(encoding="utf-8")
        sample_plate_csv = (DATA_DIR / "sample_96well_upload.csv").read_text(encoding="utf-8")
        hopkins_cwr_csv = (DATA_DIR / "hopkins2012_cwr_benchmark.csv").read_text(encoding="utf-8")
        literature_csv = (DATA_DIR / "literature_vitrification.csv").read_text(encoding="utf-8")
        return {
            "demo_vendor_catalog_csv": catalog_csv,
            "catalog_csv": catalog_csv,
            "pubchem_cryo_benchmark_csv": pubchem_csv,
            "sample_96well_upload_csv": sample_plate_csv,
            "sample_plate_csv": sample_plate_csv,
            "hopkins2012_cwr_benchmark_csv": hopkins_cwr_csv,
            "literature_vitrification_csv": literature_csv,
            "literature_csv": literature_csv,
        }

    @app.post("/api/pipeline/stage1")
    async def pipeline_stage1(
        request: Request,
        payload: Stage1FilterRequest = Body(default_factory=Stage1FilterRequest),
    ) -> dict[str, Any]:
        validate_same_origin_request(request)
        localhost = is_trusted_local_request(request)
        monitor = get_monitor()
        curate_catalog_csv = _require_stage_callable(
            "vcw.stage1_curation", "curate_catalog_csv", ("rdkit", "numpy"), localhost=localhost, monitor=monitor
        )
        has_custom_csv = bool(payload.csv_text and payload.csv_text.strip())
        csv_text = (
            payload.csv_text
            if has_custom_csv
            else _require_data_file(
                "demo_vendor_catalog.csv", "Stage 1 catalog curation", localhost=localhost, monitor=monitor
            )
        )
        if not csv_text or not csv_text.strip():
            raise VCWAPIError(400, "EMPTY_CATALOG_CSV", "Upload or provide a non-empty vendor catalog CSV.")
        req_files = ("vcw/stage1_curation.py",) if has_custom_csv else ("vcw/stage1_curation.py", "data/demo_vendor_catalog.csv")
        return await execute_diagnosed_stage(
            request,
            "Stage 1 catalog curation",
            req_files,
            curate_catalog_csv,
            {
                "csv_text": csv_text,
                "max_penetrating_mw": payload.max_penetrating_mw,
                "max_penetrating_logp": payload.max_penetrating_logp,
                "min_h_bonds": payload.min_h_bonds,
                "max_extracellular_mw": payload.max_extracellular_mw,
            },
        )

    @app.post("/api/pipeline/stage2")
    async def pipeline_stage2(
        request: Request,
        payload: Stage2Request = Body(default_factory=Stage2Request),
    ) -> dict[str, Any]:
        validate_same_origin_request(request)
        localhost = is_trusted_local_request(request)
        monitor = get_monitor()
        evaluate_solvation_stage = _require_stage_callable(
            "vcw.stage2_solvation", "evaluate_solvation_stage", ("rdkit", "numpy"), localhost=localhost, monitor=monitor
        )
        uploaded = validate_uploaded_orcacosmo(payload.uploaded_orcacosmo, allow_cas_keys=False, localhost=localhost)
        merged_vt_raw: dict[str, str] = {}
        if payload.uploaded_sigma_profiles:
            merged_vt_raw.update(payload.uploaded_sigma_profiles)
        if payload.uploaded_vt2005:
            merged_vt_raw.update(payload.uploaded_vt2005)
        uploaded_vt = validate_uploaded_orcacosmo(
            merged_vt_raw or None,
            allow_cas_keys=True,
            localhost=localhost,
        )
        if payload.run_orca and not localhost:
            raise VCWAPIError(
                403, "ORCA_LOCAL_ONLY", "Running ORCA is allowed only from a browser on the machine running the workspace."
            )

        params = inspect.signature(evaluate_solvation_stage).parameters
        if uploaded and "uploaded_orcacosmo" not in params:
            raise VCWAPIError(422, "PROFILE_UPLOAD_UNSUPPORTED", "This Stage 2 engine does not accept uploaded profiles.")
        if payload.run_orca and "run_orca" not in params:
            raise VCWAPIError(422, "ORCA_RUN_UNSUPPORTED", "This Stage 2 engine cannot run ORCA.")

        if payload.candidates is not None and len(payload.candidates) == 0:
            raise VCWAPIError(
                422,
                "EMPTY_CANDIDATES",
                "Zero curated candidates were passed from Stage 1. Relax curation bounds or load a valid catalog.",
            )
        candidates = (
            payload.candidates
            if payload.candidates is not None
            else await run_in_threadpool(_load_default_curated_candidates, localhost, monitor)
        )
        raw_dump = payload.model_dump()
        raw_dump.update(
            {
                "candidates": candidates,
                "temps_k": payload.temps_k,
                "solute_mole_fraction": payload.solute_mole_fraction,
                "uploaded_orcacosmo": uploaded,
                "uploaded_vt2005": uploaded_vt,
                "uploaded_sigma_profiles": None,
                "run_orca": payload.run_orca,
            }
        )
        kwargs = _accepted_kwargs(evaluate_solvation_stage, raw_dump)
        out = await execute_diagnosed_stage(
            request,
            "Stage 2 solvation thermodynamics",
            ("vcw/stage2_solvation.py", "vcw/cosmo_sac.py"),
            evaluate_solvation_stage,
            kwargs,
        )

        live = _collect_live_engine_probes()
        preflight_now = monitor.evaluate(localhost=localhost, engine_probes=live["probe_flags"])
        deleted_solvation = [
            item
            for item in preflight_now.get("deleted_optional", [])
            if item.get("engine_key") in {"cosmo_sac_vt2005", "opencosmors"}
        ]
        if deleted_solvation:
            out["deleted_engine_alert"] = deleted_solvation

        if not localhost:
            out["vt2005_dir"] = None
            for sub_key in ("engines", "engine_status"):
                sub = out.get(sub_key)
                if isinstance(sub, dict):
                    sub["vt2005_dir"] = None
                    sub["vt2005_path"] = None
                    sub["orcacosmo_dir"] = None
                    sub["orca_binary"] = None
        return out

    @app.post("/api/pipeline/stage2/run-orca-one")
    async def pipeline_stage2_run_orca_one(
        request: Request,
        payload: Stage2OrcaSingleRequest,
    ) -> dict[str, Any]:
        validate_same_origin_request(request)
        localhost = is_trusted_local_request(request)
        if not localhost:
            raise VCWAPIError(
                403,
                "ORCA_LOCAL_ONLY",
                "Running ORCA is allowed only from a browser on the machine running the workspace.",
            )
        monitor = get_monitor()
        run_single_orca_profile = _require_stage_callable(
            "vcw.stage2_solvation",
            "run_single_orca_profile",
            ("rdkit", "numpy"),
            localhost=localhost,
            monitor=monitor,
        )
        try:
            return await run_in_threadpool(
                run_single_orca_profile,
                payload.catalog_id,
                payload.chemical_name,
                payload.canonical_smiles,
            )
        except ValueError as exc:
            raise VCWAPIError(422, "INVALID_SOLUTE", _sanitize_host_paths(str(exc))) from exc
        except RuntimeError as exc:
            raise VCWAPIError(409, "ORCA_EXECUTION_FAILED", _sanitize_host_paths(str(exc))) from exc

    @app.post("/api/orca-job/start")
    async def pipeline_stage2_orca_job_start(
        request: Request,
        payload: Stage2OrcaJobStartRequest,
    ) -> dict[str, Any]:
        validate_same_origin_request(request)
        localhost = is_trusted_local_request(request)
        if not localhost:
            raise VCWAPIError(
                403,
                "ORCA_LOCAL_ONLY",
                "Running ORCA is allowed only from a browser on the machine running the workspace.",
            )
        monitor = get_monitor()
        uploaded = validate_uploaded_orcacosmo(payload.uploaded_orcacosmo, allow_cas_keys=False, localhost=localhost)
        merged_vt_raw: dict[str, str] = {}
        if payload.uploaded_sigma_profiles:
            merged_vt_raw.update(payload.uploaded_sigma_profiles)
        if payload.uploaded_vt2005:
            merged_vt_raw.update(payload.uploaded_vt2005)
        uploaded_vt = validate_uploaded_orcacosmo(
            merged_vt_raw or None,
            allow_cas_keys=True,
            localhost=localhost,
        )
        validate_single_orca_solute = _require_stage_callable(
            "vcw.stage2_solvation",
            "validate_single_orca_solute",
            ("rdkit", "numpy"),
            localhost=localhost,
            monitor=monitor,
        )
        run_single_orca_profile = _require_stage_callable(
            "vcw.stage2_solvation",
            "run_single_orca_profile",
            ("rdkit", "numpy"),
            localhost=localhost,
            monitor=monitor,
        )
        evaluate_solvation_stage = _require_stage_callable(
            "vcw.stage2_solvation",
            "evaluate_solvation_stage",
            ("rdkit", "numpy"),
            localhost=localhost,
            monitor=monitor,
        )
        s2_mod = importlib.import_module("vcw.stage2_solvation")
        find_orca_fn = getattr(s2_mod, "_find_orca_binary", _find_orca_executable)
        if not find_orca_fn():
            raise VCWAPIError(409, "ORCA_EXECUTION_FAILED", "Local ORCA 6 binary was not detected on this computer.")

        raw_queue = (
            [
                (it.catalog_id, it.chemical_name, it.canonical_smiles)
                for it in payload.queue
            ]
            if payload.queue
            else [
                (
                    str(c.get("catalog_id") or f"CAND_{idx + 1:03d}"),
                    str(c.get("chemical_name") or c.get("catalog_id") or f"Molecule {idx + 1}"),
                    str(c.get("canonical_smiles") or c.get("smiles") or ""),
                )
                for idx, c in enumerate(payload.candidates)
            ]
        )
        validated_items: list[tuple[str, str, str]] = []
        try:
            for cat_id, chem_name, smi in raw_queue:
                validated_items.append(validate_single_orca_solute(cat_id, chem_name, smi))
        except ValueError as exc:
            raise VCWAPIError(422, "INVALID_SOLUTE", str(exc)) from exc

        if not validated_items:
            raise VCWAPIError(422, "EMPTY_CANDIDATES", "No valid solutes were queued for ORCA 6 execution.")

        with orca_job_lock:
            if orca_job_state["status"] == "running":
                running_snap = dict(orca_job_state)
                running_snap["completed_molecules"] = list(orca_job_state.get("completed_molecules") or [])
                running_snap["already_running"] = True
                return running_snap

            job_id = int(orca_job_state["job_id"]) + 1
            total = len(validated_items)
            first_name = validated_items[0][1]
            orca_job_state.update(
                {
                    "job_id": job_id,
                    "status": "running",
                    "percent": 0,
                    "current_index": 1,
                    "total": total,
                    "current_molecule": first_name,
                    "btn_label": f"Running ORCA... 0% (1/{total})",
                    "headline": f"ORCA 6 DFT running in backend: solving {first_name} (1 of {total})",
                    "detail": "Computing BP86/def2-TZVPD CPCM conductor surface segments...",
                    "completed_molecules": [],
                    "error": None,
                    "result": None,
                    "stage1_run_id": int(payload.stage1_run_id),
                    "stage1_snapshot": payload.stage1_snapshot,
                }
            )

        candidates_copy = [dict(c) for c in payload.candidates]
        temps_copy = list(payload.temps_k)
        solute_mole_fraction_val = float(payload.solute_mole_fraction)
        ternary_cpa_val = float(payload.ternary_cpa_wt_pct)
        ternary_amide_val = float(payload.ternary_amide_wt_pct)

        def _orca_worker() -> None:
            completed_names: list[str] = []
            n_total = len(validated_items)
            try:
                for idx_item, (c_id, c_name, c_smi) in enumerate(validated_items):
                    start_pct = round((idx_item / n_total) * 92)
                    with orca_job_lock:
                        orca_job_state.update(
                            {
                                "percent": start_pct,
                                "current_index": idx_item + 1,
                                "current_molecule": c_name,
                                "btn_label": f"Running ORCA... {start_pct}% ({idx_item + 1}/{n_total})",
                                "headline": f"ORCA 6 DFT running in backend: solving {c_name} ({idx_item + 1} of {n_total})",
                                "detail": (
                                    f"Completed so far ({len(completed_names)}/{n_total}): {', '.join(completed_names)}"
                                    if completed_names
                                    else "Computing BP86/def2-TZVPD CPCM conductor surface segments..."
                                ),
                            }
                        )
                    run_single_orca_profile(c_id, c_name, c_smi)
                    completed_names.append(c_name)
                    done_pct = round(((idx_item + 1) / n_total) * 92)
                    with orca_job_lock:
                        orca_job_state.update(
                            {
                                "percent": done_pct,
                                "current_index": idx_item + 1,
                                "current_molecule": c_name,
                                "completed_molecules": list(completed_names),
                                "btn_label": f"Running ORCA... {done_pct}% ({idx_item + 1}/{n_total})",
                                "headline": f"ORCA 6 DFT finished {c_name} ({idx_item + 1} of {n_total})",
                                "detail": f"Completed so far ({len(completed_names)}/{n_total}): {', '.join(completed_names)}",
                            }
                        )

                with orca_job_lock:
                    orca_job_state.update(
                        {
                            "percent": 96,
                            "btn_label": "Running ORCA... 96%",
                            "headline": "Evaluating openCOSMO-RS binary and 253.15 K ternary activity coefficients...",
                            "detail": f"Completed ORCA 6 surfaces ({len(completed_names)}/{n_total}): {', '.join(completed_names)}",
                        }
                    )

                eval_kwargs = _accepted_kwargs(
                    evaluate_solvation_stage,
                    {
                        "candidates": candidates_copy,
                        "temps_k": temps_copy,
                        "solute_mole_fraction": solute_mole_fraction_val,
                        "ternary_cpa_wt_pct": ternary_cpa_val,
                        "ternary_amide_wt_pct": ternary_amide_val,
                        "uploaded_orcacosmo": uploaded,
                        "uploaded_vt2005": uploaded_vt,
                        "uploaded_sigma_profiles": None,
                        "run_orca": True,
                    },
                )
                stage2_out = evaluate_solvation_stage(**eval_kwargs)
                with orca_job_lock:
                    orca_job_state.update(
                        {
                            "status": "completed",
                            "percent": 100,
                            "btn_label": f"ORCA 6 complete ({len(candidates_copy)}/{len(candidates_copy)})",
                            "headline": "ORCA 6 + openCOSMO-RS complete (100%)",
                            "detail": f"All {len(completed_names)} quantum surfaces solved.",
                            "result": stage2_out,
                            "error": None,
                        }
                    )
            except Exception as exc:
                with orca_job_lock:
                    orca_job_state.update(
                        {
                            "status": "failed",
                            "error": _sanitize_host_paths(str(exc)),
                            "btn_label": "Run ORCA locally (slow)",
                        }
                    )

        threading.Thread(target=_orca_worker, name=f"vcw-orca-job-{job_id}", daemon=True).start()
        return _snapshot_orca_job()

    @app.get("/api/orca-job/status")
    async def pipeline_stage2_orca_job_status(request: Request) -> dict[str, Any]:
        if not is_trusted_local_request(request):
            return {
                "job_id": 0,
                "status": "idle",
                "percent": 0,
                "current_index": 0,
                "total": 0,
                "completed_molecules": [],
            }
        return _snapshot_orca_job()

    @app.post("/api/pipeline/stage3")
    async def pipeline_stage3(
        request: Request,
        payload: Stage3PrepRequest = Body(default_factory=Stage3PrepRequest),
    ) -> dict[str, Any]:
        validate_same_origin_request(request)
        localhost = is_trusted_local_request(request)
        monitor = get_monitor()
        prepare_3d_solvation_stage = _require_stage_callable(
            "vcw.stage3_gromacs", "prepare_3d_solvation_stage", ("rdkit", "numpy"), localhost=localhost, monitor=monitor
        )
        if payload.candidates is not None and len(payload.candidates) == 0:
            raise VCWAPIError(
                422,
                "EMPTY_CANDIDATES",
                "Zero curated candidates were passed from Stage 1. Relax curation bounds or load a valid catalog.",
            )
        candidates = (
            payload.candidates
            if payload.candidates is not None
            else await run_in_threadpool(_load_default_curated_candidates, localhost, monitor)
        )
        kwargs = _accepted_kwargs(
            prepare_3d_solvation_stage,
            {
                "candidates": candidates,
                "run_gmx_solvate": bool(payload.run_gmx_solvate and localhost),
                "run_gmx_em": bool(payload.run_gmx_em and localhost),
                "box_nm": payload.box_nm,
            },
        )
        out = await execute_diagnosed_stage(
            request,
            "Stage 3 3D conformer and GROMACS preparation",
            ("vcw/stage3_gromacs.py",),
            prepare_3d_solvation_stage,
            kwargs,
        )
        live = _collect_live_engine_probes()
        preflight_now = monitor.evaluate(localhost=localhost, engine_probes=live["probe_flags"])
        deleted_gmx = [
            item for item in preflight_now.get("deleted_optional", []) if item.get("engine_key") == "gromacs"
        ]
        if deleted_gmx:
            out["deleted_engine_alert"] = deleted_gmx
        out.pop("gmx_binary", None)
        return out

    @app.post("/api/pipeline/stage3/cocktail-md")
    async def pipeline_stage3_cocktail_md(
        request: Request,
        payload: Stage3CocktailMDRequest = Body(default_factory=Stage3CocktailMDRequest),
    ) -> dict[str, Any]:
        validate_same_origin_request(request)
        localhost = is_trusted_local_request(request)
        if payload.run_gmx_md and not localhost:
            raise VCWAPIError(
                403,
                "MD_LOCAL_ONLY",
                "Running live GROMACS cocktail molecular dynamics is allowed only from a browser on the machine running the workspace.",
            )
        monitor = get_monitor()
        simulate_cocktail_md_box = _require_stage_callable(
            "vcw.stage3_gromacs",
            "simulate_cocktail_md_box",
            ("rdkit", "numpy"),
            localhost=localhost,
            monitor=monitor,
        )
        md_kwargs = _accepted_kwargs(
            simulate_cocktail_md_box,
            {
                "penetrating_cpa_name": payload.penetrating_cpa_name,
                "penetrating_cpa_smiles": payload.penetrating_cpa_smiles,
                "penetrating_cpa_pct": payload.penetrating_cpa_pct,
                "amide_modulator_name": payload.amide_modulator_name,
                "amide_modulator_smiles": payload.amide_modulator_smiles,
                "amide_modulator_pct": payload.amide_modulator_pct,
                "extracellular_sugar_name": payload.extracellular_sugar_name,
                "extracellular_sugar_smiles": payload.extracellular_sugar_smiles,
                "extracellular_sugar_pct": payload.extracellular_sugar_pct,
                "water_pct": payload.water_pct,
                "extra_solutes": payload.extra_solutes,
                "box_nm": payload.box_nm,
                "temp_k": payload.temp_k,
                "npt_steps": payload.npt_steps,
                "run_gmx_md": bool(payload.run_gmx_md and localhost),
                "candidates": payload.candidates,
            },
        )
        out = await execute_diagnosed_stage(
            request,
            "Stage 3 concentrated multi-solute GROMACS cocktail simulation",
            ("vcw/stage3_gromacs.py",),
            simulate_cocktail_md_box,
            md_kwargs,
        )
        out.pop("gmx_binary", None)
        return out

    @app.post("/api/pipeline/stage4")
    async def pipeline_stage4(
        request: Request,
        payload: Stage4ActiveLearningRequest = Body(default_factory=Stage4ActiveLearningRequest),
    ) -> dict[str, Any]:
        validate_same_origin_request(request)
        localhost = is_trusted_local_request(request)
        monitor = get_monitor()
        if payload.candidates is not None and len(payload.candidates) == 0:
            raise VCWAPIError(
                422,
                "EMPTY_CANDIDATES",
                "Zero curated candidates were passed from Stage 1. Relax curation bounds or load a valid catalog.",
            )
        run_active_learning_plate = _require_stage_callable(
            "vcw.pipeline_al",
            "run_active_learning_plate",
            ("rdkit", "numpy", "scipy", "sklearn", "lightgbm"),
            localhost=localhost,
            monitor=monitor,
        )
        candidates = (
            payload.candidates
            if payload.candidates is not None
            else await run_in_threadpool(_load_default_curated_candidates, localhost, monitor)
        )
        uploaded_orca = validate_uploaded_orcacosmo(
            payload.uploaded_orcacosmo, allow_cas_keys=False, localhost=localhost
        )
        s4_kwargs = _accepted_kwargs(
            run_active_learning_plate,
            {
                "candidates": candidates,
                "solvation_records": payload.solvation_records,
                "uploaded_orcacosmo": uploaded_orca,
                "uploaded_plate_csv": payload.uploaded_plate_csv,
                "exploration_beta": payload.exploration_beta,
                "viability_floor_pct": payload.viability_floor_pct,
            },
        )
        req_files: list[str] = ["vcw/pipeline_al.py"]
        if not (payload.uploaded_plate_csv and payload.uploaded_plate_csv.strip()):
            req_files.append("data/literature_vitrification.csv")
        if payload.candidates is None:
            req_files.append("data/demo_vendor_catalog.csv")
        return await execute_diagnosed_stage(
            request,
            "Stage 4 96-well recipe generation",
            tuple(req_files),
            run_active_learning_plate,
            s4_kwargs,
        )

    @app.post("/api/pipeline/stage4/score-mix")
    async def pipeline_stage4_score_mix(
        request: Request,
        payload: Stage4CustomMixRequest = Body(default_factory=Stage4CustomMixRequest),
    ) -> dict[str, Any]:
        validate_same_origin_request(request)
        localhost = is_trusted_local_request(request)
        monitor = get_monitor()
        score_custom_formulation = _require_stage_callable(
            "vcw.pipeline_al",
            "score_custom_formulation",
            ("rdkit", "numpy", "scipy", "sklearn", "lightgbm"),
            localhost=localhost,
            monitor=monitor,
        )
        uploaded_orca = validate_uploaded_orcacosmo(
            payload.uploaded_orcacosmo, allow_cas_keys=False, localhost=localhost
        )
        mix_kwargs = _accepted_kwargs(
            score_custom_formulation,
            {
                "penetrating_cpa_name": payload.penetrating_cpa_name,
                "penetrating_cpa_smiles": payload.penetrating_cpa_smiles,
                "penetrating_cpa_pct": payload.penetrating_cpa_pct,
                "amide_modulator_name": payload.amide_modulator_name,
                "amide_modulator_smiles": payload.amide_modulator_smiles,
                "amide_modulator_pct": payload.amide_modulator_pct,
                "extracellular_sugar_name": payload.extracellular_sugar_name,
                "extracellular_sugar_smiles": payload.extracellular_sugar_smiles,
                "extracellular_sugar_pct": payload.extracellular_sugar_pct,
                "water_pct": payload.water_pct,
                "extra_solutes": payload.extra_solutes,
                "candidates": payload.candidates,
                "solvation_records": payload.solvation_records,
                "uploaded_orcacosmo": uploaded_orca,
                "uploaded_plate_csv": payload.uploaded_plate_csv,
                "exploration_beta": payload.exploration_beta,
                "viability_floor_pct": payload.viability_floor_pct,
            },
        )
        req_files = (
            ("vcw/pipeline_al.py",)
            if (payload.uploaded_plate_csv and payload.uploaded_plate_csv.strip())
            else ("vcw/pipeline_al.py", "data/literature_vitrification.csv")
        )
        return await execute_diagnosed_stage(
            request,
            "Stage 4 custom formulation scoring",
            req_files,
            score_custom_formulation,
            mix_kwargs,
        )

    @app.get("/api/code/{module_name}")
    async def preview_backend_code(module_name: str, request: Request) -> dict[str, Any]:
        localhost = is_trusted_local_request(request)
        monitor = get_monitor()
        target_path = ALLOWED_CODE_MODULES.get(module_name.strip())
        if target_path is None:
            raise VCWAPIError(
                404, "UNKNOWN_CODE_MODULE", f"Module '{module_name}' is not in the authorized workbench module list."
            )
        rel_path = target_path.relative_to(WORKSPACE_ROOT).as_posix()
        if not target_path.is_file() or target_path.stat().st_size == 0:
            report = monitor.evaluate(localhost=localhost)
            raise _missing_required_files_error(
                [rel_path],
                f"Python source preview ({rel_path})",
                localhost=localhost,
                preflight_report=report,
                runtime_dir=monitor.runtime_dir,
            )

        raw_bytes = target_path.read_bytes()
        source_text = raw_bytes.decode("utf-8")
        return {
            "module_name": module_name,
            "filename": target_path.name,
            "relative_path": rel_path,
            "file_path": str(target_path) if localhost else rel_path,
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "line_count": len(source_text.splitlines()),
            "size_bytes": len(raw_bytes),
            "source_code": source_text,
            "content": source_text,
            "is_localhost": localhost,
        }

    @app.post("/api/code/open-terminal")
    async def open_code_in_terminal(payload: OpenTerminalRequest, request: Request) -> dict[str, Any]:
        if not is_trusted_local_request(request):
            raise VCWAPIError(
                403, "TERMINAL_LOCAL_ONLY", "System terminal launch is allowed only from a browser on this machine."
            )
        validate_same_origin_request(request)
        monitor = get_monitor()

        clean_mod = payload.module_name.strip()
        target_path = ALLOWED_CODE_MODULES.get(clean_mod)
        if target_path is None:
            raise VCWAPIError(
                404, "UNKNOWN_CODE_MODULE", f"Module '{payload.module_name}' is not in the authorized module list."
            )
        rel_path = target_path.relative_to(WORKSPACE_ROOT).as_posix()
        if not target_path.is_file() or target_path.stat().st_size == 0:
            report = monitor.evaluate(localhost=True)
            raise _missing_required_files_error(
                [rel_path],
                f"terminal viewer ({rel_path})",
                localhost=True,
                preflight_report=report,
                runtime_dir=monitor.runtime_dir,
            )

        workdir_override: Path | None = None
        effective_show_source = payload.show_source
        if payload.live_script_source is not None and payload.live_script_source.strip():
            raw_live = payload.live_script_source
            if "\x00" in raw_live:
                raise VCWAPIError(422, "INVALID_LIVE_SCRIPT", "Live Python script contains invalid null bytes.")
            if len(raw_live.encode("utf-8")) > 262_144:
                raise VCWAPIError(413, "LIVE_SCRIPT_TOO_LARGE", "Live Python script exceeds 256 KB.")
            live_dir = monitor.runtime_dir / "live_scripts"
            live_dir.mkdir(parents=True, exist_ok=True)
            safe_mod = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in clean_mod) or "stage"
            live_file = live_dir / f"run_{safe_mod}_live.py"
            live_file.write_text(raw_live, encoding="utf-8")
            try:
                os.chmod(live_file, 0o600)
            except OSError:
                pass
            target_path = live_file
            workdir_override = WORKSPACE_ROOT
            effective_show_source = True

        effective_platform = payload.platform_name or sys.platform
        try:
            argv = build_terminal_command(
                target_path,
                platform_name=effective_platform,
                show_source=effective_show_source,
                launcher_dir=monitor.runtime_dir / "terminal_viewers",
                workdir_override=workdir_override,
            )
        except ValueError as exc:
            raise VCWAPIError(400, "UNSUPPORTED_PLATFORM", str(exc)) from exc

        is_dry_run = bool(payload.dry_run or os.environ.get("VCW_TERMINAL_DRY_RUN") == "1")
        if not is_dry_run:
            try:
                subprocess.Popen(argv, shell=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except OSError as exc:
                raise VCWAPIError(500, "TERMINAL_LAUNCH_FAILED", f"Could not launch system terminal: {exc}") from exc

        target_dir_str = str(workdir_override if workdir_override is not None else target_path.parent)
        return {
            "status": "dry_run" if is_dry_run else "launched",
            "module_name": payload.module_name,
            "show_source": effective_show_source,
            "target_file": str(target_path),
            "target_directory": target_dir_str,
            "platform": effective_platform,
            "command": argv,
            "shell": False,
            "message": (
                f"Opened {target_path.name} inside the system terminal."
                if effective_show_source
                else f"Opened {target_dir_str} in the system terminal."
            ),
        }

    @app.post("/api/system/shutdown")
    async def shutdown_local_server(
        request: Request,
        payload: ShutdownRequest = Body(default_factory=ShutdownRequest),
    ) -> dict[str, Any]:
        if not is_trusted_local_request(request):
            raise VCWAPIError(
                403,
                "SHUTDOWN_LOCAL_ONLY",
                "Stopping the local workspace server is allowed only from a browser or terminal on this machine.",
            )
        validate_same_origin_request(request)
        is_dry_run = bool(payload.dry_run or os.environ.get("VCW_SHUTDOWN_DRY_RUN") == "1")
        if not is_dry_run:

            def _trigger_shutdown() -> None:
                try:
                    signal.raise_signal(signal.SIGINT)
                except Exception:
                    try:
                        os.kill(os.getpid(), signal.SIGTERM)
                    except OSError:
                        pass

            timer = threading.Timer(0.25, _trigger_shutdown)
            timer.daemon = True
            timer.start()
        return {
            "status": "dry_run" if is_dry_run else "shutting_down",
            "message": "Local workspace server is turning off.",
        }

    return app


app = create_app()
