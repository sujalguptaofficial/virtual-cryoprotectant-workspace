# Copyright 2026 Sujal Gupta
# SPDX-License-Identifier: AGPL-3.0-only (see LICENSE)

"""Localhost origin guards, one-time system readiness preflight, and deleted-file diagnostics."""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import ipaddress
import json
import os
import re
import shlex
import shutil
import sys
import tarfile
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import Request

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VAULT_DIR = Path.home() / ".vcw_local"


def uses_bundled_wheel_data(workspace_root: Path = WORKSPACE_ROOT) -> bool:
    """True when running from an installed Python wheel instead of a source or archive checkout."""
    root = Path(workspace_root)
    if (root / "vcw" / "_bundled_data").is_dir():
        return True
    return (
        not (root / "data").exists()
        and not (root / "pyproject.toml").is_file()
        and not (root / ".git").exists()
    )


def resolve_data_dir(workspace_root: Path = WORKSPACE_ROOT) -> Path:
    """Return data/ in a source checkout, or vcw/_bundled_data/ when installed from a wheel."""
    root = Path(workspace_root)
    if uses_bundled_wheel_data(root):
        return root / "vcw" / "_bundled_data"
    return root / "data"


def workspace_archive_rel_path(workspace_root: Path, rel_path: str) -> str:
    """Return the workspace-relative path used on disk and inside recovery snapshots."""
    if rel_path.startswith("data/") and uses_bundled_wheel_data(workspace_root):
        return f"vcw/_bundled_data/{rel_path.removeprefix('data/')}"
    return rel_path


def resolve_workspace_file(workspace_root: Path, rel_path: str) -> Path:
    """Resolve a required relative path across source checkouts and wheel installations."""
    root = Path(workspace_root)
    return root / workspace_archive_rel_path(root, rel_path)
DEFAULT_RUNTIME_DIR = DEFAULT_VAULT_DIR / "runtime"
RECOVERY_ARCHIVE_NAME = "workspace_recovery.tar.gz"
AUTHOR_EMAIL = "sujalguptaofficial@gmail.com"

COSMOSAC_GIT_URL = "https://github.com/usnistgov/COSMOSAC.git"
OPENCOSMORS_GIT_URL = "https://github.com/TUHH-TVT/openCOSMO-RS_py.git"

LOOPBACK_PEERS = frozenset({"127.0.0.1", "::1", "testclient"})
LOCAL_HOST_NAMES = frozenset({"127.0.0.1", "localhost", "::1"})
TEST_HOST_NAMES = frozenset({"testserver"})
PROXY_HEADER_NAMES = (
    "x-forwarded-for",
    "x-real-ip",
    "forwarded",
    "cf-connecting-ip",
    "cf-visitor",
    "true-client-ip",
    "x-forwarded-host",
    "x-forwarded-proto",
)
SIMPLE_FORM_CONTENT_TYPES = (
    "application/x-www-form-urlencoded",
    "multipart/form-data",
    "text/plain",
)

REQUIRED_PACKAGES: tuple[tuple[str, str, str], ...] = (
    ("rdkit", "rdkit", "Stages 1 to 3 cheminformatics, SMARTS curation, and 3D conformers"),
    ("lightgbm", "lightgbm", "Stage 4 active-learning formulation ensemble"),
    ("scikit-learn", "sklearn", "Stage 4 stratified cross-validation diagnostics"),
    ("scipy", "scipy", "Stage 4 rank-correlation and statistical routines"),
    ("numpy", "numpy", "Continuum solvation matrices and mass-balance arrays"),
    ("pandas", "pandas", "Tabular plate and catalog data handling"),
)

REQUIRED_WORKSPACE_FILES: tuple[tuple[str, str], ...] = (
    ("data/demo_vendor_catalog.csv", "22-compound Stage 1 demo vendor catalog"),
    ("data/pubchem_cryo_benchmark.csv", "32-compound PubChem cryoprotectant benchmark catalog"),
    ("data/literature_vitrification.csv", "30-row published vitrification calibration dataset (Stage 4)"),
    ("data/hopkins2012_cwr_benchmark.csv", "Hopkins et al. (2012) critical warming rate benchmark plate"),
    ("data/sample_96well_upload.csv", "Sample 96-well viability assay plate template"),
    ("data/cosmo_sac_reference_lngamma.json", "NIST COSMO-SAC reference activity coefficient benchmark"),
    ("vcw/stage1_curation.py", "Stage 1 RDKit catalog curation module"),
    ("vcw/stage2_solvation.py", "Stage 2 sigma-profile and solvation module"),
    ("vcw/stage3_gromacs.py", "Stage 3 3D conformer and GROMACS TIP4P/Ice topology module"),
    ("vcw/pipeline_al.py", "Stage 4 96-well recipe synthesis and CWR screening module"),
    ("vcw/cosmo_sac.py", "Pure-Python COSMO-SAC thermodynamic solver"),
    ("vcw/schemas.py", "Pydantic data models and mass-balance validators"),
    ("vcw/static/index.html", "Workspace web interface layout"),
    ("vcw/static/app.js", "Workspace interactive client script"),
    ("vcw/static/styles.css", "Workspace stylesheet"),
)


class VCWAPIError(Exception):
    """HTTP error carrying a machine-readable detail code and user-facing diagnostic fields."""

    def __init__(
        self,
        status_code: int,
        detail_code: str,
        message: str,
        extra: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        bare: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.detail_code = detail_code
        self.message = message
        self.extra = extra or {}
        self.headers = headers or {}
        self.bare = bare

    @property
    def payload(self) -> dict[str, Any]:
        if self.bare:
            return {"detail": self.detail_code}
        body: dict[str, Any] = {"detail": self.detail_code, "message": self.message}
        body.update(self.extra)
        return body


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def is_share_mode() -> bool:
    """Sharing mode is set by vcw --share through VCW_SHARE_MODE=1."""
    return os.environ.get("VCW_SHARE_MODE", "").strip() == "1"


def _socket_peer(request: Request) -> str:
    host = (request.client.host if request.client else "").strip().lower()
    if host.startswith("::ffff:"):
        host = host.removeprefix("::ffff:")
    return host


def _split_host_header(raw_host: str) -> tuple[str, str | None]:
    """Split a Host header value into (hostname, port) and handle [IPv6]:port."""
    value = raw_host.strip().lower()
    if value.startswith("["):
        end = value.find("]")
        if end == -1:
            return value, None
        name = value[1:end]
        rest = value[end + 1 :]
        return name, rest[1:] if rest.startswith(":") else None
    if value.count(":") == 1:
        name, port = value.split(":", 1)
        return name, port
    return value, None


def has_proxy_headers(request: Request) -> bool:
    return any(request.headers.get(name) is not None for name in PROXY_HEADER_NAMES)


def is_trusted_local_request(request: Request) -> bool:
    """True only for a browser on this machine talking to the server directly on loopback."""
    peer = _socket_peer(request)
    if peer not in LOOPBACK_PEERS:
        return False
    if has_proxy_headers(request):
        return False
    host_name, port = _split_host_header(request.headers.get("host", ""))
    if port is not None and not port.isdigit():
        return False
    if host_name in LOCAL_HOST_NAMES:
        return True
    return peer == "testclient" and host_name in TEST_HOST_NAMES


is_loopback_client = is_trusted_local_request


def _clean_ip(candidate: str) -> str | None:
    value = candidate.strip().strip('"')
    if value.startswith("["):
        value = value[1:].split("]", 1)[0]
    elif value.count(":") == 1 and "." in value:
        value = value.split(":", 1)[0]
    try:
        return str(ipaddress.ip_address(value))
    except ValueError:
        return None


def get_forwarded_client_ip(request: Request) -> str | None:
    """Client IP reported by a local reverse proxy or tunnel when socket peer is loopback."""
    if _socket_peer(request) not in LOOPBACK_PEERS:
        return None
    for name in ("cf-connecting-ip", "true-client-ip", "x-real-ip"):
        raw = request.headers.get(name)
        if raw:
            cleaned = _clean_ip(raw)
            if cleaned:
                return cleaned
    xff = request.headers.get("x-forwarded-for")
    if xff:
        cleaned = _clean_ip(xff.split(",")[-1])
        if cleaned:
            return cleaned
    forwarded = request.headers.get("forwarded")
    if forwarded:
        match = re.search(r"for=([^;,]+)", forwarded.split(",")[-1], flags=re.IGNORECASE)
        if match:
            cleaned = _clean_ip(match.group(1))
            if cleaned:
                return cleaned
    if has_proxy_headers(request):
        return "unknown-forwarded"
    return None


def get_client_ip(request: Request) -> str:
    return get_forwarded_client_ip(request) or _socket_peer(request) or "unknown"


def request_is_https(request: Request) -> bool:
    if request.url.scheme == "https":
        return True
    if _socket_peer(request) in LOOPBACK_PEERS:
        proto = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
        if proto == "https":
            return True
        cf_visitor = (request.headers.get("cf-visitor") or "").strip()
        if cf_visitor:
            with contextlib.suppress(json.JSONDecodeError, TypeError, AttributeError):
                if str(json.loads(cf_visitor).get("scheme", "")).strip().lower() == "https":
                    return True
        forwarded = (request.headers.get("forwarded") or "").split(",")[0].strip()
        if forwarded and re.search(r'(?:^|;\s*)proto="?https"?(?:;|$)', forwarded, flags=re.IGNORECASE):
            return True
    return False


def _normalize_origin(scheme: str, host: str, port: str | None) -> str:
    scheme = scheme.lower()
    default_port = {"http": "80", "https": "443"}.get(scheme)
    if port is None or port == default_port:
        return f"{scheme}://{host}"
    return f"{scheme}://{host}:{port}"


def expected_request_origin(request: Request) -> str:
    """Origin a same-origin browser page would send for this request (including port)."""
    scheme = "https" if request_is_https(request) else request.url.scheme
    raw_host = request.headers.get("host", "")
    if _socket_peer(request) in LOOPBACK_PEERS and request.headers.get("x-forwarded-host"):
        raw_host = request.headers["x-forwarded-host"].split(",")[0]
    name, port = _split_host_header(raw_host)
    if ":" in name:
        name = f"[{name}]"
    return _normalize_origin(scheme, name, port)


def parse_origin_header(origin: str) -> str | None:
    parsed = urllib.parse.urlparse(origin.strip())
    if not parsed.scheme or not parsed.hostname:
        return None
    name = parsed.hostname.lower()
    if ":" in name:
        name = f"[{name}]"
    port = str(parsed.port) if parsed.port is not None else None
    return _normalize_origin(parsed.scheme, name, port)


def validate_same_origin_request(request: Request) -> None:
    """Block cross-site, cross-port, and HTML simple-form CSRF requests without requiring login."""

    def fail(message: str) -> VCWAPIError:
        return VCWAPIError(403, "ORIGIN_VALIDATION_FAILED", message)

    sec_fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
    if sec_fetch_site in {"cross-site", "same-site"}:
        raise fail("Cross-site or cross-port browser request was blocked.")

    origin = request.headers.get("origin")
    if origin is not None:
        parsed = parse_origin_header(origin) if origin.strip().lower() != "null" else None
        if parsed is None or parsed != expected_request_origin(request):
            raise fail("Origin does not match this workspace (scheme, host, and port must match).")

    ctype = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
    if ctype in SIMPLE_FORM_CONTENT_TYPES:
        raise fail("Simple HTML form content types are blocked on JSON endpoints; send application/json.")


def _posix_cd_prefix(workspace_root: Path, localhost: bool) -> str:
    if not localhost:
        return ""
    if os.name == "nt":
        return "cd <path-to>/virtual-cryoprotectant-workspace && "
    return f"cd {shlex.quote(str(workspace_root))} && "


def _win_cd_prefix(workspace_root: Path, localhost: bool) -> str:
    if not localhost:
        return ""
    if os.name != "nt":
        return "Set-Location -LiteralPath '<path-to>\\virtual-cryoprotectant-workspace'; "
    escaped = str(workspace_root).replace("'", "''")
    return f"Set-Location -LiteralPath '{escaped}'; "


def build_engine_install_commands(workspace_root: Path = WORKSPACE_ROOT, localhost: bool = False) -> dict[str, dict[str, str]]:
    """Build copy-paste terminal commands for every required and optional runtime engine."""
    px = _posix_cd_prefix(workspace_root, localhost)
    wx = _win_cd_prefix(workspace_root, localhost)

    vt_posix = (
        'mkdir -p "$HOME/.vcw_local" && '
        'rm -rf "$HOME/.vcw_local/COSMOSAC" && '
        f'git clone --depth 1 --filter=blob:none --sparse {COSMOSAC_GIT_URL} "$HOME/.vcw_local/COSMOSAC" && '
        'git -C "$HOME/.vcw_local/COSMOSAC" sparse-checkout set profiles/VT2005 profiles/UD'
    )
    vt_win = (
        'New-Item -ItemType Directory -Force "$HOME\\.vcw_local" | Out-Null; '
        'if (Test-Path "$HOME\\.vcw_local\\COSMOSAC") { Remove-Item -Recurse -Force "$HOME\\.vcw_local\\COSMOSAC" }; '
        f'git clone --depth 1 --filter=blob:none --sparse {COSMOSAC_GIT_URL} "$HOME\\.vcw_local\\COSMOSAC"; '
        'git -C "$HOME\\.vcw_local\\COSMOSAC" sparse-checkout set profiles/VT2005 profiles/UD'
    )

    orca_prof_posix = (
        'mkdir -p "$HOME/.vcw_local" && '
        'rm -rf "$HOME/.vcw_local/openCOSMO-RS_py" && '
        f'git clone --depth 1 --filter=blob:none --sparse {OPENCOSMORS_GIT_URL} "$HOME/.vcw_local/openCOSMO-RS_py" && '
        'git -C "$HOME/.vcw_local/openCOSMO-RS_py" sparse-checkout set tests/COSMO_ORCA'
    )
    orca_prof_win = (
        'New-Item -ItemType Directory -Force "$HOME\\.vcw_local" | Out-Null; '
        'if (Test-Path "$HOME\\.vcw_local\\openCOSMO-RS_py") { Remove-Item -Recurse -Force "$HOME\\.vcw_local\\openCOSMO-RS_py" }; '
        f'git clone --depth 1 --filter=blob:none --sparse {OPENCOSMORS_GIT_URL} "$HOME\\.vcw_local\\openCOSMO-RS_py"; '
        'git -C "$HOME\\.vcw_local\\openCOSMO-RS_py" sparse-checkout set tests/COSMO_ORCA'
    )

    if uses_bundled_wheel_data(workspace_root):
        core_specs = "rdkit lightgbm scikit-learn scipy numpy pandas"
        is_win = os.name == "nt"
        if localhost and shutil.which("uv"):
            if is_win:
                py_wx = sys.executable.replace("'", "''")
                core_posix = f"python -m pip install {core_specs}"
                core_win = f"uv pip install --python '{py_wx}' {core_specs}"
                ocrs_pkg_posix = 'python -m pip install "opencosmorspy>=1.0.0"'
                ocrs_pkg_win = f"uv pip install --python '{py_wx}' 'opencosmorspy>=1.0.0'"
            else:
                py_px = shlex.quote(sys.executable)
                core_posix = f"uv pip install --python {py_px} {core_specs}"
                core_win = f"python -m pip install {core_specs}"
                ocrs_pkg_posix = f"uv pip install --python {py_px} 'opencosmorspy>=1.0.0'"
                ocrs_pkg_win = 'python -m pip install "opencosmorspy>=1.0.0"'
        elif localhost:
            if is_win:
                py_wx = sys.executable.replace("'", "''")
                core_posix = f"python -m pip install {core_specs}"
                core_win = f"& '{py_wx}' -m pip install {core_specs}"
                ocrs_pkg_posix = 'python -m pip install "opencosmorspy>=1.0.0"'
                ocrs_pkg_win = f"& '{py_wx}' -m pip install 'opencosmorspy>=1.0.0'"
            else:
                py_px = shlex.quote(sys.executable)
                core_posix = f"{py_px} -m pip install {core_specs}"
                core_win = f"python -m pip install {core_specs}"
                ocrs_pkg_posix = f"{py_px} -m pip install 'opencosmorspy>=1.0.0'"
                ocrs_pkg_win = 'python -m pip install "opencosmorspy>=1.0.0"'
        else:
            core_posix = f"python -m pip install {core_specs}"
            core_win = f"python -m pip install {core_specs}"
            ocrs_pkg_posix = 'python -m pip install "opencosmorspy>=1.0.0"'
            ocrs_pkg_win = 'python -m pip install "opencosmorspy>=1.0.0"'
        ocrs_posix = f"{ocrs_pkg_posix} && {orca_prof_posix}"
        ocrs_win = f"{ocrs_pkg_win}; {orca_prof_win}"
    else:
        ocrs_posix = f"{px}uv sync --extra cosmors --inexact && {orca_prof_posix}"
        ocrs_win = f"{wx}uv sync --extra cosmors --inexact; {orca_prof_win}"
        core_posix = f"{px}uv sync --inexact"
        core_win = f"{wx}uv sync --inexact"

    return {
        "core": {
            "install_mac": core_posix,
            "install_linux": core_posix,
            "install_windows": core_win,
        },
        "cosmo_sac_vt2005": {
            "install_mac": vt_posix,
            "install_linux": vt_posix,
            "install_windows": vt_win,
        },
        "opencosmors": {
            "install_mac": ocrs_posix,
            "install_linux": ocrs_posix,
            "install_windows": ocrs_win,
        },
        "orcacosmo_profiles": {
            "install_mac": orca_prof_posix,
            "install_linux": orca_prof_posix,
            "install_windows": orca_prof_win,
        },
        "gromacs": {
            "install_mac": "brew install gromacs",
            "install_linux": "sudo apt-get update && sudo apt-get install -y gromacs",
            "install_windows": "wsl --install -d Ubuntu   # then run this workspace inside Ubuntu and install GROMACS with: sudo apt-get update && sudo apt-get install -y gromacs",
        },
        "orca": {
            "install_mac": "Optional: Stage 2 exports ready-to-run ORCA 6 .inp decks built in (or add local orca binary from https://orcaforum.kofo.mpg.de to PATH)",
            "install_linux": "Optional: Stage 2 exports ready-to-run ORCA 6 .inp decks built in (or add local orca binary from https://orcaforum.kofo.mpg.de to PATH)",
            "install_windows": "Optional: Stage 2 exports ready-to-run ORCA 6 .inp decks built in (or add local orca.exe from https://orcaforum.kofo.mpg.de to PATH)",
        },
    }


def build_file_restore_commands(
    rel_paths: list[str],
    workspace_root: Path = WORKSPACE_ROOT,
    localhost: bool = False,
    runtime_dir: Path | None = None,
) -> dict[str, str]:
    """Build copy-paste git checkout (or offline tar snapshot) commands to restore deleted repository files."""
    root_path = Path(workspace_root)
    clean_paths = sorted({p.strip() for p in rel_paths if p and p.strip()})
    if not clean_paths:
        cmds = build_engine_install_commands(root_path, localhost)["core"]
        return dict(cmds)

    px = _posix_cd_prefix(root_path, localhost)
    wx = _win_cd_prefix(root_path, localhost)
    quoted_posix = " ".join(shlex.quote(p) for p in clean_paths)
    quoted_win = " ".join(f"'{p}'" for p in clean_paths)

    if (root_path / ".git").exists():
        return {
            "install_mac": f"{px}git checkout HEAD -- {quoted_posix}",
            "install_linux": f"{px}git checkout HEAD -- {quoted_posix}",
            "install_windows": f"{wx}git checkout HEAD -- {quoted_win}",
        }

    archive_paths = [workspace_archive_rel_path(root_path, p) for p in clean_paths]
    arch_quoted_posix = " ".join(shlex.quote(p) for p in archive_paths)
    arch_quoted_win = " ".join(f"'{p}'" for p in archive_paths)

    eff_runtime = Path(runtime_dir) if runtime_dir is not None else Path(os.environ.get("VCW_RUNTIME_DIR") or DEFAULT_RUNTIME_DIR)
    archive_path = eff_runtime / RECOVERY_ARCHIVE_NAME
    if localhost and archive_path.is_file():
        if os.name == "nt":
            w_arch = str(archive_path).replace("'", "''")
            w_root = str(root_path).replace("'", "''")
            posix_fallback = f'tar -xzf "$HOME/.vcw_local/runtime/{RECOVERY_ARCHIVE_NAME}" {arch_quoted_posix}'
            return {
                "install_mac": posix_fallback,
                "install_linux": posix_fallback,
                "install_windows": f"tar -xzf '{w_arch}' -C '{w_root}' {arch_quoted_win}",
            }
        q_arch_posix = shlex.quote(str(archive_path))
        q_root_posix = shlex.quote(str(root_path))
        return {
            "install_mac": f"tar -xzf {q_arch_posix} -C {q_root_posix} {arch_quoted_posix}",
            "install_linux": f"tar -xzf {q_arch_posix} -C {q_root_posix} {arch_quoted_posix}",
            "install_windows": f'tar -xzf "$HOME\\.vcw_local\\runtime\\{RECOVERY_ARCHIVE_NAME}" {arch_quoted_win}',
        }

    if not localhost:
        return {
            "install_mac": f'tar -xzf "$HOME/.vcw_local/runtime/{RECOVERY_ARCHIVE_NAME}" {arch_quoted_posix}',
            "install_linux": f'tar -xzf "$HOME/.vcw_local/runtime/{RECOVERY_ARCHIVE_NAME}" {arch_quoted_posix}',
            "install_windows": f'tar -xzf "$HOME\\.vcw_local\\runtime\\{RECOVERY_ARCHIVE_NAME}" {arch_quoted_win}',
        }

    joined = ", ".join(clean_paths)
    if os.name == "nt":
        w_root_escaped = str(root_path).replace("'", "''")
        note_posix = f"Re-extract missing archive files ({joined}) into '<path-to>/virtual-cryoprotectant-workspace'"
        note_win = f"Re-extract missing archive files ({joined}) into '{w_root_escaped}'"
    else:
        note_posix = f"Re-extract missing archive files ({joined}) into {shlex.quote(str(root_path))}"
        note_win = f"Re-extract missing archive files ({joined}) into '<path-to>\\virtual-cryoprotectant-workspace'"
    return {
        "install_mac": note_posix,
        "install_linux": note_posix,
        "install_windows": note_win,
    }


class PreflightMonitor:
    """One-time startup integrity check and runtime deleted-file diagnostic tracker."""

    def __init__(
        self,
        runtime_dir: Path | None = None,
        workspace_root: Path = WORKSPACE_ROOT,
    ) -> None:
        env_dir = os.environ.get("VCW_RUNTIME_DIR")
        if runtime_dir is not None:
            self.runtime_dir = Path(runtime_dir)
        elif env_dir:
            self.runtime_dir = Path(env_dir)
        else:
            self.runtime_dir = DEFAULT_RUNTIME_DIR

        self.workspace_root = Path(workspace_root)
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(self.runtime_dir, 0o700)
        if self.runtime_dir.parent.resolve() == DEFAULT_VAULT_DIR.resolve():
            with contextlib.suppress(OSError):
                os.chmod(self.runtime_dir.parent, 0o700)

        self.state_path = self.runtime_dir / "preflight_state.json"
        self.recovery_archive_path = self.runtime_dir / RECOVERY_ARCHIVE_NAME

    def _ensure_recovery_snapshot(self) -> None:
        """Cache a compact recovery archive of required files so .zip downloads without .git can self-heal."""
        if self.recovery_archive_path.is_file() and self.recovery_archive_path.stat().st_size > 0:
            archive_mtime = self.recovery_archive_path.stat().st_mtime
            sources_newer = False
            for rel_path, _ in REQUIRED_WORKSPACE_FILES:
                src_chk = resolve_workspace_file(self.workspace_root, rel_path)
                if not src_chk.is_file() or src_chk.stat().st_size == 0:
                    return
                if src_chk.stat().st_mtime > archive_mtime:
                    sources_newer = True
            if not sources_newer:
                return
        tmp_archive = self.runtime_dir / f".{RECOVERY_ARCHIVE_NAME}.{os.getpid()}.tmp"
        try:
            self.runtime_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(tmp_archive, "w:gz", compresslevel=6) as tf:
                for rel_path, _ in REQUIRED_WORKSPACE_FILES:
                    src = resolve_workspace_file(self.workspace_root, rel_path)
                    if not src.is_file() or src.stat().st_size == 0:
                        tmp_archive.unlink(missing_ok=True)
                        return
                    tf.add(src, arcname=workspace_archive_rel_path(self.workspace_root, rel_path))
            tmp_archive.replace(self.recovery_archive_path)
            with contextlib.suppress(OSError):
                os.chmod(self.recovery_archive_path, 0o600)
        except OSError:
            with contextlib.suppress(OSError):
                tmp_archive.unlink(missing_ok=True)

    def _read_state(self) -> dict[str, Any]:
        if not self.state_path.is_file():
            return {}
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _write_state(self, doc: dict[str, Any]) -> None:
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8")
        with contextlib.suppress(OSError):
            os.chmod(self.state_path, 0o600)

    @staticmethod
    def _probe_package_error(import_name: str, check_import: bool = False) -> BaseException | None:
        try:
            spec = importlib.util.find_spec(import_name)
            if spec is None:
                return ModuleNotFoundError(f"No module named '{import_name}'", name=import_name)
            if check_import or import_name == "lightgbm":
                importlib.import_module(import_name)
            return None
        except (ModuleNotFoundError, ImportError, ValueError, OSError) as exc:
            return exc

    @classmethod
    def _is_package_present(cls, import_name: str, check_import: bool = False) -> bool:
        return cls._probe_package_error(import_name, check_import=check_import) is None

    @staticmethod
    def _env_intentionally_disabled(env_var: str, disable_autodetect_var: str) -> bool:
        if os.environ.get(disable_autodetect_var, "").strip() == "1":
            return True
        if env_var in os.environ:
            val = os.environ[env_var].strip().lower()
            if val in {"", "none", "off", "false", "0"}:
                return True
        return False

    def evaluate(
        self,
        localhost: bool = False,
        *,
        engine_probes: dict[str, bool] | None = None,
        check_imports: bool = False,
    ) -> dict[str, Any]:
        """Verify all required packages and files once, and diagnose any deleted files or profiles."""
        importlib.invalidate_caches()
        prior = self._read_state()
        was_verified = bool(prior.get("verified", False))
        first_verified_at = prior.get("first_verified_at")
        ever_files: set[str] = {str(x) for x in prior.get("ever_present_files", []) if x}
        ever_pkgs: set[str] = {str(x) for x in prior.get("ever_present_packages", []) if x}
        ever_engines: dict[str, bool] = {
            str(k): bool(v) for k, v in (prior.get("ever_present_engines") or {}).items()
        }

        cmds = build_engine_install_commands(self.workspace_root, localhost)
        missing_required: list[dict[str, Any]] = []
        deleted_files: list[str] = []
        missing_packages: list[str] = []

        for pkg_label, import_name, role in REQUIRED_PACKAGES:
            pkg_err = self._probe_package_error(import_name, check_import=check_imports)
            if pkg_err is None:
                ever_pkgs.add(pkg_label)
            else:
                was_present = pkg_label in ever_pkgs
                missing_packages.append(pkg_label)
                err_low = str(pkg_err).lower()
                is_openmp_os_err = isinstance(pkg_err, OSError) and any(
                    tok in err_low for tok in ("libomp", "libgomp", "vcomp")
                )
                pkg_cmds = dict(cmds["core"])
                if is_openmp_os_err:
                    pkg_cmds["install_mac"] = f"brew install libomp && {cmds['core']['install_mac']}"
                    pkg_cmds["install_linux"] = (
                        f"sudo apt-get update && sudo apt-get install -y libgomp1 && {cmds['core']['install_linux']}"
                    )
                    reason_txt = (
                        f"Required native OpenMP runtime library for '{pkg_label}' is missing "
                        "(install libomp on macOS or libgomp1 on Linux)."
                    )
                else:
                    reason_txt = (
                        f"Required Python package '{pkg_label}' was removed from the virtual environment."
                        if was_present
                        else f"Required Python package '{pkg_label}' is not installed."
                    )
                missing_required.append(
                    {
                        "kind": "package",
                        "name": pkg_label,
                        "status": "deleted_or_removed" if was_present else "not_installed",
                        "was_previously_present": was_present,
                        "role": role,
                        "reason": reason_txt,
                        **pkg_cmds,
                    }
                )

        for rel_path, role in REQUIRED_WORKSPACE_FILES:
            full_path = resolve_workspace_file(self.workspace_root, rel_path)
            if full_path.is_file() and full_path.stat().st_size > 0:
                ever_files.add(rel_path)
            else:
                deleted_files.append(rel_path)
                file_cmds = build_file_restore_commands(
                    [rel_path], self.workspace_root, localhost, runtime_dir=self.runtime_dir
                )
                missing_required.append(
                    {
                        "kind": "file",
                        "name": rel_path,
                        "status": "deleted_or_removed",
                        "was_previously_present": True,
                        "role": role,
                        "reason": f"Required workspace file '{rel_path}' was deleted or removed.",
                        **file_cmds,
                    }
                )

        probes = engine_probes or {}
        deleted_optional: list[dict[str, Any]] = []

        vt_now = bool(probes.get("vt2005_available", False))
        if vt_now:
            ever_engines["cosmo_sac_vt2005"] = True
        elif not self._env_intentionally_disabled("VCW_VT2005_DIR", "VCW_DISABLE_VT2005_AUTODETECT"):
            env_vt = os.environ.get("VCW_VT2005_DIR", "").strip()
            env_vt_missing = bool(env_vt and not Path(env_vt).is_dir())
            if ever_engines.get("cosmo_sac_vt2005") or env_vt_missing:
                deleted_optional.append(
                    {
                        "kind": "optional_profiles",
                        "engine_key": "cosmo_sac_vt2005",
                        "name": "NIST VT-2005 sigma profiles",
                        "status": "deleted_or_removed",
                        "was_previously_present": True,
                        "reason": (
                            "NIST VT-2005 sigma profile files were deleted or removed, "
                            "so Stage 2 COSMO-SAC calculations cannot run until re-downloaded."
                        ),
                        **cmds["cosmo_sac_vt2005"],
                    }
                )

        ocrs_pkg_now = bool(probes.get("opencosmors_available", False))
        orca_prof_now = bool(probes.get("water_orcacosmo_available", False))
        if ocrs_pkg_now:
            ever_engines["opencosmors"] = True
        if orca_prof_now:
            ever_engines["orcacosmo_profiles"] = True

        if not self._env_intentionally_disabled("VCW_ORCACOSMO_DIR", "VCW_DISABLE_ORCA_AUTODETECT"):
            env_orca = os.environ.get("VCW_ORCACOSMO_DIR", "").strip()
            env_orca_missing = bool(env_orca and not Path(env_orca).is_dir())
            pkg_removed = bool(ever_engines.get("opencosmors") and not ocrs_pkg_now)
            prof_removed = bool((ever_engines.get("orcacosmo_profiles") or env_orca_missing) and not orca_prof_now)
            if pkg_removed or prof_removed:
                use_cmd = cmds["opencosmors"] if (pkg_removed or not ocrs_pkg_now) else cmds["orcacosmo_profiles"]
                deleted_optional.append(
                    {
                        "kind": "optional_profiles",
                        "engine_key": "opencosmors",
                        "name": "openCOSMO-RS solver / ORCA .orcacosmo reference profiles",
                        "status": "deleted_or_removed",
                        "was_previously_present": True,
                        "reason": (
                            "openCOSMO-RS package or ORCA .orcacosmo profile files (including water.orcacosmo) "
                            "were deleted or removed, so Stage 2 openCOSMO-RS calculations cannot run until restored."
                        ),
                        **use_cmd,
                    }
                )

        gmx_now = bool(probes.get("gromacs_available", False))
        if gmx_now:
            ever_engines["gromacs"] = True
        elif ever_engines.get("gromacs"):
            deleted_optional.append(
                {
                    "kind": "optional_binary",
                    "engine_key": "gromacs",
                    "name": "GROMACS (gmx)",
                    "status": "deleted_or_removed",
                    "was_previously_present": True,
                    "reason": "GROMACS (gmx) was previously detected on this machine and has been removed from PATH.",
                    **cmds["gromacs"],
                }
            )

        if not deleted_files:
            self._ensure_recovery_snapshot()

        ready = len(missing_required) == 0
        now_iso = utc_now_iso()
        if ready:
            verified_flag = True
            first_ts = first_verified_at or now_iso
            one_time_just_completed = not was_verified
            already_verified = was_verified
        else:
            verified_flag = False
            first_ts = first_verified_at
            one_time_just_completed = False
            already_verified = False

        self._write_state(
            {
                "version": 1,
                "verified": verified_flag,
                "first_verified_at": first_ts,
                "last_checked_at": now_iso,
                "ever_present_files": sorted(ever_files),
                "ever_present_packages": sorted(ever_pkgs),
                "ever_present_engines": ever_engines,
            }
        )

        recovery_cmds = self._combine_recovery_commands(
            deleted_files, missing_packages, missing_required, localhost
        )
        summary_msg = self._build_summary_message(ready, deleted_files, missing_packages, deleted_optional)

        return {
            "ready_to_work": ready,
            "verified": verified_flag,
            "already_verified": already_verified,
            "one_time_check_completed": one_time_just_completed,
            "first_verified_at": first_ts,
            "checked_at": now_iso,
            "required_files_total": len(REQUIRED_WORKSPACE_FILES),
            "required_packages_total": len(REQUIRED_PACKAGES),
            "deleted_files": deleted_files,
            "missing_packages": missing_packages,
            "missing_required": missing_required,
            "deleted_optional": deleted_optional,
            "summary_message": summary_msg,
            **recovery_cmds,
        }

    def _combine_recovery_commands(
        self,
        deleted_files: list[str],
        missing_packages: list[str],
        missing_required: list[dict[str, Any]],
        localhost: bool,
    ) -> dict[str, str]:
        core_cmds = dict(build_engine_install_commands(self.workspace_root, localhost)["core"])
        needs_openmp = any(
            item.get("kind") == "package"
            and ("libomp" in str(item.get("install_mac", "")) or "libgomp1" in str(item.get("install_linux", "")))
            for item in missing_required
        )
        if needs_openmp:
            core_cmds["install_mac"] = f"brew install libomp && {core_cmds['install_mac']}"
            core_cmds["install_linux"] = (
                f"sudo apt-get update && sudo apt-get install -y libgomp1 && {core_cmds['install_linux']}"
            )
        if deleted_files and missing_packages:
            file_cmds = build_file_restore_commands(
                deleted_files, self.workspace_root, localhost, runtime_dir=self.runtime_dir
            )
            return {
                "install_mac": f"{file_cmds['install_mac']} && {core_cmds['install_mac']}",
                "install_linux": f"{file_cmds['install_linux']} && {core_cmds['install_linux']}",
                "install_windows": f"{file_cmds['install_windows']}; {core_cmds['install_windows']}",
            }
        if deleted_files:
            return build_file_restore_commands(
                deleted_files, self.workspace_root, localhost, runtime_dir=self.runtime_dir
            )
        if missing_packages:
            return core_cmds
        return {"install_mac": "", "install_linux": "", "install_windows": ""}

    @staticmethod
    def _build_summary_message(
        ready: bool,
        deleted_files: list[str],
        missing_packages: list[str],
        deleted_optional: list[dict[str, Any]],
    ) -> str:
        if not ready:
            parts: list[str] = []
            if deleted_files:
                joined = ", ".join(deleted_files[:4]) + ("..." if len(deleted_files) > 4 else "")
                parts.append(f"Required workspace files were deleted or removed ({joined}).")
            if missing_packages:
                joined_pkg = ", ".join(missing_packages)
                parts.append(f"Required Python packages are missing ({joined_pkg}).")
            parts.append("Paste the recovery command below in your terminal to restore them.")
            return " ".join(parts)
        if deleted_optional:
            names = ", ".join(item["name"] for item in deleted_optional)
            return f"Previously detected optional engine files were deleted or removed ({names}). Paste the command below to restore them."
        return "All required workspace files and scientific Python packages are verified."
