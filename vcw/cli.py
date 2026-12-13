# Copyright 2026 Sujal Gupta
# SPDX-License-Identifier: AGPL-3.0-only (see LICENSE)

"""Local launcher for Virtual Cryoprotectant Workspace on macOS, Windows, and Linux."""

from __future__ import annotations

import argparse
import contextlib
import importlib
import importlib.util
import json
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

import uvicorn

from vcw.system_preflight import (
    COSMOSAC_GIT_URL,
    DEFAULT_RUNTIME_DIR,
    DEFAULT_VAULT_DIR,
    OPENCOSMORS_GIT_URL,
    RECOVERY_ARCHIVE_NAME,
    REQUIRED_PACKAGES,
    REQUIRED_WORKSPACE_FILES,
    WORKSPACE_ROOT,
    PreflightMonitor,
    resolve_workspace_file,
    uses_bundled_wheel_data,
    workspace_archive_rel_path,
)

LOOPBACK_BIND_HOSTS = {"127.0.0.1", "localhost", "::1"}
GITHUB_REPO_URL = "https://github.com/sujalguptaofficial/virtual-cryoprotectant-workspace"

THANK_YOU_BANNER = (
    "\n==============================================================================\n"
    "  ##### #   #   ###   #   # #   #   #   #  ###  #   #\n"
    "    #   #   #  #   #  ##  # #  #     # #  #   # #   #\n"
    "    #   #####  #####  # # # ###       #   #   # #   #\n"
    "    #   #   #  #   #  #  ## #  #      #   #   # #   #\n"
    "    #   #   #  #   #  #   # #   #     #    ###   ###\n"
    "\n"
    "  Welcome to Virtual Cryoprotectant Workspace by Sujal Gupta\n"
    f"  {GITHUB_REPO_URL}\n"
    "=============================================================================="
)

LAYER_DIVIDER = (
    "--layer --layer --layer --layer --layer --layer --layer --layer --layer --layer\n"
    "--layer --layer --layer --layer --layer --layer --layer --layer --layer --layer\n"
    "--layer --layer --layer --layer --layer --layer --layer --layer --layer --layer"
)

SHARE_INSTRUCTIONS = """
Sharing mode is on. The server still listens only on 127.0.0.1:{port}.

To give a reviewer a temporary public link, open a second terminal and run:

    cloudflared tunnel --url http://127.0.0.1:{port}

cloudflared prints an https address ending in trycloudflare.com. Send that
address to the reviewer. This program never starts a tunnel by itself.

What changes while sharing:
  - Remote visitors open the four-stage workspace directly without a login wall.
  - Requests that arrive through the tunnel count as remote. Remote visitors
    cannot open a terminal on this computer, cannot run local ORCA or live
    GROMACS processes, and never see host filesystem paths.

To stop sharing, press Ctrl+C in the cloudflared window.
"""


def _browser_connect_host(host: str) -> str:
    return "127.0.0.1" if host in {"0.0.0.0", "::", "localhost"} else host


def _url_host(host: str) -> str:
    connect_host = _browser_connect_host(host)
    if ":" in connect_host and not connect_host.startswith("["):
        return f"[{connect_host}]"
    return connect_host


def _is_port_listening(host: str, port: int, timeout_seconds: float = 0.25) -> bool:
    connect_host = _browser_connect_host(host)
    family = socket.AF_INET6 if ":" in connect_host else socket.AF_INET
    try:
        with socket.socket(family, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout_seconds)
            return sock.connect_ex((connect_host, port)) == 0
    except OSError:
        return False


def _fetch_vcw_status_payload(host: str, port: int, timeout_seconds: float = 1.5) -> dict[str, object] | None:
    status_url = f"http://{_url_host(host)}:{port}/api/system/status"
    req = urllib.request.Request(status_url, method="GET")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout_seconds) as resp:
            if resp.status != 200:
                return None
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
            if isinstance(payload, dict) and (
                payload.get("product") == "Virtual Cryoprotectant Workspace"
                or ("rdkit_available" in payload and "preflight" in payload)
            ):
                return payload
            return None
    except (OSError, ValueError, urllib.error.URLError):
        return None


def _is_vcw_running_at(host: str, port: int, timeout_seconds: float = 1.5) -> bool:
    return _fetch_vcw_status_payload(host, port, timeout_seconds=timeout_seconds) is not None


def _find_next_available_port(host: str, start_port: int, attempts: int = 30) -> int | None:
    bind_host = "127.0.0.1" if host == "localhost" else host
    family = socket.AF_INET6 if ":" in bind_host else socket.AF_INET
    for offset in range(1, attempts + 1):
        cand = start_port + offset
        if cand > 65535:
            break
        if _is_port_listening(host, cand):
            continue
        try:
            with socket.socket(family, socket.SOCK_STREAM) as sock:
                sock.bind((bind_host, cand))
            return cand
        except OSError:
            continue
    return None


def _wait_and_open_browser(host: str, port: int, timeout_seconds: float = 8.0) -> None:
    """Wait until the server accepts connections, then open the default browser."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if _is_port_listening(host, port):
            webbrowser.open(f"http://{_url_host(host)}:{port}")
            return
        time.sleep(0.15)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Launch or manage the Virtual Cryoprotectant Workspace web application.")
    parser.add_argument(
        "action",
        nargs="?",
        choices=("on", "off", "start", "background", "status", "stop"),
        default=None,
        help="Optional lifecycle command: on (background start), off (stop), start (foreground), status.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1, this computer only).")
    parser.add_argument("--port", type=int, default=8765, help="TCP port (default: 8765).")
    parser.add_argument("--no-browser", action="store_true", help="Do not open the browser automatically.")
    parser.add_argument("--no-auto-setup", action="store_true", help="Skip automatic download of missing optional profiles.")
    parser.add_argument("--reload", action="store_true", help="Reload when Python files change (development).")
    parser.add_argument(
        "--background",
        action="store_true",
        help="Start the local server quietly in the background so you can close the terminal window.",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Check whether the local workspace server is currently running.",
    )
    parser.add_argument(
        "--stop",
        action="store_true",
        help="Gracefully turn off the running local workspace server.",
    )
    parser.add_argument(
        "--_daemon-child",
        dest="daemon_child",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Sharing mode for a reviewer behind a tunnel. Prints tunnel instructions; never starts one.",
    )
    return parser


SERVER_STATE_FILENAME = "server_state.json"
SERVER_LOG_FILENAME = "vcw_server.log"


def _effective_runtime_dir(runtime_dir: Path | None = None) -> Path:
    if runtime_dir is not None:
        return Path(runtime_dir)
    return Path(os.environ.get("VCW_RUNTIME_DIR") or DEFAULT_RUNTIME_DIR)


def _read_server_state(runtime_dir: Path | None = None) -> dict[str, object] | None:
    state_file = _effective_runtime_dir(runtime_dir) / SERVER_STATE_FILENAME
    if not state_file.is_file():
        return None
    with contextlib.suppress(OSError, ValueError):
        raw = json.loads(state_file.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return raw
    return None


def _write_server_state(
    host: str,
    port: int,
    pid: int,
    mode: str,
    runtime_dir: Path | None = None,
) -> Path:
    rt_dir = _effective_runtime_dir(runtime_dir)
    rt_dir.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(rt_dir, 0o700)
    state_file = rt_dir / SERVER_STATE_FILENAME
    payload = {
        "pid": int(pid),
        "host": host,
        "port": int(port),
        "url": f"http://{_url_host(host)}:{port}",
        "mode": mode,
        "started_at": int(time.time()),
    }
    state_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with contextlib.suppress(OSError):
        os.chmod(state_file, 0o600)
    return state_file


def _clear_server_state(expected_pid: int | None = None, runtime_dir: Path | None = None) -> None:
    rt_dir = _effective_runtime_dir(runtime_dir)
    state_file = rt_dir / SERVER_STATE_FILENAME
    if not state_file.is_file():
        return
    if expected_pid is not None:
        cur = _read_server_state(rt_dir)
        if cur and isinstance(cur.get("pid"), int) and int(cur["pid"]) != int(expected_pid):
            return
    with contextlib.suppress(OSError):
        state_file.unlink()


def _request_http_shutdown(host: str, port: int, timeout_seconds: float = 2.0) -> bool:
    base_url = f"http://{_url_host(host)}:{port}"
    req = urllib.request.Request(
        f"{base_url}/api/system/shutdown",
        data=b"{}",
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Origin": base_url,
        },
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout_seconds) as resp:
            return resp.status == 200
    except (OSError, urllib.error.URLError):
        return False


def get_server_status(
    host: str = "127.0.0.1",
    port: int = 8765,
    runtime_dir: Path | None = None,
) -> dict[str, object]:
    """Probe whether Virtual Cryoprotectant Workspace is online on host:port or the saved runtime port."""
    saved = _read_server_state(runtime_dir)
    candidates: list[tuple[str, int, int | None, str]] = []
    if saved and isinstance(saved.get("port"), int):
        s_host = str(saved.get("host") or host)
        s_port = int(saved["port"])
        s_pid = int(saved["pid"]) if isinstance(saved.get("pid"), int) else None
        s_mode = str(saved.get("mode") or "foreground")
        candidates.append((s_host, s_port, s_pid, s_mode))
    if not any(h == host and p == port for h, p, _, _ in candidates):
        candidates.append((host, port, None, "foreground"))

    for c_host, c_port, c_pid, c_mode in candidates:
        if _is_vcw_running_at(c_host, c_port):
            return {
                "online": True,
                "host": c_host,
                "port": c_port,
                "url": f"http://{_url_host(c_host)}:{c_port}",
                "pid": c_pid,
                "mode": c_mode,
            }
    return {
        "online": False,
        "host": host,
        "port": port,
        "url": f"http://{_url_host(host)}:{port}",
        "pid": None,
        "mode": None,
    }


def stop_local_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    runtime_dir: Path | None = None,
) -> int:
    """Safely turn off a running local Virtual Cryoprotectant Workspace server without touching unrelated PIDs."""
    rt_dir = _effective_runtime_dir(runtime_dir)
    info = get_server_status(host=host, port=port, runtime_dir=rt_dir)
    if not info["online"]:
        _clear_server_state(runtime_dir=rt_dir)
        print("Virtual Cryoprotectant Workspace is already turned off.")
        return 0

    active_host = str(info["host"])
    active_port = int(info["port"])  # type: ignore[arg-type]
    active_url = str(info["url"])
    saved_pid = int(info["pid"]) if isinstance(info.get("pid"), int) else None

    _request_http_shutdown(active_host, active_port)
    deadline = time.monotonic() + 4.0
    while time.monotonic() < deadline:
        if not _is_port_listening(active_host, active_port):
            _clear_server_state(runtime_dir=rt_dir)
            print(f"Virtual Cryoprotectant Workspace at {active_url} has been turned off.")
            return 0
        time.sleep(0.12)

    if saved_pid and saved_pid > 1 and saved_pid != os.getpid() and _is_vcw_running_at(active_host, active_port):
        if platform.system().lower() == "windows":
            subprocess.run(
                ["taskkill", "/PID", str(saved_pid), "/T", "/F"],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
        else:
            with contextlib.suppress(OSError):
                os.kill(saved_pid, signal.SIGTERM)
        kill_deadline = time.monotonic() + 3.0
        while time.monotonic() < kill_deadline:
            if not _is_port_listening(active_host, active_port):
                break
            time.sleep(0.12)

    if not _is_port_listening(active_host, active_port):
        _clear_server_state(runtime_dir=rt_dir)
        print(f"Virtual Cryoprotectant Workspace at {active_url} has been turned off.")
        return 0

    print(f"Warning: server at {active_url} is still closing. Press Ctrl+C in its terminal window if it remains open.")
    return 1


def _spawn_background_server(
    host: str,
    port: int,
    share: bool,
    runtime_dir: Path | None = None,
) -> tuple[bool, int | None, Path]:
    """Launch a detached local server process and wait until /api/system/status responds HTTP 200."""
    rt_dir = _effective_runtime_dir(runtime_dir)
    rt_dir.mkdir(parents=True, exist_ok=True)
    log_path = rt_dir / SERVER_LOG_FILENAME
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "vcw.cli",
        "--host",
        host,
        "--port",
        str(port),
        "--no-browser",
        "--no-auto-setup",
        "--_daemon-child",
    ]
    if share:
        cmd.append("--share")

    env = os.environ.copy()
    env["VCW_RUNTIME_DIR"] = str(rt_dir)
    env["VCW_WELCOME_SHOWN"] = "1"
    package_parent = str(Path(__file__).resolve().parent.parent)
    existing_pypath = env.get("PYTHONPATH", "").strip()
    if existing_pypath:
        pypath_parts = existing_pypath.split(os.pathsep)
        if package_parent not in pypath_parts:
            env["PYTHONPATH"] = os.pathsep.join([package_parent, existing_pypath])
    else:
        env["PYTHONPATH"] = package_parent
    popen_kwargs: dict[str, object] = {
        "cwd": str(WORKSPACE_ROOT),
        "env": env,
        "stdin": subprocess.DEVNULL,
    }
    if platform.system().lower() == "windows":
        creation_flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(
            subprocess, "DETACHED_PROCESS", 0
        )
        popen_kwargs["creationflags"] = creation_flags
    else:
        popen_kwargs["start_new_session"] = True

    with open(log_path, "ab") as log_handle:
        proc = subprocess.Popen(cmd, stdout=log_handle, stderr=log_handle, **popen_kwargs)  # type: ignore[arg-type]

    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False, None, log_path
        if _is_vcw_running_at(host, port):
            _write_server_state(host, port, proc.pid, mode="background", runtime_dir=rt_dir)
            return True, proc.pid, log_path
        time.sleep(0.15)
    return _is_vcw_running_at(host, port), proc.pid, log_path


def format_welcome_banner() -> str:
    """Return the startup thank-you and welcome header."""
    return THANK_YOU_BANNER


def parse_auto_downloaded_items(raw_value: str | None) -> list[str]:
    """Parse semicolon- or newline-delimited items recorded by the platform launcher."""
    if not raw_value:
        return []
    seen: set[str] = set()
    items: list[str] = []
    for piece in raw_value.replace("\n", ";").split(";"):
        cleaned = piece.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            items.append(cleaned)
    return items


def _env_disabled(env_var: str, disable_flag: str) -> bool:
    if os.environ.get(disable_flag, "").strip() == "1":
        return True
    if env_var in os.environ:
        val = os.environ[env_var].strip().lower()
        if val in {"", "none", "off", "false", "0"}:
            return True
    return False


def _vt2005_profiles_present(workspace_root: Path, vault_dir: Path) -> bool:
    if _env_disabled("VCW_VT2005_DIR", "VCW_DISABLE_VT2005_AUTODETECT"):
        return False
    env_vt = os.environ.get("VCW_VT2005_DIR", "").strip()
    if env_vt:
        return (Path(env_vt) / "Sigma_Profile_Database_Index_v2.txt").is_file()
    user_vt_idx = vault_dir / "COSMOSAC" / "profiles" / "VT2005" / "Sigma_Profile_Database_Index_v2.txt"
    sibling_vt_idx = workspace_root.parent / "COSMOSAC" / "profiles" / "VT2005" / "Sigma_Profile_Database_Index_v2.txt"
    return user_vt_idx.is_file() or sibling_vt_idx.is_file()


def _dir_has_water_orcacosmo(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    for path in directory.rglob("*.orcacosmo"):
        rel_parts = path.relative_to(directory).parts
        if any(part.startswith("OLD_") for part in rel_parts):
            continue
        stem_low = path.stem.lower()
        if stem_low == "water" or "h2o" in stem_low or "water" in stem_low:
            return True
    return False


def _orcacosmo_profiles_present(workspace_root: Path, vault_dir: Path) -> bool:
    if _env_disabled("VCW_ORCACOSMO_DIR", "VCW_DISABLE_ORCA_AUTODETECT"):
        return False
    env_orca = os.environ.get("VCW_ORCACOSMO_DIR", "").strip()
    if env_orca:
        return _dir_has_water_orcacosmo(Path(env_orca))
    user_orca_dir = vault_dir / "openCOSMO-RS_py" / "tests" / "COSMO_ORCA"
    sibling_orca_dir = workspace_root.parent / "openCOSMO-RS_py" / "tests" / "COSMO_ORCA"
    return _dir_has_water_orcacosmo(user_orca_dir) or _dir_has_water_orcacosmo(sibling_orca_dir)


def _gmx_present() -> bool:
    if shutil.which("gmx") or shutil.which("gmx_mpi"):
        return True
    with contextlib.suppress(Exception):
        from vcw.app import _find_gmx_executable

        return bool(_find_gmx_executable())
    return False


def _usable_git_executable() -> str | None:
    """Return a working git binary without triggering the macOS Xcode Command Line Tools dialog."""
    git_bin = shutil.which("git")
    if not git_bin:
        return None
    if platform.system().lower() == "darwin" and Path(git_bin).as_posix() == "/usr/bin/git":
        try:
            xc = subprocess.run(["xcode-select", "-p"], capture_output=True, text=True, timeout=3, check=False)
            if xc.returncode != 0:
                return None
        except (OSError, subprocess.SubprocessError):
            return None
    try:
        ver = subprocess.run([git_bin, "--version"], capture_output=True, text=True, timeout=3, check=False)
        return git_bin if ver.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def restore_missing_workspace_files(
    workspace_root: Path = WORKSPACE_ROOT,
    runtime_dir: Path | None = None,
) -> list[str]:
    """Restore accidentally deleted tracked workspace files from git or the local recovery snapshot."""
    missing_rel = [
        rel
        for rel, _ in REQUIRED_WORKSPACE_FILES
        if not resolve_workspace_file(workspace_root, rel).is_file()
        or resolve_workspace_file(workspace_root, rel).stat().st_size == 0
    ]
    if not missing_rel:
        return []

    git_bin = _usable_git_executable()
    if git_bin and (workspace_root / ".git").exists():
        print(f"Checking workspace files: restoring {len(missing_rel)} missing file(s) from git...")
        subprocess.run(
            [git_bin, "-C", str(workspace_root), "checkout", "HEAD", "--", *missing_rel],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

    still_missing = [
        rel
        for rel in missing_rel
        if not resolve_workspace_file(workspace_root, rel).is_file()
        or resolve_workspace_file(workspace_root, rel).stat().st_size == 0
    ]
    if still_missing:
        eff_runtime = (
            Path(runtime_dir)
            if runtime_dir is not None
            else Path(os.environ.get("VCW_RUNTIME_DIR") or DEFAULT_RUNTIME_DIR)
        )
        archive_path = eff_runtime / RECOVERY_ARCHIVE_NAME
        if archive_path.is_file():
            wanted_targets: dict[str, Path] = {}
            for rel in still_missing:
                target_dest = resolve_workspace_file(workspace_root, rel).resolve()
                wanted_targets[workspace_archive_rel_path(workspace_root, rel)] = target_dest
                wanted_targets[rel] = target_dest
            with contextlib.suppress(OSError, tarfile.TarError):
                with tarfile.open(archive_path, "r:gz") as tf:
                    for member in tf.getmembers():
                        dest = wanted_targets.get(member.name)
                        if member.isfile() and dest is not None:
                            if workspace_root.resolve() in dest.parents:
                                dest.parent.mkdir(parents=True, exist_ok=True)
                                extracted = tf.extractfile(member)
                                if extracted is not None:
                                    dest.write_bytes(extracted.read())

    restored_count = sum(
        1
        for rel in missing_rel
        if resolve_workspace_file(workspace_root, rel).is_file()
        and resolve_workspace_file(workspace_root, rel).stat().st_size > 0
    )
    if restored_count > 0:
        return ["Required workspace modules and reference datasets"]
    return []


def _sparse_clone_profiles(git_bin: str, repo_url: str, dest_dir: Path, sparse_paths: list[str]) -> bool:
    """Perform a shallow sparse git checkout into ~/.vcw_local without touching the app repo."""
    try:
        dest_dir.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(dest_dir.parent, 0o700)
        if dest_dir.exists():
            shutil.rmtree(dest_dir, ignore_errors=True)
        clone_proc = subprocess.run(
            [git_bin, "clone", "--depth", "1", "--filter=blob:none", "--sparse", repo_url, str(dest_dir)],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if clone_proc.returncode != 0:
            return False
        sparse_proc = subprocess.run(
            [git_bin, "-C", str(dest_dir), "sparse-checkout", "set", *sparse_paths],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        return sparse_proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _archive_download_profiles(tar_url: str, dest_dir: Path, sparse_paths: list[str]) -> bool:
    """Download and extract requested profile subdirectories over HTTPS without requiring git."""
    import tempfile

    clean_prefixes = [p.strip("/") + "/" for p in sparse_paths if p.strip("/")]
    if not clean_prefixes:
        return False
    try:
        dest_dir.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(dest_dir.parent, 0o700)
        with tempfile.TemporaryDirectory(prefix="vcw_prof_") as tmp_root:
            archive_file = Path(tmp_root) / "profiles.tar.gz"
            req = urllib.request.Request(tar_url, headers={"User-Agent": "Virtual-Cryoprotectant-Workspace/1.9"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                archive_file.write_bytes(resp.read())
            if dest_dir.exists():
                shutil.rmtree(dest_dir, ignore_errors=True)
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_resolved = dest_dir.resolve()
            extracted_any = False
            with tarfile.open(archive_file, "r:gz") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    parts = Path(member.name).parts
                    if len(parts) < 2:
                        continue
                    rel_inside = "/".join(parts[1:])
                    if not any(rel_inside.startswith(pref) for pref in clean_prefixes):
                        continue
                    out_file = (dest_dir / rel_inside).resolve()
                    if dest_resolved not in out_file.parents:
                        continue
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                    src_f = tf.extractfile(member)
                    if src_f is not None:
                        out_file.write_bytes(src_f.read())
                        extracted_any = True
            return extracted_any
    except (OSError, tarfile.TarError, urllib.error.URLError):
        return False


def auto_fulfill_missing_requirements(
    workspace_root: Path = WORKSPACE_ROOT,
    vault_dir: Path = DEFAULT_VAULT_DIR,
) -> list[str]:
    """Check and automatically download missing packages or quantum profile caches when launched directly."""
    downloaded: list[str] = []
    git_bin = _usable_git_executable()
    uv_bin = shutil.which("uv")

    # 1. Restore any accidentally deleted tracked workspace files
    downloaded.extend(restore_missing_workspace_files(workspace_root=workspace_root))

    # 2. Core Python scientific packages
    importlib.invalidate_caches()
    missing_core = [
        pkg_label
        for pkg_label, import_name, _ in REQUIRED_PACKAGES
        if importlib.util.find_spec(import_name) is None
    ]
    if missing_core and uv_bin and (workspace_root / "pyproject.toml").is_file():
        print(f"Checking core Python packages: installing missing {', '.join(missing_core)}...")
        proc = subprocess.run(
            [uv_bin, "sync", "--inexact", "--no-install-project"],
            cwd=str(workspace_root),
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        importlib.invalidate_caches()
        if proc.returncode == 0:
            downloaded.append(f"Core scientific Python packages ({', '.join(missing_core)})")

    allow_sys_bin = (
        not uses_bundled_wheel_data(workspace_root) and (workspace_root / "pyproject.toml").is_file()
    ) or os.environ.get("VCW_ALLOW_SYSTEM_BINARY_INSTALL", "").strip() == "1"

    # 2b. Native OpenMP runtime required by LightGBM (libomp on macOS, libgomp1 on Linux)
    if allow_sys_bin and os.environ.get("VCW_SKIP_SYSTEM_BINARY_INSTALL", "").strip() != "1":
        if importlib.util.find_spec("lightgbm") is not None:
            lgb_loads = True
            try:
                importlib.import_module("lightgbm")
            except Exception:
                lgb_loads = False
            if not lgb_loads:
                sys_name = platform.system().lower()
                if sys_name == "darwin" and shutil.which("brew"):
                    print("Checking LightGBM OpenMP runtime (libomp): missing, installing via Homebrew...")
                    if subprocess.run(["brew", "install", "libomp"], check=False, timeout=300).returncode == 0:
                        downloaded.append("OpenMP runtime library (libomp for LightGBM)")
                elif sys_name == "linux" and shutil.which("apt-get"):
                    if hasattr(os, "geteuid") and os.geteuid() == 0:
                        print("Checking LightGBM OpenMP runtime (libgomp1): missing, installing via apt-get...")
                        subprocess.run(["apt-get", "update"], check=False, timeout=180)
                        if (
                            subprocess.run(
                                ["apt-get", "install", "-y", "--no-install-recommends", "libgomp1"],
                                check=False,
                                timeout=300,
                            ).returncode
                            == 0
                        ):
                            downloaded.append("OpenMP runtime library (libgomp1 for LightGBM)")
                    elif shutil.which("sudo"):
                        sudo_ok = (
                            subprocess.run(["sudo", "-n", "true"], capture_output=True, check=False, timeout=5).returncode == 0
                        )
                        if sudo_ok:
                            print("Checking LightGBM OpenMP runtime (libgomp1): missing, installing via sudo apt-get...")
                            subprocess.run(["sudo", "apt-get", "update"], check=False, timeout=180)
                            if (
                                subprocess.run(
                                    ["sudo", "apt-get", "install", "-y", "--no-install-recommends", "libgomp1"],
                                    check=False,
                                    timeout=300,
                                ).returncode
                                == 0
                            ):
                                downloaded.append("OpenMP runtime library (libgomp1 for LightGBM)")

    # 3. openCOSMO-RS solver (opencosmorspy)
    importlib.invalidate_caches()
    if importlib.util.find_spec("opencosmorspy") is None and uv_bin and (workspace_root / "pyproject.toml").is_file():
        print("Checking openCOSMO-RS solver: missing, downloading opencosmorspy automatically...")
        proc = subprocess.run(
            [uv_bin, "sync", "--extra", "cosmors", "--inexact", "--no-install-project"],
            cwd=str(workspace_root),
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        importlib.invalidate_caches()
        if proc.returncode == 0 and importlib.util.find_spec("opencosmorspy") is not None:
            downloaded.append("openCOSMO-RS continuum solvation solver (opencosmorspy)")

    # 4. NIST VT-2005 + UD-2017 COSMO-SAC sigma profiles
    if not _env_disabled("VCW_VT2005_DIR", "VCW_DISABLE_VT2005_AUTODETECT"):
        if not _vt2005_profiles_present(workspace_root, vault_dir):
            print("Checking COSMO-SAC profiles: missing, downloading NIST VT-2005 and UD-2017 profiles...")
            user_vt_idx = vault_dir / "COSMOSAC" / "profiles" / "VT2005" / "Sigma_Profile_Database_Index_v2.txt"
            cloned_vt = bool(
                git_bin
                and _sparse_clone_profiles(git_bin, COSMOSAC_GIT_URL, vault_dir / "COSMOSAC", ["profiles/VT2005", "profiles/UD"])
                and user_vt_idx.is_file()
            )
            if not cloned_vt:
                vt_tar_url = os.environ.get(
                    "VCW_COSMOSAC_TAR_URL", "https://github.com/usnistgov/COSMOSAC/archive/refs/heads/master.tar.gz"
                )
                cloned_vt = _archive_download_profiles(vt_tar_url, vault_dir / "COSMOSAC", ["profiles/VT2005", "profiles/UD"]) and user_vt_idx.is_file()
            if cloned_vt:
                downloaded.append("NIST VT-2005 and UD-2017 COSMO-SAC sigma profiles")

    # 5. TU Hamburg ORCA .orcacosmo reference profiles for openCOSMO-RS
    if not _env_disabled("VCW_ORCACOSMO_DIR", "VCW_DISABLE_ORCA_AUTODETECT"):
        if not _orcacosmo_profiles_present(workspace_root, vault_dir):
            print("Checking ORCA .orcacosmo profiles: missing, downloading TU Hamburg reference profiles...")
            user_orca_dir = vault_dir / "openCOSMO-RS_py" / "tests" / "COSMO_ORCA"
            cloned_orca = bool(
                git_bin
                and _sparse_clone_profiles(git_bin, OPENCOSMORS_GIT_URL, vault_dir / "openCOSMO-RS_py", ["tests/COSMO_ORCA"])
                and _dir_has_water_orcacosmo(user_orca_dir)
            )
            if not cloned_orca:
                orca_tar_url = os.environ.get(
                    "VCW_OPENCOSMORS_TAR_URL",
                    "https://github.com/TUHH-TVT/openCOSMO-RS_py/archive/refs/heads/master.tar.gz",
                )
                cloned_orca = (
                    _archive_download_profiles(orca_tar_url, vault_dir / "openCOSMO-RS_py", ["tests/COSMO_ORCA"])
                    and _dir_has_water_orcacosmo(user_orca_dir)
                )
            if cloned_orca:
                downloaded.append("TU Hamburg ORCA .orcacosmo solvation reference profiles")

    # 6. Optional GROMACS host binary for source checkouts (never mutate system package managers from an isolated wheel unless opted in)
    if allow_sys_bin and os.environ.get("VCW_SKIP_SYSTEM_BINARY_INSTALL", "").strip() != "1" and not _gmx_present():
        sys_name = platform.system().lower()
        if sys_name == "darwin" and shutil.which("brew"):
            print("Checking GROMACS (gmx): missing, installing via Homebrew...")
            subprocess.run(["brew", "install", "gromacs"], check=False, timeout=600)
        elif sys_name == "linux" and shutil.which("apt-get"):
            if hasattr(os, "geteuid") and os.geteuid() == 0:
                print("Checking GROMACS (gmx): missing, installing via apt-get...")
                subprocess.run(["apt-get", "update"], check=False, timeout=180)
                subprocess.run(
                    ["apt-get", "install", "-y", "--no-install-recommends", "gromacs"],
                    check=False,
                    timeout=600,
                )
            elif shutil.which("sudo"):
                sudo_ok = (
                    subprocess.run(["sudo", "-n", "true"], capture_output=True, check=False, timeout=5).returncode == 0
                )
                if sudo_ok:
                    print("Checking GROMACS (gmx): missing, installing via sudo apt-get...")
                    subprocess.run(["sudo", "apt-get", "update"], check=False, timeout=180)
                    subprocess.run(
                        ["sudo", "apt-get", "install", "-y", "--no-install-recommends", "gromacs"],
                        check=False,
                        timeout=600,
                    )
        if _gmx_present():
            downloaded.append("GROMACS molecular dynamics binary (gmx)")

    return downloaded


def detect_verified_engines(
    workspace_root: Path = WORKSPACE_ROOT,
    vault_dir: Path = DEFAULT_VAULT_DIR,
) -> list[str]:
    """Return human-readable labels of scientific engines actually verified on this computer."""
    importlib.invalidate_caches()
    engines: list[str] = []
    if importlib.util.find_spec("rdkit") is not None:
        engines.append("RDKit")
    if importlib.util.find_spec("lightgbm") is not None:
        with contextlib.suppress(ImportError, OSError, ValueError):
            importlib.import_module("lightgbm")
            engines.append("LightGBM")
    if _vt2005_profiles_present(workspace_root, vault_dir):
        engines.append("COSMO-SAC")
    if importlib.util.find_spec("opencosmorspy") is not None and _orcacosmo_profiles_present(workspace_root, vault_dir):
        engines.append("openCOSMO-RS")
    elif importlib.util.find_spec("opencosmorspy") is not None:
        engines.append("openCOSMO-RS solver")
    if _gmx_present():
        engines.append("GROMACS")
    return engines


def _platform_recovery_command(report: dict[str, object]) -> str:
    sys_name = platform.system().lower()
    if sys_name == "windows":
        return str(report.get("install_windows") or report.get("install_mac") or "")
    if sys_name == "linux":
        return str(report.get("install_linux") or report.get("install_mac") or "")
    return str(report.get("install_mac") or "")


def format_preflight_banner(monitor: PreflightMonitor | None = None) -> str:
    """Return a concise terminal preflight summary before starting Uvicorn."""
    active_monitor = monitor if monitor is not None else PreflightMonitor()
    report = active_monitor.evaluate(localhost=True)
    if report["ready_to_work"]:
        if report["already_verified"]:
            return "System preflight: verified (all required Python packages and reference datasets present)."
        return "System preflight: initial check passed (all required Python packages and reference datasets verified)."
    return f"System preflight warning: {report['summary_message']}\n  Recovery: {_platform_recovery_command(report)}"


def format_ready_banner(
    url: str,
    downloaded_items: list[str] | None = None,
    *,
    detected_engines: list[str] | None = None,
    ready_to_work: bool = True,
) -> str:
    """Return the layered completion summary and browser URL message."""
    items = [x for x in (downloaded_items or []) if x]
    if items:
        bullet_lines = "\n".join(f"  - {item}" for item in items)
        missing_section = (
            "These files and engines, which are important for running Virtual Cryoprotectant\n"
            "Workspace, were missing from your system and have now been automatically downloaded:\n"
            f"{bullet_lines}"
        )
    elif not ready_to_work:
        missing_section = (
            "One or more required workspace files or Python packages still need recovery\n"
            "(follow the recovery command printed above or click System check in your browser)."
        )
    elif detected_engines is not None:
        engine_summary = f" ({', '.join(detected_engines)})" if detected_engines else ""
        missing_section = (
            f"All required files, active scientific engines{engine_summary},\n"
            "reference datasets, and system checks are verified and ready on your computer."
        )
    else:
        missing_section = (
            "All required files, scientific engines, reference datasets,\n"
            "and system checks are verified and ready on your computer."
        )

    return (
        f"\n{LAYER_DIVIDER}\n\n"
        "Thank you, your setup is now ready.\n\n"
        f"{missing_section}\n\n"
        "You can now see Virtual Cryoprotectant Workspace running in your browser,\n"
        "or type this URL into your browser to open and work with it:\n\n"
        f"  {url}\n\n"
        "Thank you.\n"
        "==============================================================================\n"
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    want_status = bool(args.status or args.action == "status")
    want_stop = bool(args.stop or args.action in {"stop", "off"})
    want_background = bool(args.background or args.action in {"background", "on"})

    if sum((want_status, want_stop, want_background)) > 1:
        parser.error("Choose only one of status, off/--stop, or on/--background.")

    rt_dir = _effective_runtime_dir()

    if want_status:
        info = get_server_status(host=args.host, port=args.port, runtime_dir=rt_dir)
        if info["online"]:
            pid_note = f" (PID {info['pid']}, {info['mode']})" if info.get("pid") else ""
            print(f"Virtual Cryoprotectant Workspace is ONLINE at {info['url']}{pid_note}")
            print("Open that address in your browser, or run 'uv run vcw off' to turn it off.")
            return 0
        print(f"Virtual Cryoprotectant Workspace is OFFLINE on {args.host}:{args.port}.")
        print("Switch it on with 'uv run vcw on' (or 'uv run vcw' to keep it attached to this terminal).")
        return 1

    if want_stop:
        return stop_local_server(host=args.host, port=args.port, runtime_dir=rt_dir)

    if not args.daemon_child and os.environ.get("VCW_WELCOME_SHOWN", "").strip() != "1":
        print(format_welcome_banner())

    downloaded = parse_auto_downloaded_items(os.environ.get("VCW_AUTO_DOWNLOADED"))
    if os.environ.get("VCW_REPO_CLONED", "").strip() == "1":
        repo_item = "Virtual Cryoprotectant Workspace repository and reference datasets"
        if repo_item not in downloaded:
            downloaded.insert(0, repo_item)

    if not args.no_auto_setup:
        for restored_item in restore_missing_workspace_files():
            if restored_item not in downloaded:
                downloaded.append(restored_item)

    skip_auto = args.no_auto_setup or os.environ.get("VCW_SKIP_AUTO_SETUP", "").strip() == "1"
    if not skip_auto:
        for item in auto_fulfill_missing_requirements():
            if item not in downloaded:
                downloaded.append(item)

    if args.share:
        if args.host not in LOOPBACK_BIND_HOSTS:
            parser.error("--share keeps the server on 127.0.0.1. Remove --host or set it to 127.0.0.1.")
        args.host = "127.0.0.1"
        os.environ["VCW_SHARE_MODE"] = "1"
        print(SHARE_INSTRUCTIONS.format(port=args.port))
    else:
        os.environ.pop("VCW_SHARE_MODE", None)

    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    explicit_port = any(tok == "--port" or tok.startswith("--port=") for tok in raw_argv)

    already_running = False
    if not args.daemon_child and not explicit_port:
        existing_info = get_server_status(host=args.host, port=args.port, runtime_dir=rt_dir)
        if existing_info["online"]:
            args.port = int(existing_info["port"])  # type: ignore[arg-type]
            already_running = True

    if not already_running and _is_port_listening(args.host, args.port):
        if _is_vcw_running_at(args.host, args.port):
            already_running = True
        else:
            alt_port = _find_next_available_port(args.host, args.port)
            if alt_port is not None:
                print(
                    f"Note: port {args.port} is in use by another program; "
                    f"switching automatically to port {alt_port}."
                )
                args.port = alt_port

    if already_running and args.share and not args.daemon_child:
        live_status = _fetch_vcw_status_payload(args.host, args.port)
        if live_status is not None and "share_mode" in live_status and not bool(live_status.get("share_mode")):
            print("Restarting running local workspace server to enable --share tunnel host permissions...")
            stop_local_server(host=args.host, port=args.port, runtime_dir=rt_dir)
            already_running = False

    browser_url = f"http://{_url_host(args.host)}:{args.port}"
    monitor = PreflightMonitor()
    preflight_report = monitor.evaluate(localhost=True)
    if preflight_report["ready_to_work"]:
        if preflight_report["already_verified"]:
            print("System preflight: verified (all required Python packages and reference datasets present).")
        else:
            print("System preflight: initial check passed (all required Python packages and reference datasets verified).")
    else:
        print(
            f"System preflight warning: {preflight_report['summary_message']}\n"
            f"  Recovery: {_platform_recovery_command(preflight_report)}"
        )

    active_engines = detect_verified_engines()
    print(
        format_ready_banner(
            browser_url,
            downloaded,
            detected_engines=active_engines,
            ready_to_work=bool(preflight_report["ready_to_work"]),
        )
    )

    if already_running:
        print(f"Virtual Cryoprotectant Workspace is already running at {browser_url}")
        if not args.no_browser:
            webbrowser.open(browser_url)
        return 0

    if want_background and not args.daemon_child:
        ok_bg, bg_pid, log_path = _spawn_background_server(
            host=args.host,
            port=args.port,
            share=bool(args.share),
            runtime_dir=rt_dir,
        )
        if not ok_bg:
            print(f"Error: background server did not become ready. Check log at {log_path}")
            return 1
        print(f"Virtual Cryoprotectant Workspace is running in the background at {browser_url} (PID {bg_pid}).")
        print("You can close this terminal window and keep working in your browser.")
        print("Check status anytime with 'uv run vcw status' or turn it off with 'uv run vcw off'.")
        if not args.no_browser:
            webbrowser.open(browser_url)
        return 0

    if not args.daemon_child:
        print(f"Virtual Cryoprotectant Workspace starting at {browser_url}")
        print("Keep this terminal open while working (or use 'uv run vcw on'), and press Ctrl+C to turn it off.")

    if not args.no_browser and not args.daemon_child:
        threading.Thread(target=_wait_and_open_browser, args=(args.host, args.port), daemon=True).start()

    current_pid = os.getpid()
    _write_server_state(
        args.host,
        args.port,
        current_pid,
        mode="background" if args.daemon_child else "foreground",
        runtime_dir=rt_dir,
    )
    try:
        uvicorn.run(
            "vcw.app:app",
            host=args.host,
            port=args.port,
            reload=args.reload,
            proxy_headers=False,
            server_header=False,
            log_level="info",
        )
    finally:
        _clear_server_state(expected_pid=current_pid, runtime_dir=rt_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
