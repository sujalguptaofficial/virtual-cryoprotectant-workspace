# Copyright 2026 Sujal Gupta
# SPDX-License-Identifier: AGPL-3.0-only (see LICENSE)

"""Localhost security, tunnel isolation, one-time preflight state retention, and deleted-file diagnostics tests."""

from __future__ import annotations

import importlib
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

from vcw import cli as run_workspace
from tests.conftest import ORCA_TEST_PROFILES_DIR, REPO_ROOT, VT2005_SIBLING_DIR, make_isolated_app
import vcw.app as vcw_app_mod
from vcw import cosmo_sac, stage2_solvation
from vcw.app import build_terminal_command
from vcw.system_preflight import (
    DEFAULT_RUNTIME_DIR,
    PreflightMonitor,
    is_trusted_local_request,
)


def _build_starlette_request(
    peer_ip: str = "127.0.0.1",
    host_header: str = "127.0.0.1:8765",
    extra_headers: dict[str, str] | None = None,
) -> Request:
    raw_headers = [(b"host", host_header.encode("latin-1"))]
    for k, v in (extra_headers or {}).items():
        raw_headers.append((k.lower().encode("latin-1"), v.encode("latin-1")))
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/api/system/status",
        "scheme": "http",
        "client": (peer_ip, 54321),
        "headers": raw_headers,
    }
    return Request(scope)


def test_package_module_whitelist_and_external_runtime_state() -> None:
    expected_vcw_modules = {
        "__init__.py",
        "__main__.py",
        "app.py",
        "cli.py",
        "cosmo_sac.py",
        "pipeline_al.py",
        "pipeline_chem.py",
        "schemas.py",
        "stage1_curation.py",
        "stage2_solvation.py",
        "stage3_gromacs.py",
        "system_preflight.py",
    }
    actual_vcw_modules = {p.name for p in (REPO_ROOT / "vcw").glob("*.py")}
    assert actual_vcw_modules == expected_vcw_modules
    assert not (REPO_ROOT / ".vcw_runtime").exists()
    assert not (REPO_ROOT / ".vcw_local").exists()
    assert not DEFAULT_RUNTIME_DIR.resolve().is_relative_to(REPO_ROOT.resolve())
    skip_dirs = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache"}
    for path in REPO_ROOT.rglob("*"):
        if path.is_dir() or any(part in skip_dirs for part in path.parts):
            continue
        assert path.suffix.lower() not in {".sqlite3", ".db", ".key", ".pem"}


def test_is_trusted_local_request_and_proxy_header_403_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert is_trusted_local_request(_build_starlette_request("127.0.0.1", "127.0.0.1:8765")) is True
    assert is_trusted_local_request(_build_starlette_request("::1", "localhost:8765")) is True
    assert is_trusted_local_request(_build_starlette_request("::1", "[::1]:8765")) is True
    assert is_trusted_local_request(_build_starlette_request("203.0.113.9", "127.0.0.1:8765")) is False
    assert is_trusted_local_request(_build_starlette_request("127.0.0.1", "demo.trycloudflare.com")) is False

    for proxy_hdr, val in (
        ("X-Forwarded-For", "198.51.100.42"),
        ("X-Real-IP", "198.51.100.42"),
        ("Forwarded", "for=198.51.100.42;proto=https"),
        ("CF-Connecting-IP", "198.51.100.42"),
        ("True-Client-IP", "198.51.100.42"),
        ("X-Forwarded-Host", "demo.trycloudflare.com"),
        ("X-Forwarded-Proto", "https"),
    ):
        req = _build_starlette_request("127.0.0.1", "127.0.0.1:8765", {proxy_hdr: val})
        assert is_trusted_local_request(req) is False, f"{proxy_hdr} must mark request non-local"

    ctx = make_isolated_app(tmp_path, monkeypatch, share_mode=True)
    client = TestClient(ctx.app)

    tunnel_header_cases = [
        {"X-Forwarded-For": "198.51.100.77"},
        {"CF-Connecting-IP": "198.51.100.77"},
        {"Host": "vcw-demo.trycloudflare.com"},
    ]

    for hdrs in tunnel_header_cases:
        r_stat = client.get("/api/system/status", headers=hdrs)
        assert r_stat.status_code == 200
        assert r_stat.json()["is_localhost"] is False
        assert r_stat.json()["gromacs_path"] is None

        r_term = client.post(
            "/api/code/open-terminal",
            json={"module_name": "pipeline_chem", "dry_run": True},
            headers=hdrs,
        )
        assert r_term.status_code == 403
        assert r_term.json()["detail"] == "TERMINAL_LOCAL_ONLY"

        r_orca = client.post(
            "/api/pipeline/stage2",
            json={
                "candidates": [{"catalog_id": "C1", "chemical_name": "DMSO", "canonical_smiles": "CS(C)=O"}],
                "run_orca": True,
            },
            headers=hdrs,
        )
        assert r_orca.status_code == 403
        assert r_orca.json()["detail"] == "ORCA_LOCAL_ONLY"


def test_same_origin_guard_blocks_cross_origin_cross_port_and_html_form_csrf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = make_isolated_app(tmp_path, monkeypatch)
    client = TestClient(ctx.app, base_url="http://127.0.0.1:8765")

    # HTML <form> simple Content-Type (text/plain or application/x-www-form-urlencoded) must be blocked
    for form_ctype in ("text/plain", "application/x-www-form-urlencoded"):
        r_form = client.post(
            "/api/code/open-terminal",
            content="module_name=stage1",
            headers={"Content-Type": form_ctype},
        )
        assert r_form.status_code == 403
        assert r_form.json()["detail"] == "ORIGIN_VALIDATION_FAILED"

    # Sec-Fetch-Site: cross-site must be blocked
    r_cross_site = client.post(
        "/api/pipeline/stage1",
        json={},
        headers={"Sec-Fetch-Site": "cross-site"},
    )
    assert r_cross_site.status_code == 403
    assert r_cross_site.json()["detail"] == "ORIGIN_VALIDATION_FAILED"

    # Cross-port localhost Origin (127.0.0.1:9999 vs 127.0.0.1:8765) must be blocked
    r_bad_port = client.post(
        "/api/code/open-terminal",
        json={"module_name": "stage1", "dry_run": True},
        headers={"Origin": "http://127.0.0.1:9999"},
    )
    assert r_bad_port.status_code == 403
    assert r_bad_port.json()["detail"] == "ORIGIN_VALIDATION_FAILED"

    # Exact matching Origin succeeds
    r_ok = client.post(
        "/api/code/open-terminal",
        json={"module_name": "stage1", "dry_run": True, "platform_name": "darwin"},
        headers={"Origin": "http://127.0.0.1:8765"},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["shell"] is False

    target_script = REPO_ROOT / "vcw" / "pipeline_chem.py"
    expected_dir = str(target_script.parent)
    assert build_terminal_command(target_script, "darwin") == ["open", "-a", "Terminal", expected_dir]
    assert build_terminal_command(target_script, "win32") == [
        "cmd.exe",
        "/c",
        "start",
        "powershell",
        "-NoExit",
        "-Command",
        f"Set-Location -LiteralPath '{expected_dir}'",
    ]


def test_one_time_preflight_state_retention_and_deleted_file_runtime_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Verify CLI --share and on/off power-switch parser + preflight startup banner
    args = run_workspace.build_arg_parser().parse_args(["--share", "--no-browser"])
    assert args.share is True
    assert args.host == "127.0.0.1"
    assert run_workspace.build_arg_parser().parse_args(["on"]).action == "on"
    assert run_workspace.build_arg_parser().parse_args(["off"]).action == "off"

    # Build an isolated miniature workspace root in tmp_path so we can safely delete and restore real files
    fake_root = tmp_path / "workspace_copy"
    (fake_root / "data").mkdir(parents=True)
    (fake_root / "vcw" / "static").mkdir(parents=True)
    for rel in (
        "data/demo_vendor_catalog.csv",
        "data/pubchem_cryo_benchmark.csv",
        "data/literature_vitrification.csv",
        "data/hopkins2012_cwr_benchmark.csv",
        "data/sample_96well_upload.csv",
        "data/cosmo_sac_reference_lngamma.json",
        "vcw/stage1_curation.py",
        "vcw/stage2_solvation.py",
        "vcw/stage3_gromacs.py",
        "vcw/pipeline_al.py",
        "vcw/cosmo_sac.py",
        "vcw/schemas.py",
        "vcw/static/index.html",
        "vcw/static/app.js",
        "vcw/static/styles.css",
    ):
        shutil.copyfile(REPO_ROOT / rel, fake_root / rel)

    git_env = {
        "PATH": "/usr/bin:/bin:/opt/homebrew/bin:/usr/local/bin",
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "init", "-q"], cwd=str(fake_root), env=git_env, check=True)
    subprocess.run(["git", "add", "."], cwd=str(fake_root), env=git_env, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "baseline"], cwd=str(fake_root), env=git_env, check=True)

    rt_dir = tmp_path / "preflight_rt"
    monitor = PreflightMonitor(runtime_dir=rt_dir, workspace_root=fake_root)

    # 1. First preflight check completes the one-time check (one_time_check_completed=True, already_verified=False)
    first = monitor.evaluate(localhost=True, engine_probes={"vt2005_available": True, "opencosmors_available": True, "water_orcacosmo_available": True})
    assert first["ready_to_work"] is True
    assert first["verified"] is True
    assert first["one_time_check_completed"] is True
    assert first["already_verified"] is False

    banner1 = run_workspace.format_preflight_banner(monitor)
    assert "verified" in banner1.lower()

    # 2. Second preflight check recognizes that the one-time check already succeeded (already_verified=True)
    second = monitor.evaluate(localhost=True, engine_probes={"vt2005_available": True, "opencosmors_available": True, "water_orcacosmo_available": True})
    assert second["ready_to_work"] is True
    assert second["one_time_check_completed"] is False
    assert second["already_verified"] is True

    # 3. Deleting a required dataset triggers HTTP 503 MISSING_REQUIRED_FILES with copy-paste git checkout recovery
    monkeypatch.setattr(vcw_app_mod, "WORKSPACE_ROOT", fake_root)
    monkeypatch.setattr(vcw_app_mod, "DATA_DIR", fake_root / "data")
    monkeypatch.setattr(vcw_app_mod, "STATIC_DIR", fake_root / "vcw" / "static")
    monkeypatch.setattr(
        vcw_app_mod,
        "ALLOWED_CODE_MODULES",
        {k: fake_root / v.relative_to(REPO_ROOT) for k, v in vcw_app_mod.ALLOWED_CODE_MODULES.items() if (fake_root / v.relative_to(REPO_ROOT)).exists()},
    )
    monkeypatch.setenv("VCW_RUNTIME_DIR", str(rt_dir))

    app = vcw_app_mod.create_app(runtime_dir=rt_dir)
    client = TestClient(app, base_url="http://127.0.0.1:8765")

    lit_file = fake_root / "data" / "literature_vitrification.csv"
    lit_backup = lit_file.read_bytes()
    lit_file.unlink()

    r_s4_missing = client.post("/api/pipeline/stage4", json={})
    assert r_s4_missing.status_code == 503
    err_body = r_s4_missing.json()
    assert err_body["detail"] == "MISSING_REQUIRED_FILES"
    assert "data/literature_vitrification.csv" in err_body["deleted_files"]
    assert "deleted or removed" in err_body["message"].lower()
    assert "git checkout HEAD -- data/literature_vitrification.csv" in err_body["install_mac"]

    r_demo_missing = client.get("/api/demo-data")
    assert r_demo_missing.status_code == 503
    assert r_demo_missing.json()["detail"] == "MISSING_REQUIRED_FILES"

    # Executing the exact copy-paste terminal command restores the deleted file live without restarting the app
    subprocess.run(["/bin/sh", "-c", err_body["install_mac"]], cwd=str(tmp_path), check=True)
    assert lit_file.read_bytes() == lit_backup
    r_recheck = client.get("/api/system/preflight").json()
    assert r_recheck["ready_to_work"] is True
    assert client.get("/api/demo-data").status_code == 200
    assert client.post("/api/pipeline/stage4", json={}).status_code == 200

    # 4. Deleting a stage Python module causes /api/code/stage3 to return HTTP 503 with exact restore command
    s3_mod = fake_root / "vcw" / "stage3_gromacs.py"
    s3_backup = s3_mod.read_bytes()
    s3_mod.unlink()
    r_code_missing = client.get("/api/code/stage3")
    assert r_code_missing.status_code == 503
    assert r_code_missing.json()["detail"] == "MISSING_REQUIRED_FILES"
    assert "vcw/stage3_gromacs.py" in r_code_missing.json()["deleted_files"]
    assert "git checkout HEAD -- vcw/stage3_gromacs.py" in r_code_missing.json()["install_mac"]
    subprocess.run(["/bin/sh", "-c", r_code_missing.json()["install_mac"]], cwd=str(tmp_path), check=True)
    assert s3_mod.read_bytes() == s3_backup

    # 5. If previously detected VT-2005 / openCOSMO-RS profiles are deleted, Stage 2 reports deleted_engine_alert
    monkeypatch.delenv("VCW_DISABLE_VT2005_AUTODETECT", raising=False)
    monkeypatch.delenv("VCW_DISABLE_ORCA_AUTODETECT", raising=False)
    monkeypatch.setenv("VCW_VT2005_DIR", str(tmp_path / "deleted_vt2005_folder"))
    monkeypatch.setenv("VCW_ORCACOSMO_DIR", str(tmp_path / "deleted_orca_folder"))

    r_s2_deleted_opt = client.post(
        "/api/pipeline/stage2",
        json={"candidates": [{"catalog_id": "C1", "chemical_name": "DMSO", "canonical_smiles": "CS(C)=O"}]},
    )
    assert r_s2_deleted_opt.status_code == 200
    alerts = r_s2_deleted_opt.json().get("deleted_engine_alert") or []
    alert_keys = {item["engine_key"] for item in alerts}
    assert "cosmo_sac_vt2005" in alert_keys
    assert "opencosmors" in alert_keys
    assert any("https://github.com/usnistgov/COSMOSAC.git" in item["install_mac"] for item in alerts)
    assert any("https://github.com/TUHH-TVT/openCOSMO-RS_py.git" in item["install_mac"] for item in alerts)


def test_missing_dependency_returns_503_with_copy_paste_uv_sync_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = make_isolated_app(tmp_path, monkeypatch)
    client = TestClient(ctx.app, base_url="http://127.0.0.1:8765")

    real_import = importlib.import_module

    def fake_missing_rdkit(name: str, package: str | None = None):
        if name == "rdkit" or name.startswith("rdkit."):
            raise ModuleNotFoundError("No module named 'rdkit'", name="rdkit")
        return real_import(name, package)

    monkeypatch.setattr(vcw_app_mod.importlib, "import_module", fake_missing_rdkit)
    r_s1 = client.post("/api/pipeline/stage1", json={})
    assert r_s1.status_code == 503
    body_s1 = r_s1.json()
    assert body_s1["detail"] == "MISSING_DEPENDENCY"
    assert body_s1["missing_package"] == "rdkit"
    assert "uv sync" in body_s1["install_mac"]
    assert "uv sync" in body_s1["install_windows"]

    r_s2_up = client.post(
        "/api/pipeline/stage2",
        json={"uploaded_orcacosmo": {"CCO": "dummy"}},
    )
    assert r_s2_up.status_code == 503
    assert r_s2_up.json()["detail"] == "MISSING_DEPENDENCY"

    def fake_missing_lgbm(name: str, package: str | None = None):
        if name == "lightgbm" or name.startswith("lightgbm."):
            raise ModuleNotFoundError("No module named 'lightgbm'", name="lightgbm")
        return real_import(name, package)

    monkeypatch.setattr(vcw_app_mod.importlib, "import_module", fake_missing_lgbm)
    r_s4 = client.post("/api/pipeline/stage4", json={})
    assert r_s4.status_code == 503
    body_s4 = r_s4.json()
    assert body_s4["detail"] == "MISSING_DEPENDENCY"
    assert body_s4["missing_package"] == "lightgbm"
    assert "uv sync" in body_s4["install_mac"]


def test_user_local_profile_cache_detection_and_deletion_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Verify mtime-aware profile cache invalidation when files in ~/.vcw_local/ are added or deleted live
    if VT2005_SIBLING_DIR.is_dir():
        user_vt = tmp_path / "user_vcw_local" / "COSMOSAC" / "profiles" / "VT2005"
        (user_vt / "Sigma_Profiles_v2").mkdir(parents=True)
        shutil.copyfile(
            VT2005_SIBLING_DIR / "Sigma_Profile_Database_Index_v2.txt",
            user_vt / "Sigma_Profile_Database_Index_v2.txt",
        )
        idx_map = cosmo_sac.load_vt2005_index(VT2005_SIBLING_DIR)
        water_idx = int(idx_map["7732-18-5"]["index"])
        dmso_idx = int(idx_map["67-68-5"]["index"])
        water_prof_src = VT2005_SIBLING_DIR / "Sigma_Profiles_v2" / f"VT2005-{water_idx:04d}-PROF.txt"
        dmso_prof_src = VT2005_SIBLING_DIR / "Sigma_Profiles_v2" / f"VT2005-{dmso_idx:04d}-PROF.txt"
        shutil.copyfile(water_prof_src, user_vt / "Sigma_Profiles_v2" / water_prof_src.name)
        dmso_dst = user_vt / "Sigma_Profiles_v2" / dmso_prof_src.name
        shutil.copyfile(dmso_prof_src, dmso_dst)

        monkeypatch.delenv("VCW_VT2005_DIR", raising=False)
        monkeypatch.delenv("VCW_DISABLE_VT2005_AUTODETECT", raising=False)
        monkeypatch.setattr(cosmo_sac, "DEFAULT_USER_VT2005_DIR", user_vt)
        monkeypatch.setattr(cosmo_sac, "DEFAULT_SANDBOX_VT2005_DIR", tmp_path / "nonexistent_sandbox_vt")

        assert cosmo_sac.resolve_vt2005_dir() == user_vt.resolve()
        assert cosmo_sac.profile_for_smiles("CS(C)=O") is not None

        # Deleting DMSO profile file must immediately return None instead of serving stale lru_cache data
        dmso_dst.unlink()
        assert cosmo_sac.profile_for_smiles("CS(C)=O") is None

    if ORCA_TEST_PROFILES_DIR.is_dir():
        user_orca = tmp_path / "user_vcw_local" / "openCOSMO-RS_py" / "tests" / "COSMO_ORCA"
        user_orca.mkdir(parents=True)
        water_dst = user_orca / "water.orcacosmo"
        shutil.copyfile(ORCA_TEST_PROFILES_DIR / "water.orcacosmo", water_dst)

        monkeypatch.delenv("VCW_ORCACOSMO_DIR", raising=False)
        monkeypatch.delenv("VCW_DISABLE_ORCA_AUTODETECT", raising=False)
        monkeypatch.setattr(stage2_solvation, "DEFAULT_USER_ORCACOSMO_DIR", user_orca)
        monkeypatch.setattr(stage2_solvation, "DEFAULT_SANDBOX_ORCACOSMO_DIR", tmp_path / "nonexistent_sandbox_orca")

        probe1 = stage2_solvation.probe_orcacosmo_status()
        assert probe1["water_orcacosmo_available"] is True
        assert probe1["profile_count"] == 1

        # Adding ethanol.orcacosmo live while running must immediately update profile_count without stale cache
        etoh_dst = user_orca / "ethanol.orcacosmo"
        shutil.copyfile(ORCA_TEST_PROFILES_DIR / "ethanol.orcacosmo", etoh_dst)
        probe2 = stage2_solvation.probe_orcacosmo_status()
        assert probe2["profile_count"] == 2
        assert "CCO" in probe2["available_smiles"]

        # Deleting water.orcacosmo live must immediately flip water_orcacosmo_available to False
        water_dst.unlink()
        probe3 = stage2_solvation.probe_orcacosmo_status()
        assert probe3["water_orcacosmo_available"] is False


def test_startup_boot_without_scientific_packages_zip_archive_self_heal_and_static_ui_503(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Subprocess boot check: importing run_workspace and vcw.app must NOT crash when scientific wheels
    #    or vcw.schemas are missing before startup (so the preflight modal can still be served in the browser).
    boot_probe = """
import sys, tempfile
from pathlib import Path
blocked = {"rdkit", "lightgbm", "sklearn", "scipy", "numpy", "pandas", "vcw.schemas"}
class BlockSci:
    def find_spec(self, fullname, path, target=None):
        if fullname in blocked or fullname.split(".")[0] in blocked:
            raise ModuleNotFoundError(f"No module named {fullname}", name=fullname)
sys.meta_path.insert(0, BlockSci())
from vcw import cli as run_workspace
from vcw.app import create_app
from fastapi.testclient import TestClient
with tempfile.TemporaryDirectory() as td:
    mon = run_workspace.PreflightMonitor(runtime_dir=Path(td) / "rt")
    assert "uv sync --inexact" in run_workspace.format_preflight_banner(mon)
    client = TestClient(create_app(runtime_dir=Path(td) / "rt"), base_url="http://127.0.0.1:8765")
    st = client.get("/api/system/status")
    assert st.status_code == 200
    assert st.json()["preflight"]["ready_to_work"] is False
    s1 = client.post("/api/pipeline/stage1", json={})
    assert s1.status_code == 503 and s1.json()["detail"] == "MISSING_DEPENDENCY"
"""
    proc = subprocess.run(
        [sys.executable, "-c", boot_probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"Startup boot without scientific packages crashed:\n{proc.stderr}"

    # 2. .zip archive download without .git directory (in a folder containing '&' to test HTML escaping too)
    zip_root = tmp_path / "R&D Zip Copy"
    (zip_root / "data").mkdir(parents=True)
    (zip_root / "vcw" / "static").mkdir(parents=True)
    for rel in (
        "data/demo_vendor_catalog.csv",
        "data/pubchem_cryo_benchmark.csv",
        "data/literature_vitrification.csv",
        "data/hopkins2012_cwr_benchmark.csv",
        "data/sample_96well_upload.csv",
        "data/cosmo_sac_reference_lngamma.json",
        "vcw/stage1_curation.py",
        "vcw/stage2_solvation.py",
        "vcw/stage3_gromacs.py",
        "vcw/pipeline_al.py",
        "vcw/cosmo_sac.py",
        "vcw/schemas.py",
        "vcw/static/index.html",
        "vcw/static/app.js",
        "vcw/static/styles.css",
    ):
        shutil.copyfile(REPO_ROOT / rel, zip_root / rel)
    assert not (zip_root / ".git").exists()

    rt_dir = tmp_path / "zip_rt"
    monitor = PreflightMonitor(runtime_dir=rt_dir, workspace_root=zip_root)
    init_rep = monitor.evaluate(localhost=True, engine_probes={"gromacs_available": True})
    assert init_rep["ready_to_work"] is True
    assert (rt_dir / "workspace_recovery.tar.gz").is_file()

    monkeypatch.setattr(vcw_app_mod, "WORKSPACE_ROOT", zip_root)
    monkeypatch.setattr(vcw_app_mod, "DATA_DIR", zip_root / "data")
    monkeypatch.setattr(vcw_app_mod, "STATIC_DIR", zip_root / "vcw" / "static")
    monkeypatch.setattr(
        vcw_app_mod,
        "ALLOWED_CODE_MODULES",
        {
            k: zip_root / v.relative_to(REPO_ROOT)
            for k, v in vcw_app_mod.ALLOWED_CODE_MODULES.items()
            if (zip_root / v.relative_to(REPO_ROOT)).exists()
        },
    )
    monkeypatch.setenv("VCW_RUNTIME_DIR", str(rt_dir))
    app = vcw_app_mod.create_app(runtime_dir=rt_dir)
    client = TestClient(app, base_url="http://127.0.0.1:8765")

    # Deleting a dataset in a .git-less ZIP folder emits a working tar -xzf restore command
    lit_file = zip_root / "data" / "literature_vitrification.csv"
    expected_lit = lit_file.read_bytes()
    lit_file.unlink()
    r_zip_miss = client.post("/api/pipeline/stage4", json={})
    assert r_zip_miss.status_code == 503
    cmd_posix = r_zip_miss.json()["install_mac"]
    assert "tar -xzf" in cmd_posix and "git checkout" not in cmd_posix
    subprocess.run(["/bin/sh", "-c", cmd_posix], cwd=str(tmp_path), check=True)
    assert lit_file.read_bytes() == expected_lit

    # Deleting vcw/schemas.py at runtime is caught on Stage 1, and 0-byte stage3_gromacs.py is caught on /api/code/stage3
    schemas_file = zip_root / "vcw" / "schemas.py"
    schemas_file.unlink()
    r_sch = client.post("/api/pipeline/stage1", json={})
    assert r_sch.status_code == 503
    assert "vcw/schemas.py" in r_sch.json()["deleted_files"]
    subprocess.run(["/bin/sh", "-c", r_sch.json()["install_mac"]], cwd=str(tmp_path), check=True)
    assert schemas_file.is_file() and schemas_file.stat().st_size > 0

    s3_file = zip_root / "vcw" / "stage3_gromacs.py"
    s3_file.write_bytes(b"")
    r_zero = client.get("/api/code/stage3")
    assert r_zero.status_code == 503
    assert "vcw/stage3_gromacs.py" in r_zero.json()["deleted_files"]
    subprocess.run(["/bin/sh", "-c", r_zero.json()["install_mac"]], cwd=str(tmp_path), check=True)
    assert s3_file.stat().st_size > 0

    # Deleting vcw/static/app.js causes GET / to serve an HTML-escaped 503 recovery page instead of a frozen locked UI
    app_js_file = zip_root / "vcw" / "static" / "app.js"
    app_js_file.unlink()
    r_root_503 = client.get("/")
    assert r_root_503.status_code == 503
    assert "vcw/static/app.js" in r_root_503.text
    assert "R&amp;D Zip Copy" in r_root_503.text
    assert "R&D Zip Copy" not in r_root_503.text
    shutil.copyfile(REPO_ROOT / "vcw/static/app.js", app_js_file)
    assert client.get("/").status_code == 200

    # Removing previously detected GROMACS surfaces deleted_engine_alert on POST /api/pipeline/stage3
    monkeypatch.setattr(vcw_app_mod, "_find_gmx_executable", lambda: None)
    r_s3_alert = client.post(
        "/api/pipeline/stage3",
        json={"candidates": [{"catalog_id": "C1", "chemical_name": "DMSO", "canonical_smiles": "CS(C)=O"}], "run_gmx_solvate": False},
    )
    assert r_s3_alert.status_code == 200
    gmx_alerts = r_s3_alert.json().get("deleted_engine_alert") or []
    assert any(item["engine_key"] == "gromacs" for item in gmx_alerts)


def test_openmp_oserror_503_remote_gmx_solvate_block_windows_log_scrub_and_water_orcacosmo_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vcw import cli as run_workspace
    from vcw import stage3_gromacs

    # 1. Missing native OpenMP shared library (OSError on import lightgbm) must yield HTTP 503 (never 500)
    omp_probe = """
import importlib, sys, tempfile
from pathlib import Path
orig_import = importlib.import_module
def broken_omp_import(name, package=None):
    if name == "lightgbm" or name.startswith("lightgbm."):
        raise OSError("dlopen(lib_lightgbm.dylib): Library not loaded: @rpath/libomp.dylib")
    return orig_import(name, package=package)
importlib.import_module = broken_omp_import
sys.modules.pop("lightgbm", None)
sys.modules.pop("vcw.pipeline_al", None)
from vcw import cli as run_workspace
from vcw.app import create_app
from fastapi.testclient import TestClient
with tempfile.TemporaryDirectory() as td:
    assert "LightGBM" not in run_workspace.detect_verified_engines()
    mon = run_workspace.PreflightMonitor(runtime_dir=Path(td) / "rt_banner")
    banner_txt = run_workspace.format_preflight_banner(mon)
    assert "libomp" in banner_txt or "libgomp1" in banner_txt or "uv sync" in banner_txt
    client = TestClient(create_app(runtime_dir=Path(td) / "rt"), base_url="http://127.0.0.1:8765")
    st = client.get("/api/system/status")
    assert st.status_code == 200
    body = st.json()
    assert body["lightgbm_available"] is False
    assert body["preflight"]["ready_to_work"] is False
    assert "brew install libomp" in body["preflight"]["install_mac"]
    assert "libgomp1" in body["preflight"]["install_linux"]
    assert "brew install libomp" in body["engines"]["lightgbm"]["install_mac"]
    assert "libgomp1" in body["engines"]["lightgbm"]["install_linux"]
    req_items = body["preflight"]["missing_required"]
    assert any("libomp" in it["install_mac"] and "libgomp1" in it["install_linux"] for it in req_items)
    s4 = client.post("/api/pipeline/stage4", json={})
    assert s4.status_code == 503
    s4_json = s4.json()
    assert s4_json["detail"] == "MISSING_DEPENDENCY"
    assert s4_json["missing_package"] == "lightgbm"
    assert "brew install libomp" in s4_json["install_mac"]
    assert "libgomp1" in s4_json["install_linux"]
"""
    proc = subprocess.run(
        [sys.executable, "-c", omp_probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, f"OpenMP OSError 503 probe failed:\n{proc.stdout}\n{proc.stderr}"

    # 1b. Versioned Windows ProgramFiles directories (e.g., GROMACS 2024.4 / ORCA 6.0.1) are discovered when not on PATH
    win_pf = tmp_path / "MockProgramFiles"
    gmx_exe = win_pf / "GROMACS 2024.4" / "bin" / "gmx.exe"
    orca_exe = win_pf / "ORCA 6.0.1" / "orca.exe"
    gmx_exe.parent.mkdir(parents=True)
    orca_exe.parent.mkdir(parents=True)
    gmx_exe.write_text("stub", encoding="utf-8")
    orca_exe.write_text("stub", encoding="utf-8")
    with monkeypatch.context() as mp_win:
        mp_win.setenv("ProgramFiles", str(win_pf))
        mp_win.setenv("CONDA_PREFIX", "")
        mp_win.setattr(vcw_app_mod.shutil, "which", lambda _cmd: None)
        mp_win.setattr(stage3_gromacs.shutil, "which", lambda _cmd: None)
        mp_win.setattr(stage2_solvation.shutil, "which", lambda _cmd: None)
        mp_win.setattr(vcw_app_mod.Path, "is_file", lambda p: str(p) in {str(gmx_exe), str(orca_exe)})
        assert vcw_app_mod._find_gmx_executable() == str(gmx_exe)
        assert stage3_gromacs._find_gmx_binary() == str(gmx_exe)
        assert vcw_app_mod._find_orca_executable() == str(orca_exe)
        assert stage2_solvation._find_orca_binary() == str(orca_exe)

    # 2. Remote --share tunnel requests must never trigger host gmx solvate or gmx mdrun on Stage 3
    ctx = make_isolated_app(tmp_path, monkeypatch, share_mode=True)
    solvate_calls: list[str] = []

    def forbidden_solvate(**_kwargs: object) -> object:
        solvate_calls.append("called")
        raise AssertionError("Remote tunnel request must not spawn host gmx solvate")

    monkeypatch.setattr(stage3_gromacs, "_find_gmx_binary", lambda: "/usr/local/bin/gmx")
    monkeypatch.setattr(stage3_gromacs, "_solvate_with_gromacs_detailed", forbidden_solvate)
    tunnel_client = TestClient(ctx.app, base_url="https://demo-review.trycloudflare.com")
    remote_headers = {
        "host": "demo-review.trycloudflare.com",
        "origin": "https://demo-review.trycloudflare.com",
        "cf-connecting-ip": "203.0.113.42",
        "x-forwarded-proto": "https",
    }
    r_remote_s3 = tunnel_client.post(
        "/api/pipeline/stage3",
        headers=remote_headers,
        json={
            "candidates": [{"catalog_id": "C1", "chemical_name": "DMSO", "canonical_smiles": "CS(C)=O"}],
            "run_gmx_solvate": True,
            "run_gmx_em": True,
            "box_nm": 4.0,
        },
    )
    assert r_remote_s3.status_code == 200
    assert solvate_calls == []
    rec0 = r_remote_s3.json()["records"][0]
    assert rec0["gmx_solvated"] is False
    assert rec0["gmx_em_executed"] is False
    assert rec0["gro_filename"].endswith("_4nm.gro")

    ck_233 = stage3_gromacs.simulate_cocktail_md_box(
        penetrating_cpa_name="Dimethyl sulfoxide",
        penetrating_cpa_pct=30.0,
        amide_modulator_name="None",
        amide_modulator_pct=0.0,
        extracellular_sugar_name="None",
        extracellular_sugar_pct=0.0,
        temp_k=233.15,
        run_gmx_md=False,
    )
    assert ck_233["gro_filename"] == "vcw_cocktail_233k.gro"
    assert ck_233["mdp_filename"] == "vcw_cocktail_npt_233k.mdp"

    # 3. Windows username (including spaces), AppData Temp, and Program Files gmx.exe paths are scrubbed
    raw_win_log = (
        "Reading C:\\Users\\alice_secret\\AppData\\Local\\Temp\\vcw_gmx_88\\box.gro\n"
        "Spaced C:\\Users\\Alice Secret\\Documents\\solute.itp\n"
        "Profile C:/Users/alice_secret/Documents/solute.itp\n"
        "Ran C:\\Program Files\\GROMACS\\bin\\gmx.exe solvate"
    )
    scrubbed = stage3_gromacs._sanitize_gmx_log(
        raw_win_log, extra_paths=(r"C:\Users\alice_secret\AppData\Local\Temp\vcw_gmx_88",)
    )
    assert "alice_secret" not in scrubbed
    assert "Alice Secret" not in scrubbed
    assert "Program Files" not in scrubbed
    assert "<gmx_sandbox>" in scrubbed
    assert "<user_home>" in scrubbed

    # 4. _orcacosmo_profiles_present requires water.orcacosmo (not merely a solute .orcacosmo)
    orca_vault = tmp_path / "orca_vault"
    cosmo_dir = orca_vault / "openCOSMO-RS_py" / "tests" / "COSMO_ORCA"
    cosmo_dir.mkdir(parents=True)
    (cosmo_dir / "ethanol.orcacosmo").write_text("ETHANOL", encoding="utf-8")
    monkeypatch.delenv("VCW_ORCACOSMO_DIR", raising=False)
    monkeypatch.delenv("VCW_DISABLE_ORCA_AUTODETECT", raising=False)
    assert run_workspace._orcacosmo_profiles_present(tmp_path / "ws", orca_vault) is False
    (cosmo_dir / "water.orcacosmo").write_text("WATER", encoding="utf-8")
    assert run_workspace._orcacosmo_profiles_present(tmp_path / "ws", orca_vault) is True

    monkeypatch.setattr(run_workspace.platform, "system", lambda: "Windows")
    assert (
        run_workspace._platform_recovery_command(
            {"install_mac": "mac_cmd", "install_linux": "linux_cmd", "install_windows": "win_cmd"}
        )
        == "win_cmd"
    )

    # 5. Every repository CSV in data/ must have strict rectangular column counts for GitHub's table viewer
    import csv as _csv
    import io as _io

    for csv_path in sorted((REPO_ROOT / "data").glob("*.csv")):
        raw_lines = csv_path.read_text(encoding="utf-8").splitlines()
        assert raw_lines and not any(not ln.strip() for ln in raw_lines), f"Blank line in {csv_path.name}"
        parsed_rows = list(_csv.reader(_io.StringIO("\n".join(raw_lines))))
        expected_cols = len(parsed_rows[0])
        for row_idx, row_vals in enumerate(parsed_rows[1:], start=2):
            assert len(row_vals) == expected_cols, (
                f"{csv_path.name} line {row_idx} has {len(row_vals)} columns, expected {expected_cols}"
            )

    # 6. Non-finite JSON floats (NaN, Infinity, -Infinity) return clean HTTP 422 (never 500), and Windows GROMACS uses WSL2
    local_client = TestClient(ctx.app, base_url="http://127.0.0.1:8765")
    st_local = local_client.get("/api/system/status").json()
    assert "GROMACS.GROMACS" not in st_local["engines"]["gromacs"]["install_windows"]
    assert "wsl" in st_local["engines"]["gromacs"]["install_windows"].lower()
    assert "inside ubuntu" in st_local["engines"]["gromacs"]["install_windows"].lower()
    assert "apt-get update" in st_local["engines"]["gromacs"]["install_windows"].lower()

    with monkeypatch.context() as mp_cpu:
        mp_cpu.setattr(stage3_gromacs.os, "cpu_count", lambda: 2)
        assert stage3_gromacs._gmx_mdrun_thread_flags("/usr/bin/gmx", 4) == ["-nt", "2"]
        assert stage3_gromacs._gmx_mdrun_thread_flags("/usr/bin/gmx_mpi", 4) == ["-ntomp", "2"]

    idx_html = (REPO_ROOT / "vcw" / "static" / "index.html").read_text(encoding="utf-8")
    assert idx_html.index('/static/styles.css') < idx_html.index('id="vcw-webfonts"')
    assert 'media="print"' in idx_html

    for route_path, bad_json in (
        ("/api/pipeline/stage2", '{"solute_mole_fraction": Infinity}'),
        ("/api/pipeline/stage3", '{"box_nm": -Infinity}'),
        ("/api/pipeline/stage3/cocktail-md", '{"temp_k": NaN}'),
        ("/api/pipeline/stage4", '{"exploration_beta": NaN}'),
        ("/api/pipeline/stage4/score-mix", '{"penetrating_cpa_pct": NaN}'),
    ):
        r_nan = local_client.post(
            route_path,
            content=bad_json,
            headers={"Content-Type": "application/json", "Origin": "http://127.0.0.1:8765"},
        )
        assert r_nan.status_code == 422, f"Expected 422 on {route_path} for {bad_json}, got {r_nan.status_code}"


def test_host_allowlist_security_headers_and_input_size_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = make_isolated_app(tmp_path, monkeypatch, share_mode=False)
    client = TestClient(ctx.app, base_url="http://127.0.0.1:8765")

    # 1. Host header allowlist blocks DNS rebinding and non-share trycloudflare hosts with 400
    r_evil = client.get("/api/system/status", headers={"Host": "attacker.example:8765"})
    assert r_evil.status_code == 400
    assert r_evil.json()["detail"] == "HOST_NOT_ALLOWED"

    r_cf_off = client.get("/api/system/status", headers={"Host": "demo.trycloudflare.com"})
    assert r_cf_off.status_code == 400
    assert r_cf_off.json()["detail"] == "HOST_NOT_ALLOWED"

    monkeypatch.setenv("VCW_SHARE_MODE", "1")
    r_cf_on = client.get("/api/system/status", headers={"Host": "demo.trycloudflare.com"})
    assert r_cf_on.status_code == 200
    assert r_cf_on.json()["is_localhost"] is False
    r_evil_share = client.get("/api/system/status", headers={"Host": "attacker.example"})
    assert r_evil_share.status_code == 400
    monkeypatch.delenv("VCW_SHARE_MODE", raising=False)

    # 2. Browser security headers & CSP present on HTML and API responses
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert r_home.headers.get("X-Frame-Options") == "DENY"
    assert r_home.headers.get("X-Content-Type-Options") == "nosniff"
    assert r_home.headers.get("Referrer-Policy") == "no-referrer"
    csp = r_home.headers.get("Content-Security-Policy", "")
    assert "script-src 'self'" in csp
    assert "frame-ancestors 'none'" in csp

    # 3. Input caps: candidate count limits, SMILES > 500 chars, > 100 heavy atoms
    many_101 = [{"catalog_id": f"C{i}", "chemical_name": f"C{i}", "canonical_smiles": "CCO"} for i in range(101)]
    many_501 = [{"catalog_id": f"C{i}", "chemical_name": f"C{i}", "canonical_smiles": "CCO"} for i in range(501)]
    assert client.post("/api/pipeline/stage3", json={"candidates": many_101, "run_gmx_solvate": False}).status_code == 422
    assert client.post("/api/pipeline/stage2", json={"candidates": many_501}).status_code == 422
    assert client.post("/api/pipeline/stage4", json={"candidates": many_501}).status_code == 422

    big_mol = [{"catalog_id": "BIG1", "chemical_name": "Huge alkane", "canonical_smiles": "C" * 120}]
    assert client.post("/api/pipeline/stage2", json={"candidates": big_mol}).status_code == 422
    assert client.post("/api/pipeline/stage3", json={"candidates": big_mol, "run_gmx_solvate": False}).status_code == 422
    assert client.post("/api/pipeline/stage4", json={"candidates": big_mol}).status_code == 422

    s1_big = client.post(
        "/api/pipeline/stage1",
        json={"csv_text": f"catalog_id,chemical_name,smiles\nB1,Huge,{'C' * 120}\nOK1,DMSO,CS(C)=O\n"},
    )
    assert s1_big.status_code == 200
    s1_body = s1_big.json()
    assert len(s1_body["candidates"]) == 1
    assert s1_body["quarantined"][0]["reason_code"] == "TOO_LARGE"

