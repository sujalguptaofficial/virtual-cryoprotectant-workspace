# Copyright 2026 Sujal Gupta
# SPDX-License-Identifier: AGPL-3.0-only (see LICENSE)

"""AGPL-3.0 licensing, external repo isolation, punctuation hygiene, and static UI contract checks."""

from __future__ import annotations

import ast
import hashlib
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.conftest import (
    COSMORS_SIBLING_REPO,
    COSMOSAC_SIBLING_REPO,
    EXTERNAL_LOCAL_PATH_HEX,
    REPO_ROOT,
    decode_hex_tokens,
    make_isolated_app,
)


def test_agpl3_licensing_notice_no_ui_noncommercial_pill_and_no_copied_external_files() -> None:
    license_text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "GNU AFFERO GENERAL PUBLIC LICENSE" in license_text
    assert "Version 3, 19 November 2007" in license_text
    assert "13. Remote Network Interaction" in license_text
    assert "Apache License" not in license_text

    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "AGPL-3.0-only" in readme_text
    assert "GNU Affero General Public License" in readme_text
    assert "Apache-2.0" not in readme_text

    index_html = (REPO_ROOT / "vcw" / "static" / "index.html").read_text(encoding="utf-8")
    assert "license-pill" not in index_html
    assert "Non-Commercial" not in index_html
    assert "Non-commercial use only" not in index_html
    assert "Apache-2.0" not in index_html

    notice_text = (REPO_ROOT / "NOTICE").read_text(encoding="utf-8")
    assert "GNU Affero General Public License" in notice_text
    assert "AGPL-3.0-only" in notice_text
    assert "Sujal Gupta" in notice_text
    assert "sujalguptaofficial@gmail.com" in notice_text
    for required_attribution in (
        "RDKit",
        "LightGBM",
        "FastAPI",
        "Pydantic",
        "NIST",
        "VT-2005",
        "opencosmorspy",
        "GROMACS",
    ):
        assert required_attribution in notice_text

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["license"]["text"] == "AGPL-3.0-only"

    mandatory_deps = [dep.lower() for dep in pyproject["project"]["dependencies"]]
    for forbidden_lgpl in ("opencosmorspy", "gromacs", "pyqt", "pyside"):
        assert all(forbidden_lgpl not in dep for dep in mandatory_deps)

    opt_deps = pyproject["project"].get("optional-dependencies", {})
    assert any("opencosmorspy" in dep.lower() for group in opt_deps.values() for dep in group)

    gitignore_text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".vcw_runtime/" in gitignore_text
    assert ".vcw_local/" in gitignore_text

    # Compare SHA-256 digests against optional local sibling checkouts when present
    skip_parts = {".venv", ".vcw_runtime", "__pycache__", ".pytest_cache", ".ruff_cache", ".git"}
    vcw_hashes: dict[str, str] = {}
    for path in REPO_ROOT.rglob("*"):
        if path.is_file() and not any(p in path.parts for p in skip_parts) and path.name not in {"uv.lock", ".DS_Store"}:
            if path.stat().st_size > 0:
                vcw_hashes[hashlib.sha256(path.read_bytes()).hexdigest()] = path.relative_to(REPO_ROOT).as_posix()

    if COSMORS_SIBLING_REPO.is_dir():
        for ext_file in COSMORS_SIBLING_REPO.rglob("*"):
            if ext_file.is_file() and ".git" not in ext_file.parts and "__pycache__" not in ext_file.parts:
                if ext_file.stat().st_size > 0 and ext_file.name != ".DS_Store":
                    digest = hashlib.sha256(ext_file.read_bytes()).hexdigest()
                    assert digest not in vcw_hashes, (
                        f"Copied file detected from openCOSMO-RS_py: {ext_file} == {vcw_hashes[digest]}"
                    )

    cosmosac_profiles_dir = COSMOSAC_SIBLING_REPO / "profiles"
    if cosmosac_profiles_dir.is_dir():
        for prof_file in cosmosac_profiles_dir.rglob("*"):
            if prof_file.is_file() and prof_file.stat().st_size > 0 and prof_file.name != ".DS_Store":
                digest = hashlib.sha256(prof_file.read_bytes()).hexdigest()
                assert digest not in vcw_hashes, (
                    f"External COSMOSAC profile file bundled in repo: {prof_file} == {vcw_hashes[digest]}"
                )


def test_repository_isolation_zero_external_paths_or_undeclared_imports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    forbidden_path_tokens = decode_hex_tokens(EXTERNAL_LOCAL_PATH_HEX)

    shipping_files: list[Path] = []
    for folder_name in ("vcw", "data", ".github"):
        folder = REPO_ROOT / folder_name
        if folder.is_dir():
            for item in sorted(folder.rglob("*")):
                if (
                    item.is_file()
                    and "__pycache__" not in item.parts
                    and not item.name.endswith(".pyc")
                    and item.name != ".DS_Store"
                ):
                    shipping_files.append(item)

    for root_name in (
        "README.md",
        "LICENSE",
        "NOTICE",
        "CITATION.cff",
        "pyproject.toml",
        "run_workspace.py",
        "install.sh",
        "install.ps1",
        "start_mac.command",
        "start_linux.sh",
        "start_windows.bat",
    ):
        shipping_files.append(REPO_ROOT / root_name)

    path_leaks: list[str] = []
    for file_path in shipping_files:
        rel = file_path.relative_to(REPO_ROOT).as_posix()
        low = file_path.read_text(encoding="utf-8").lower()
        for tok in forbidden_path_tokens:
            if tok in low:
                path_leaks.append(f"{rel}: contains workstation home path token {tok!r}")
        if "sys.path.insert" in low or "sys.path.append" in low:
            path_leaks.append(f"{rel}: mutates sys.path")

    assert not path_leaks, "External local path or sys.path coupling found:\n" + "\n".join(path_leaks)

    allowed_third_party = {
        "vcw",
        "fastapi",
        "starlette",
        "uvicorn",
        "pydantic",
        "numpy",
        "scipy",
        "sklearn",
        "pandas",
        "rdkit",
        "lightgbm",
    }
    allowed_roots = set(sys.stdlib_module_names) | allowed_third_party
    py_sources = sorted((REPO_ROOT / "vcw").glob("*.py")) + [REPO_ROOT / "run_workspace.py"]
    undeclared_imports: list[str] = []
    for py_file in py_sources:
        rel = py_file.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top not in allowed_roots:
                        undeclared_imports.append(f"{rel}: imports undeclared module {alias.name!r}")
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                top = node.module.split(".")[0]
                if top not in allowed_roots:
                    undeclared_imports.append(f"{rel}: imports undeclared module {node.module!r}")

    assert not undeclared_imports, "Undeclared Python imports found:\n" + "\n".join(undeclared_imports)

    # Verify direct open-access boot across all 4 stages when optional external profile folders are absent
    monkeypatch.delenv("VCW_VT2005_DIR", raising=False)
    monkeypatch.delenv("VCW_ORCACOSMO_DIR", raising=False)
    monkeypatch.setenv("VCW_DISABLE_VT2005_AUTODETECT", "1")
    monkeypatch.setenv("VCW_DISABLE_ORCA_AUTODETECT", "1")

    ctx = make_isolated_app(tmp_path, monkeypatch, subdir="standalone_rt")
    client = TestClient(ctx.app, base_url="http://127.0.0.1:8765")
    st = client.get("/api/system/status").json()
    assert st["vt2005_available"] is False
    assert st["orcacosmo_available"] is False
    assert st["preflight"]["ready_to_work"] is True

    # Existing empty directory without VT-2005 index file must also report vt2005_available == False
    empty_vt = tmp_path / "empty_vt_dir"
    empty_vt.mkdir()
    monkeypatch.setenv("VCW_VT2005_DIR", str(empty_vt))
    assert client.get("/api/system/status").json()["vt2005_available"] is False
    monkeypatch.delenv("VCW_VT2005_DIR", raising=False)

    s1 = client.post("/api/pipeline/stage1", json={})
    assert s1.status_code == 200
    cands = s1.json()["candidates"]
    assert len(cands) == 11

    s2 = client.post("/api/pipeline/stage2", json={"candidates": cands[:3]})
    assert s2.status_code == 200
    assert s2.json()["vt2005_found"] is False
    assert all(r["status"] == "pending_external_qc" for r in s2.json()["records"])

    s3 = client.post(
        "/api/pipeline/stage3",
        json={"candidates": cands[:2], "run_gmx_solvate": False},
    )
    assert s3.status_code == 200
    assert len(s3.json()["records"]) == 2

    s4 = client.post(
        "/api/pipeline/stage4",
        json={"candidates": cands, "solvation_records": s2.json()["records"]},
    )
    assert s4.status_code == 200
    assert len(s4.json()["wells"]) == 96


def test_ascii_dash_hygiene_and_static_ui_serving(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    em_dash = chr(8212)
    en_dash = chr(8211)

    tracked_candidates: list[Path] = []
    for folder_name in ("vcw", "data", "tests", ".github"):
        folder = REPO_ROOT / folder_name
        if folder.is_dir():
            for item in sorted(folder.rglob("*")):
                if (
                    item.is_file()
                    and "__pycache__" not in item.parts
                    and not item.name.endswith(".pyc")
                    and item.name != ".DS_Store"
                ):
                    tracked_candidates.append(item)

    for root_name in (
        "README.md",
        "LICENSE",
        "NOTICE",
        "CITATION.cff",
        "pyproject.toml",
        "run_workspace.py",
        "install.sh",
        "install.ps1",
        "start_mac.command",
        "start_linux.sh",
        "start_windows.bat",
    ):
        root_file = REPO_ROOT / root_name
        assert root_file.is_file(), f"Expected root file {root_name} to exist"
        tracked_candidates.append(root_file)

    dash_checked_suffixes = {".md", ".py", ".html", ".js", ".css", ".sh", ".ps1", ".command", ".bat", ".cff", ".yml"}
    violations: list[str] = []
    for file_path in tracked_candidates:
        rel = file_path.relative_to(REPO_ROOT).as_posix()
        text = file_path.read_text(encoding="utf-8")
        if file_path.suffix.lower() in dash_checked_suffixes:
            if em_dash in text:
                violations.append(f"{rel}: contains em dash (U+2014)")
            if en_dash in text:
                violations.append(f"{rel}: contains en dash (U+2013)")

    assert not violations, "Formatting audit violations found:\n" + "\n".join(violations)

    ctx = make_isolated_app(tmp_path, monkeypatch)
    client = TestClient(ctx.app)
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "Virtual Cryoprotectant Workspace" in r_index.text
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200

    node_bin = shutil.which("node")
    if node_bin:
        js_check = subprocess.run(
            [node_bin, "--check", str(REPO_ROOT / "vcw" / "static" / "app.js")],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        assert js_check.returncode == 0, f"app.js syntax error: {js_check.stderr}"


def test_readme_ui_dom_contracts_and_stage2_upload_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. README length, required technical disclosures, and author-only email check
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    readme_lines = readme_text.splitlines()
    assert len(readme_lines) < 180
    for required_phrase in ("Known limitations", "--share", "VCW_VT2005_DIR", "VCW_ORCACOSMO_DIR", "AGPL-3.0-only"):
        assert required_phrase in readme_text

    emails_in_readme = set(re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", readme_text))
    assert emails_in_readme <= {"sujalguptaofficial@gmail.com"}, (
        f"Unexpected email addresses in README.md: {emails_in_readme}"
    )

    # 2. Static UI DOM ID parity
    html_text = (REPO_ROOT / "vcw" / "static" / "index.html").read_text(encoding="utf-8")
    js_text = (REPO_ROOT / "vcw" / "static" / "app.js").read_text(encoding="utf-8")

    defined_ids = set(re.findall(r'\bid="([^"]+)"', html_text)) | set(re.findall(r'\.id\s*=\s*"([^"]+)"', js_text))
    js_dollar_ids = set(re.findall(r'\$\("([a-zA-Z0-9_-]+)"\)', js_text))
    missing_dom_ids = sorted(js_dollar_ids - defined_ids)
    assert not missing_dom_ids, f"app.js references missing HTML element IDs: {missing_dom_ids}"

    # 3. Stage 2 upload size/count validation and Stage 4 mass-balance error check
    ctx = make_isolated_app(tmp_path, monkeypatch)
    client = TestClient(ctx.app, base_url="http://127.0.0.1:8765")

    bad_stage4 = client.post(
        "/api/pipeline/stage4",
        json={
            "uploaded_plate_csv": "well_id,penetrating_cpa_name,penetrating_cpa_pct,water_pct,state\nA1,DMSO,20.0,70.0,ice\n"
        },
    )
    assert bad_stage4.status_code == 422

    # Stage 2 upload limits: >20 files -> 413, >2 MB file -> 413, invalid SMILES -> 422
    too_many = {f"{'C' * i}O": "stub" for i in range(1, 22)}
    r_many = client.post("/api/pipeline/stage2", json={"uploaded_orcacosmo": too_many})
    assert r_many.status_code == 413
    assert r_many.json()["detail"] == "TOO_MANY_PROFILE_FILES"

    r_huge = client.post(
        "/api/pipeline/stage2",
        json={"uploaded_orcacosmo": {"CCO": "x" * (2 * 1024 * 1024 + 64)}},
    )
    assert r_huge.status_code == 413
    assert r_huge.json()["detail"] == "PROFILE_FILE_TOO_LARGE"

    r_bad_smi = client.post(
        "/api/pipeline/stage2",
        json={"uploaded_orcacosmo": {"NOT_A_SMILES(((": "content"}},
    )
    assert r_bad_smi.status_code == 422
    assert r_bad_smi.json()["detail"] == "INVALID_PROFILE_SMILES"

    # 4. Full Stages 1 -> 2 -> 3 -> 4 open-access HTTP contract verification
    s1 = client.post("/api/pipeline/stage1", json={})
    assert s1.status_code == 200
    cands = s1.json()["candidates"]
    assert len(cands) > 0

    s2 = client.post("/api/pipeline/stage2", json={"candidates": cands[:3]})
    assert s2.status_code == 200
    s2_body = s2.json()
    assert len(s2_body["sigma_grid"]) == 51
    assert all(r["provenance"] in {"cosmo_sac_vt2005", "opencosmors_orca", "pending_external_qc"} for r in s2_body["records"])

    s3 = client.post(
        "/api/pipeline/stage3",
        json={"candidates": cands[:2], "run_gmx_solvate": False},
    )
    assert s3.status_code == 200
    assert all(r["shell_provenance"] == "display_placement_not_md" for r in s3.json()["records"])

    s4 = client.post("/api/pipeline/stage4", json={"candidates": cands})
    assert s4.status_code == 200
    s4_body = s4.json()
    assert s4_body["viability_model_status"] == "no_viability_data"
    assert len(s4_body["wells"]) == 96
    assert all(w["pred_viability_pct"] is None for w in s4_body["wells"])
    assert len(s4_body["literature_records"]) == 30


def test_favicon_present_and_single_modal_exclusivity() -> None:
    html_text = (REPO_ROOT / "vcw" / "static" / "index.html").read_text(encoding="utf-8")
    js_text = (REPO_ROOT / "vcw" / "static" / "app.js").read_text(encoding="utf-8")

    # Inline SVG favicon prevents /favicon.ico 404 log noise
    assert re.search(r'<link[^>]+rel="icon"[^>]+href="data:image/svg\+xml,', html_text) is not None

    for modal_id in ("preflight-modal", "engine-modal", "orca-modal", "code-drawer"):
        assert f'"{modal_id}"' in js_text

    node_bin = shutil.which("node")
    if node_bin is None:
        return

    vm_script = """
    const fs = require("fs");
    const vm = require("vm");
    const html = fs.readFileSync("vcw/static/index.html", "utf8");
    const js = fs.readFileSync("vcw/static/app.js", "utf8");
    const elements = {};
    function makeEl(id) {
      return {
        id,
        hidden: id.endsWith("-modal") || id === "code-drawer",
        textContent: "",
        innerHTML: "",
        value: "",
        checked: false,
        disabled: false,
        className: "",
        attrs: {},
        style: {},
        dataset: {},
        classList: { add(){}, remove(){}, toggle(){} },
        addEventListener(ev, fn) { this["_on_" + ev] = fn; },
        setAttribute(k, v){ this.attrs[k] = String(v); },
        getAttribute(k){ return this.attrs[k] || ""; },
        querySelectorAll(){ return []; },
        appendChild(){},
        removeChild(){},
        getBoundingClientRect(){ return { width: 800, height: 400, left: 0, top: 0 }; },
        getContext(){
          return {
            setTransform(){}, clearRect(){}, fillRect(){}, beginPath(){}, moveTo(){}, lineTo(){},
            stroke(){}, fill(){}, arc(){}, save(){}, restore(){}, translate(){}, rotate(){},
            fillText(){}, setLineDash(){}, closePath(){},
            createRadialGradient(){ return { addColorStop(){} }; }
          };
        }
      };
    }
    for (const m of html.matchAll(/\\bid="([^"]+)"/g)) {
      elements[m[1]] = makeEl(m[1]);
    }
    const store = {};
    let nextStatus = { status: 200, body: { status: "ok", rdkit_available: true, lightgbm_available: true, preflight: { ready_to_work: true, verified: true, already_verified: false } } };
    const sandbox = {
      window: { innerWidth: 1440, innerHeight: 900, devicePixelRatio: 1, addEventListener(){}, matchMedia(){ return { matches: true }; } },
      document: {
        readyState: "complete",
        hidden: false,
        documentElement: { setAttribute(){} },
        body: makeEl("body"),
        getElementById(id) { if (!elements[id]) elements[id] = makeEl(id); return elements[id]; },
        querySelectorAll(){ return []; },
        createElement(t){ return makeEl(t); },
        createElementNS(_ns, t){ return makeEl(t); },
        addEventListener(){}
      },
      localStorage: { getItem(k){ return store[k] || null; }, setItem(k, v){ store[k] = String(v); }, removeItem(k){ delete store[k]; } },
      navigator: { platform: "MacIntel" },
      requestAnimationFrame(){ return 1; },
      setTimeout(){ return 1; },
      URL: class { constructor(u){ this.href = u; this.protocol = u.startsWith("https:") ? "https:" : "http:"; } },
      fetch: async (url) => {
        if (url.includes("/api/system/status")) {
          return { ok: nextStatus.status === 200, status: nextStatus.status, headers: { get: () => "application/json" }, json: async () => nextStatus.body };
        }
        return { ok: true, status: 200, headers: { get: () => "application/json" }, json: async () => ({}) };
      }
    };
    vm.runInNewContext(js, sandbox);
    const modalIds = ["preflight-modal", "engine-modal", "orca-modal", "code-drawer"];
    const openNow = () => modalIds.filter((id) => !elements[id].hidden);
    (async () => {
      await new Promise((r) => setImmediate(r));
      // Healthy startup unlocks immediately with zero blocking modals open
      if (openNow().length !== 0) process.exit(2);
      if (sandbox.document.body.getAttribute("data-locked") !== "false") process.exit(3);
      if (store["vcw_preflight_ok_v1"] !== "1") process.exit(4);

      // Opening engine-modal then verify-system keeps at most 1 modal open at a time
      elements["btn-engine-guide"]._on_click();
      if (openNow().length !== 1 || openNow()[0] !== "engine-modal") process.exit(5);
      await elements["btn-verify-system"]._on_click();
      if (openNow().length !== 1 || openNow()[0] !== "preflight-modal") process.exit(6);
    })();
    """
    proc = subprocess.run(
        [node_bin, "-e", vm_script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert proc.returncode == 0, f"Modal exclusivity VM check failed ({proc.returncode}): {proc.stderr}"


def test_stage2_api_dual_acetamide_and_zero_orcacosmo_in_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if (REPO_ROOT / ".git").exists():
        git_files = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "ls-files"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.splitlines()
        assert not [f for f in git_files if f.lower().endswith(".orcacosmo")]

    monkeypatch.delenv("VCW_ORCACOSMO_DIR", raising=False)
    monkeypatch.delenv("VCW_DISABLE_ORCA_AUTODETECT", raising=False)
    monkeypatch.delenv("VCW_VT2005_DIR", raising=False)

    ctx = make_isolated_app(tmp_path, monkeypatch)
    client = TestClient(ctx.app, base_url="http://127.0.0.1:8765")

    st = client.get("/api/system/status").json()
    s1 = client.post("/api/pipeline/stage1", json={})
    assert s1.status_code == 200
    s2 = client.post(
        "/api/pipeline/stage2",
        json={"candidates": s1.json()["candidates"]},
    )
    assert s2.status_code == 200
    by_id = {r["catalog_id"]: r for r in s2.json()["records"]}
    acet = by_id["VCW_008"]
    if st.get("orcacosmo_available") and st["engines"]["opencosmors"]["available"]:
        assert acet["provenance"] == "opencosmors_orca"
        assert abs(float(acet["opencosmors_ln_gamma_298k"]) - (-0.237)) < 0.01
        if st["engines"]["cosmo_sac_vt2005"]["available"]:
            assert acet["cosmo_sac_ln_gamma_298k"] is not None


def test_css_uniform_fraunces_typography_and_frosted_glass_surfaces() -> None:
    css_text = (REPO_ROOT / "vcw" / "static" / "styles.css").read_text(encoding="utf-8")

    assert re.search(r'--font-ui:\s*"Fraunces"', css_text) is not None
    uni_match = re.search(
        r"html,\s*body,\s*button,\s*input,\s*textarea,\s*select,\s*table,\s*th,\s*td,\s*:not\(pre\)\s*>\s*code,\s*\.mono[^{]*\{([^}]*)\}",
        css_text,
        flags=re.DOTALL,
    )
    assert uni_match is not None, "Missing unified Fraunces selector block in styles.css"
    assert "font-family: var(--font-ui)" in uni_match.group(1)

    header_match = re.search(r"\.top-header\s*\{([^}]*)\}", css_text, flags=re.DOTALL)
    assert header_match is not None
    assert "backdrop-filter: blur(" in header_match.group(1)
    assert "-webkit-backdrop-filter: blur(" in header_match.group(1)

    card_match = re.search(r"\.card\s*\{([^}]*)\}", css_text, flags=re.DOTALL)
    assert card_match is not None
    assert "backdrop-filter: blur(" in card_match.group(1)
    assert "-webkit-backdrop-filter: blur(" in card_match.group(1)
