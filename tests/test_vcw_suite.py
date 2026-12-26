# Copyright 2026 Sujal Gupta
# SPDX-License-Identifier: AGPL-3.0-only (see LICENSE)

"""AGPL-3.0 licensing, external repo isolation, punctuation hygiene, and static UI contract checks."""

from __future__ import annotations

import ast
import hashlib
import os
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
    py_sources = sorted((REPO_ROOT / "vcw").glob("*.py"))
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
    for folder_name in ("vcw", "data", "tests", "benchmarks", ".github"):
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
    ):
        root_file = REPO_ROOT / root_name
        assert root_file.is_file(), f"Expected root file {root_name} to exist"
        tracked_candidates.append(root_file)

    dash_checked_suffixes = {".md", ".py", ".html", ".js", ".css", ".sh", ".ps1", ".command", ".bat", ".cff", ".yml"}
    violations: list[str] = []
    for file_path in tracked_candidates:
        rel = file_path.relative_to(REPO_ROOT).as_posix()
        if file_path.suffix.lower() in dash_checked_suffixes:
            text = file_path.read_text(encoding="utf-8")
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
    assert all(
        r["provenance"] in {"cosmo_sac_vt2005", "cosmo_sac_ud2017", "opencosmors_orca", "pending_external_qc"}
        for r in s2_body["records"]
    )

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
        assert abs(float(acet["opencosmors_ln_gamma_298k"]) - (-0.549)) < 0.01
        if st["engines"]["cosmo_sac_vt2005"]["available"]:
            assert acet["cosmo_sac_ln_gamma_298k"] is not None
            assert acet["headline_engine"] == "cosmo_sac_vt2005"
        else:
            assert acet["provenance"] == "opencosmors_orca"

    # Phase 1 chemistry & CSV regression checks
    r_semi = client.post(
        "/api/pipeline/stage1",
        json={"csv_text": "catalog_id;chemical_name;smiles\n;Formaldehyde;C=O\nF1;Formamide;NC=O\nF2;Formic acid;O=CO\nA1;Aziridine;C1CN1\nM1;Methyl acrylate;C=CC(=O)OC\nS1;Sodium acetate;CC(=O)O[Na]\n"},
    )
    assert r_semi.status_code == 200
    semi_body = r_semi.json()
    q_by_name = {q["chemical_name"]: (q["catalog_id"], q["reason_code"]) for q in semi_body["quarantined"]}
    assert q_by_name["Formaldehyde"] == ("ROW_0001", "REACTIVE_ALDEHYDE")
    assert q_by_name["Aziridine"][1] == "REACTIVE_AZIRIDINE"
    assert q_by_name["Methyl acrylate"][1] == "REACTIVE_MICHAEL_ACCEPTOR"
    assert q_by_name["Sodium acetate"][1] == "DISALLOWED_ELEMENT"
    kept_names = {c["chemical_name"] for c in semi_body["candidates"]}
    assert {"Formamide", "Formic acid"} <= kept_names

    r_nosmi = client.post("/api/pipeline/stage1", json={"csv_text": "id,name\n1,DMSO\n"})
    assert r_nosmi.status_code == 422
    assert "smiles" in r_nosmi.json()["message"].lower()

    r_huge_field = client.post("/api/pipeline/stage1", json={"csv_text": "name,smiles\n" + ("A" * 200000) + ",CS(C)=O\n"})
    assert r_huge_field.status_code == 422

    # Bogus CAS hint must NOT map 3-methoxy-1,2-propanediol to diethylene glycol, and UD stereo fallback works
    if st["engines"]["cosmo_sac_vt2005"]["available"]:
        monkeypatch.setenv("VCW_ORCACOSMO_DIR", "off")
        r_cas = client.post(
            "/api/pipeline/stage2",
            json={
                "candidates": [
                    {"catalog_id": "M1", "chemical_name": "3-Methoxy-1,2-propanediol", "canonical_smiles": "COCC(O)CO", "cas_number": "111-46-6"},
                    {"catalog_id": "S1", "chemical_name": "(S)-1,3-Butanediol", "canonical_smiles": "C[C@H](O)CCO"},
                    {"catalog_id": "R1", "chemical_name": "(R)-1,3-Butanediol", "canonical_smiles": "C[C@@H](O)CCO"},
                ]
            },
        )
        assert r_cas.status_code == 200
        cas_body = r_cas.json()
        assert cas_body["records"][0]["status"] == "pending_external_qc"
        assert any("111-46-6" in w for w in cas_body["warnings"])
        assert cas_body["records"][1]["status"] == "cosmo_sac_ud2017"
        assert cas_body["records"][2]["status"] == "cosmo_sac_ud2017"
        assert "stereo-agnostic match" in (cas_body["records"][2]["profile_source"] or "")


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


def test_dynamic_live_stage_scripts_and_manual_tab_carryover_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    node_bin = shutil.which("node")
    if node_bin is None:
        pytest.skip("Node.js not installed for frontend VM harness")

    monkeypatch.setenv("VCW_DISABLE_VT2005_AUTODETECT", "1")
    monkeypatch.setenv("VCW_DISABLE_ORCA_AUTODETECT", "1")
    ctx = make_isolated_app(tmp_path, monkeypatch, subdir="live_scripts_rt")
    client = TestClient(ctx.app, base_url="http://127.0.0.1:8765")

    status_json = client.get("/api/system/status").json()
    demo_json = client.get("/api/demo-data").json()
    code_s1_json = client.get("/api/code/stage1").json()

    from vcw.pipeline_al import run_active_learning_plate
    from vcw.stage1_curation import curate_catalog_csv
    from vcw.stage2_solvation import evaluate_solvation_stage
    from vcw.stage3_gromacs import prepare_3d_solvation_stage

    pubchem_csv = demo_json["pubchem_cryo_benchmark_csv"]
    s1_200 = curate_catalog_csv(pubchem_csv, max_penetrating_mw=200.0)
    s1_90 = curate_catalog_csv(pubchem_csv, max_penetrating_mw=90.0)
    assert any(
        c["chemical_name"] == "D-Sorbitol" and c["cryo_role"] == "penetrating_solute"
        for c in s1_200["candidates"]
    )
    assert len(s1_90["candidates"]) < len(s1_200["candidates"])

    s2_200 = evaluate_solvation_stage(s1_200["candidates"][:4])
    s2_90 = evaluate_solvation_stage(s1_90["candidates"][:4])
    s3_200 = prepare_3d_solvation_stage(s1_200["candidates"][:2], run_gmx_solvate=False)
    s4_200 = run_active_learning_plate(candidates=s1_200["candidates"], solvation_records=s2_200["records"])
    s4_90 = run_active_learning_plate(candidates=s1_90["candidates"], solvation_records=s2_90["records"])

    import json as _json

    fixtures_path = tmp_path / "vm_fixtures.json"
    out_scripts_path = tmp_path / "generated_scripts.json"
    fixtures_path.write_text(
        _json.dumps(
            {
                "status": status_json,
                "demo": demo_json,
                "code_stage1": code_s1_json,
                "s1_200": s1_200,
                "s1_90": s1_90,
                "s2_200": s2_200,
                "s2_90": s2_90,
                "s3_200": s3_200,
                "s4_200": s4_200,
                "s4_90": s4_90,
            }
        ),
        encoding="utf-8",
    )

    vm_driver = f"""
    const fs = require("fs");
    const vm = require("vm");
    const fixtures = JSON.parse(fs.readFileSync({_json.dumps(str(fixtures_path))}, "utf8"));
    const html = fs.readFileSync("vcw/static/index.html", "utf8");
    const js = fs.readFileSync("vcw/static/app.js", "utf8");

    const elements = {{}};
    function makeClassList(el) {{
      const set = new Set((el.className || "").split(/\\s+/).filter(Boolean));
      function sync() {{ el.className = Array.from(set).join(" "); }}
      return {{
        add(c) {{ set.add(c); sync(); }},
        remove(c) {{ set.delete(c); sync(); }},
        toggle(c, force) {{
          const next = force === undefined ? !set.has(c) : Boolean(force);
          if (next) set.add(c); else set.delete(c);
          sync();
          return next;
        }},
        contains(c) {{ return set.has(c); }}
      }};
    }}
    function makeEl(id, initVal, initHidden) {{
      const el = {{
        id,
        hidden: Boolean(initHidden),
        textContent: "",
        innerHTML: "",
        value: initVal || "",
        checked: false,
        disabled: false,
        open: false,
        className: "",
        attrs: {{}},
        style: {{ setProperty(){{}} }},
        dataset: {{}},
        options: [],
        selectedOptions: [],
        listeners: {{}},
        addEventListener(ev, fn) {{ this.listeners[ev] = fn; }},
        click() {{ if (this.listeners.click) return this.listeners.click({{ preventDefault(){{}}, stopPropagation(){{}}, target: this }}); }},
        setAttribute(k, v) {{ this.attrs[k] = String(v); }},
        getAttribute(k) {{ return this.attrs[k] || ""; }},
        querySelectorAll() {{ return []; }},
        appendChild() {{}},
        removeChild() {{}},
        closest() {{ return null; }},
        getBoundingClientRect() {{ return {{ width: 800, height: 360, left: 0, top: 0 }}; }},
        getContext() {{
          return {{
            setTransform(){{}}, clearRect(){{}}, fillRect(){{}}, beginPath(){{}}, moveTo(){{}}, lineTo(){{}},
            stroke(){{}}, fill(){{}}, arc(){{}}, save(){{}}, restore(){{}}, translate(){{}}, rotate(){{}},
            fillText(){{}}, setLineDash(){{}}, closePath(){{}},
            createRadialGradient(){{ return {{ addColorStop(){{}} }}; }}
          }};
        }}
      }};
      el.classList = makeClassList(el);
      return el;
    }}

    for (const m of html.matchAll(/<([a-zA-Z0-9]+)([^>]*\\bid="([^"]+)"[^>]*)>/g)) {{
      const rawAttrs = m[2];
      const id = m[3];
      const valMatch = rawAttrs.match(/\\bvalue="([^"]*)"/);
      const isHidden = /\\bhidden\\b/.test(rawAttrs);
      elements[id] = makeEl(id, valMatch ? valMatch[1] : "", isHidden);
    }}

    const stageTabBtns = ["stage1", "stage2", "stage3", "stage4"].map((st) => {{
      const b = elements["tab-" + st];
      b.setAttribute("data-tab", st);
      return b;
    }});
    const codePreviewBtns = ["stage1", "stage2", "stage3", "stage4"].map((st) => {{
      const b = makeEl("preview-" + st, "", false);
      b.setAttribute("data-code-module", st);
      return b;
    }});
    const drawerViewBtns = ["live", "engine"].map((v) => {{
      const b = makeEl("dview-" + v, "", false);
      b.setAttribute("data-drawer-view", v);
      b.closest = (sel) => sel === "[data-drawer-view]" ? b : null;
      return b;
    }});

    const store = {{}};
    const sessionStore = {{}};
    const s4Payloads = [];
    const sandbox = {{
      window: {{ innerWidth: 1440, innerHeight: 900, devicePixelRatio: 1, addEventListener(){{}}, scrollTo(){{}}, matchMedia(){{ return {{ matches: true }}; }} }},
      document: {{
        readyState: "complete",
        hidden: false,
        documentElement: {{ style: {{ setProperty(){{}} }}, setAttribute(){{}} }},
        body: makeEl("body", "", false),
        getElementById(id) {{ if (!elements[id]) elements[id] = makeEl(id, "", false); return elements[id]; }},
        querySelectorAll(sel) {{
          if (sel === ".stage-tab") return stageTabBtns;
          if (sel === ".btn-code-preview") return codePreviewBtns;
          if (sel === "[data-drawer-view]") return drawerViewBtns;
          return [];
        }},
        createElement(t) {{ return makeEl(t, "", false); }},
        createElementNS(_ns, t) {{ return makeEl(t, "", false); }},
        addEventListener() {{}}
      }},
      localStorage: {{ getItem(k){{ return store[k] || null; }}, setItem(k, v){{ store[k] = String(v); }}, removeItem(k){{ delete store[k]; }} }},
      sessionStorage: {{ getItem(k){{ return sessionStore[k] || null; }}, setItem(k, v){{ sessionStore[k] = String(v); }}, removeItem(k){{ delete sessionStore[k]; }} }},
      navigator: {{ platform: "MacIntel" }},
      requestAnimationFrame() {{ return 1; }},
      setTimeout(fn) {{ return 1; }},
      clearTimeout() {{}},
      setInterval() {{ return 1; }},
      clearInterval() {{}},
      DOMParser: class {{ parseFromString() {{ return {{ querySelector() {{ return null; }}, querySelectorAll() {{ return []; }} }}; }} }},
      URL: class {{ constructor(u){{ this.href = u; this.protocol = "http:"; }} static createObjectURL(){{ return "blob:1"; }} static revokeObjectURL(){{}} }},
      Blob: class {{ constructor(p){{ this.parts = p; }} }},
      fetch: async (url, opts) => {{
        const body = opts && opts.body ? JSON.parse(opts.body) : {{}};
        let resp = {{}};
        if (url.includes("/api/system/status")) resp = fixtures.status;
        else if (url.includes("/api/demo-data")) resp = fixtures.demo;
        else if (url.includes("/api/code/stage1")) resp = fixtures.code_stage1;
        else if (url.includes("/api/pipeline/stage1")) {{
          resp = Number(body.max_penetrating_mw) <= 100 ? fixtures.s1_90 : fixtures.s1_200;
        }} else if (url.includes("/api/pipeline/stage2")) {{
          resp = (body.candidates && body.candidates.length === fixtures.s1_90.candidates.length) ? fixtures.s2_90 : fixtures.s2_200;
        }} else if (url.includes("/api/pipeline/stage3")) {{
          resp = fixtures.s3_200;
        }} else if (url.includes("/api/pipeline/stage4")) {{
          s4Payloads.push(body);
          resp = (body.candidates && body.candidates.length === fixtures.s1_90.candidates.length) ? fixtures.s4_90 : fixtures.s4_200;
        }}
        return {{ ok: true, status: 200, headers: {{ get: () => "application/json" }}, json: async () => resp }};
      }}
    }};

    vm.runInNewContext(js, sandbox);
    const flush = async () => {{ for (let i = 0; i < 8; i++) await new Promise((r) => setImmediate(r)); }};

    (async () => {{
      await flush();
      // 1. Open Stage 1 code drawer: default view is Live run script with MAX_PENETRATING_MW = 180.0
      await codePreviewBtns[0].click();
      await flush();
      if (!elements["code-drawer-code"].textContent.includes("MAX_PENETRATING_MW = 180.0")) process.exit(11);

      // Switch to Backend engine module and back to Live run script
      elements["code-drawer-view-group"].listeners.click({{ target: drawerViewBtns[1] }});
      await flush();
      if (!elements["code-drawer-code"].textContent.includes("def curate_catalog_csv(")) process.exit(12);
      elements["code-drawer-view-group"].listeners.click({{ target: drawerViewBtns[0] }});
      await flush();

      // 2. Load 32-row PubChem catalog and change MW 180 -> 200: live script updates immediately before Execute!
      await elements["btn-load-pubchem-catalog"].click();
      elements["s1-max-pen-mw"].value = "200.0";
      elements["s1-max-pen-mw"].listeners.input();
      if (!elements["code-drawer-code"].textContent.includes("MAX_PENETRATING_MW = 200.0")) process.exit(13);
      if (!elements["code-drawer-code"].textContent.includes("pubchem_cryo_benchmark.csv")) process.exit(14);

      // 3. Execute Stage 1 -> Move to Stage 2 -> Move to Stage 3 -> Move to Stage 4
      await elements["btn-run-stage1"].click();
      await elements["btn-next-stage2"].click();
      await elements["btn-next-stage3"].click();
      await elements["btn-next-stage4"].click();
      await flush();

      if (!elements["s2-candidate-source"].textContent.includes(String(fixtures.s1_200.candidates.length) + " curated compounds")) process.exit(18);
      if (!sessionStore["vcw_tab_session_v1"]) process.exit(19);

      // Capture live scripts for Stages 1..4 at MAX_PENETRATING_MW = 200.0
      const scripts = {{}};
      for (let i = 0; i < 4; i++) {{
        const key = "stage" + (i + 1);
        await codePreviewBtns[i].click();
        await flush();
        scripts[key] = elements["code-drawer-code"].textContent;
        if (!scripts[key].includes("MAX_PENETRATING_MW = 200.0")) process.exit(20 + i);
      }}

      // 4. Return to Stage 1 while pubchem_cryo_benchmark.csv is active in Stage 4:
      //    mutating Stage 1 MW is blocked (reverting to 200.0 and naming 'pubchem_cryo_benchmark.csv' in 'Stage 4') until Start new run is clicked!
      stageTabBtns[0].click();
      elements["s1-max-pen-mw"].value = "90.0";
      elements["s1-max-pen-mw"].listeners.change();
      if (elements["s1-max-pen-mw"].value !== "200.0") process.exit(24);
      if (!elements["status-banner"].textContent.includes("pubchem_cryo_benchmark.csv")) process.exit(26);
      elements["btn-new-project-stage1"].click();
      await elements["btn-load-pubchem-catalog"].click();
      elements["s1-max-pen-mw"].value = "90.0";
      elements["s1-max-pen-mw"].listeners.change();
      stageTabBtns[3].click();
      await codePreviewBtns[3].click();
      await flush();
      if (!elements["code-drawer-code"].textContent.includes("MAX_PENETRATING_MW = 90.0")) process.exit(25);

      // 5. Click Generate 96-well recipes on Stage 4 directly without executing Stage 1: blocked with sequential notification!
      await elements["btn-run-stage4"].click();
      await flush();
      if (!elements["status-banner"].textContent.includes("Please execute Stage 1 first")) process.exit(29);
      await elements["btn-run-stage1"].click();
      await elements["btn-next-stage2"].click();
      await elements["btn-next-stage3"].click();
      await elements["btn-next-stage4"].click();
      await flush();
      const lastS4 = s4Payloads[s4Payloads.length - 1];
      if (!lastS4.candidates || lastS4.candidates.length !== fixtures.s1_90.candidates.length) process.exit(30);
      if (!lastS4.solvation_records || lastS4.solvation_records.length !== fixtures.s2_90.records.length) process.exit(31);

      // 6. Simulate opening http://127.0.0.1:8765 in a NEW browser tab (empty sessionStorage, stale Stage 4 snapshot in localStorage):
      //    must wipe the stale snapshot and open fresh on Stage 1 with NOTHING run!
      if (!store["vcw_workspace_state_v1"]) process.exit(32);
      const freshEls = {{}};
      for (const m of html.matchAll(/<([a-zA-Z0-9]+)([^>]*\\bid="([^"]+)"[^>]*)>/g)) {{
        const rawAttrs = m[2];
        const id = m[3];
        const valMatch = rawAttrs.match(/\\bvalue="([^"]*)"/);
        const isHidden = /\\bhidden\\b/.test(rawAttrs);
        freshEls[id] = makeEl(id, valMatch ? valMatch[1] : "", isHidden);
      }}
      freshEls["kpi-s1-retained"].textContent = "0";
      const freshTabBtns = ["stage1", "stage2", "stage3", "stage4"].map((st) => {{
        const b = freshEls["tab-" + st];
        b.setAttribute("data-tab", st);
        return b;
      }});
      const freshSessionStore = {{}};
      const freshSandbox = Object.assign({{}}, sandbox, {{
        document: Object.assign({{}}, sandbox.document, {{
          getElementById(id) {{ if (!freshEls[id]) freshEls[id] = makeEl(id, "", false); return freshEls[id]; }},
          querySelectorAll(sel) {{ return sel === ".stage-tab" ? freshTabBtns : []; }}
        }}),
        sessionStorage: {{ getItem(k){{ return freshSessionStore[k] || null; }}, setItem(k, v){{ freshSessionStore[k] = String(v); }}, removeItem(k){{ delete freshSessionStore[k]; }} }}
      }});
      vm.runInNewContext(js, freshSandbox);
      await flush();
      if (freshEls["panel-stage1"].hidden !== false || freshEls["panel-stage2"].hidden !== true || freshEls["panel-stage4"].hidden !== true) process.exit(33);
      if (freshEls["kpi-s1-retained"].textContent !== "0") process.exit(34);
      if (store["vcw_workspace_state_v1"]) process.exit(35);

      fs.writeFileSync({_json.dumps(str(out_scripts_path))}, JSON.stringify(scripts), "utf8");
    }})();
    """

    vm_res = subprocess.run(
        [node_bin, "-e", vm_driver],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert vm_res.returncode == 0, f"Dynamic script & carryover VM check failed (exit {vm_res.returncode}): {vm_res.stderr}"

    generated_scripts = _json.loads(out_scripts_path.read_text(encoding="utf-8"))
    env = {
        **dict(os.environ),
        "PYTHONDONTWRITEBYTECODE": "1",
        "VCW_DISABLE_VT2005_AUTODETECT": "1",
        "VCW_DISABLE_ORCA_AUTODETECT": "1",
    }
    for stage_key, script_body in generated_scripts.items():
        script_file = tmp_path / f"run_{stage_key}_live.py"
        script_file.write_text(script_body, encoding="utf-8")
        run_proc = subprocess.run(
            [sys.executable, "-B", str(script_file)],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=45,
            check=False,
        )
        assert run_proc.returncode == 0, f"{stage_key} generated script failed:\n{run_proc.stderr}\n{run_proc.stdout}"
    assert "D-Sorbitol (penetrating_solute)" in subprocess.run(
        [sys.executable, "-B", str(tmp_path / "run_stage1_live.py")],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    ).stdout

    for rel_ship in (
        "README.md",
        "CITATION.cff",
        "pyproject.toml",
        "vcw/cli.py",
        "vcw/app.py",
        "vcw/static/index.html",
        "vcw/static/app.js",
        "vcw/static/styles.css",
    ):
        txt = (REPO_ROOT / rel_ship).read_text(encoding="utf-8")
        legacy_handle = "sujalguptaofficial" + "-create"
        assert legacy_handle not in txt, f"Old GitHub handle left in {rel_ship}"
        assert "btn-stop-server" not in txt, f"Removed stop button left in {rel_ship}"
        assert "Turn off server" not in txt, f"Removed stop button copy left in {rel_ship}"
        assert "Stage 1 data active" not in txt, f"Internal carryover banner left in {rel_ship}"


def test_local_server_lifecycle_background_status_stop_and_recycled_pid_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json as _json
    import os as _os
    import socket as _socket

    # 1. Endpoint guards: /api/system/shutdown and live_script_source in /api/code/open-terminal
    share_ctx = make_isolated_app(tmp_path, monkeypatch, subdir="shutdown_share_rt", share_mode=True)
    tunnel_client = TestClient(share_ctx.app, base_url="https://demo.trycloudflare.com")
    tunnel_hdrs = {
        "X-Forwarded-For": "203.0.113.55",
        "X-Forwarded-Proto": "https",
        "Host": "demo.trycloudflare.com",
        "Origin": "https://demo.trycloudflare.com",
    }
    r_tunnel_stop = tunnel_client.post("/api/system/shutdown", json={"dry_run": True}, headers=tunnel_hdrs)
    assert r_tunnel_stop.status_code == 403
    assert r_tunnel_stop.json()["detail"] == "SHUTDOWN_LOCAL_ONLY"

    local_ctx = make_isolated_app(tmp_path, monkeypatch, subdir="shutdown_local_rt")
    local_client = TestClient(local_ctx.app, base_url="http://127.0.0.1:8765")
    r_csrf_stop = local_client.post(
        "/api/system/shutdown",
        json={"dry_run": True},
        headers={"Origin": "https://evil.example"},
    )
    assert r_csrf_stop.status_code == 403

    r_ok_stop = local_client.post(
        "/api/system/shutdown",
        json={"dry_run": True},
        headers={"Origin": "http://127.0.0.1:8765"},
    )
    assert r_ok_stop.status_code == 200
    assert r_ok_stop.json()["status"] == "dry_run"

    r_live_term = local_client.post(
        "/api/code/open-terminal",
        json={
            "module_name": "stage1",
            "show_source": True,
            "dry_run": True,
            "platform_name": "darwin",
            "live_script_source": "MAX_PENETRATING_MW = 200.0\nprint(MAX_PENETRATING_MW)\n",
        },
        headers={"Origin": "http://127.0.0.1:8765"},
    )
    assert r_live_term.status_code == 200
    term_body = r_live_term.json()
    assert term_body["target_file"].endswith("run_stage1_live.py")
    assert Path(term_body["target_file"]).is_file()
    assert term_body["target_directory"] == str(REPO_ROOT)

    # 2. Full CLI lifecycle: --status (OFFLINE) -> --background -> --status (ONLINE) -> --stop -> --status (OFFLINE)
    with _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        free_port = int(sock.getsockname()[1])

    rt_dir = tmp_path / "cli_lifecycle_rt"
    rt_dir.mkdir(parents=True, exist_ok=True)
    cli_env = {
        **dict(_os.environ),
        "PYTHONDONTWRITEBYTECODE": "1",
        "VCW_RUNTIME_DIR": str(rt_dir),
        "VCW_SKIP_AUTO_SETUP": "1",
        "VCW_DISABLE_VT2005_AUTODETECT": "1",
        "VCW_DISABLE_ORCA_AUTODETECT": "1",
    }

    st_before = subprocess.run(
        [sys.executable, "-B", "-m", "vcw.cli", "status", "--port", str(free_port)],
        cwd=str(REPO_ROOT),
        env=cli_env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert st_before.returncode == 1
    assert "OFFLINE" in st_before.stdout

    bg_start = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "vcw.cli",
            "on",
            "--no-browser",
            "--no-auto-setup",
            "--port",
            str(free_port),
        ],
        cwd=str(REPO_ROOT),
        env=cli_env,
        capture_output=True,
        text=True,
        timeout=25,
        check=False,
    )
    try:
        assert bg_start.returncode == 0, f"vcw on failed:\n{bg_start.stderr}\n{bg_start.stdout}"
        st_online = subprocess.run(
            [sys.executable, "-B", "-m", "vcw.cli", "status", "--port", str(free_port)],
            cwd=str(REPO_ROOT),
            env=cli_env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert st_online.returncode == 0
        assert "ONLINE" in st_online.stdout
    finally:
        stop_proc = subprocess.run(
            [sys.executable, "-B", "-m", "vcw.cli", "off", "--port", str(free_port)],
            cwd=str(REPO_ROOT),
            env=cli_env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert stop_proc.returncode == 0

    st_after = subprocess.run(
        [sys.executable, "-B", "-m", "vcw.cli", "--status", "--port", str(free_port)],
        cwd=str(REPO_ROOT),
        env=cli_env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert st_after.returncode == 1
    assert "OFFLINE" in st_after.stdout

    # 3. Recycled-PID safety: stale server_state.json pointing to an unrelated live process must NOT kill it
    sleeper = subprocess.Popen([sys.executable, "-B", "-c", "import time; time.sleep(30)"])
    try:
        (rt_dir / "server_state.json").write_text(
            _json.dumps(
                {
                    "pid": sleeper.pid,
                    "host": "127.0.0.1",
                    "port": free_port,
                    "url": f"http://127.0.0.1:{free_port}",
                    "mode": "background",
                }
            ),
            encoding="utf-8",
        )
        stale_stop = subprocess.run(
            [sys.executable, "-B", "-m", "vcw.cli", "--stop", "--port", str(free_port)],
            cwd=str(REPO_ROOT),
            env=cli_env,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        assert stale_stop.returncode == 0
        assert sleeper.poll() is None, "Recycled-PID safety failed: --stop killed an unrelated process!"
        assert not (rt_dir / "server_state.json").exists()
    finally:
        sleeper.terminate()
        sleeper.wait(timeout=5)
