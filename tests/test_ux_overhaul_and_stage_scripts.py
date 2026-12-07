# Copyright 2026 Sujal Gupta
# SPDX-License-Identifier: AGPL-3.0-only (see LICENSE)

"""Regression tests for open-access UX, preflight diagnostics, stage scripts, terminal display, and 96-well zones."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.conftest import REPO_ROOT, make_isolated_app
from vcw.app import build_terminal_command
from vcw.pipeline_al import load_demo_vendor_catalog_csv, run_active_learning_plate
from vcw.pipeline_chem import curate_catalog_csv, evaluate_solvation_stage


def test_open_ui_removes_login_noncommercial_pill_and_stage2_duplicate_engine_line() -> None:
    html_text = (REPO_ROOT / "vcw" / "static" / "index.html").read_text(encoding="utf-8")
    css_text = (REPO_ROOT / "vcw" / "static" / "styles.css").read_text(encoding="utf-8")
    js_text = (REPO_ROOT / "vcw" / "static" / "app.js").read_text(encoding="utf-8")

    dialog_ids = set(re.findall(r'role="dialog"[^>]*\bid="([^"]+)"|\bid="([^"]+)"[^>]*role="dialog"', html_text))
    flat_dialog_ids = {a or b for a, b in dialog_ids}
    assert flat_dialog_ids == {"preflight-modal", "engine-modal", "orca-modal", "code-drawer"}

    removed_phrases = (
        "Sign in",
        "Sign out",
        "Log in",
        "Non-Commercial",
        "Non-commercial use only",
        "license-pill",
        "s2-engine-status",
        "Dark theme",
        "Switch account",
        "Catalog SHA-256",
        "Literature records used as the training seed",
        "Every value is labeled with its source",
        "drawer-module-tabs",
        "code-meta-strip",
        "header-nav",
        "monolith-kpi-bar",
        "monolith-eyebrow",
        "AT A GLANCE",
        "eyebrow-dot",
        "&middot;",
    )
    for phrase in removed_phrases:
        assert phrase not in html_text, f"Expected removed UI element {phrase!r} to be absent from index.html"

    assert "/path/to/" not in js_text, "Install guide in app.js must use working commands rather than /path/to/ placeholders"
    assert "academic non-commercial" not in js_text.lower()

    assert 'href="https://sujalgupta.vercel.app"' in html_text
    assert 'id="btn-verify-system"' in html_text
    assert 'id="badge-vt2005"' in html_text
    assert 'id="preflight-modal"' in html_text
    assert 'id="btn-preflight-recheck"' in html_text
    assert 'id="btn-engine-recheck"' in html_text
    assert 'class="kpi-strip"' in html_text
    assert 'class="kpi-strip kpi-strip-4"' in html_text
    assert "accent-green" in html_text
    assert "accent-indigo" in html_text
    assert "accent-teal" in html_text
    assert "accent-crimson" in html_text
    assert 'class="eyebrow-pill"' in html_text
    assert ".eyebrow-dot" not in css_text
    assert ".monolith-kpi-bar" not in css_text
    assert ".header-nav" not in css_text
    assert ".license-pill" not in css_text
    assert ".engine-guide-card.is-highlighted" in css_text
    assert ".prov-alert" in css_text
    assert 'id="code-drawer-content"' in html_text

    uv_lock_text = (REPO_ROOT / "uv.lock").read_text(encoding="utf-8")
    assert 'name = "virtual-cryoprotectant-workspace"\nversion = "1.9.0"' in uv_lock_text
    assert 'id="btn-animate-plate"' in html_text
    assert 'id="stage4-recipes-tbody"' in html_text
    assert 'id="pred-lngamma"' in html_text
    assert 'id="pred-gert"' in html_text
    assert "Mixture G^E / RT (253 K)" in html_text
    assert 'id="pred-osmolality"' in html_text
    assert 'id="pred-cwr"' in html_text
    assert 'id="btn-download-itp"' in html_text
    assert 'id="btn-download-top"' in html_text
    assert 'id="stage2-ternary-tbody"' in html_text
    assert 'id="btn-download-ternary-csv"' in html_text
    assert 'id="status-banner-text"' in html_text
    assert 'id="btn-status-close"' in html_text
    for alert_id in ("preflight-modal-alert", "engine-modal-alert"):
        assert f'data-dismiss-alert="{alert_id}"' in html_text
    assert 'id="pour-cpa" min="0" max="85"' in html_text
    assert 'id="pour-amide" min="0" max="65"' in html_text
    assert 'id="pour-sugar" min="0" max="75"' in html_text
    for next_btn_id in ("btn-next-stage2", "btn-next-stage3", "btn-next-stage4", "btn-s2-inspect-all"):
        assert re.search(rf'id="{next_btn_id}"[^>]*\bdisabled\b', html_text) is not None
    assert 'id="s2-multi-legend"' in html_text
    assert ".btn-inspect-all" in css_text
    assert ".chart-multi-legend" in css_text
    assert 'id="btn-next-stage1"' not in html_text
    assert 'id="stage3-gmx-checkbox"' not in html_text
    assert "Pack 4-site" not in html_text
    assert "Back to Stage 1" not in html_text
    assert html_text.count("btn-stage-next") == 3
    assert ".btn-stage-next" in css_text
    assert ".btn-stage-next:disabled" in css_text

    assert "body::before" not in css_text
    header_rule = re.search(r"\.top-header\s*\{([^}]*)\}", css_text, flags=re.DOTALL)
    assert header_rule is not None
    assert "position: relative" in header_rule.group(1)
    assert "position: sticky" not in header_rule.group(1)

    pos_controls = html_text.index('id="stage4-controls-card"')
    pos_preview = html_text.index('id="stage4-plate-vessel-grid"')
    pos_kpis = html_text.index('id="stage4-data-banner"')
    pos_recipes = html_text.index('id="stage4-recipes-tbody"')
    pos_cal = html_text.index('id="stage4-calibration-details"')
    pos_domain = html_text.index('id="stage4-domain-banner"')
    pos_cv = html_text.index('id="stage4-cv-details"')
    assert pos_controls < pos_preview < pos_kpis < pos_recipes < pos_cal < pos_domain < pos_cv
    cv_tag = re.search(r'<details[^>]+id="stage4-cv-details"[^>]*>', html_text)
    assert cv_tag is not None and "open" not in cv_tag.group(0)
    cal_tag = re.search(r'<details[^>]+id="stage4-calibration-details"[^>]*>', html_text)
    assert cal_tag is not None and "open" not in cal_tag.group(0)

    slider_ctrl_rule = re.search(r"\n\.slider-control\s*\{([^}]*)\}", css_text, flags=re.DOTALL)
    assert slider_ctrl_rule is not None
    assert "min-width: 0" in slider_ctrl_rule.group(1)
    pour_item_rule = re.search(
        r"\.pour-sliders-grid\s*>\s*\*,\s*\.pour-sliders-grid\s+\.slider-control\s*\{([^}]*)\}",
        css_text,
        flags=re.DOTALL,
    )
    assert pour_item_rule is not None
    assert "min-width: 0" in pour_item_rule.group(1)
    pour_range_rule = re.search(
        r"\.pour-sliders-grid\s+input\[type=\"range\"\]\s*\{([^}]*)\}",
        css_text,
        flags=re.DOTALL,
    )
    assert pour_range_rule is not None
    for prop in ("width: 100%", "min-width: 0", "max-width: 100%", "box-sizing: border-box"):
        assert prop in pour_range_rule.group(1)

    plate_grid_rule = re.search(r"\.plate-vessel-grid\s*\{([^}]*)\}", css_text, flags=re.DOTALL)
    assert plate_grid_rule is not None
    assert "minmax(0, 1.14fr) minmax(0, 1fr)" in plate_grid_rule.group(1)
    assert "@media (max-width: 1250px)" in css_text
    table_btn_rule = re.search(r"\.data-table\s+\.btn\s*\{([^}]*)\}", css_text, flags=re.DOTALL)
    assert table_btn_rule is not None
    assert "white-space: nowrap" in table_btn_rule.group(1)

    pill_rule = re.search(
        r"\.role-badge,\s*\.pill-count,\s*\.prov-badge,\s*\.well-pill\s*\{([^}]*)\}",
        css_text,
        flags=re.DOTALL,
    )
    assert pill_rule is not None, "Expected single-line pill CSS rule in styles.css"
    assert "white-space: nowrap" in pill_rule.group(1)
    assert "flex-shrink: 0" in pill_rule.group(1)

    card_hover = re.search(r"\.card:hover\s*\{([^}]*)\}", css_text, flags=re.DOTALL)
    assert card_hover is not None
    assert "background:" in card_hover.group(1)
    assert "border-color:" in card_hover.group(1)
    assert "box-shadow:" in card_hover.group(1)

    dz_hover = re.search(
        r"#stage1-dropzone:hover,[^{]*\.csv-dropzone:hover[^{]*\{([^}]*)\}",
        css_text,
        flags=re.DOTALL,
    )
    assert dz_hover is not None
    assert "border: 1.5px dashed #bfb7a2" in dz_hover.group(1)
    assert "transform: none" in dz_hover.group(1)
    dz_textarea_focus = re.search(
        r"#stage1-dropzone\s+\.mono-textarea:focus,\s*\.csv-dropzone\s+\.mono-textarea:focus\s*\{([^}]*)\}",
        css_text,
        flags=re.DOTALL,
    )
    assert dz_textarea_focus is not None
    assert "box-shadow: none" in dz_textarea_focus.group(1)

    mol_hover = re.search(
        r"\.mol-card:hover,\s*\.molecule-card:hover\s*\{([^}]*)\}",
        css_text,
        flags=re.DOTALL,
    )
    assert mol_hover is not None
    assert "background:" in mol_hover.group(1)
    assert "border-color:" in mol_hover.group(1)
    assert "box-shadow:" in mol_hover.group(1)
    assert css_text.index(".molecule-card.is-extracellular") < css_text.index(".molecule-card:hover")


def test_stage_focused_code_endpoints_and_terminal_source_display(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = make_isolated_app(tmp_path, monkeypatch)
    client = TestClient(ctx.app, base_url="http://127.0.0.1:8765")

    s1_code = client.get("/api/code/stage1").json()["source_code"]
    s2_code = client.get("/api/code/stage2").json()["source_code"]
    s3_code = client.get("/api/code/stage3").json()["source_code"]
    s4_code = client.get("/api/code/stage4").json()["source_code"]

    assert "def curate_catalog_csv(" in s1_code
    assert "def evaluate_solvation_stage(" not in s1_code
    assert "def prepare_3d_solvation_stage(" not in s1_code

    assert "def evaluate_solvation_stage(" in s2_code
    assert "def curate_catalog_csv(" not in s2_code
    assert "def prepare_3d_solvation_stage(" not in s2_code

    assert "def prepare_3d_solvation_stage(" in s3_code
    assert "def curate_catalog_csv(" not in s3_code
    assert "def evaluate_solvation_stage(" not in s3_code

    assert "def run_active_learning_plate(" in s4_code
    assert "def curate_catalog_csv(" not in s4_code

    viewers_dir = tmp_path / "Folder With Spaces (1)" / "term_viewers"
    s1_path = REPO_ROOT / "vcw" / "stage1_curation.py"

    mac_cmd = build_terminal_command(s1_path, "darwin", show_source=True, launcher_dir=viewers_dir)
    assert mac_cmd[:3] == ["open", "-a", "Terminal"]
    mac_script = Path(mac_cmd[3])
    assert mac_script.is_file()
    proc = subprocess.run(
        ["/bin/sh", str(mac_script)],
        env={"PATH": "/usr/bin:/bin", "SHELL": "/usr/bin/true"},
        capture_output=True,
        text=True,
        timeout=5,
        check=True,
    )
    assert "def curate_catalog_csv(" in proc.stdout
    assert "stage1_curation.py" in proc.stdout

    win_cmd = build_terminal_command(s1_path, "win32", show_source=True, launcher_dir=viewers_dir)
    assert win_cmd[:6] == ["cmd.exe", "/c", "start", "Virtual Cryoprotectant Workspace", "/D", str(viewers_dir)]
    assert win_cmd[6:] == ["cmd.exe", "/d", "/k", "show_stage1_curation.cmd"]
    win_script = viewers_dir / win_cmd[-1]
    assert win_script.is_file()
    win_body = win_script.read_text(encoding="utf-8")
    assert "chcp 65001 >nul" in win_body
    assert 'findstr /n "^"' in win_body
    assert win_body.index('findstr /n "^"') < win_body.index("cd /d ")

    pct_target = tmp_path / "100%Lab (1)" / "stage1_curation.py"
    pct_target.parent.mkdir(parents=True, exist_ok=True)
    pct_target.write_text("# sample\n", encoding="utf-8")
    build_terminal_command(pct_target, "win32", show_source=True, launcher_dir=viewers_dir)
    pct_body = (viewers_dir / "show_stage1_curation.cmd").read_text(encoding="utf-8")
    assert "100%%Lab (1)" in pct_body

    r_term = client.post(
        "/api/code/open-terminal",
        json={"module_name": "stage1", "show_source": True, "dry_run": True, "platform_name": "darwin"},
    )
    assert r_term.status_code == 200
    body = r_term.json()
    assert body["show_source"] is True
    assert body["target_file"].endswith("stage1_curation.py")


def test_iupac_catalog_names_salt_quarantine_and_stereochemical_inchikeys() -> None:
    out = curate_catalog_csv(load_demo_vendor_catalog_csv())
    assert out["total_rows"] == 22
    assert len(out["candidates"]) == 11
    assert len(out["quarantined"]) == 11

    by_id = {c["catalog_id"]: c for c in out["candidates"]}
    quar_by_id = {q["catalog_id"]: q for q in out["quarantined"]}

    assert by_id["VCW_009"]["chemical_name"] == "3-Methoxy-1,2-propanediol"
    assert by_id["VCW_010"]["chemical_name"] == "1,3-Propanediol"
    assert quar_by_id["VCW_003"]["chemical_name"] == "1,2-Ethanediol alias"

    assert by_id["VCW_011"]["inchikey"] == "HDTRYLNUVZCQOY-LIZSDCNHSA-N"
    assert by_id["VCW_012"]["inchikey"] == "CZMRCDWAGMRECN-UGDNZRGBSA-N"

    salt_out = curate_catalog_csv(
        "catalog_id,chemical_name,smiles\n"
        "S_MIX,Ethylene glycol NaCl mix,OCCO.[Na+].[Cl-]\n"
        "S_ION,Choline cation,C[N+](C)(C)CCO\n"
        "S_OK,Formamide,NC=O\n"
    )
    assert [c["catalog_id"] for c in salt_out["candidates"]] == ["S_OK"]
    salt_quar = {q["catalog_id"]: q["reason_code"] for q in salt_out["quarantined"]}
    assert salt_quar["S_MIX"] == "SALT_OR_MIXTURE"
    assert salt_quar["S_ION"] == "CHARGED_OR_RADICAL_SPECIES"

    dup_haz = curate_catalog_csv(
        "catalog_id,chemical_name,smiles\n"
        "H_01,Ethylene oxide,C1CO1\n"
        "H_02,Oxirane synonym,C1OC1\n"
    )
    assert len(dup_haz["candidates"]) == 0
    haz_by_id = {q["catalog_id"]: q for q in dup_haz["quarantined"]}
    assert haz_by_id["H_01"]["reason_code"] == "REACTIVE_EPOXIDE"
    assert haz_by_id["H_02"]["reason_code"] == "DUPLICATE_STRUCTURE"
    assert "already quarantined under H_01 (REACTIVE_EPOXIDE)" in haz_by_id["H_02"]["reason_detail"]


def test_empty_stage1_candidates_and_remote_path_scrubbing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = make_isolated_app(tmp_path, monkeypatch, share_mode=True)
    client = TestClient(ctx.app, base_url="http://127.0.0.1:8765")

    for stage_url in ("/api/pipeline/stage2", "/api/pipeline/stage3", "/api/pipeline/stage4"):
        r_empty = client.post(stage_url, json={"candidates": []})
        assert r_empty.status_code == 422
        assert r_empty.json()["detail"] == "EMPTY_CANDIDATES"

    r_bad_s2 = client.post(
        "/api/pipeline/stage2",
        json={"candidates": [{"catalog_id": "BAD", "chemical_name": "Broken", "canonical_smiles": "((("}]},
    )
    assert r_bad_s2.status_code == 422

    tunnel_client = TestClient(ctx.app, base_url="https://demo.trycloudflare.com")
    tunnel_hdrs = {
        "X-Forwarded-For": "203.0.113.55",
        "X-Forwarded-Proto": "https",
        "Host": "demo.trycloudflare.com",
    }

    r_status = tunnel_client.get("/api/system/status", headers=tunnel_hdrs)
    assert r_status.status_code == 200
    assert "/Users/" not in r_status.text

    r_s2 = tunnel_client.post("/api/pipeline/stage2", json={}, headers=tunnel_hdrs)
    assert r_s2.status_code == 200
    s2_body = r_s2.json()
    assert s2_body["vt2005_dir"] is None
    assert s2_body["engines"]["vt2005_dir"] is None
    assert s2_body["engines"]["orcacosmo_dir"] is None
    assert "/Users/" not in r_s2.text

    r_s3 = tunnel_client.post("/api/pipeline/stage3", json={"run_gmx_solvate": False}, headers=tunnel_hdrs)
    assert r_s3.status_code == 200
    assert r_s3.json()["gmx_binary"] is None
    assert "/Users/" not in r_s3.text


def test_one_time_preflight_deleted_file_popup_and_copy_paste_guide_in_vm() -> None:
    node_bin = shutil.which("node")
    if node_bin is None:
        pytest.skip("node not installed")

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
    elements["s1-max-pen-mw"].value = "180.0";
    elements["s1-max-logp"].value = "0.5";
    elements["s1-min-hbonds"].value = "1";
    elements["s1-max-extra-mw"].value = "600.0";
    elements["stage1-csv-input"].value = "catalog_id,chemical_name,smiles\\nC1,DMSO,CS(C)=O\\n";

    const bodyEl = makeEl("body");
    bodyEl.setAttribute("data-locked", "true");
    const store = {};
    let copiedText = "";
    let simulateMissingStartup = true;
    let simulateDeletedFileOnStage1 = false;
    let demoDataCalls = 0;
    const docListeners = {};

    const sandbox = {
      window: { innerWidth: 1440, innerHeight: 900, devicePixelRatio: 1, addEventListener(){}, matchMedia(){ return { matches: true }; } },
      document: {
        readyState: "complete",
        hidden: false,
        documentElement: { setAttribute(){} },
        body: bodyEl,
        getElementById(id) { if (!elements[id]) elements[id] = makeEl(id); return elements[id]; },
        querySelectorAll(){ return []; },
        querySelector(){ return null; },
        createElement(t){ return makeEl(t); },
        createElementNS(_ns, t){ return makeEl(t); },
        addEventListener(ev, fn){ docListeners[ev] = fn; }
      },
      localStorage: {
        getItem(k){ return store[k] || null; },
        setItem(k, v){ store[k] = String(v); },
        removeItem(k){ delete store[k]; }
      },
      navigator: {
        platform: "MacIntel",
        clipboard: { writeText: async (txt) => { copiedText = txt; } }
      },
      requestAnimationFrame(){ return 1; },
      setTimeout(){ return 1; },
      clearTimeout(){},
      setInterval(){ return 1; },
      clearInterval(){},
      URL: class { constructor(u){ this.href = u; this.protocol = u.startsWith("https:") ? "https:" : "http:"; } },
      fetch: async (url) => {
        if (url.includes("/api/system/status") || url.includes("/api/system/preflight")) {
          if (simulateMissingStartup) {
            return {
              ok: true,
              status: 200,
              headers: { get: () => "application/json" },
              json: async () => ({
                status: "ok",
                rdkit_available: false,
                lightgbm_available: true,
                preflight: {
                  ready_to_work: false,
                  verified: false,
                  already_verified: false,
                  missing_required: [{
                    kind: "package",
                    name: "rdkit",
                    status: "not_installed",
                    reason: "Required Python package 'rdkit' is not installed.",
                    install_mac: "uv sync",
                    install_windows: "uv sync"
                  }],
                  summary_message: "Required Python packages are missing (rdkit)."
                }
              })
            };
          }
          return {
            ok: true,
            status: 200,
            headers: { get: () => "application/json" },
            json: async () => ({
              status: "ok",
              rdkit_available: true,
              lightgbm_available: true,
              vt2005_available: true,
              opencosmors_available: false,
              preflight: {
                ready_to_work: true,
                verified: true,
                already_verified: true,
                missing_required: [],
                deleted_optional: []
              }
            })
          };
        }
        if (url.includes("/api/demo-data")) {
          demoDataCalls += 1;
          return {
            ok: true,
            status: 200,
            headers: { get: () => "application/json" },
            json: async () => ({
              demo_vendor_catalog_csv: "catalog_id,chemical_name,smiles\\nC1,DMSO,CS(C)=O\\n"
            })
          };
        }
        if (url.includes("/api/pipeline/stage1") && simulateDeletedFileOnStage1) {
          return {
            ok: false,
            status: 503,
            headers: { get: () => "application/json" },
            json: async () => ({
              detail: "MISSING_REQUIRED_FILES",
              message: "Required workspace files were deleted or removed (data/demo_vendor_catalog.csv).",
              deleted_files: ["data/demo_vendor_catalog.csv"],
              install_mac: "git checkout HEAD -- data/demo_vendor_catalog.csv",
              install_windows: "git checkout HEAD -- 'data/demo_vendor_catalog.csv'"
            })
          };
        }
        return {
          ok: true,
          status: 200,
          headers: { get: () => "application/json" },
          json: async () => ({ candidates: [], quarantined: [] })
        };
      }
    };
    vm.runInNewContext(js, sandbox);
    (async () => {
      await new Promise((r) => setImmediate(r));
      // 1. Missing required package at startup blocks workspace, skips premature /api/demo-data fetch, and opens preflight-modal
      if (bodyEl.getAttribute("data-locked") !== "true") process.exit(10);
      if (elements["preflight-modal"].hidden !== false) process.exit(11);
      if (elements["btn-preflight-close"].hidden !== true) process.exit(12);
      if (!elements["preflight-items-grid"].innerHTML.includes("uv sync")) process.exit(13);
      if (demoDataCalls !== 0) process.exit(25);

      // 2. Restoring dependency and returning to tab (visibilitychange) unlocks workspace, loads demo data, and stores one-time marker
      elements["stage1-csv-input"].value = "";
      simulateMissingStartup = false;
      if (!docListeners["visibilitychange"]) process.exit(26);
      docListeners["visibilitychange"]();
      await new Promise((r) => setImmediate(r));
      await new Promise((r) => setImmediate(r));
      if (bodyEl.getAttribute("data-locked") !== "false") process.exit(14);
      if (elements["preflight-modal"].hidden !== true) process.exit(15);
      if (store["vcw_preflight_ok_v1"] !== "1") process.exit(16);
      if (demoDataCalls !== 1 || !elements["stage1-csv-input"].value.includes("DMSO")) process.exit(27);

      // 3. Install guide renders macOS, Linux (apt-get for GROMACS), and Windows (PowerShell) commands and Copy button copies exact command
      elements["btn-engine-guide"]._on_click();
      if (elements["engine-modal"].hidden !== false) process.exit(17);
      const guideHtml = elements["engine-guide-grid"].innerHTML;
      if (!guideHtml.includes("https://github.com/usnistgov/COSMOSAC.git")) process.exit(18);
      if (!guideHtml.includes("https://github.com/TUHH-TVT/openCOSMO-RS_py.git")) process.exit(19);
      if (!guideHtml.includes("uv sync --extra cosmors --inexact")) process.exit(28);
      if (!guideHtml.includes("sudo apt-get update &amp;&amp; sudo apt-get install -y gromacs")) process.exit(29);
      if (!guideHtml.includes("Windows (PowerShell)")) process.exit(30);
      const cmdMatch = guideHtml.match(/data-copy-cmd="([^"]+)"/);
      if (!cmdMatch) process.exit(20);
      elements["engine-guide-grid"]._on_click({
        target: { closest: () => ({ getAttribute: () => cmdMatch[1] }) }
      });
      await new Promise((r) => setImmediate(r));
      if (!copiedText) process.exit(21);

      // 4. Mid-session deleted file error (HTTP 503 MISSING_REQUIRED_FILES) pops preflight-modal with restore command
      simulateDeletedFileOnStage1 = true;
      await elements["btn-run-stage1"]._on_click();
      if (elements["preflight-modal"].hidden !== false) process.exit(22);
      if (!elements["preflight-items-grid"].innerHTML.includes("Deleted or removed")) process.exit(23);
      if (!elements["preflight-items-grid"].innerHTML.includes("git checkout HEAD -- data/demo_vendor_catalog.csv")) process.exit(24);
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
    assert proc.returncode == 0, f"VM preflight and install guide check failed ({proc.returncode}): {proc.stderr}"


def test_stage4_zones_multi_solute_primary_controls_and_solvation_handoff() -> None:
    s1 = curate_catalog_csv(load_demo_vendor_catalog_csv())
    s2 = evaluate_solvation_stage(s1["candidates"])

    for cands, s2_recs in ((None, None), (s1["candidates"], s2["records"])):
        out = run_active_learning_plate(candidates=cands, solvation_records=s2_recs, exploration_beta=1.2)
        assert out["prediction_cooling_rate_c_min"] == 1062.0
        wells = out["wells"]
        assert len(wells) == 96

        primary = wells[:72]
        boundary = wells[72:84]
        pos_ctrl = wells[84:88]
        ice_ctrl = wells[88:96]

        assert all(w["well_role"] == "primary_candidate" for w in primary)
        assert all(w["predicted_state"] == "glass" for w in primary)
        assert all((w["amide_modulator_pct"] > 0.0 or w["extracellular_sugar_pct"] > 0.0) for w in primary)

        assert all(w["well_role"] == "boundary_titration" for w in boundary)
        assert all(w["predicted_state"] == "haze" for w in boundary)

        assert all(w["well_role"] == "positive_control" for w in pos_ctrl)
        assert all(w["predicted_state"] == "glass" for w in pos_ctrl)
        assert all(w["amide_modulator_pct"] == 0.0 and w["extracellular_sugar_pct"] == 0.0 for w in pos_ctrl)

        assert all(w["well_role"] == "ice_control" for w in ice_ctrl)
        assert all(w["predicted_state"] == "ice" for w in ice_ctrl)
        assert all(w["amide_modulator_pct"] == 0.0 and w["extracellular_sugar_pct"] == 0.0 for w in ice_ctrl)

    chained = run_active_learning_plate(candidates=s1["candidates"], solvation_records=s2["records"])
    if s2["summary"]["cosmo_sac_vt2005_count"] > 0 or s2["summary"]["opencosmors_orca_count"] > 0:
        assert any(w["solute_ln_gamma_253k"] is not None for w in chained["wells"])

    diol_only = curate_catalog_csv(
        "catalog_id,chemical_name,smiles\nD1,Ethylene glycol,OCCO\nD2,Propylene glycol,CC(O)CO\n"
    )
    diol_plate = run_active_learning_plate(candidates=diol_only["candidates"])
    assert len(diol_plate["wells"]) == 96
    assert {w["penetrating_cpa_name"] for w in diol_plate["wells"]} <= {"Ethylene glycol", "Propylene glycol"}
    assert all(w["amide_modulator_name"] == "None" and w["amide_modulator_pct"] == 0.0 for w in diol_plate["wells"])
    assert all(w["extracellular_sugar_name"] == "None" and w["extracellular_sugar_pct"] == 0.0 for w in diol_plate["wells"])

    exp_lines = diol_plate["plate_csv"].splitlines()
    reupload_rows = [exp_lines[0] + ",state,viability_pct,recovery_pct"]
    for i, row_line in enumerate(exp_lines[1:]):
        st = "empty" if i >= 92 else ("glass" if i < 48 else "ice")
        viab = "" if i >= 10 else str(88.0 - i)
        rec = "" if st == "empty" else "84.5"
        reupload_rows.append(f"{row_line},{st},{viab},{rec}")
    re_out = run_active_learning_plate(candidates=diol_only["candidates"], uploaded_plate_csv="\n".join(reupload_rows))
    assert re_out["empty_wells_masked"] == 4
    assert re_out["training_rows_used"] == 92
    assert re_out["viability_model_status"] == "trained"
    assert len(re_out["wells"]) == 96


def test_cross_stage_flow_buttons_auto_execute_and_guard_empty_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    node_bin = shutil.which("node")
    if node_bin is None:
        pytest.skip("node not installed")

    ctx = make_isolated_app(tmp_path, monkeypatch)
    client = TestClient(ctx.app, base_url="http://127.0.0.1:8765")

    demo = client.get("/api/demo-data").json()
    sys_status = client.get("/api/system/status").json()
    s1 = client.post("/api/pipeline/stage1", json={"csv_text": demo["demo_vendor_catalog_csv"]}).json()
    s2 = client.post("/api/pipeline/stage2", json={"candidates": s1["candidates"]}).json()
    s3 = client.post("/api/pipeline/stage3", json={"candidates": s1["candidates"][:3]}).json()
    s4 = client.post(
        "/api/pipeline/stage4",
        json={"candidates": s1["candidates"], "solvation_records": s2["records"]},
    ).json()

    payload_path = tmp_path / "flow_payloads.json"
    payload_path.write_text(
        json.dumps({"sys_status": sys_status, "demo": demo, "s1": s1, "s2": s2, "s3": s3, "s4": s4}),
        encoding="utf-8",
    )

    vm_script = """
    const fs = require("fs");
    const vm = require("vm");
    const payloads = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
    const html = fs.readFileSync("vcw/static/index.html", "utf8");
    const js = fs.readFileSync("vcw/static/app.js", "utf8");
    const elements = {};
    const listeners = {};
    const apiCalls = [];
    let forceZeroCandidates = false;
    let forceSugarOnlyStage4 = false;

    function makeEl(id) {
      return {
        id,
        value: "",
        textContent: "",
        innerHTML: "",
        className: "",
        title: "",
        hidden: id === "panel-stage2" || id === "panel-stage3" || id === "panel-stage4" || id === "s2-multi-legend" || id.endsWith("-modal") || id === "code-drawer",
        disabled: false,
        checked: false,
        files: [],
        style: {},
        attrs: {},
        children: [],
        get firstChild() { return this.children[0] || null; },
        classList: {
          _s: new Set(),
          add(c) { this._s.add(c); },
          remove(c) { this._s.delete(c); },
          toggle(c, f) {
            if (f === undefined) { this._s.has(c) ? this._s.delete(c) : this._s.add(c); }
            else if (f) this._s.add(c); else this._s.delete(c);
          },
          contains(c) { return this._s.has(c); }
        },
        setAttribute(k, v) { this.attrs[k] = String(v); },
        getAttribute(k) { return this.attrs[k] || ""; },
        removeAttribute(k) { delete this.attrs[k]; },
        appendChild(ch) { this.children.push(ch); return ch; },
        removeChild(ch) { const i = this.children.indexOf(ch); if (i >= 0) this.children.splice(i, 1); return ch; },
        remove() {},
        click() {
          const fn = listeners[this.id + ":click"];
          if (fn) return fn({ preventDefault(){}, stopPropagation(){}, target: this });
        },
        addEventListener(ev, fn) { listeners[this.id + ":" + ev] = fn; },
        getBoundingClientRect() { return { left: 0, top: 0, width: 880, height: 360 }; },
        setPointerCapture() {},
        getContext() {
          const noop = () => {};
          return {
            setTransform: noop, clearRect: noop, fillRect: noop, beginPath: noop, moveTo: noop,
            lineTo: noop, stroke: noop, fill: noop, arc: noop, save: noop, restore: noop,
            translate: noop, rotate: noop, setLineDash: noop, fillText: noop, closePath: noop,
            createRadialGradient: () => ({ addColorStop: noop })
          };
        }
      };
    }
    for (const m of html.matchAll(/\\bid="([^"]+)"/g)) {
      elements[m[1]] = makeEl(m[1]);
    }
    elements["s1-max-pen-mw"].value = "180.0";
    elements["s1-max-logp"].value = "0.5";
    elements["s1-min-hbonds"].value = "1";
    elements["s1-max-extra-mw"].value = "600.0";
    elements["s4-beta"].value = "1.2";
    elements["s4-viability-floor"].value = "70";

    let lastIntervalFn = null;
    let activeIntervals = new Set();
    let nextIntervalId = 10;
    const sandbox = {
      console, Math, Number, String, Boolean, Array, Object, Promise, Error, Set, Map, JSON,
      parseFloat, parseInt, isFinite,
      setTimeout: () => 1, clearTimeout: () => {},
      setInterval: (fn) => { const id = ++nextIntervalId; activeIntervals.add(id); lastIntervalFn = fn; return id; },
      clearInterval: (id) => { activeIntervals.delete(id); },
      requestAnimationFrame: () => 1,
      DOMParser: function() { return { parseFromString: () => ({ querySelector: () => null, querySelectorAll: () => [] }) }; },
      XMLSerializer: function() { return { serializeToString: () => "<svg/>" }; },
      FormData: function(){},
      Blob: function(){},
      FileReader: function() {
        this.readAsText = function(f) {
          if (this.onload) this.onload({ target: { result: f._text || "" } });
        };
      },
      URL: { createObjectURL: () => "blob:1", revokeObjectURL: () => {} },
      fetch: async (url, opts) => {
        let bodyObj = null;
        if (opts && typeof opts.body === "string") {
          try { bodyObj = JSON.parse(opts.body); } catch (_e) {}
        }
        apiCalls.push({ url, body: bodyObj });
        let data = {};
        if (url.includes("/api/system/status")) data = payloads.sys_status;
        else if (url.includes("/api/demo-data")) data = payloads.demo;
        else if (url.includes("/api/pipeline/stage1")) {
          data = forceZeroCandidates ? Object.assign({}, payloads.s1, { candidates: [] }) : payloads.s1;
        }
        else if (url.includes("/api/pipeline/stage2")) data = payloads.s2;
        else if (url.includes("/api/pipeline/stage3")) data = payloads.s3;
        else if (url.includes("/api/pipeline/stage4/score-mix")) {
          data = {
            well: Object.assign({}, payloads.s4.wells[0], {
              well_id: "CUSTOM",
              penetrating_cpa_name: bodyObj.penetrating_cpa_name,
              penetrating_cpa_pct: bodyObj.penetrating_cpa_pct,
              amide_modulator_name: bodyObj.amide_modulator_name,
              amide_modulator_pct: bodyObj.amide_modulator_pct,
              extracellular_sugar_name: bodyObj.extracellular_sugar_name,
              extracellular_sugar_pct: bodyObj.extracellular_sugar_pct,
              water_pct: bodyObj.water_pct
            }),
            data_source: "literature_measured",
            viability_model_status: "no_viability_data"
          };
        }
        else if (url.includes("/api/pipeline/stage4")) {
          if (forceSugarOnlyStage4) {
            const sugWells = payloads.s4.wells.map((w) => Object.assign({}, w, {
              penetrating_cpa_name: "None",
              penetrating_cpa_smiles: "",
              penetrating_cpa_pct: 0.0,
              amide_modulator_name: "None",
              amide_modulator_smiles: "",
              amide_modulator_pct: 0.0,
              extracellular_sugar_name: "Sucrose",
              extracellular_sugar_pct: 58.0,
              water_pct: 42.0
            }));
            data = Object.assign({}, payloads.s4, { wells: sugWells });
          } else {
            data = payloads.s4;
          }
        }
        return { ok: true, status: 200, headers: { get: () => "application/json" }, json: async () => data };
      },
      document: {
        readyState: "complete",
        hidden: false,
        documentElement: makeEl("html"),
        body: makeEl("body"),
        getElementById(id) { if (!elements[id]) elements[id] = makeEl(id); return elements[id]; },
        createElement: (t) => makeEl(t),
        createElementNS: (_ns, t) => makeEl(t),
        querySelector: () => null,
        querySelectorAll: () => [],
        addEventListener: () => {}
      },
      window: {
        devicePixelRatio: 1, innerWidth: 1440, innerHeight: 900,
        scrollTo: () => {},
        matchMedia: () => ({ matches: true }),
        addEventListener: () => {}
      }
    };
    vm.runInNewContext(js, sandbox);

    (async () => {
      await new Promise((r) => setImmediate(r));
      await new Promise((r) => setImmediate(r));

      elements["pour-cpa"].value = "40";
      listeners["pour-cpa:input"]({ target: elements["pour-cpa"] });
      if (elements["pour-cpa-lbl"].textContent !== "40.0%" || elements["vessel-well-id"].textContent !== "Custom mix") process.exit(42);
      elements["btn-reset-well-pour"].click();
      if (elements["pour-cpa"].value !== "0" || elements["pour-cpa-lbl"].textContent !== "0.0%") process.exit(43);
      if (elements["vessel-well-id"].textContent !== "Well A1" || elements["pred-gert"].textContent !== "-") process.exit(44);

      if (elements["btn-next-stage2"].disabled !== true) process.exit(20);
      if (elements["btn-s2-inspect-all"].disabled !== true) process.exit(62);
      elements["btn-s2-inspect-all"].click();
      if (elements["s2-multi-legend"].hidden !== true || elements["btn-s2-inspect-all"].getAttribute("aria-pressed") !== "false") process.exit(63);
      const callsAtBoot = apiCalls.length;
      await elements["btn-next-stage2"].click();
      if (elements["panel-stage2"].hidden !== true || apiCalls.length !== callsAtBoot) process.exit(21);

      await elements["btn-run-stage1"].click();
      if (elements["btn-next-stage2"].disabled !== false) process.exit(22);
      if (elements["btn-s2-inspect-all"].disabled !== true) process.exit(64);
      if (elements["status-banner"].hidden !== false) process.exit(49);
      elements["btn-status-close"].click();
      if (elements["status-banner"].hidden !== true) process.exit(50);

      await elements["btn-next-stage2"].click();
      if (elements["panel-stage2"].hidden !== false) process.exit(51);
      const s2Call = apiCalls.find((c) => c.url.includes("/api/pipeline/stage2"));
      if (!s2Call || !Array.isArray(s2Call.body.candidates) || s2Call.body.candidates.length !== 11) process.exit(52);
      if (elements["btn-next-stage3"].disabled !== false) process.exit(53);
      if (elements["btn-s2-inspect-all"].disabled !== false || elements["btn-s2-inspect-all"].getAttribute("aria-pressed") !== "false") process.exit(65);
      elements["btn-s2-inspect-all"].click();
      if (elements["btn-s2-inspect-all"].getAttribute("aria-pressed") !== "true" || elements["s2-multi-legend"].hidden !== false) process.exit(66);
      if (!elements["s2-multi-legend"].innerHTML.includes("data-s2-chip-idx")) process.exit(67);
      listeners["s2-multi-legend:click"]({ target: { closest: () => ({ getAttribute: () => "2" }) } });
      if (elements["stage2-compound-select"].value !== "2" || elements["btn-s2-inspect-all"].getAttribute("aria-pressed") !== "false" || elements["s2-multi-legend"].hidden !== true) process.exit(72);
      elements["btn-s2-inspect-all"].click();
      listeners["stage2-compound-select:change"]();
      if (elements["btn-s2-inspect-all"].getAttribute("aria-pressed") !== "false" || elements["s2-multi-legend"].hidden !== true) process.exit(68);
      elements["btn-s2-inspect-all"].click();
      if (elements["btn-s2-inspect-all"].getAttribute("aria-pressed") !== "true") process.exit(69);

      const beforeS3Count = apiCalls.length;
      await elements["btn-next-stage3"].click();
      if (elements["panel-stage3"].hidden !== false) process.exit(23);
      if (apiCalls.length !== beforeS3Count + 1 || !apiCalls[apiCalls.length - 1].url.includes("/api/pipeline/stage3")) process.exit(24);
      if (elements["btn-next-stage4"].disabled !== false) process.exit(54);

      await elements["btn-next-stage4"].click();
      if (elements["panel-stage4"].hidden !== false) process.exit(25);
      const s4Call = apiCalls[apiCalls.length - 1];
      if (!s4Call.url.includes("/api/pipeline/stage4") || !Array.isArray(s4Call.body.solvation_records)) process.exit(26);
      if (elements["pred-lngamma"].innerHTML.includes("G^E/RT")) process.exit(39);
      if (!elements["pred-gert"].innerHTML || elements["pred-gert"].innerHTML === "-") process.exit(40);
      elements["pour-cpa"].value = "40";
      listeners["pour-cpa:input"]({ target: elements["pour-cpa"] });
      if (!elements["pred-gert"].innerHTML.includes("val-missing")) process.exit(41);
      elements["btn-reset-well-pour"].click();

      elements["panel-stage1"].hidden = false;
      elements["panel-stage4"].hidden = true;
      forceZeroCandidates = true;
      elements["stage1-csv-input"].value = "catalog_id,chemical_name,smiles\\nX1,Octane,CCCCCCCC\\n";
      listeners["stage1-csv-input:input"]();
      if (elements["btn-next-stage2"].disabled !== true || elements["btn-download-clean-csv"].disabled !== true) process.exit(27);
      if (elements["btn-s2-inspect-all"].disabled !== true || elements["btn-s2-inspect-all"].getAttribute("aria-pressed") !== "false") process.exit(70);
      await elements["btn-run-stage1"].click();
      if (elements["btn-next-stage2"].disabled !== true || elements["btn-download-clean-csv"].disabled !== true) process.exit(28);
      const callsBeforeZeroAdvance = apiCalls.length;
      await elements["btn-next-stage2"].click();
      if (elements["panel-stage1"].hidden !== false || apiCalls.length !== callsBeforeZeroAdvance) process.exit(29);

      forceZeroCandidates = false;
      elements["stage1-csv-input"].value = payloads.demo.demo_vendor_catalog_csv;
      elements["s1-max-pen-mw"].value = "0";
      await elements["btn-run-stage1"].click();
      if (apiCalls[apiCalls.length - 1].body.max_penetrating_mw !== 0) process.exit(31);
      elements["s1-max-pen-mw"].value = "180.0";
      listeners["s1-max-pen-mw:change"]();
      if (elements["btn-next-stage2"].disabled !== true) process.exit(30);

      elements["stage1-csv-input"].value = payloads.demo.pubchem_cryo_benchmark_csv;
      listeners["stage1-csv-input:input"]();
      const beforeDirectS2 = apiCalls.length;
      await elements["btn-run-stage2"].click();
      if (apiCalls.length !== beforeDirectS2 + 2) process.exit(32);
      if (!apiCalls[beforeDirectS2].url.includes("/api/pipeline/stage1")) process.exit(33);
      if (!apiCalls[beforeDirectS2 + 1].url.includes("/api/pipeline/stage2")) process.exit(34);
      if (elements["btn-next-stage2"].disabled !== false || elements["btn-next-stage3"].disabled !== false) process.exit(55);

      listeners["s2-orca-upload-details:drop"]({
        preventDefault(){},
        dataTransfer: { files: [{ name: "custom_unknown.orcacosmo", size: 512, _text: "#XYZ_FILE\\n" }] }
      });
      await new Promise((r) => setImmediate(r));
      if (elements["btn-next-stage3"].disabled !== true) process.exit(35);
      await elements["btn-run-stage2"].click();
      if (!elements["status-banner"].textContent.includes("Pick a SMILES")) process.exit(36);
      elements["btn-s2-clear-orca"].click();
      if (elements["btn-next-stage3"].disabled !== false) process.exit(56);

      await elements["btn-next-stage3"].click();
      if (elements["btn-next-stage4"].disabled !== false) process.exit(57);
      const expectedAutoGmx = Boolean(payloads.sys_status.gromacs_available);
      if (apiCalls[apiCalls.length - 1].body.run_gmx_solvate !== expectedAutoGmx) process.exit(38);
      await elements["btn-next-stage4"].click();

      forceSugarOnlyStage4 = true;
      await elements["btn-run-stage4"].click();
      if (elements["vessel-components-title"].textContent !== "Recipe: Sucrose + water") process.exit(45);
      if (elements["stage4-recipes-tbody"].innerHTML.includes("<strong>None</strong>")) process.exit(46);
      forceSugarOnlyStage4 = false;

      listeners["s2-orca-upload-details:drop"]({
        preventDefault(){},
        dataTransfer: { files: [{ name: "ethanol.orcacosmo", size: 512, _text: "#XYZ_FILE\\n" }] }
      });
      await new Promise((r) => setImmediate(r));
      if (elements["tab-stage2"].classList.contains("is-done") !== false) process.exit(47);
      await elements["btn-run-stage4"].click();
      if (apiCalls[apiCalls.length - 1].body.solvation_records !== null) process.exit(48);

      elements["btn-animate-plate"].click();
      if (activeIntervals.size !== 1) process.exit(58);
      if (lastIntervalFn) lastIntervalFn();
      elements["pour-sugar-select"].value = "D-(+)-Trehalose";
      listeners["pour-sugar-select:change"]({ target: elements["pour-sugar-select"] });
      if (activeIntervals.size !== 0) process.exit(59);
      if (parseFloat(elements["pour-sugar"].value) <= 0 || elements["lbl-sugar-name"].textContent !== "D-(+)-Trehalose") process.exit(60);
      await elements["btn-score-custom-pour"].click();
      if (elements["vessel-well-id"].textContent !== "Custom mix") process.exit(61);
      elements["btn-inspect-calibration"].click();
      if (elements["stage4-calibration-details"].open !== true) process.exit(71);
    })().catch((err) => { console.error(err); process.exit(1); });
    """
    runner_path = tmp_path / "flow_runner.js"
    runner_path.write_text(vm_script, encoding="utf-8")
    proc = subprocess.run(
        [node_bin, str(runner_path), str(payload_path)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"Cross-stage flow VM test failed ({proc.returncode}):\n{proc.stderr}"


def test_stage4_calibration_explorer_and_custom_mix_scoring_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vcw.pipeline_al import load_sample_96well_upload_csv, score_custom_formulation

    s1 = curate_catalog_csv(load_demo_vendor_catalog_csv())
    s2 = evaluate_solvation_stage(s1["candidates"])
    plate = run_active_learning_plate(candidates=s1["candidates"], solvation_records=s2["records"], exploration_beta=1.2)
    a1 = plate["wells"][0]

    scored = score_custom_formulation(
        penetrating_cpa_name=a1["penetrating_cpa_name"],
        penetrating_cpa_smiles=a1["penetrating_cpa_smiles"],
        penetrating_cpa_pct=a1["penetrating_cpa_pct"],
        amide_modulator_name=a1["amide_modulator_name"],
        amide_modulator_smiles=a1["amide_modulator_smiles"],
        amide_modulator_pct=a1["amide_modulator_pct"],
        extracellular_sugar_name=a1["extracellular_sugar_name"],
        extracellular_sugar_smiles=a1["extracellular_sugar_smiles"],
        extracellular_sugar_pct=a1["extracellular_sugar_pct"],
        water_pct=a1["water_pct"],
        candidates=s1["candidates"],
        solvation_records=s2["records"],
        exploration_beta=1.2,
    )["well"]

    for field_name in (
        "pred_glass_prob",
        "model_uncertainty",
        "predicted_state",
        "solute_ln_gamma_253k",
        "ternary_ge_rt_253k",
        "osmolality_osm_kg",
        "loading_protocol",
        "est_cwr_c_min",
        "devitrification_risk",
        "acquisition_score",
        "in_training_domain",
    ):
        assert scored[field_name] == a1[field_name], f"Mismatch on {field_name}: {scored[field_name]} != {a1[field_name]}"

    sample_csv = load_sample_96well_upload_csv()
    plate_viab = run_active_learning_plate(uploaded_plate_csv=sample_csv, viability_floor_pct=75.0)
    v_a1 = plate_viab["wells"][0]
    scored_viab = score_custom_formulation(
        penetrating_cpa_name=v_a1["penetrating_cpa_name"],
        penetrating_cpa_smiles=v_a1["penetrating_cpa_smiles"],
        penetrating_cpa_pct=v_a1["penetrating_cpa_pct"],
        amide_modulator_name=v_a1["amide_modulator_name"],
        amide_modulator_smiles=v_a1["amide_modulator_smiles"],
        amide_modulator_pct=v_a1["amide_modulator_pct"],
        extracellular_sugar_name=v_a1["extracellular_sugar_name"],
        extracellular_sugar_smiles=v_a1["extracellular_sugar_smiles"],
        extracellular_sugar_pct=v_a1["extracellular_sugar_pct"],
        water_pct=v_a1["water_pct"],
        uploaded_plate_csv=sample_csv,
        viability_floor_pct=75.0,
    )["well"]
    assert scored_viab["pred_viability_pct"] == v_a1["pred_viability_pct"]
    assert scored_viab["meets_viability_floor"] == v_a1["meets_viability_floor"]

    ctx = make_isolated_app(tmp_path, monkeypatch)
    client = TestClient(ctx.app, base_url="http://127.0.0.1:8765")

    # Cross-port Origin is blocked by same-origin validation
    assert (
        client.post("/api/pipeline/stage4/score-mix", json={}, headers={"Origin": "http://127.0.0.1:9999"}).status_code
        == 403
    )

    r_water = client.post(
        "/api/pipeline/stage4/score-mix",
        json={"penetrating_cpa_pct": 0.0, "amide_modulator_pct": 0.0, "extracellular_sugar_pct": 0.0, "water_pct": 100.0},
    )
    assert r_water.status_code == 200
    w_pure = r_water.json()["well"]
    assert w_pure["pred_glass_prob"] == 0.0
    assert w_pure["predicted_state"] == "ice"
    assert w_pure["osmolality_osm_kg"] == 0.0
    assert w_pure["est_cwr_c_min"] == 1.0e9

    r_bad_sum = client.post(
        "/api/pipeline/stage4/score-mix",
        json={
            "penetrating_cpa_name": "Dimethyl sulfoxide",
            "penetrating_cpa_pct": 60.0,
            "amide_modulator_name": "Formamide",
            "amide_modulator_pct": 50.0,
            "water_pct": 0.0,
        },
    )
    assert r_bad_sum.status_code == 422

    r_bad_smi = client.post(
        "/api/pipeline/stage4/score-mix",
        json={"penetrating_cpa_name": "Custom", "penetrating_cpa_smiles": "(((", "penetrating_cpa_pct": 30.0},
    )
    assert r_bad_smi.status_code == 422

    r_valid_mix = client.post(
        "/api/pipeline/stage4/score-mix",
        json={
            "penetrating_cpa_name": "Dimethyl sulfoxide",
            "penetrating_cpa_smiles": "CS(C)=O",
            "penetrating_cpa_pct": 24.0,
            "amide_modulator_name": "Formamide",
            "amide_modulator_smiles": "NC=O",
            "amide_modulator_pct": 14.0,
            "extracellular_sugar_name": "Sucrose",
            "extracellular_sugar_pct": 6.0,
        },
    )
    assert r_valid_mix.status_code == 200
    assert r_valid_mix.json()["well"]["water_pct"] == 56.0

    r_dup_solute = client.post(
        "/api/pipeline/stage4/score-mix",
        json={
            "penetrating_cpa_name": "Formamide",
            "penetrating_cpa_smiles": "NC=O",
            "penetrating_cpa_pct": 20.0,
            "amide_modulator_name": "Formamide",
            "amide_modulator_smiles": "NC=O",
            "amide_modulator_pct": 15.0,
        },
    )
    assert r_dup_solute.status_code == 422

    monkeypatch.setenv("VCW_SHARE_MODE", "1")
    r_cf_https = client.post(
        "/api/pipeline/stage4/score-mix",
        json={"penetrating_cpa_name": "Sucrose", "extracellular_sugar_name": "Sucrose", "penetrating_cpa_pct": 0.0, "extracellular_sugar_pct": 64.0},
        headers={
            "Host": "demo-cryo.trycloudflare.com",
            "CF-Connecting-IP": "198.51.100.42",
            "CF-Visitor": '{"scheme":"https"}',
            "Origin": "https://demo-cryo.trycloudflare.com",
        },
    )
    assert r_cf_https.status_code == 200
    assert r_cf_https.json()["well"]["extracellular_sugar_pct"] == 64.0

    r_rfc_https = client.post(
        "/api/pipeline/stage4/score-mix",
        json={"extracellular_sugar_name": "Sucrose", "extracellular_sugar_pct": 60.0},
        headers={
            "Host": "demo-cryo.trycloudflare.com",
            "Forwarded": "for=198.51.100.42;proto=https",
            "Origin": "https://demo-cryo.trycloudflare.com",
        },
    )
    assert r_rfc_https.status_code == 200
    monkeypatch.delenv("VCW_SHARE_MODE", raising=False)
