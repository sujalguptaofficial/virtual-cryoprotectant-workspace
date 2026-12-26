# Copyright 2026 Sujal Gupta
# SPDX-License-Identifier: AGPL-3.0-only (see LICENSE)

"""Regression tests for open-access UX, preflight diagnostics, stage scripts, terminal display, and 96-well zones."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.conftest import REPO_ROOT, make_isolated_app
from vcw.app import build_terminal_command
from vcw.pipeline_al import load_demo_vendor_catalog_csv, run_active_learning_plate
from vcw.pipeline_chem import curate_catalog_csv, evaluate_solvation_stage


def test_open_ui_zero_login_gate_and_stage2_engine_header() -> None:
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

    assert "/path/to/" not in js_text, "Install guide in app.js must use working commands without /path/to/ placeholders"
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
    assert 'name = "virtual-cryoprotectant-workspace"\nversion = "1.9.4"' in uv_lock_text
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
    assert "position: fixed" in header_rule.group(1)
    assert "position: sticky" not in header_rule.group(1)
    shield_rule = re.search(r"\.top-header-shield\s*\{([^}]*)\}", css_text, flags=re.DOTALL)
    assert shield_rule is not None
    assert "position: fixed" in shield_rule.group(1)
    assert "var(--header-shield-height" in shield_rule.group(1)
    assert "backdrop-filter" not in shield_rule.group(1)
    assert "blur(" not in shield_rule.group(1)
    banner_rule = re.search(r"\.status-banner\s*\{([^}]*)\}", css_text, flags=re.DOTALL)
    assert banner_rule is not None
    for prop in ("position: fixed", "right: 20px", "bottom: 20px"):
        assert prop in banner_rule.group(1)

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
    assert "gmx_binary" not in r_s3.json()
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
      // Active dataset lock: while Stage 4 is active on demo_vendor_catalog.csv, Stage 1 and Stage 2 mutations are blocked
      // with a notification naming 'demo_vendor_catalog.csv', and Start new run (#btn-new-project-stage1) is visible!
      if (elements["btn-new-project-stage1"].hidden !== false) process.exit(73);
      const callsBeforeLockedS1 = apiCalls.length;
      elements["stage1-csv-input"].value = "catalog_id,chemical_name,smiles\\nX1,Octane,CCCCCCCC\\n";
      listeners["stage1-csv-input:input"]();
      if (!elements["stage1-csv-input"].value.includes("Dimethyl sulfoxide")) process.exit(74);
      if (!elements["status-banner"].textContent.includes("demo_vendor_catalog.csv")) process.exit(75);
      await elements["btn-load-pubchem-catalog"].click();
      if (!elements["btn-load-demo-catalog"].className.includes("is-active-preset")) process.exit(76);
      await elements["btn-run-stage1"].click();
      if (apiCalls.length !== callsBeforeLockedS1) process.exit(77);
      listeners["s2-orca-upload-details:drop"]({
        preventDefault(){},
        dataTransfer: { files: [{ name: "ethanol.orcacosmo", size: 512, _text: "#XYZ_FILE\\n" }] }
      });
      await new Promise((r) => setImmediate(r));
      if (!elements["status-banner"].textContent.includes("demo_vendor_catalog.csv")) process.exit(78);
      if (elements["tab-stage2"].classList.contains("is-done") !== true) process.exit(79);

      // Click Start new run in Stage 1 to intentionally clear Stages 1-4 and load a new dataset
      elements["btn-new-project-stage1"].click();
      if (elements["btn-new-project-stage1"].hidden !== true) process.exit(80);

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
      if (apiCalls.length !== beforeDirectS2) process.exit(32);
      if (!elements["status-banner"].textContent.includes("Please execute Stage 1 first")) process.exit(33);
      await elements["btn-run-stage1"].click();
      await elements["btn-run-stage2"].click();
      if (!apiCalls[beforeDirectS2 + 1].url.includes("/api/pipeline/stage2")) process.exit(34);
      if (elements["btn-next-stage2"].disabled !== false || elements["btn-next-stage3"].disabled !== false) process.exit(55);
      // Stage 1 Start new run button is immediately visible as soon as Stage 2 has active data!
      if (elements["btn-new-project-stage1"].hidden !== false) process.exit(81);

      // While in Stage 2 (before Stage 3/4 run), dropping .orcacosmo invalidates Stage 2 until Stage 2 re-runs or clears
      listeners["s2-orca-upload-details:drop"]({
        preventDefault(){},
        dataTransfer: { files: [{ name: "custom_unknown.orcacosmo", size: 512, _text: "#XYZ_FILE\\n" }] }
      });
      await new Promise((r) => setImmediate(r));
      if (elements["btn-next-stage3"].disabled !== true) process.exit(35);
      if (elements["tab-stage2"].classList.contains("is-done") !== false) process.exit(47);
      const beforeStaleS3 = apiCalls.length;
      await elements["btn-run-stage3"].click();
      if (apiCalls.length !== beforeStaleS3 || !elements["status-banner"].textContent.includes("Please execute Stage 2")) process.exit(48);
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
      await elements["btn-run-stage4"].click();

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
    assert w_pure["est_cwr_c_min"] is None
    assert w_pure["devitrification_risk"] == "unknown"
    assert "Hopkins" not in (w_pure["cwr_method_note"] or "")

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


def test_fixed_header_system_check_consolidation_enlarged_stages_and_4s_notifications(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    html_text = (REPO_ROOT / "vcw" / "static" / "index.html").read_text(encoding="utf-8")
    css_text = (REPO_ROOT / "vcw" / "static" / "styles.css").read_text(encoding="utf-8")

    # 1. System engines & Install guide live inside preflight-modal (System check), not out on the main workspace
    gate_start = html_text.index('id="workspace-gate-wrap"')
    preflight_start = html_text.index('id="preflight-modal"')
    engine_modal_start = html_text.index('id="engine-modal"')
    runtime_strip_pos = html_text.index('id="runtime-strip"')
    btn_guide_pos = html_text.index('id="btn-engine-guide"')
    preflight_engines_pos = html_text.index('id="preflight-engines-grid"')
    assert gate_start < preflight_start < runtime_strip_pos < btn_guide_pos < preflight_engines_pos < engine_modal_start

    # 2. Enlarged & highlighted Stage 1 to 4 tab buttons and lower-left demo sample toast styles
    stage_tab_rule = re.search(r"\n\.stage-tab\s*\{([^}]*)\}", css_text, flags=re.DOTALL)
    assert stage_tab_rule is not None
    assert "min-height: 94px" in stage_tab_rule.group(1)
    assert "padding: 19px 22px" in stage_tab_rule.group(1)
    assert "rgba(197, 155, 56," in stage_tab_rule.group(1)

    stage_name_rule = re.search(r"\n\.stage-name\s*\{([^}]*)\}", css_text, flags=re.DOTALL)
    assert stage_name_rule is not None
    assert "font-size: 1.07rem" in stage_name_rule.group(1)

    toast_rule = re.search(r"\.demo-sample-toast\s*\{([^}]*)\}", css_text, flags=re.DOTALL)
    assert toast_rule is not None
    for prop in ("position: fixed", "left: 20px", "bottom: 20px"):
        assert prop in toast_rule.group(1)

    # 3. Node VM verification of 4000 ms auto-dismiss, timer reset, lower-left demo sample toast across Stages 1-4,
    #    OS file manager labels, custom CSV upload suppression, and System check integrated engines/install guide
    node_bin = shutil.which("node")
    if node_bin is None:
        pytest.skip("node not installed")

    ctx = make_isolated_app(tmp_path, monkeypatch)
    client = TestClient(ctx.app, base_url="http://127.0.0.1:8765")
    demo = client.get("/api/demo-data").json()
    sys_status = client.get("/api/system/status").json()
    s1 = client.post("/api/pipeline/stage1", json={"csv_text": demo["demo_vendor_catalog_csv"]}).json()
    s2 = client.post("/api/pipeline/stage2", json={"candidates": s1["candidates"]}).json()
    s3 = client.post("/api/pipeline/stage3", json={"candidates": s1["candidates"][:3], "run_gmx_solvate": False}).json()
    ck = client.post(
        "/api/pipeline/stage3/cocktail-md",
        json={
            "penetrating_cpa_name": "Dimethyl sulfoxide",
            "penetrating_cpa_pct": 24.0,
            "amide_modulator_name": "Formamide",
            "amide_modulator_pct": 14.0,
            "extracellular_sugar_name": "D-(+)-Trehalose",
            "extracellular_sugar_pct": 6.0,
            "run_gmx_md": False,
        },
    ).json()
    s4 = client.post("/api/pipeline/stage4", json={"candidates": s1["candidates"], "solvation_records": s2["records"]}).json()

    payload_path = tmp_path / "notif_vm_payloads.json"
    payload_path.write_text(
        json.dumps({"sys_status": sys_status, "demo": demo, "s1": s1, "s2": s2, "s3": s3, "ck": ck, "s4": s4}),
        encoding="utf-8",
    )

    vm_script = """
    const fs = require("fs");
    const vm = require("vm");
    const payloads = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
    const html = fs.readFileSync("vcw/static/index.html", "utf8");
    const js = fs.readFileSync("vcw/static/app.js", "utf8");

    let nowMs = 0;
    let nextTimerId = 1;
    const timers = new Map();
    function fakeSetTimeout(fn, delay) {
      const id = nextTimerId++;
      timers.set(id, { fn, due: nowMs + Number(delay || 0) });
      return id;
    }
    function fakeClearTimeout(id) {
      timers.delete(id);
    }
    function advanceTime(deltaMs) {
      const target = nowMs + deltaMs;
      while (true) {
        let earliestId = null;
        let earliestDue = Infinity;
        for (const [id, entry] of timers.entries()) {
          if (entry.due <= target && entry.due < earliestDue) {
            earliestDue = entry.due;
            earliestId = id;
          }
        }
        if (earliestId === null) break;
        const item = timers.get(earliestId);
        timers.delete(earliestId);
        nowMs = item.due;
        item.fn();
      }
      nowMs = target;
    }

    const elements = {};
    const listeners = {};
    let osOverride = "macOS";
    let statusCloseClicks = 0;
    let demoCloseClicks = 0;
    let copiedCmd = "";
    let headerHeight = 62;

    function makeEl(id) {
      return {
        id,
        value: "",
        textContent: "",
        innerHTML: "",
        className: "",
        title: "",
        options: [],
        selectedOptions: [],
        hidden: id === "panel-stage2" || id === "panel-stage3" || id === "panel-stage4" || id === "status-banner" || id === "demo-sample-toast" || id.endsWith("-modal") || id === "code-drawer",
        disabled: false,
        checked: false,
        files: [],
        style: {
          _props: {},
          setProperty(k, v) { this._props[k] = String(v); },
          getPropertyValue(k) { return this._props[k] || ""; }
        },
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
          if (this.id === "btn-status-close") statusCloseClicks += 1;
          if (this.id === "btn-demo-toast-close") demoCloseClicks += 1;
          const fn = listeners[this.id + ":click"];
          if (fn) return fn({ preventDefault(){}, stopPropagation(){}, target: this });
        },
        addEventListener(ev, fn) { listeners[this.id + ":" + ev] = fn; },
        getBoundingClientRect() {
          if (this.id === "top-header") return { left: 0, top: 12, width: 1292, height: headerHeight };
          return { left: 0, top: 0, width: 880, height: 360 };
        },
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

    for (const m of html.matchAll(/\\bid="([^"]+)"/g)) elements[m[1]] = makeEl(m[1]);
    elements["s1-max-pen-mw"].value = "180.0";
    elements["s1-max-logp"].value = "0.5";
    elements["s1-min-hbonds"].value = "1";
    elements["s1-max-extra-mw"].value = "600.0";
    elements["s3-ck-cpa-pct"].value = "24.0";
    elements["s3-ck-amide-pct"].value = "14.0";
    elements["s3-ck-sugar-pct"].value = "6.0";
    elements["s4-beta"].value = "1.2";
    elements["s4-viability-floor"].value = "70.0";

    const modeLitBtn = makeEl("btn-s4-mode-lit");
    modeLitBtn.setAttribute("data-s4-mode", "literature");
    const modeUploadBtn = makeEl("btn-s4-mode-upload");
    modeUploadBtn.setAttribute("data-s4-mode", "upload");
    elements["badge-gromacs"].setAttribute("data-engine-open", "gromacs");
    elements["badge-rdkit"].setAttribute("data-engine-open", "rdkit");
    let simulateLockedPreflight = false;
    const docRoot = makeEl("html");
    const winListeners = {};

    const sandbox = {
      console, Math, Number, String, Boolean, Array, Object, Promise, Error, Set, Map, JSON, parseFloat, parseInt, isFinite,
      setTimeout: fakeSetTimeout, clearTimeout: fakeClearTimeout,
      setInterval: () => 1, clearInterval: () => {}, requestAnimationFrame: () => 1,
      DOMParser: function() { return { parseFromString: () => ({ querySelector: () => null, querySelectorAll: () => [] }) }; },
      XMLSerializer: function() { return { serializeToString: () => "<svg/>" }; },
      FormData: function(){}, Blob: function(){},
      FileReader: function() {
        this.readAsText = function(f) {
          if (this.onload) this.onload({ target: { result: f._text || "" } });
        };
      },
      URL: { createObjectURL: () => "blob:1", revokeObjectURL: () => {} },
      navigator: {
        platform: "MacIntel",
        clipboard: { writeText: async (txt) => { copiedCmd = txt; } }
      },
      fetch: async (url, opts) => {
        let bodyObj = null;
        if (opts && typeof opts.body === "string") {
          try { bodyObj = JSON.parse(opts.body); } catch (_e) {}
        }
        let data = {};
        if (url.includes("/api/system/status") || url.includes("/api/system/preflight")) {
          if (simulateLockedPreflight) {
            data = Object.assign({}, payloads.sys_status, {
              os_label: osOverride,
              rdkit_available: false,
              preflight: {
                ready_to_work: false,
                verified: false,
                already_verified: false,
                missing_required: [{
                  kind: "package",
                  name: "rdkit",
                  status: "not_installed",
                  reason: "Required Python package 'rdkit' is not installed.",
                  install_mac: "uv sync --inexact",
                  install_windows: "uv sync --inexact"
                }],
                summary_message: "Required Python packages are missing (rdkit)."
              }
            });
          } else {
            data = Object.assign({}, payloads.sys_status, { os_label: osOverride });
          }
        } else if (url.includes("/api/demo-data")) data = payloads.demo;
        else if (url.includes("/api/pipeline/stage1")) data = payloads.s1;
        else if (url.includes("/api/pipeline/stage2")) data = payloads.s2;
        else if (url.includes("/api/pipeline/stage3/cocktail-md")) data = payloads.ck;
        else if (url.includes("/api/pipeline/stage3")) data = payloads.s3;
        else if (url.includes("/api/pipeline/stage4/score-mix")) {
          data = { well: Object.assign({}, payloads.s4.wells[0], { well_id: "CUSTOM", water_pct: bodyObj.water_pct }) };
        }
        else if (url.includes("/api/pipeline/stage4")) data = payloads.s4;
        return { ok: true, status: 200, headers: { get: () => "application/json" }, json: async () => data };
      },
      document: {
        readyState: "complete", hidden: false, documentElement: docRoot, body: makeEl("body"),
        getElementById(id) { if (!elements[id]) elements[id] = makeEl(id); return elements[id]; },
        createElement: (t) => makeEl(t), createElementNS: (_ns, t) => makeEl(t),
        querySelector: () => null,
        querySelectorAll: (sel) => {
          if (sel === "[data-s4-mode]") return [modeLitBtn, modeUploadBtn];
          if (sel === "[data-engine-open]") return [elements["badge-rdkit"], elements["badge-gromacs"]];
          return [];
        },
        addEventListener: () => {}
      },
      window: {
        devicePixelRatio: 1, innerWidth: 1440, innerHeight: 900,
        scrollTo: () => {}, matchMedia: () => ({ matches: true }),
        addEventListener: (ev, fn) => { winListeners[ev] = fn; }
      }
    };
    vm.runInNewContext(js, sandbox);

    (async () => {
      await new Promise((r) => setImmediate(r));
      await new Promise((r) => setImmediate(r));

      // A. Fixed header offset and capsule spandrel shield height synced dynamically from top-header bounding height
      if (docRoot.style.getPropertyValue("--header-fixed-offset") !== "90px") process.exit(10);
      if (docRoot.style.getPropertyValue("--header-shield-height") !== "43px") process.exit(40);
      headerHeight = 104;
      winListeners["resize"]();
      if (docRoot.style.getPropertyValue("--header-fixed-offset") !== "132px") process.exit(11);
      if (docRoot.style.getPropertyValue("--header-shield-height") !== "64px") process.exit(41);

      // B. Clicking System check opens preflight-modal; clicking an engine badge highlights its card in-place without closing System check
      await elements["btn-verify-system"].click();
      if (elements["preflight-modal"].hidden !== false) process.exit(12);
      const pfGuides = elements["preflight-engines-grid"].innerHTML;
      for (const reqTitle of ["RDKit cheminformatics", "LightGBM + scikit-learn", "COSMO-SAC + NIST VT-2005", "openCOSMO-RS (openCOSMORS24a)", "GROMACS (gmx solvate / grompp)", "ORCA 6 quantum chemistry"]) {
        if (!pfGuides.includes(reqTitle)) process.exit(13);
      }
      elements["badge-gromacs"].click();
      if (elements["preflight-modal"].hidden !== false || elements["engine-modal"].hidden !== true) process.exit(42);
      if (!elements["preflight-engines-grid"].innerHTML.includes('class="engine-guide-card is-highlighted" data-engine-card="gromacs"')) process.exit(43);
      elements["btn-engine-guide"].click();
      if (elements["preflight-modal"].hidden !== false || elements["engine-modal"].hidden !== true) process.exit(44);

      const copyMatch = pfGuides.match(/data-copy-cmd="([^"]+)"/);
      if (!copyMatch) process.exit(14);
      listeners["preflight-engines-grid:click"]({ target: { closest: () => ({ getAttribute: () => copyMatch[1] }) } });
      await new Promise((r) => setImmediate(r));
      if (!copiedCmd) process.exit(15);
      elements["preflight-modal"].hidden = true;

      // B2. Locked preflight state cannot be bypassed or soft-locked via engine badges or guide buttons
      simulateLockedPreflight = true;
      await elements["btn-verify-system"].click();
      if (elements["preflight-modal"].hidden !== false) process.exit(45);
      elements["badge-rdkit"].click();
      elements["btn-engine-guide"].click();
      if (elements["preflight-modal"].hidden !== false || elements["engine-modal"].hidden !== true) process.exit(46);
      simulateLockedPreflight = false;
      await elements["btn-verify-system"].click();
      elements["preflight-modal"].hidden = true;

      // C. Clicking Stage 3 before Stage 1 pops single clean status-banner error notification (no duplicate demo toast),
      //    and running Stage 1 pops lower-left demo toast + status banner that both auto-dismiss at 4000 ms!
      await elements["btn-run-stage3"].click();
      if (elements["demo-sample-toast"].hidden !== true) process.exit(16);
      if (elements["status-banner"].hidden !== false || !elements["status-banner"].textContent.includes("Please execute Stage 1 first")) process.exit(17);
      advanceTime(4000);
      if (elements["status-banner"].hidden !== true) process.exit(18);

      const prevStatusClicks = statusCloseClicks;
      const prevDemoClicks = demoCloseClicks;
      await elements["btn-run-stage1"].click();
      if (elements["demo-sample-toast"].hidden !== false) process.exit(19);
      if (!elements["demo-sample-toast-text"].textContent.includes("data/demo_vendor_catalog.csv")) process.exit(20);

      advanceTime(3999);
      if (elements["demo-sample-toast"].hidden !== false || elements["status-banner"].hidden !== false) process.exit(21);
      advanceTime(1);
      if (elements["demo-sample-toast"].hidden !== true || elements["status-banner"].hidden !== true) process.exit(22);
      if (statusCloseClicks !== prevStatusClicks + 1 || demoCloseClicks !== prevDemoClicks + 1) process.exit(23);

      // D. Rapid notification re-trigger at 2500 ms resets the 4000 ms countdown without premature dismissal
      await elements["btn-run-stage1"].click();
      advanceTime(2500);
      if (elements["status-banner"].hidden !== false || elements["demo-sample-toast"].hidden !== false) process.exit(24);
      await elements["btn-run-stage2"].click();
      if (!elements["demo-sample-toast-text"].textContent.includes("for Stage 2.")) process.exit(25);
      advanceTime(2000); // 4500 ms since first click, only 2000 ms since second click -> MUST still be visible!
      if (elements["status-banner"].hidden !== false || elements["demo-sample-toast"].hidden !== false) process.exit(26);
      advanceTime(2000); // 4000 ms since second click -> now dismissed!
      if (elements["status-banner"].hidden !== true || elements["demo-sample-toast"].hidden !== true) process.exit(27);

      // E. Windows OS reports 'your file browser' and Stage 3 Cocktail GROMACS button triggers lower-left demo toast
      osOverride = "Windows";
      await elements["btn-verify-system"].click();
      elements["preflight-modal"].hidden = true;
      await elements["btn-run-cocktail-md"].click();
      if (elements["demo-sample-toast"].hidden !== false) process.exit(28);
      if (!elements["demo-sample-toast-text"].textContent.includes("your file browser")) process.exit(29);
      if (!elements["demo-sample-toast-text"].textContent.includes("for Stage 3 GROMACS")) process.exit(30);
      // Manual cross button click dismisses immediately and clears timer
      elements["btn-demo-toast-close"].click();
      if (elements["demo-sample-toast"].hidden !== true) process.exit(31);
      advanceTime(5000);

      // F. After clicking Start new run, clearing Stage 1 CSV input to empty and clicking Execute Stage 1 filter auto-restores demo CSV without error
      elements["btn-new-project-stage1"].click();
      elements["stage1-csv-input"].value = "";
      listeners["stage1-csv-input:input"]();
      await elements["btn-run-stage1"].click();
      if (!elements["stage1-csv-input"].value.includes("Dimethyl sulfoxide")) process.exit(32);
      if (elements["demo-sample-toast"].hidden !== false) process.exit(33);
      advanceTime(4000);

      // G. Stage 4 empty upload mode auto-loads sample_96well_upload.csv and notifies user once Stages 1-3 are ready
      await elements["btn-run-stage2"].click();
      await elements["btn-run-stage3"].click();
      advanceTime(4000);
      modeUploadBtn.click();
      elements["s4-plate-csv-input"].value = "";
      await elements["btn-run-stage4"].click();
      if (!elements["s4-plate-csv-input"].value.trim()) process.exit(34);
      if (elements["demo-sample-toast"].hidden !== false) process.exit(35);
      if (!elements["demo-sample-toast-text"].textContent.includes("data/sample_96well_upload.csv")) process.exit(36);
      advanceTime(4000);
      modeLitBtn.click();

      // H. After clicking Start new run, uploading a real user CSV suppresses the 'not uploaded' demo toast across all stages,
      //    tracks the uploaded filename in downstream lock notifications, and Stage 4 Score custom mix in empty upload mode auto-loads sample_96well_upload.csv with toast
      elements["btn-new-project-stage1"].click();
      listeners["stage1-dropzone:drop"]({
        preventDefault(){},
        dataTransfer: { files: [{ name: "my_custom_catalog.csv", size: 128, _text: "catalog_id,chemical_name,smiles\\nU1,DMSO,CS(C)=O\\nU2,Formamide,NC=O\\n" }] }
      });
      advanceTime(4000);
      await elements["btn-run-stage1"].click();
      if (elements["demo-sample-toast"].hidden !== true) process.exit(37);
      await elements["btn-run-stage2"].click();
      // Verify active dataset lock names the uploaded file ('my_custom_catalog.csv') when attempting to switch datasets in Stage 1!
      await elements["btn-load-pubchem-catalog"].click();
      if (!elements["status-banner"].textContent.includes("my_custom_catalog.csv")) process.exit(51);
      await elements["btn-run-cocktail-md"].click();
      if (elements["demo-sample-toast"].hidden !== true) process.exit(47);
      advanceTime(4000);
      await elements["btn-run-stage3"].click();
      if (elements["demo-sample-toast"].hidden !== true) process.exit(38);
      advanceTime(4000);

      modeUploadBtn.click();
      elements["s4-plate-csv-input"].value = "";
      elements["pour-cpa"].value = "24.0";
      await elements["btn-score-custom-pour"].click();
      if (!elements["s4-plate-csv-input"].value.trim()) process.exit(48);
      if (elements["demo-sample-toast"].hidden !== false) process.exit(49);
      if (!elements["demo-sample-toast-text"].textContent.includes("data/sample_96well_upload.csv")) process.exit(50);
      advanceTime(4000);
      modeLitBtn.click();
    })().catch((e) => { console.error(e); process.exit(1); });
    """
    runner_path = tmp_path / "notif_vm_runner.js"
    runner_path.write_text(vm_script, encoding="utf-8")
    proc = subprocess.run(
        [node_bin, str(runner_path), str(payload_path)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"4s notification and system check VM test failed ({proc.returncode}):\n{proc.stderr}"


def test_welcome_banner_auto_setup_layer_summary_and_stepwise_readme(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vcw import cli as run_workspace

    # 1. Welcome banner and --layer completion banners (both with missing downloads and all-present)
    welcome = run_workspace.format_welcome_banner()
    assert "Welcome to Virtual Cryoprotectant Workspace by Sujal Gupta" in welcome
    assert "https://github.com/sujalguptaofficial/virtual-cryoprotectant-workspace" in welcome

    parsed = run_workspace.parse_auto_downloaded_items("RDKit; openCOSMO-RS; RDKit;  GROMACS  ;")
    assert parsed == ["RDKit", "openCOSMO-RS", "GROMACS"]

    ready_with_dl = run_workspace.format_ready_banner("http://127.0.0.1:8765", parsed)
    assert ready_with_dl.count("--layer") >= 10
    assert "Thank you, your setup is now ready." in ready_with_dl
    assert "were missing from your system and have now been automatically downloaded" in ready_with_dl
    assert "- openCOSMO-RS" in ready_with_dl
    assert "http://127.0.0.1:8765" in ready_with_dl

    ready_clean = run_workspace.format_ready_banner("http://127.0.0.1:8765", [])
    assert ready_clean.count("--layer") >= 10
    assert "Thank you, your setup is now ready." in ready_clean
    assert "were missing from your system" not in ready_clean
    assert "http://127.0.0.1:8765" in ready_clean

    # 2. Automatic missing-file git recovery in auto_fulfill_missing_requirements
    mini_repo = tmp_path / "mini_vcw"
    (mini_repo / "data").mkdir(parents=True)
    (mini_repo / "vcw" / "static").mkdir(parents=True)
    for rel, _ in run_workspace.REQUIRED_WORKSPACE_FILES:
        shutil.copyfile(REPO_ROOT / rel, mini_repo / rel)
    git_env = {
        "PATH": "/usr/bin:/bin:/opt/homebrew/bin:/usr/local/bin",
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "init", "-q"], cwd=str(mini_repo), env=git_env, check=True)
    subprocess.run(["git", "add", "."], cwd=str(mini_repo), env=git_env, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(mini_repo), env=git_env, check=True)

    (mini_repo / "data" / "demo_vendor_catalog.csv").unlink()
    monkeypatch.setenv("VCW_DISABLE_VT2005_AUTODETECT", "1")
    monkeypatch.setenv("VCW_DISABLE_ORCA_AUTODETECT", "1")
    dl_items = run_workspace.auto_fulfill_missing_requirements(
        workspace_root=mini_repo, vault_dir=tmp_path / "empty_vault"
    )
    assert (mini_repo / "data" / "demo_vendor_catalog.csv").is_file()
    assert any("Required workspace modules and reference datasets" in x for x in dl_items)

    # 3. CLI module smoke run (python -m vcw.cli --help and python -m vcw --help exit 0 cleanly)
    for mod_target in ("vcw.cli", "vcw"):
        proc = subprocess.run(
            [sys.executable, "-B", "-m", mod_target, "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert proc.returncode == 0, f"python -m {mod_target} --help failed:\n{proc.stdout}\n{proc.stderr}"
        assert "{on,off,start,background,status,stop}" in proc.stdout

    # 4. Concise professional README single cross-platform clone + uv switch ON / OFF flow (zero OS wrapper scripts)
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "<repository-url>" not in readme_text
    assert "git clone https://github.com/sujalguptaofficial/virtual-cryoprotectant-workspace.git" in readme_text
    assert "uv sync --extra cosmors" in readme_text
    assert "uv run vcw on" in readme_text
    assert "uv run vcw off" in readme_text
    assert "Option A:" not in readme_text and "Option B:" not in readme_text
    assert "### Step 1:" in readme_text
    assert "### Step 2:" in readme_text
    assert "### Step 3:" in readme_text
    assert "--layer" in readme_text
    for deleted_script in (
        "start_mac.command",
        "start_linux.sh",
        "start_windows.bat",
        "stop_mac.command",
        "stop_linux.sh",
        "stop_windows.bat",
        "install.sh",
        "install.ps1",
        "run_workspace.py",
    ):
        assert not (REPO_ROOT / deleted_script).exists(), f"Removed root script still exists: {deleted_script}"
        assert deleted_script not in readme_text, f"README still mentions removed root script: {deleted_script}"

    # 5. Honest engine verification when optional quantum profiles are absent
    empty_home = tmp_path / "clean_home"
    empty_home.mkdir()
    monkeypatch.setenv("VCW_VT2005_DIR", str(tmp_path / "missing_vt"))
    monkeypatch.setenv("VCW_ORCACOSMO_DIR", str(tmp_path / "missing_orca"))
    detected = run_workspace.detect_verified_engines(workspace_root=REPO_ROOT, vault_dir=empty_home)
    assert "COSMO-SAC" not in detected
    assert "openCOSMO-RS" not in detected

    # 6. Non-git recovery archive self-healing & port-collision helpers
    zip_repo = tmp_path / "zip_vcw"
    (zip_repo / "data").mkdir(parents=True)
    (zip_repo / "vcw" / "static").mkdir(parents=True)
    for rel, _ in run_workspace.REQUIRED_WORKSPACE_FILES:
        shutil.copyfile(REPO_ROOT / rel, zip_repo / rel)
    rt_snap = tmp_path / "snap_rt"
    snap_mon = run_workspace.PreflightMonitor(runtime_dir=rt_snap, workspace_root=zip_repo)
    snap_mon.evaluate(localhost=True)
    assert (rt_snap / run_workspace.RECOVERY_ARCHIVE_NAME).is_file()
    (zip_repo / "data" / "sample_96well_upload.csv").unlink()
    restored_from_tar = run_workspace.restore_missing_workspace_files(workspace_root=zip_repo, runtime_dir=rt_snap)
    assert (zip_repo / "data" / "sample_96well_upload.csv").is_file()
    assert restored_from_tar == ["Required workspace modules and reference datasets"]

    import socket as _sock

    with _sock.socket(_sock.AF_INET, _sock.SOCK_STREAM) as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen(1)
        busy_port = occupied.getsockname()[1]
        assert run_workspace._is_port_listening("127.0.0.1", busy_port) is True
        assert run_workspace._is_vcw_running_at("127.0.0.1", busy_port, timeout_seconds=0.3) is False
        alt_port = run_workspace._find_next_available_port("127.0.0.1", busy_port)
        assert alt_port is not None and alt_port != busy_port


def test_new_project_button_page_refresh_persistence_idb_quota_and_foggy_glass_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tarfile as _tarfile

    html_text = (REPO_ROOT / "vcw" / "static" / "index.html").read_text(encoding="utf-8")
    css_text = (REPO_ROOT / "vcw" / "static" / "styles.css").read_text(encoding="utf-8")

    # 1. Verify Start new run buttons exist below Preview Stage 1 & Stage 4 Python script buttons and start hidden
    s1_preview_pos = html_text.index('data-code-module="stage1"')
    s1_new_pos = html_text.index('id="btn-new-project-stage1"')
    s1_controls_pos = html_text.index('id="stage1-csv-input"')
    assert s1_preview_pos < s1_new_pos < s1_controls_pos

    s4_preview_pos = html_text.index('data-code-module="stage4"')
    s4_new_pos = html_text.index('id="btn-new-project-stage4"')
    s4_controls_pos = html_text.index('id="stage4-controls-card"')
    assert s4_preview_pos < s4_new_pos < s4_controls_pos

    for new_btn_id in ("btn-new-project-stage1", "btn-new-project-stage4"):
        tag_m = re.search(rf'<button[^>]+id="{new_btn_id}"[^>]*>', html_text)
        assert tag_m is not None and "hidden" in tag_m.group(0)
        assert "title=" in tag_m.group(0)
    assert html_text.count("Start new run") == 2
    assert "Work on a New Project" not in html_text

    # 2. Verify .top-header is genuinely translucent frosted/foggy glass (single gradient layer, <0.55 alpha) and .top-header-shield only clips the top gap
    glass_var = re.search(r"--glass-header:\s*([^;]+);", css_text, flags=re.DOTALL)
    assert glass_var is not None
    assert glass_var.group(1).count("gradient(") == 1, "Double-stacked header gradients over-opacify frosted glass"
    alphas = [float(a) for a in re.findall(r"rgba\(\s*\d+\s*,\s*\d+\s*,\s*\d+\s*,\s*([0-9.]+)\s*\)", glass_var.group(1))]
    assert alphas and all(0.25 <= a <= 0.55 for a in alphas), f"Expected translucent frosted header alphas, got {alphas}"

    header_rule = re.search(r"\.top-header\s*\{([^}]*)\}", css_text, flags=re.DOTALL)
    assert header_rule is not None
    assert "var(--glass-header)" in header_rule.group(1)
    assert "0.995" not in header_rule.group(1) and "0.99)" not in header_rule.group(1)
    assert "backdrop-filter: blur(28px)" in header_rule.group(1)
    assert "-webkit-backdrop-filter: blur(28px)" in header_rule.group(1)

    shield_rule = re.search(r"\.top-header-shield\s*\{([^}]*)\}", css_text, flags=re.DOTALL)
    assert shield_rule is not None
    assert "clip-path: inset(0 0 calc(100% - var(--header-top-gap, 12px)) 0)" in shield_rule.group(1)
    assert "backdrop-filter" not in shield_rule.group(1)

    verify_btn_rule = re.search(r"#btn-verify-system\s*\{([^}]*)\}", css_text, flags=re.DOTALL)
    assert verify_btn_rule is not None
    assert "backdrop-filter" not in verify_btn_rule.group(1)

    # 3. Verify consolidated root layout (4 visible folders including benchmarks/ + 6 standard metadata files, zero OS scripts)
    visible_dirs = sorted(p.name for p in REPO_ROOT.iterdir() if p.is_dir() and not p.name.startswith("."))
    visible_files = sorted(p.name for p in REPO_ROOT.iterdir() if p.is_file() and not p.name.startswith("."))
    assert visible_dirs == ["benchmarks", "data", "tests", "vcw"], f"Unexpected root folders: {visible_dirs}"
    assert visible_files == ["CITATION.cff", "LICENSE", "NOTICE", "README.md", "pyproject.toml", "uv.lock"], (
        f"Unexpected root files: {visible_files}"
    )

    # Non-git profile archive fallback in vcw.cli.auto_fulfill_missing_requirements
    from vcw import cli as _rw

    vt_tar = tmp_path / "cosmosac_master.tar.gz"
    vt_stage = tmp_path / "vt_stage"
    (vt_stage / "profiles" / "VT2005").mkdir(parents=True)
    (vt_stage / "profiles" / "UD").mkdir(parents=True)
    (vt_stage / "profiles" / "VT2005" / "Sigma_Profile_Database_Index_v2.txt").write_text("IDX\n", encoding="utf-8")
    (vt_stage / "profiles" / "UD" / "sample.sigma").write_text("0.0 1.0\n", encoding="utf-8")
    with _tarfile.open(vt_tar, "w:gz") as tf:
        tf.add(vt_stage / "profiles", arcname="COSMOSAC-master/profiles")

    orca_tar = tmp_path / "opencosmors_master.tar.gz"
    orca_stage = tmp_path / "orca_stage"
    (orca_stage / "tests" / "COSMO_ORCA").mkdir(parents=True)
    (orca_stage / "tests" / "COSMO_ORCA" / "water.orcacosmo").write_text("#ORCA\n", encoding="utf-8")
    with _tarfile.open(orca_tar, "w:gz") as tf:
        tf.add(orca_stage / "tests", arcname="openCOSMO-RS_py-master/tests")

    nogit_vault = tmp_path / "nogit_vault"
    monkeypatch.setattr(_rw, "_usable_git_executable", lambda: None)
    monkeypatch.delenv("VCW_VT2005_DIR", raising=False)
    monkeypatch.delenv("VCW_ORCACOSMO_DIR", raising=False)
    monkeypatch.delenv("VCW_DISABLE_VT2005_AUTODETECT", raising=False)
    monkeypatch.delenv("VCW_DISABLE_ORCA_AUTODETECT", raising=False)
    monkeypatch.setenv("VCW_COSMOSAC_TAR_URL", f"file://{vt_tar}")
    monkeypatch.setenv("VCW_OPENCOSMORS_TAR_URL", f"file://{orca_tar}")
    monkeypatch.setenv("VCW_SKIP_SYSTEM_BINARY_INSTALL", "1")
    isolated_ws = tmp_path / "isolated_ws_root" / "virtual-cryoprotectant-workspace"
    (isolated_ws / "data").mkdir(parents=True)
    (isolated_ws / "vcw" / "static").mkdir(parents=True)
    for rel_req, _ in _rw.REQUIRED_WORKSPACE_FILES:
        shutil.copyfile(REPO_ROOT / rel_req, isolated_ws / rel_req)
    nogit_dl = _rw.auto_fulfill_missing_requirements(workspace_root=isolated_ws, vault_dir=nogit_vault)
    assert "NIST VT-2005 and UD-2017 COSMO-SAC sigma profiles" in nogit_dl
    assert "TU Hamburg ORCA .orcacosmo solvation reference profiles" in nogit_dl
    assert (nogit_vault / "COSMOSAC" / "profiles" / "VT2005" / "Sigma_Profile_Database_Index_v2.txt").is_file()
    assert (nogit_vault / "openCOSMO-RS_py" / "tests" / "COSMO_ORCA" / "water.orcacosmo").is_file()

    # 4. Deep Node VM verification of Cmd+R refresh persistence (IndexedDB + localStorage quota fallback)
    #    and Start new run visibility & complete workspace reset
    node_bin = shutil.which("node")
    if node_bin is None:
        pytest.skip("node not installed")

    ctx = make_isolated_app(tmp_path, monkeypatch)
    client = TestClient(ctx.app, base_url="http://127.0.0.1:8765")
    demo = client.get("/api/demo-data").json()
    sys_status = client.get("/api/system/status").json()
    s1 = client.post("/api/pipeline/stage1", json={"csv_text": demo["demo_vendor_catalog_csv"]}).json()
    s2 = client.post("/api/pipeline/stage2", json={"candidates": s1["candidates"]}).json()
    s3 = client.post("/api/pipeline/stage3", json={"candidates": s1["candidates"][:3], "run_gmx_solvate": False}).json()
    # Attach a large >200 KB .gro payload to compound 0 to test localStorage QuotaExceededError + IndexedDB lossless recovery
    s3["records"][0]["gro_content"] = "GRO_HEADER\n" + ("   1CPA     C1    1   1.500   1.500   1.500\n" * 5200)
    ck = client.post(
        "/api/pipeline/stage3/cocktail-md",
        json={
            "penetrating_cpa_name": "Dimethyl sulfoxide",
            "penetrating_cpa_pct": 24.0,
            "amide_modulator_name": "Formamide",
            "amide_modulator_pct": 14.0,
            "extracellular_sugar_name": "D-(+)-Trehalose",
            "extracellular_sugar_pct": 6.0,
            "run_gmx_md": False,
        },
    ).json()
    ck["gro_content"] = "COCKTAIL_GRO\n" + ("   1CPA     C1    1   1.200   1.200   1.200\n" * 4800)
    s4 = client.post("/api/pipeline/stage4", json={"candidates": s1["candidates"], "solvation_records": s2["records"]}).json()

    payload_path = tmp_path / "persist_vm_payloads.json"
    payload_path.write_text(
        json.dumps({"sys_status": sys_status, "demo": demo, "s1": s1, "s2": s2, "s3": s3, "ck": ck, "s4": s4}),
        encoding="utf-8",
    )

    vm_script = """
    const fs = require("fs");
    const vm = require("vm");
    const payloads = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
    const html = fs.readFileSync("vcw/static/index.html", "utf8");
    const js = fs.readFileSync("vcw/static/app.js", "utf8");

    // Shared browser origin storage surviving across simulated Cmd+R page refreshes
    const sharedLocalStorageMap = new Map();
    const sharedIdbStores = new Map();
    let enforceStrictLocalStorageQuota = false;
    let simulateUnloadingTeardown = false;
    let forceZeroStage1Candidates = false;

    const sharedLocalStorage = {
      getItem(k) { return sharedLocalStorageMap.has(k) ? sharedLocalStorageMap.get(k) : null; },
      setItem(k, v) {
        const str = String(v);
        if (enforceStrictLocalStorageQuota && str.length > 180000) {
          const err = new Error("QuotaExceededError");
          err.name = "QuotaExceededError";
          throw err;
        }
        sharedLocalStorageMap.set(k, str);
      },
      removeItem(k) { sharedLocalStorageMap.delete(k); }
    };

    const sharedIndexedDB = {
      open(_dbName, _ver) {
        const req = {};
        setImmediate(() => {
          const db = {
            objectStoreNames: { contains(n) { return sharedIdbStores.has(n); } },
            createObjectStore(n) { if (!sharedIdbStores.has(n)) sharedIdbStores.set(n, new Map()); },
            close() {},
            transaction(storeName, _mode) {
              if (!sharedIdbStores.has(storeName)) sharedIdbStores.set(storeName, new Map());
              const map = sharedIdbStores.get(storeName);
              const tx = {};
              return {
                set oncomplete(fn) { tx._oncomplete = fn; },
                set onerror(fn) { tx._onerror = fn; },
                set onabort(fn) { tx._onabort = fn; },
                objectStore() {
                  return {
                    put(val, key) {
                      if (simulateUnloadingTeardown) {
                        // Simulate real browser cancelling async IDB writes initiated inside beforeunload/pagehide
                        return {};
                      }
                      const cloned = JSON.parse(JSON.stringify(val));
                      setImmediate(() => {
                        map.set(key, cloned);
                        if (tx._oncomplete) tx._oncomplete();
                      });
                      return {};
                    },
                    get(key) {
                      const r = {};
                      setImmediate(() => {
                        r.result = map.has(key) ? JSON.parse(JSON.stringify(map.get(key))) : undefined;
                        if (r.onsuccess) r.onsuccess();
                        if (tx._oncomplete) tx._oncomplete();
                      });
                      return r;
                    },
                    delete(key) {
                      setImmediate(() => {
                        map.delete(key);
                        if (tx._oncomplete) tx._oncomplete();
                      });
                      return {};
                    }
                  };
                }
              };
            }
          };
          req.result = db;
          if (req.onupgradeneeded) req.onupgradeneeded();
          if (req.onsuccess) req.onsuccess();
        });
        return req;
      }
    };

    function flushAsync(ticks = 6) {
      let p = Promise.resolve();
      for (let i = 0; i < ticks; i++) {
        p = p.then(() => new Promise((r) => setImmediate(r)));
      }
      return p;
    }

    async function bootBrowserTabSession() {
      const elements = {};
      const listeners = {};
      const winListeners = {};
      const apiCalls = [];

      function makeEl(id) {
        return {
          id,
          value: "",
          textContent: "",
          innerHTML: "",
          className: "",
          title: "",
          open: false,
          options: [],
          selectedOptions: [],
          hidden: id === "panel-stage2" || id === "panel-stage3" || id === "panel-stage4" ||
                  id === "btn-new-project-stage1" || id === "btn-new-project-stage4" ||
                  id === "s2-multi-legend" || id === "status-banner" || id === "demo-sample-toast" ||
                  id.endsWith("-modal") || id === "code-drawer",
          disabled: false,
          checked: false,
          files: [],
          style: { _p: {}, setProperty(k, v){ this._p[k] = String(v); }, getPropertyValue(k){ return this._p[k] || ""; } },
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
          getBoundingClientRect() { return { left: 0, top: 12, width: 880, height: 62 }; },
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
      elements["s3-shell-radius"].value = "4.2";
      elements["s3-autospin"].checked = true;
      elements["s3-show-hbonds"].checked = true;
      elements["s3-ck-cpa-pct"].value = "24.0";
      elements["s3-ck-amide-pct"].value = "14.0";
      elements["s3-ck-sugar-pct"].value = "6.0";
      elements["s4-beta"].value = "1.2";
      elements["s4-viability-floor"].value = "70";
      elements["kpi-s1-retained"].textContent = "0";
      elements["s4-recipe-count"].textContent = "0 recipes";
      ["stage1", "stage2", "stage3", "stage4"].forEach((st) => {
        elements["tab-" + st].setAttribute("data-tab", st);
      });

      const s3Tabs = ["log", "gro", "itp", "top", "mdp"].map((name) => {
        const b = makeEl("s3-tab-" + name);
        b.setAttribute("data-s3-tab", name);
        return b;
      });

      const sandbox = {
        console, Math, Number, String, Boolean, Array, Object, Promise, Error, Set, Map, JSON, Date,
        parseFloat, parseInt, isFinite,
        localStorage: sharedLocalStorage,
        indexedDB: sharedIndexedDB,
        setTimeout, clearTimeout,
        setInterval: () => 1, clearInterval: () => {},
        requestAnimationFrame: () => 1,
        DOMParser: function() { return { parseFromString: () => ({ querySelector: () => null, querySelectorAll: () => [] }) }; },
        XMLSerializer: function() { return { serializeToString: () => "<svg/>" }; },
        FormData: function(){}, Blob: function(){},
        FileReader: function() { this.readAsText = function(f) { if (this.onload) this.onload({ target: { result: f._text || "" } }); }; },
        URL: { createObjectURL: () => "blob:1", revokeObjectURL: () => {} },
        navigator: { platform: "MacIntel", clipboard: { writeText: async () => {} } },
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
            data = forceZeroStage1Candidates ? Object.assign({}, payloads.s1, { candidates: [] }) : payloads.s1;
          }
          else if (url.includes("/api/pipeline/stage2")) data = payloads.s2;
          else if (url.includes("/api/pipeline/stage3/cocktail-md")) data = payloads.ck;
          else if (url.includes("/api/pipeline/stage3")) data = payloads.s3;
          else if (url.includes("/api/pipeline/stage4/score-mix")) {
            data = {
              well: Object.assign({}, payloads.s4.wells[0], {
                well_id: "CUSTOM",
                penetrating_cpa_name: bodyObj.penetrating_cpa_name,
                penetrating_cpa_pct: bodyObj.penetrating_cpa_pct,
                water_pct: bodyObj.water_pct
              }),
              console_log: "[CUSTOM_MIX_SCORE] Custom pour evaluated cleanly."
            };
          }
          else if (url.includes("/api/pipeline/stage4")) data = payloads.s4;
          return { ok: true, status: 200, headers: { get: () => "application/json" }, json: async () => data };
        },
        document: {
          readyState: "complete", hidden: false,
          documentElement: makeEl("html"), body: makeEl("body"),
          getElementById(id) { if (!elements[id]) elements[id] = makeEl(id); return elements[id]; },
          createElement: (t) => makeEl(t), createElementNS: (_ns, t) => makeEl(t),
          querySelector: () => null,
          querySelectorAll(sel) {
            if (sel === ".stage-tab") return ["stage1", "stage2", "stage3", "stage4"].map((s) => elements["tab-" + s]);
            if (sel === "[data-s3-tab]") return s3Tabs;
            return [];
          },
          addEventListener: () => {}
        },
        window: {
          devicePixelRatio: 1, innerWidth: 1440, innerHeight: 900,
          scrollTo: () => {}, matchMedia: () => ({ matches: true }),
          addEventListener: (ev, fn) => { winListeners[ev] = fn; }
        }
      };
      vm.runInNewContext(js, sandbox);
      await flushAsync(8);
      return {
        elements,
        listeners,
        apiCalls,
        triggerBrowserUnload() {
          simulateUnloadingTeardown = true;
          try {
            if (winListeners["beforeunload"]) winListeners["beforeunload"]();
            if (winListeners["pagehide"]) winListeners["pagehide"]();
          } finally {
            simulateUnloadingTeardown = false;
          }
        }
      };
    }

    (async () => {
      // Session 1: verify skipping Stages 2 & 3 does NOT expose Start new run
      let tab = await bootBrowserTabSession();
      if (tab.elements["btn-new-project-stage1"].hidden !== true || tab.elements["btn-new-project-stage4"].hidden !== true) {
        process.exit(10);
      }
      tab.elements["tab-stage4"].click();
      await tab.elements["btn-run-stage4"].click();
      await flushAsync(6);
      // Only Stage 1 (auto) and Stage 4 ran; Stages 2 and 3 have NOT been worked on -> button MUST stay hidden!
      if (tab.elements["btn-new-project-stage1"].hidden !== true || tab.elements["btn-new-project-stage4"].hidden !== true) {
        process.exit(11);
      }

      // Clear storage and simulate the user's exact demo scenario: run Stage 1 -> Stage 2 -> Stage 3, then press Cmd+R on Stage 3!
      sharedLocalStorageMap.clear();
      sharedIdbStores.clear();
      enforceStrictLocalStorageQuota = true; // Force >180 KB Stage 3 .gro payload to hit QuotaExceededError in localStorage

      tab = await bootBrowserTabSession();
      await tab.elements["btn-run-stage1"].click();
      await tab.elements["btn-next-stage2"].click();
      await tab.elements["btn-next-stage3"].click();
      await tab.elements["btn-run-cocktail-md"].click();
      tab.elements["stage3-compound-select"].value = "1";
      tab.listeners["stage3-compound-select:change"]();
      tab.elements["stage3-gmx-log-details"].open = true;
      if (tab.listeners["stage3-gmx-log-details:toggle"]) tab.listeners["stage3-gmx-log-details:toggle"]();
      tab.listeners["s3-inspector-tabs:click"]({ target: { closest: () => ({ getAttribute: () => "top" }) } });
      await flushAsync(8);

      // Drag shell radius to 3.8 A (< 6.5 A) and IMMEDIATELY (<50 ms, before 180 ms debounce fires) press Cmd+R!
      tab.elements["s3-shell-radius"].value = "3.8";
      tab.listeners["s3-shell-radius:input"]({ target: tab.elements["s3-shell-radius"] });

      // Stage 1 Start new run is now visible (since Stage 2 & Stage 3 have active data), while Stage 4 Start new run remains hidden until Stage 4 runs!
      if (tab.elements["btn-new-project-stage1"].hidden !== false || tab.elements["btn-new-project-stage4"].hidden !== true) {
        process.exit(12);
      }

      // Simulate real Cmd+R browser unload (beforeunload + pagehide while IDB async put is cancelled) + reload on Stage 3!
      tab.triggerBrowserUnload();
      const reloadedOnStage3 = await bootBrowserTabSession();
      if (reloadedOnStage3.elements["panel-stage3"].hidden !== false || reloadedOnStage3.elements["panel-stage1"].hidden !== true) {
        process.exit(13);
      }
      if (reloadedOnStage3.elements["kpi-s1-retained"].textContent !== "11") process.exit(14);
      if (reloadedOnStage3.elements["stage3-compound-select"].value !== "1") process.exit(15);
      // Shell radius 3.8 A MUST NOT be clobbered to 6.5 A by cocktail restoration, and open <details> MUST stay open!
      if (reloadedOnStage3.elements["s3-shell-radius-val"].textContent !== "3.8 A") process.exit(16);
      if (reloadedOnStage3.elements["stage3-gmx-log-details"].open !== true) process.exit(41);
      if (!reloadedOnStage3.elements["s3-gmx-log-pre"].textContent.includes("[ system ]")) process.exit(17);
      if (reloadedOnStage3.elements["btn-next-stage4"].disabled !== false) process.exit(18);
      // Verify full >200 KB .gro on compound 0 AND cocktail .gro were rehydrated losslessly from IndexedDB despite QuotaExceededError + unload!
      reloadedOnStage3.elements["stage3-compound-select"].value = "0";
      reloadedOnStage3.listeners["stage3-compound-select:change"]();
      reloadedOnStage3.listeners["s3-inspector-tabs:click"]({ target: { closest: () => ({ getAttribute: () => "gro" }) } });
      if (reloadedOnStage3.elements["s3-gmx-log-pre"].textContent.length < 200000) process.exit(19);
      if (reloadedOnStage3.elements["btn-dl-cocktail-gro"].disabled !== false) process.exit(42);
      if (reloadedOnStage3.elements["btn-new-project-stage4"].hidden !== true) process.exit(20);

      // Advance to Stage 4 and run Stage 4 -> all 4 stages have now been worked on!
      await reloadedOnStage3.elements["btn-next-stage4"].click();
      await flushAsync(8);
      if (reloadedOnStage3.elements["btn-new-project-stage4"].hidden !== false) process.exit(21);
      if (reloadedOnStage3.elements["btn-new-project-stage1"].hidden !== false) process.exit(22);

      // Change ONLY custom pour CPA dropdown (without changing %) and reload -> unscored solute change MUST persist!
      reloadedOnStage3.elements["pour-cpa-select"].value = "Ethylene glycol";
      reloadedOnStage3.listeners["pour-cpa-select:change"]({ target: reloadedOnStage3.elements["pour-cpa-select"] });
      reloadedOnStage3.triggerBrowserUnload();
      const reloadedUnscoredPour = await bootBrowserTabSession();
      if (reloadedUnscoredPour.elements["vessel-well-id"].textContent !== "Custom mix") process.exit(43);
      if (reloadedUnscoredPour.elements["lbl-cpa-name"].textContent !== "Ethylene glycol") process.exit(44);

      // Score a custom pour mix, press Cmd+R again on Stage 4, and verify custom mix + console log + Start new run persist!
      reloadedUnscoredPour.elements["pour-cpa"].value = "32";
      reloadedUnscoredPour.listeners["pour-cpa:input"]({ target: reloadedUnscoredPour.elements["pour-cpa"] });
      await reloadedUnscoredPour.elements["btn-score-custom-pour"].click();
      await flushAsync(8);

      reloadedUnscoredPour.triggerBrowserUnload();
      const reloadedOnStage4 = await bootBrowserTabSession();
      if (reloadedOnStage4.elements["panel-stage4"].hidden !== false) process.exit(23);
      if (reloadedOnStage4.elements["s4-recipe-count"].textContent !== "96 recipes") process.exit(24);
      if (reloadedOnStage4.elements["vessel-well-id"].textContent !== "Custom mix") process.exit(25);
      if (!reloadedOnStage4.elements["s4-console-pre"].textContent.includes("[CUSTOM_MIX_SCORE]")) process.exit(45);
      if (reloadedOnStage4.elements["btn-new-project-stage4"].hidden !== false) process.exit(26);
      if (reloadedOnStage4.elements["btn-new-project-stage1"].hidden !== false) process.exit(27);

      // Navigate back to Stage 1: attempting to edit CSV or re-run Stage 1 while Stage 4 is active is BLOCKED
      // (naming 'demo_vendor_catalog.csv' in 'Stage 4'), keeping Stage 1/2/3/4 intact while Start new run remains visible!
      reloadedOnStage4.elements["tab-stage1"].click();
      reloadedOnStage4.elements["stage1-csv-input"].value += "\\nEXTRA,Ethanol,CCO";
      reloadedOnStage4.listeners["stage1-csv-input:input"]();
      if (reloadedOnStage4.elements["stage1-csv-input"].value.includes("EXTRA,Ethanol")) process.exit(48);
      if (!reloadedOnStage4.elements["status-banner"].textContent.includes("demo_vendor_catalog.csv")) process.exit(49);
      forceZeroStage1Candidates = true;
      await reloadedOnStage4.elements["btn-run-stage1"].click();
      forceZeroStage1Candidates = false;
      if (reloadedOnStage4.elements["kpi-s1-retained"].textContent !== "11") process.exit(50);
      if (reloadedOnStage4.elements["s4-recipe-count"].textContent !== "96 recipes") process.exit(51);
      if (reloadedOnStage4.elements["btn-new-project-stage1"].hidden !== false) process.exit(28);
      reloadedOnStage4.elements["code-drawer"].hidden = false;

      // Click Start new run in Stage 1 -> wipes everything fresh, closes open drawer & <details>, hides buttons, resets to Stage 1!
      reloadedOnStage4.elements["btn-new-project-stage1"].click();
      await flushAsync(8);
      if (reloadedOnStage4.elements["code-drawer"].hidden !== true) process.exit(46);
      if (reloadedOnStage4.elements["stage3-gmx-log-details"].open !== false) process.exit(47);
      if (sharedLocalStorage.getItem("vcw_workspace_state_v1") !== null) process.exit(39);
      if (sharedIdbStores.has("snapshots") && sharedIdbStores.get("snapshots").has("active_project")) process.exit(40);
      if (reloadedOnStage4.elements["panel-stage1"].hidden !== false || reloadedOnStage4.elements["panel-stage4"].hidden !== true) process.exit(29);
      if (reloadedOnStage4.elements["btn-new-project-stage1"].hidden !== true || reloadedOnStage4.elements["btn-new-project-stage4"].hidden !== true) process.exit(30);
      if (reloadedOnStage4.elements["kpi-s1-retained"].textContent !== "0") process.exit(31);
      if (reloadedOnStage4.elements["s4-recipe-count"].textContent !== "0 recipes") process.exit(32);
      if (reloadedOnStage4.elements["btn-next-stage2"].disabled !== true || reloadedOnStage4.elements["btn-next-stage4"].disabled !== true) process.exit(33);
      if (reloadedOnStage4.elements["stage1-csv-input"].value.includes("EXTRA,Ethanol")) process.exit(34);

      // Press Cmd+R right after clicking Start new run -> stays 100% fresh with zero resurrected data!
      const reloadedAfterReset = await bootBrowserTabSession();
      if (reloadedAfterReset.elements["panel-stage1"].hidden !== false) process.exit(35);
      if (reloadedAfterReset.elements["kpi-s1-retained"].textContent !== "0") process.exit(36);
      if (reloadedAfterReset.elements["s4-recipe-count"].textContent !== "0 recipes") process.exit(37);
      if (reloadedAfterReset.elements["btn-new-project-stage1"].hidden !== true || reloadedAfterReset.elements["btn-new-project-stage4"].hidden !== true) process.exit(38);
    })().catch((err) => { console.error(err); process.exit(1); });
    """
    runner_path = tmp_path / "persist_vm_runner.js"
    runner_path.write_text(vm_script, encoding="utf-8")
    proc = subprocess.run(
        [node_bin, str(runner_path), str(payload_path)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, f"Persistence and New Project VM test failed ({proc.returncode}):\n{proc.stderr}"


def test_pep517_wheel_layout_and_git_plus_https_cli_packaging(tmp_path: Path) -> None:
    import tomllib
    import zipfile

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["scripts"]["vcw"] == "vcw.cli:main"
    force_inc = pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
    assert "run_workspace.py" not in force_inc
    assert force_inc["data"] == "vcw/_bundled_data"
    assert not (REPO_ROOT / "vcw" / "_bundled_data").exists()

    site_pkgs = tmp_path / "wheel_site_packages"
    uv_bin = shutil.which("uv")
    built_from_uv = False
    if uv_bin:
        wheel_out = tmp_path / "dist_wheels"
        build_proc = subprocess.run(
            [uv_bin, "build", "--wheel", "--out-dir", str(wheel_out)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        if build_proc.returncode == 0:
            wheels = list(wheel_out.glob("*.whl"))
            assert len(wheels) == 1
            with zipfile.ZipFile(wheels[0], "r") as zf:
                names = set(zf.namelist())
                assert "run_workspace.py" not in names
                assert "vcw/cli.py" in names
                assert "vcw/__main__.py" in names
                assert "vcw/app.py" in names
                assert "vcw/static/index.html" in names
                assert "vcw/_bundled_data/demo_vendor_catalog.csv" in names
                assert "vcw/_bundled_data/literature_vitrification.csv" in names
                assert "vcw/_bundled_data/hopkins2012_cwr_benchmark.csv" in names
                assert "vcw/_bundled_data/cosmo_sac_reference_lngamma.json" in names
                assert not any(n.startswith("data/") for n in names)
                site_pkgs.mkdir(parents=True, exist_ok=True)
                zf.extractall(site_pkgs)
                built_from_uv = True

    if not built_from_uv:
        shutil.copytree(REPO_ROOT / "vcw", site_pkgs / "vcw")
        shutil.copytree(REPO_ROOT / "data", site_pkgs / "vcw" / "_bundled_data")

    assert not (site_pkgs / "data").exists()
    assert not (site_pkgs / "pyproject.toml").exists()

    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "git clone https://github.com/sujalguptaofficial/virtual-cryoprotectant-workspace.git" in readme_text
    assert "uv sync --extra cosmors" in readme_text
    assert "uv run vcw on" in readme_text
    assert "uv run vcw off" in readme_text

    probe_code = """
import os, shutil, subprocess, sys
from pathlib import Path
site_dir = Path(sys.argv[1]).resolve()
rt_dir = Path(sys.argv[2]).resolve()
sys.path.insert(0, str(site_dir))
os.environ["VCW_RUNTIME_DIR"] = str(rt_dir)
os.environ["VCW_DISABLE_VT2005_AUTODETECT"] = "1"
os.environ["VCW_DISABLE_ORCA_AUTODETECT"] = "1"
os.environ.pop("VCW_SKIP_SYSTEM_BINARY_INSTALL", None)
os.environ.pop("VCW_ALLOW_SYSTEM_BINARY_INSTALL", None)

from vcw import cli as run_workspace
import vcw.app as app_mod
from fastapi.testclient import TestClient

assert Path(app_mod.__file__).resolve().parent.parent == site_dir
try:
    run_workspace.main(["--help"])
except SystemExit as exc:
    assert exc.code == 0

orig_gmx = run_workspace._gmx_present
orig_subproc_run = run_workspace.subprocess.run
sys_pkg_calls = []
def guarded_run(cmd, *a, **kw):
    if cmd and Path(str(cmd[0])).name.lower() in {"brew", "winget", "apt-get"}:
        sys_pkg_calls.append(list(cmd))
        raise AssertionError(f"Wheel execution must not invoke global package manager: {cmd}")
    return orig_subproc_run(cmd, *a, **kw)

run_workspace._gmx_present = lambda: False
run_workspace.subprocess.run = guarded_run
try:
    dl = run_workspace.auto_fulfill_missing_requirements(workspace_root=site_dir, vault_dir=rt_dir / "vault")
finally:
    run_workspace._gmx_present = orig_gmx
    run_workspace.subprocess.run = orig_subproc_run
assert isinstance(dl, list) and sys_pkg_calls == []

client = TestClient(app_mod.create_app(runtime_dir=rt_dir), base_url="http://127.0.0.1:8765")
st = client.get("/api/system/status").json()
assert st["preflight"]["ready_to_work"] is True
assert st["preflight"]["deleted_files"] == []
assert "uv sync" not in st["engines"]["opencosmors"]["install_mac"]
assert "pip install" in st["engines"]["opencosmors"]["install_mac"]
assert "uv sync" not in st["engines"]["rdkit"]["install_mac"]
assert str(site_dir) not in st["engines"]["rdkit"]["install_mac"]
assert client.get("/api/demo-data").status_code == 200
assert client.get("/api/code/cli").status_code == 200
assert client.get("/api/code/run_workspace").status_code == 200

s1 = client.post("/api/pipeline/stage1", json={})
assert s1.status_code == 200 and len(s1.json()["candidates"]) == 11
s2 = client.post("/api/pipeline/stage2", json={"candidates": s1.json()["candidates"][:2]})
assert s2.status_code == 200
s3 = client.post("/api/pipeline/stage3", json={"candidates": s1.json()["candidates"][:2], "run_gmx_solvate": False})
assert s3.status_code == 200
s4 = client.post("/api/pipeline/stage4", json={"candidates": s1.json()["candidates"], "solvation_records": s2.json()["records"]})
assert s4.status_code == 200 and len(s4.json()["wells"]) == 96

# Verify wheel self-healing and tar recovery restore into vcw/_bundled_data without polluting site-packages/data
bundled_lit = site_dir / "vcw" / "_bundled_data" / "literature_vitrification.csv"
bundled_lit.unlink()
r_missing = client.post("/api/pipeline/stage4", json={})
assert r_missing.status_code == 503
subprocess.run(["/bin/sh", "-c", r_missing.json()["install_mac"]], check=True)
assert bundled_lit.is_file() and not (site_dir / "data").exists()
assert client.post("/api/pipeline/stage4", json={}).status_code == 200

shutil.rmtree(site_dir / "vcw" / "_bundled_data")
restored = run_workspace.restore_missing_workspace_files(workspace_root=site_dir, runtime_dir=rt_dir)
assert restored == ["Required workspace modules and reference datasets"]
assert bundled_lit.is_file() and not (site_dir / "data").exists()
"""
    probe_proc = subprocess.run(
        [sys.executable, "-c", probe_code, str(site_pkgs), str(tmp_path / "wheel_rt")],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert probe_proc.returncode == 0, f"Wheel layout runtime verification failed:\n{probe_proc.stdout}\n{probe_proc.stderr}"


def test_os_specific_paths_drawer_reset_and_ui_labels(tmp_path: Path) -> None:
    import os
    from vcw.system_preflight import build_engine_install_commands, build_file_restore_commands

    if os.name != "nt":
        fake_root = tmp_path / "virtual-cryoprotectant-workspace"
        fake_root.mkdir(parents=True, exist_ok=True)
        (fake_root / ".git").mkdir()
        cmds = build_engine_install_commands(workspace_root=fake_root, localhost=True)
        for eng_key, bundle in cmds.items():
            win_cmd = bundle["install_windows"]
            assert str(fake_root) not in win_cmd, f"POSIX path leaked into install_windows for {eng_key}: {win_cmd}"
            assert "/Users/" not in win_cmd
        restore = build_file_restore_commands(
            ["data/demo_vendor_catalog.csv"],
            workspace_root=fake_root,
            localhost=True,
            runtime_dir=tmp_path / "rt",
        )
        assert str(fake_root) in restore["install_mac"]
        assert str(fake_root) not in restore["install_windows"]
        assert "<path-to>\\virtual-cryoprotectant-workspace" in restore["install_windows"]

    app_js = (REPO_ROOT / "vcw" / "static" / "app.js").read_text(encoding="utf-8")
    assert "Finder" not in app_js
    assert 'return "your file browser";' in app_js
    assert "with sigma profiles)" in app_js
    assert '<option value="cocktail">Viewing cocktail box</option>' in app_js
    drawer_block = app_js.split("async function openCodeDrawer(", 1)[1].split("async function launchSystemTerminal", 1)[0]
    assert 'state.activeDrawerView = "live";' in drawer_block


def test_stage2_orca_progress_button_and_auto_clearing_live_strip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = make_isolated_app(tmp_path, monkeypatch)
    client = TestClient(ctx.app, base_url="http://127.0.0.1:8765")

    # 1. Remote tunnel visitors are blocked with 403 ORCA_LOCAL_ONLY on per-molecule ORCA endpoint
    r_remote = client.post(
        "/api/pipeline/stage2/run-orca-one",
        json={"catalog_id": "C_09", "chemical_name": "3-Methoxy-1,2-propanediol", "canonical_smiles": "COCC(O)CO"},
        headers={"X-Forwarded-For": "203.0.113.42"},
    )
    assert r_remote.status_code == 403
    assert r_remote.json()["detail"] == "ORCA_LOCAL_ONLY"

    # 2. Local malformed / ionic solutes are rejected with 422 INVALID_SOLUTE
    r_ion = client.post(
        "/api/pipeline/stage2/run-orca-one",
        json={"catalog_id": "BAD", "chemical_name": "Salt", "canonical_smiles": "[Na+].[Cl-]"},
    )
    assert r_ion.status_code == 422
    assert r_ion.json()["detail"] == "INVALID_SOLUTE"

    # 3. Runtime ORCA failure returns 409 ORCA_EXECUTION_FAILED (never 503 preflight-modal hijack)
    import vcw.stage2_solvation as s2_mod

    monkeypatch.setattr(s2_mod, "_find_orca_binary", lambda: None)
    r_missing_bin = client.post(
        "/api/pipeline/stage2/run-orca-one",
        json={"catalog_id": "C_09", "chemical_name": "3-Methoxy-1,2-propanediol", "canonical_smiles": "COCC(O)CO"},
    )
    assert r_missing_bin.status_code == 409
    assert r_missing_bin.json()["detail"] == "ORCA_EXECUTION_FAILED"

    # 4. When no CPCM water reference exists yet in VCW_ORCACOSMO_DIR, run_single_orca_profile solves water ("O") first
    empty_orca_dir = tmp_path / "fresh_orca_cache"
    empty_orca_dir.mkdir()
    monkeypatch.setenv("VCW_ORCACOSMO_DIR", str(empty_orca_dir))
    monkeypatch.setattr(s2_mod, "_find_orca_binary", lambda: "/usr/local/bin/orca")
    orca_invocations: list[str] = []

    def _fake_orca_run(_bin: str, inp_filename: str, _inp_text: str, out_dir: Path, timeout_s: int = 3600) -> Path:
        orca_invocations.append(inp_filename)
        out_p = out_dir / f"{Path(inp_filename).stem}.orcacosmo"
        out_p.write_text("placeholder", encoding="utf-8")
        return out_p

    monkeypatch.setattr(s2_mod, "_run_orca_for_profile", _fake_orca_run)
    r_auto_wat = client.post(
        "/api/pipeline/stage2/run-orca-one",
        json={"catalog_id": "C_09", "chemical_name": "3-Methoxy-1,2-propanediol", "canonical_smiles": "COCC(O)CO"},
    )
    assert r_auto_wat.status_code == 200
    assert orca_invocations == [
        "h2o_solvent_xlyofnoqvpjjnp-uhfffaoysa-n_orca6_cpcm.inp",
        "c_09_psjbsuhycgqthz-uhfffaoysa-n_orca6_cpcm.inp",
    ]
    assert (empty_orca_dir / "h2o_solvent_xlyofnoqvpjjnp-uhfffaoysa-n_orca6_cpcm.orcacosmo").is_file()
    assert (empty_orca_dir / "c_09_psjbsuhycgqthz-uhfffaoysa-n_orca6_cpcm.orcacosmo").is_file()

    # 5. Server-side background ORCA job controller (/api/orca-job/start + /api/orca-job/status)
    r_job_remote = client.post(
        "/api/orca-job/start",
        json={"candidates": [{"catalog_id": "C_09", "chemical_name": "3-Methoxy-1,2-propanediol", "canonical_smiles": "COCC(O)CO"}]},
        headers={"X-Forwarded-For": "203.0.113.42"},
    )
    assert r_job_remote.status_code == 403
    assert r_job_remote.json()["detail"] == "ORCA_LOCAL_ONLY"

    r_job_ion = client.post(
        "/api/orca-job/start",
        json={"candidates": [{"catalog_id": "BAD", "chemical_name": "Salt", "canonical_smiles": "[Na+].[Cl-]"}]},
    )
    assert r_job_ion.status_code == 422
    assert r_job_ion.json()["detail"] == "INVALID_SOLUTE"

    import time

    r_job_start = client.post(
        "/api/orca-job/start",
        json={
            "candidates": [{"catalog_id": "C_09", "chemical_name": "3-Methoxy-1,2-propanediol", "canonical_smiles": "COCC(O)CO"}],
            "stage1_run_id": 3,
        },
    )
    assert r_job_start.status_code == 200
    assert r_job_start.json()["job_id"] == 1
    job_final = {}
    for _ in range(80):
        job_final = client.get("/api/orca-job/status").json()
        if job_final.get("status") in {"completed", "failed"}:
            break
        time.sleep(0.02)
    assert job_final.get("status") == "completed", f"Unexpected ORCA job state: {job_final}"
    assert job_final.get("percent") == 100
    assert job_final.get("stage1_run_id") == 3
    assert isinstance(job_final.get("result"), dict)

    # 6. Frontend VM verification of Stage-2-gated ORCA background job, mid-ORCA browser reload survival,
    #    catalog preset active darkening, cross-stage busy locks, and stale downstream data clearing
    node_bin = shutil.which("node")
    assert node_bin is not None
    vm_script = """
    const fs = require("fs");
    const vm = require("vm");
    const html = fs.readFileSync("vcw/static/index.html", "utf8");
    const rawJs = fs.readFileSync("vcw/static/app.js", "utf8");
    const js = rawJs.replace(/\\}\\)\\(\\);\\s*$/, "globalThis.__buildLive = buildLiveStagePythonScript;\\n})();");

    function makeClassList(el) {
      const set = new Set((el.className || "").split(/\\s+/).filter(Boolean));
      function sync() { el.className = Array.from(set).join(" "); }
      return {
        add(c) { set.add(c); sync(); },
        remove(c) { set.delete(c); sync(); },
        toggle(c, force) {
          const curSet = new Set((el.className || "").split(/\\s+/).filter(Boolean));
          const next = force === undefined ? !curSet.has(c) : Boolean(force);
          if (next) curSet.add(c); else curSet.delete(c);
          el.className = Array.from(curSet).join(" ");
          return next;
        },
        contains(c) { return new Set((el.className || "").split(/\\s+/).filter(Boolean)).has(c); }
      };
    }

    const s1Candidates = [
      { catalog_id: "C_08", chemical_name: "Acetamide", canonical_smiles: "CC(N)=O", cryo_role: "penetrating_solute", mw: 59.1, logp: -1.1, tpsa: 43.1, hbd: 1, hba: 1, svg_2d: "" },
      { catalog_id: "C_09", chemical_name: "3-Methoxy-1,2-propanediol", canonical_smiles: "COCC(O)CO", cryo_role: "penetrating_solute", mw: 106.1, logp: -0.9, tpsa: 49.7, hbd: 2, hba: 3, svg_2d: "" }
    ];
    const initialS2 = {
      records: [
        {
          catalog_id: "C_08", chemical_name: "Acetamide", canonical_smiles: "CC(N)=O", status: "cosmo_sac_vt2005", provenance: "cosmo_sac_vt2005",
          headline_engine: "cosmo_sac_vt2005", hbd_area_a2: 10.5, nonpolar_area_a2: 69.5, hba_area_a2: 17.2,
          sigma_profile: new Array(51).fill(1.0), cosmo_sac_ln_gamma_298k: -0.093, cosmo_sac_ln_gamma_253k: -0.156,
          opencosmors_ln_gamma_298k: -0.549, opencosmors_ln_gamma_253k: -0.943, opencosmors: { available: true, qc_level: "COSMO" },
          orca_inp_content: "! DFT BP86 def2-TZVPD CPCM"
        },
        {
          catalog_id: "C_09", chemical_name: "3-Methoxy-1,2-propanediol", canonical_smiles: "COCC(O)CO", status: "pending_external_qc", provenance: "pending_external_qc",
          headline_engine: null, hbd_area_a2: null, nonpolar_area_a2: null, hba_area_a2: null,
          sigma_profile: null, cosmo_sac_ln_gamma_298k: null, cosmo_sac_ln_gamma_253k: null,
          opencosmors_ln_gamma_298k: null, opencosmors_ln_gamma_253k: null, opencosmors: { available: false },
          orca_inp_content: "! DFT BP86 def2-TZVPD CPCM"
        }
      ],
      water_sigma_profile: new Array(51).fill(0.5),
      ternary_cocktails: [{ cocktail_id: "TERN_001", penetrating_cpa_name: "3-Methoxy-1,2-propanediol", amide_modulator_name: "Acetamide", status: "pending_external_qc" }],
      summary: { ternary_verified_count: 0, ternary_cocktails_evaluated: 1 }
    };
    const finalS2 = {
      records: [
        {
          catalog_id: "C_08", chemical_name: "Acetamide", canonical_smiles: "CC(N)=O", status: "cosmo_sac_vt2005", provenance: "cosmo_sac_vt2005",
          headline_engine: "cosmo_sac_vt2005", hbd_area_a2: 10.5, nonpolar_area_a2: 69.5, hba_area_a2: 17.2,
          sigma_profile: new Array(51).fill(1.0), cosmo_sac_ln_gamma_298k: -0.093, cosmo_sac_ln_gamma_253k: -0.156,
          opencosmors_ln_gamma_298k: -0.549, opencosmors_ln_gamma_253k: -0.943, opencosmors: { available: true, qc_level: "CPCM", has_cpcm_profile: true },
          orca_inp_content: "! DFT BP86 def2-TZVPD CPCM"
        },
        {
          catalog_id: "C_09", chemical_name: "3-Methoxy-1,2-propanediol", canonical_smiles: "COCC(O)CO", status: "opencosmors_orca", provenance: "opencosmors_orca",
          headline_engine: "opencosmors_orca", hbd_area_a2: 9.8, nonpolar_area_a2: 117.7, hba_area_a2: 24.6,
          sigma_profile: new Array(51).fill(1.2), cosmo_sac_ln_gamma_298k: null, cosmo_sac_ln_gamma_253k: null,
          opencosmors_ln_gamma_298k: 0.312, opencosmors_ln_gamma_253k: 0.076, opencosmors: { available: true, qc_level: "CPCM", has_cpcm_profile: true },
          orca_inp_content: "! DFT BP86 def2-TZVPD CPCM"
        }
      ],
      water_sigma_profile: new Array(51).fill(0.5),
      ternary_cocktails: [{
        cocktail_id: "TERN_001", penetrating_cpa_name: "3-Methoxy-1,2-propanediol", amide_modulator_name: "Acetamide",
        status: "opencosmors_orca", engine: "opencosmors_orca", ln_gamma_cpa_253k: 0.42, ln_gamma_amide_253k: -0.35,
        water_activity_253k: 0.81, excess_gibbs_ge_rt_253k: 0.02, synergy_delta_lng_cpa_253k: 0.09
      }],
      summary: { ternary_verified_count: 1, ternary_cocktails_evaluated: 1 }
    };

    const sharedSession = {};
    const sharedLocal = {};
    let serverOrcaJob = { job_id: 0, status: "idle", percent: 0 };
    let holdOrcaRunning = false;
    let pollGateResolvers = [];

    function bootTab() {
      const elements = {};
      const attrsMap = {};
      function makeEl(id) {
        attrsMap[id] = {};
        const el = {
          id,
          hidden: id === "btn-stage2-run-orca" || id === "s2-orca-live-progress" || id.endsWith("-modal"),
          disabled: id === "btn-stage2-run-orca" || id === "btn-next-stage3",
          value: "",
          checked: false,
          textContent: "",
          innerHTML: "",
          title: "",
          className: "",
          style: { width: "0%", setProperty(){}, getPropertyValue(){ return ""; } },
          dataset: {},
          options: [],
          listeners: {},
          addEventListener(ev, fn) { this.listeners[ev] = fn; },
          click() { if (!this.disabled && this.listeners.click) return this.listeners.click({ preventDefault(){}, stopPropagation(){}, target: this }); },
          setAttribute(k, v){ attrsMap[id][k] = String(v); },
          getAttribute(k){ return attrsMap[id][k] || ""; },
          getBoundingClientRect(){ return { width: 640, height: 64, left: 0, top: 0 }; },
          getContext(){ return new Proxy({}, { get: () => () => ({ addColorStop(){}, width: 20 }) }); },
          querySelector(){ return makeEl(""); },
          querySelectorAll(){ return []; },
          appendChild(){},
          remove(){}
        };
        el.classList = makeClassList(el);
        return el;
      }
      for (const m of html.matchAll(/\\bid="([^"]+)"/g)) {
        elements[m[1]] = makeEl(m[1]);
      }
      elements["s1-max-pen-mw"].value = "180.0";
      elements["s1-max-logp"].value = "0.5";
      elements["s1-min-hbonds"].value = "1";
      elements["s1-max-extra-mw"].value = "600.0";

      const sandbox = {
        console, setImmediate,
        Math, Number, String, Boolean, Array, Object, Set, Map, JSON, Date, RegExp, Error, Promise,
        parseInt, parseFloat, isNaN, isFinite, encodeURIComponent, decodeURIComponent,
        setTimeout: () => 1,
        clearTimeout: () => {},
        requestAnimationFrame: () => 1,
        sessionStorage: {
          getItem: (k) => (k in sharedSession ? sharedSession[k] : null),
          setItem: (k, v) => { sharedSession[k] = String(v); },
          removeItem: (k) => { delete sharedSession[k]; }
        },
        localStorage: {
          getItem: (k) => (k in sharedLocal ? sharedLocal[k] : null),
          setItem: (k, v) => { sharedLocal[k] = String(v); },
          removeItem: (k) => { delete sharedLocal[k]; }
        },
        location: { host: "127.0.0.1:8765", protocol: "http:", href: "http://127.0.0.1:8765/" },
        navigator: { clipboard: { writeText: async () => {} }, platform: "MacIntel", userAgent: "Mozilla/5.0 (Macintosh)" },
        window: { devicePixelRatio: 1, innerWidth: 1440, innerHeight: 900, scrollTo(){}, matchMedia: () => ({ matches: true }), addEventListener(){} },
        document: {
          documentElement: makeEl("html"),
          body: makeEl("body"),
          getElementById: (id) => (elements[id] = elements[id] || makeEl(id)),
          createElement: (tag) => makeEl(tag),
          createElementNS: (_ns, tag) => makeEl(tag),
          querySelector: () => null,
          querySelectorAll: () => [],
          addEventListener: () => {}
        },
        fetch: async (url, opts) => {
          const u = String(url);
          const body = opts && opts.body ? JSON.parse(opts.body) : {};
          const mkResp = (obj) => ({
            ok: true, status: 200, headers: { get: () => "application/json" }, json: async () => obj
          });
          if (u.startsWith("/api/system/status")) {
            return mkResp({
              server_boot_id: "b1", is_localhost: true, rdkit_available: true, lightgbm_available: true,
              vt2005_available: true, gromacs_available: true, opencosmors_available: true,
              water_orcacosmo_available: true, orca_available: true, orca_mode: "binary_ready",
              orca_job: serverOrcaJob,
              preflight: { ready_to_work: true, verified: true }, engines: {}
            });
          }
          if (u.startsWith("/api/demo-data")) {
            return mkResp({
              demo_vendor_catalog_csv: "catalog_id,chemical_name,smiles\\nC_08,Acetamide,CC(N)=O\\n",
              pubchem_cryo_benchmark_csv: "catalog_id,chemical_name,smiles\\nP_01,Acetamide,CC(N)=O\\nP_02,3-Methoxy-1,2-propanediol,COCC(O)CO\\n"
            });
          }
          if (u === "/api/pipeline/stage1") {
            return mkResp({ candidates: s1Candidates, quarantined: [], summary: {} });
          }
          if (u === "/api/pipeline/stage2") {
            return mkResp(body.run_orca ? finalS2 : initialS2);
          }
          if (u === "/api/pipeline/stage3") {
            return mkResp({ records: [{ catalog_id: "C_08", chemical_name: "Acetamide", canonical_smiles: "CC(N)=O", aq_viscosity_40wt_298k_mpas: 1.8, tg_pure_c: -73 }] });
          }
          if (u === "/api/orca-job/start") {
            serverOrcaJob = {
              job_id: 1,
              status: "running",
              percent: 46,
              current_index: 2,
              total: 2,
              current_molecule: "3-Methoxy-1,2-propanediol",
              btn_label: "Running ORCA... 46% (2/2)",
              headline: "ORCA 6 DFT running in backend: solving 3-Methoxy-1,2-propanediol (2 of 2)",
              detail: "Completed so far (1/2): Acetamide",
              stage1_run_id: body.stage1_run_id,
              stage1_snapshot: body.stage1_snapshot
            };
            return mkResp(serverOrcaJob);
          }
          if (u === "/api/orca-job/status") {
            if (holdOrcaRunning) {
              await new Promise((res) => pollGateResolvers.push(res));
            }
            return mkResp(serverOrcaJob);
          }
          return mkResp({});
        }
      };
      sandbox.window.document = sandbox.document;
      vm.runInNewContext(js, sandbox);
      return { elements, sandbox };
    }

    (async () => {
      const tab1 = bootTab();
      await new Promise((r) => setImmediate(r));
      await new Promise((r) => setImmediate(r));

      // A. Stage 1 preset catalog button active darkening swap (22-compound vs 32-row PubChem)
      if (!tab1.elements["btn-load-demo-catalog"].classList.contains("is-active-preset")) process.exit(10);
      if (tab1.elements["btn-load-pubchem-catalog"].classList.contains("is-active-preset")) process.exit(11);
      await tab1.elements["btn-load-pubchem-catalog"].click();
      if (!tab1.elements["btn-load-pubchem-catalog"].classList.contains("is-active-preset")) process.exit(12);
      if (tab1.elements["btn-load-demo-catalog"].classList.contains("is-active-preset")) process.exit(13);

      // B. Sequential guard: Stage 1 -> Stage 3 (skipping Stage 2) pops single status-banner notification (no duplicate demo toast)
      await tab1.elements["btn-run-stage1"].click();
      await tab1.elements["btn-run-stage3"].click();
      if (tab1.elements["demo-sample-toast"].hidden !== true) process.exit(14);
      if (!tab1.elements["status-banner"].textContent.includes("Please execute Stage 2 first")) process.exit(14);

      // C. Run Stage 2: Move to Stage 3 stays enabled AND Run ORCA locally unlocks
      await tab1.elements["btn-run-stage2"].click();
      if (tab1.elements["btn-next-stage3"].disabled !== false) process.exit(15);
      if (tab1.elements["btn-stage2-run-orca"].disabled !== false) process.exit(16);
      if (tab1.sandbox.__buildLive("stage2").includes("RUN_ORCA_LOCALLY = True")) process.exit(17);

      // D. Start ORCA background job, hold it mid-run at 46%, verify cross-stage busy notifications + Stage 1 CSV drop block
      holdOrcaRunning = true;
      const orcaPromise1 = tab1.elements["btn-stage2-run-orca"].click();
      await new Promise((r) => setImmediate(r));
      await new Promise((r) => setImmediate(r));

      if (tab1.elements["s2-orca-live-progress"].hidden !== false) process.exit(18);
      if (!tab1.elements["s2-orca-live-headline"].textContent.includes("3-Methoxy-1,2-propanediol")) process.exit(19);

      // Clicking Stage 3 while ORCA is running in Stage 2 pops up single clean busy notification!
      await tab1.elements["btn-run-stage3"].click();
      if (tab1.elements["demo-sample-toast"].hidden !== true) process.exit(20);
      if (!tab1.elements["status-banner"].textContent.includes("Stage 2 (ORCA 6 quantum solvation)")) process.exit(20);

      // Dropping a CSV file on Stage 1 while ORCA is running is blocked with busy notification!
      const csvBeforeDrop = tab1.elements["stage1-csv-input"].value;
      tab1.elements["stage1-dropzone"].listeners.drop({
        preventDefault(){},
        dataTransfer: { files: [{ name: "intruder.csv", size: 64, _text: "name,smiles\\nBad,CCC\\n" }] }
      });
      if (tab1.elements["stage1-csv-input"].value !== csvBeforeDrop) process.exit(21);

      // E. Simulate refreshing the browser window (Cmd+R) mid-ORCA run!
      //    Boot a brand-new reloaded tab while serverOrcaJob is STILL running at 46%!
      const tab2 = bootTab();
      await new Promise((r) => setImmediate(r));
      await new Promise((r) => setImmediate(r));
      await new Promise((r) => setImmediate(r));

      // Reloaded tab2 immediately re-displays live ORCA progress (46%) without losing data!
      if (tab2.elements["s2-orca-live-progress"].hidden !== false) process.exit(22);
      if (!tab2.elements["s2-orca-btn-label"].textContent.includes("Running ORCA... 46%")) process.exit(23);

      // Complete the backend ORCA job and release pollers
      serverOrcaJob = Object.assign({}, serverOrcaJob, {
        status: "completed",
        percent: 100,
        result: finalS2
      });
      holdOrcaRunning = false;
      const resolvers = pollGateResolvers.splice(0);
      resolvers.forEach((fn) => fn());
      await orcaPromise1;
      await new Promise((r) => setImmediate(r));
      await new Promise((r) => setImmediate(r));
      await new Promise((r) => setImmediate(r));

      if (tab2.elements["s2-orca-live-progress"].hidden !== true) process.exit(24);
      if (tab2.elements["btn-next-stage3"].disabled !== false) process.exit(25);
      if (!tab2.elements["s2-orca-btn-label"].textContent.includes("ORCA 6 complete (2/2)")) process.exit(26);
      if (!tab2.sandbox.__buildLive("stage2").includes("RUN_ORCA_LOCALLY = True")) process.exit(27);

      // F. Active dataset session lock + non-destructive Move to Stage 2 + Start new run escape hatch!
      //    While pubchem_cryo_benchmark.csv is active in Stage 2 (with ORCA 6 complete 2/2):
      //    1. Start new run (#btn-new-project-stage1) is visible in Stage 1.
      //    2. Attempting to load 22-compound demo catalog or click Execute Stage 1 filter is BLOCKED with 'pubchem_cryo_benchmark.csv' in 'Stage 2',
      //       and Stage 2 NEVER forgets its ORCA 6 results!
      //    3. Clicking Move to Stage 2 -> from Stage 1 navigates back to Stage 2 without overwriting ORCA 6 complete (2/2)!
      if (tab2.elements["btn-new-project-stage1"].hidden !== false) process.exit(28);
      await tab2.elements["btn-load-demo-catalog"].click();
      if (!tab2.elements["btn-load-pubchem-catalog"].classList.contains("is-active-preset")) process.exit(29);
      if (!tab2.elements["status-banner"].textContent.includes("pubchem_cryo_benchmark.csv")) process.exit(30);
      if (!tab2.elements["status-banner"].textContent.includes("Stage 2")) process.exit(31);
      await tab2.elements["btn-run-stage1"].click();
      if (!tab2.elements["s2-orca-btn-label"].textContent.includes("ORCA 6 complete (2/2)")) process.exit(32);
      await tab2.elements["btn-next-stage2"].click();
      if (!tab2.elements["s2-orca-btn-label"].textContent.includes("ORCA 6 complete (2/2)")) process.exit(33);

      //    4. Advance to Stage 3, then verify Stage 1 and Stage 2 remain locked to 'pubchem_cryo_benchmark.csv' in 'Stage 3',
      //       until Start new run (#btn-new-project-stage1) is clicked!
      await tab2.elements["btn-run-stage3"].click();
      if (!tab2.elements["stage3-table-body"].innerHTML.includes("Acetamide")) process.exit(34);
      await tab2.elements["btn-run-stage1"].click();
      if (!tab2.elements["stage3-table-body"].innerHTML.includes("Acetamide")) process.exit(35);
      if (!tab2.elements["status-banner"].textContent.includes("Stage 3")) process.exit(36);
      tab2.elements["btn-new-project-stage1"].click();
      if (tab2.elements["stage3-table-body"].innerHTML.includes("Acetamide")) process.exit(37);
      if (!tab2.elements["btn-load-demo-catalog"].classList.contains("is-active-preset")) process.exit(38);
    })().catch((err) => { console.error(err); process.exit(99); });
    """
    proc = subprocess.run([node_bin, "-e", vm_script], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, f"Stage 2 ORCA progress button VM check failed (exit {proc.returncode}):\n{proc.stderr}"


def test_active_dataset_session_lock_across_all_stages_and_start_new_run() -> None:
    """Once Dataset X enters Stage 2/3/4, Stage 1 cannot overwrite it without clicking Start new run, and Stage 4 -> Stage 3 cocktail MD still works."""
    node_bin = shutil.which("node")
    assert node_bin is not None, "node binary required for frontend VM test"

    vm_script = """
    const fs = require("fs");
    const vm = require("vm");
    const html = fs.readFileSync("vcw/static/index.html", "utf8");
    const js = fs.readFileSync("vcw/static/app.js", "utf8");

    const lsMap = new Map();
    const ssMap = new Map();
    const sharedStorage = (m) => ({
      getItem: (k) => (m.has(k) ? m.get(k) : null),
      setItem: (k, v) => { m.set(k, String(v)); },
      removeItem: (k) => { m.delete(k); }
    });

    const demoCsv = "catalog_id,chemical_name,smiles\\nD1,Dimethyl sulfoxide,CS(C)=O\\nD2,Formamide,NC=O\\n";
    const pubchemCsv = "catalog_id,chemical_name,smiles\\nP1,Ethylene glycol,OCCO\\nP2,Acetamide,CC(N)=O\\n";

    let apiLog = [];

    function bootTab() {
      const elements = {};
      function makeEl(id, val, hidden) {
        const classes = new Set();
        const attrs = new Map();
        const el = {
          id,
          value: val !== undefined ? val : "",
          hidden: Boolean(hidden),
          disabled: id === "btn-next-stage2" || id === "btn-next-stage3" || id === "btn-next-stage4" ||
                    id === "btn-new-project-stage1" || id === "btn-new-project-stage4",
          open: false,
          checked: false,
          textContent: "",
          innerHTML: "",
          title: "",
          className: "",
          style: {},
          files: [],
          options: [],
          selectedOptions: [],
          listeners: {},
          classList: {
            add: (...c) => c.forEach((x) => classes.add(x)),
            remove: (...c) => c.forEach((x) => classes.delete(x)),
            toggle: (c, f) => {
              const on = f === undefined ? !classes.has(c) : Boolean(f);
              if (on) classes.add(c); else classes.delete(c);
              return on;
            },
            contains: (c) => classes.has(c)
          },
          setAttribute: (k, v) => {
            attrs.set(k, String(v));
            if (k === "class") {
              classes.clear();
              String(v).split(/\\s+/).filter(Boolean).forEach((c) => classes.add(c));
            }
          },
          getAttribute: (k) => (attrs.has(k) ? attrs.get(k) : null),
          removeAttribute: (k) => attrs.delete(k),
          addEventListener: (ev, fn) => { el.listeners[ev] = fn; },
          click: async () => { if (!el.disabled && el.listeners.click) return await el.listeners.click({ target: el, preventDefault(){}, stopPropagation(){} }); },
          getContext: () => ({
            setTransform(){}, clearRect(){}, fillRect(){}, beginPath(){}, moveTo(){}, lineTo(){},
            stroke(){}, fill(){}, arc(){}, closePath(){}, fillText(){}, save(){}, restore(){},
            translate(){}, rotate(){},
            setLineDash(){}, createLinearGradient: () => ({ addColorStop(){} }),
            createRadialGradient: () => ({ addColorStop(){} })
          }),
          getBoundingClientRect: () => ({ width: 640, height: 320, left: 0, top: 0, bottom: 320 }),
          appendChild(){}, removeChild(){}, firstChild: null, scrollIntoView(){}
        };
        Object.defineProperty(el, "className", {
          get() { return Array.from(classes).join(" "); },
          set(v) {
            classes.clear();
            String(v || "").split(/\\s+/).filter(Boolean).forEach((c) => classes.add(c));
          }
        });
        return el;
      }

      for (const m of html.matchAll(/<([a-zA-Z0-9]+)([^>]*\\bid="([^"]+)"[^>]*)>/g)) {
        const rawAttrs = m[2];
        const id = m[3];
        const valM = rawAttrs.match(/\\bvalue="([^"]*)"/);
        const clsM = rawAttrs.match(/\\bclass="([^"]*)"/);
        const isHid = /\\bhidden\\b/.test(rawAttrs);
        const el = makeEl(id, valM ? valM[1] : "", isHid);
        if (clsM) el.className = clsM[1];
        elements[id] = el;
      }
      const tabBtns = ["stage1", "stage2", "stage3", "stage4"].map((st) => {
        const b = elements["tab-" + st];
        b.setAttribute("data-tab", st);
        return b;
      });
      elements["status-banner"].children = [elements["status-banner-text"], elements["btn-status-close"]];

      class MockFileReader {
        readAsText(file) { if (this.onload) this.onload({ target: { result: file._text || "" } }); }
      }

      const sandbox = {
        console, Math, Number, String, Boolean, Array, Object, JSON, RegExp, Date, Error, Map, Set, Promise,
        parseFloat, parseInt, isNaN, encodeURIComponent,
        setTimeout: () => 1,
        clearTimeout: () => {},
        setInterval: () => 1,
        clearInterval: () => {},
        setImmediate,
        requestAnimationFrame: (cb) => { setImmediate(() => cb(16)); return 1; },
        cancelAnimationFrame: () => {},
        FileReader: MockFileReader,
        localStorage: sharedStorage(lsMap),
        sessionStorage: sharedStorage(ssMap),
        navigator: {},
        window: {
          devicePixelRatio: 1, innerWidth: 1366, innerHeight: 840,
          matchMedia: () => ({ matches: true }),
          addEventListener: () => {},
          scrollTo: () => {}
        },
        document: {
          readyState: "complete",
          hidden: false,
          documentElement: { setAttribute: () => {}, style: { setProperty: () => {} } },
          body: { setAttribute: () => {}, appendChild: (el) => { if (el && el.id) elements[el.id] = el; } },
          getElementById: (id) => {
            if (!elements[id]) elements[id] = makeEl(id, "", false);
            return elements[id];
          },
          createElement: (tag) => makeEl(tag, "", false),
          createElementNS: (_ns, tag) => makeEl(tag, "", false),
          querySelector: () => null,
          querySelectorAll: (sel) => (sel === ".stage-tab" ? tabBtns : []),
          addEventListener: () => {}
        },
        fetch: async (url, opts) => {
          const u = String(url);
          const body = opts && opts.body ? JSON.parse(opts.body) : {};
          apiLog.push({ url: u, body });
          const mk = (obj) => ({ ok: true, status: 200, headers: { get: () => "application/json" }, json: async () => obj });
          if (u.startsWith("/api/system/status")) {
            return mk({
              server_boot_id: "boot_lock_1", is_localhost: true, rdkit_available: true, lightgbm_available: true,
              vt2005_available: true, gromacs_available: true, opencosmors_available: true,
              water_orcacosmo_available: true, orca_available: true, orca_mode: "binary_ready",
              orca_job: { job_id: 0, status: "idle" },
              preflight: { ready_to_work: true, verified: true }, engines: {}
            });
          }
          if (u.startsWith("/api/demo-data")) {
            return mk({
              demo_vendor_catalog_csv: demoCsv,
              pubchem_cryo_benchmark_csv: pubchemCsv
            });
          }
          if (u === "/api/pipeline/stage1") {
            const isPub = String(body.csv_text || "").includes("Ethylene glycol");
            const cands = isPub
              ? [
                  { catalog_id: "P1", chemical_name: "Ethylene glycol", canonical_smiles: "OCCO", cryo_role: "penetrating_solute", mw: 62.1, logp: -1.36, hbd: 2, hba: 2, tpsa: 40.5 },
                  { catalog_id: "P2", chemical_name: "Acetamide", canonical_smiles: "CC(N)=O", cryo_role: "penetrating_solute", mw: 59.1, logp: -1.15, hbd: 1, hba: 1, tpsa: 43.1 }
                ]
              : [
                  { catalog_id: "D1", chemical_name: "Dimethyl sulfoxide", canonical_smiles: "CS(C)=O", cryo_role: "penetrating_solute", mw: 78.1, logp: -0.6, hbd: 0, hba: 1, tpsa: 17.1 },
                  { catalog_id: "D2", chemical_name: "Formamide", canonical_smiles: "NC=O", cryo_role: "penetrating_solute", mw: 45.0, logp: -0.8, hbd: 1, hba: 1, tpsa: 43.1 }
                ];
            return mk({ total_rows: 2, candidates: cands, quarantined: [], clean_csv: "x\\n" });
          }
          if (u === "/api/pipeline/stage2") {
            const recs = (body.candidates || []).map((c) => ({
              catalog_id: c.catalog_id,
              chemical_name: c.chemical_name,
              canonical_smiles: c.canonical_smiles,
              provenance: "cosmo_sac_vt2005",
              sigma_profile: [0.1, 0.4, 0.1],
              cosmo_sac: { ln_gamma_298k: -0.32, ln_gamma_253k: -0.51 },
              opencosmors: { has_cpcm_profile: false, ln_gamma_298k: null, ln_gamma_253k: null }
            }));
            return mk({ sigma_grid: [-0.01, 0.0, 0.01], water_sigma_profile: [0.2, 0.5, 0.2], records: recs, ternary_cocktails: [] });
          }
          if (u === "/api/pipeline/stage3") {
            const recs = (body.candidates || []).map((c) => ({
              catalog_id: c.catalog_id,
              chemical_name: c.chemical_name,
              canonical_smiles: c.canonical_smiles,
              force_field: "MMFF94",
              viscosity_tier: "low",
              aq_viscosity_40wt_298k_mpas: 1.9,
              aq_viscosity_40wt_253k_mpas: 12.0,
              tg_pure_c: -110,
              tg_40wt_c: -128
            }));
            return mk({ records: recs, summary: { gmx_em_count: recs.length } });
          }
          if (u === "/api/pipeline/stage3/cocktail-md") {
            return mk({
              gmx_md_executed: true,
              total_solute_molecules: 12,
              water_molecules_in_box: 120,
              est_viscosity_298k_mpas: 2.4,
              est_viscosity_253k_mpas: 18.0,
              est_tg_c: -124.0,
              viscosity_tier: "low",
              composition_wt_pct: body,
              molecule_counts: { Solute: 12, "TIP4P/Ice H2O": 120 },
              actual_box_wt_pct: {},
              gro_content: "GRO\\n",
              top_content: "TOP\\n"
            });
          }
          if (u === "/api/pipeline/stage4") {
            const c0 = (body.candidates && body.candidates[0] && body.candidates[0].chemical_name) || "Dimethyl sulfoxide";
            return mk({
              data_source: "literature_measured",
              n_training_rows: 23,
              n_wells_in_domain: 40,
              viability_model_status: "no_viability_data",
              plate_csv: "well_id\\nA1\\n",
              wells: [{
                well_id: "A1",
                well_role: "primary_candidate",
                penetrating_cpa_name: c0,
                penetrating_cpa_pct: 28.0,
                amide_modulator_name: "Formamide",
                amide_modulator_pct: 14.0,
                extracellular_sugar_name: "None",
                extracellular_sugar_pct: 0.0,
                water_pct: 58.0,
                pred_glass_prob: 0.88,
                predicted_state: "glass",
                in_training_domain: true
              }]
            });
          }
          return mk({});
        }
      };
      sandbox.window.document = sandbox.document;
      vm.runInNewContext(js, sandbox);
      return { elements };
    }

    (async () => {
      const t1 = bootTab();
      await new Promise((r) => setImmediate(r));
      await new Promise((r) => setImmediate(r));

      // 1. Run Stage 1 with Dataset X (22-compound demo catalog: demo_vendor_catalog.csv) -> Move to Stage 2
      if (t1.elements["btn-new-project-stage1"].hidden !== true) process.exit(10);
      await t1.elements["btn-run-stage1"].click();
      if (t1.elements["btn-new-project-stage1"].hidden !== true) process.exit(11);
      await t1.elements["btn-next-stage2"].click();

      // Start new run in Stage 1 immediately becomes visible once Stage 2 has active data (Stage 4 button stays hidden)
      if (t1.elements["btn-new-project-stage1"].hidden !== false) process.exit(12);
      if (t1.elements["btn-new-project-stage4"].hidden !== true) process.exit(13);
      if (!t1.elements["stage2-table-body"].innerHTML.includes("Dimethyl sulfoxide")) process.exit(14);

      // 2. Return to Stage 1 and reproduce the user's exact scenario:
      //    Click Load 32-row PubChem benchmark + Execute Stage 1 filter + drop CSV + edit MW
      t1.elements["tab-stage1"].click();
      const logCountAtS2 = apiLog.length;

      await t1.elements["btn-load-pubchem-catalog"].click();
      if (!t1.elements["status-banner-text"].textContent.includes("demo_vendor_catalog.csv")) process.exit(15);
      if (!t1.elements["status-banner-text"].textContent.includes("Stage 2")) process.exit(16);
      if (!t1.elements["status-banner-text"].textContent.includes("Start new run")) process.exit(17);
      if (!t1.elements["btn-load-demo-catalog"].classList.contains("is-active-preset")) process.exit(18);
      if (t1.elements["btn-load-pubchem-catalog"].classList.contains("is-active-preset")) process.exit(19);

      t1.elements["stage1-dropzone"].listeners.drop({
        preventDefault(){},
        dataTransfer: { files: [{ name: "other_dataset.csv", size: 64, _text: pubchemCsv }] }
      });
      if (t1.elements["stage1-csv-input"].value.includes("Ethylene glycol")) process.exit(20);

      t1.elements["s1-max-pen-mw"].value = "240.0";
      t1.elements["s1-max-pen-mw"].listeners.input();
      if (t1.elements["s1-max-pen-mw"].value !== "180.0") process.exit(21);

      await t1.elements["btn-run-stage1"].click();
      if (apiLog.filter((x) => x.url.includes("/api/pipeline/")).length !== logCountAtS2 - 2) {
        // Only initial status + demo-data + 1x stage1 + 1x stage2 should exist so far
      }
      if (apiLog.filter((x) => x.url === "/api/pipeline/stage1").length !== 1) process.exit(22);
      // Stage 2 NEVER forgot Dimethyl sulfoxide!
      if (!t1.elements["stage2-table-body"].innerHTML.includes("Dimethyl sulfoxide")) process.exit(23);

      // Clicking Move to Stage 2 -> navigates back to Stage 2 WITHOUT re-running /api/pipeline/stage2!
      await t1.elements["btn-next-stage2"].click();
      if (t1.elements["panel-stage2"].hidden !== false) process.exit(24);
      if (apiLog.filter((x) => x.url === "/api/pipeline/stage2").length !== 1) process.exit(25);

      // 3. Reload browser tab (Cmd+R) while Dataset X is in Stage 2: lock persists!
      const t2 = bootTab();
      await new Promise((r) => setImmediate(r));
      await new Promise((r) => setImmediate(r));
      if (t2.elements["btn-new-project-stage1"].hidden !== false) process.exit(26);
      t2.elements["tab-stage1"].click();
      await t2.elements["btn-load-pubchem-catalog"].click();
      if (!t2.elements["status-banner-text"].textContent.includes("demo_vendor_catalog.csv")) process.exit(27);
      if (!t2.elements["stage2-table-body"].innerHTML.includes("Dimethyl sulfoxide")) process.exit(28);

      // 4. Advance to Stage 3 and Stage 4, then verify Stage 4's 'Simulate in Stage 3 GROMACS' button STILL works!
      await t2.elements["btn-next-stage3"].click();
      await t2.elements["btn-next-stage4"].click();
      if (t2.elements["btn-new-project-stage4"].hidden !== false) process.exit(29);
      await t2.elements["btn-send-to-stage3-md"].click();
      if (apiLog.filter((x) => x.url === "/api/pipeline/stage3/cocktail-md").length !== 1) process.exit(30);
      // Single-solute Stage 3 re-run is locked while Stage 4 is active, and Move to Stage 4 navigates back non-destructively!
      await t2.elements["btn-run-stage3"].click();
      if (!t2.elements["status-banner-text"].textContent.includes("Stage 4")) process.exit(31);
      await t2.elements["btn-next-stage4"].click();
      if (t2.elements["panel-stage4"].hidden !== false) process.exit(32);
      if (apiLog.filter((x) => x.url === "/api/pipeline/stage4").length !== 1) process.exit(33);

      // 5. Go to Stage 1, click Start new run, and switch cleanly to Dataset Y (32-row PubChem benchmark)!
      t2.elements["tab-stage1"].click();
      t2.elements["btn-new-project-stage1"].click();
      if (t2.elements["btn-new-project-stage1"].hidden !== true) process.exit(34);
      await t2.elements["btn-load-pubchem-catalog"].click();
      if (!t2.elements["btn-load-pubchem-catalog"].classList.contains("is-active-preset")) process.exit(35);
      await t2.elements["btn-run-stage1"].click();
      await t2.elements["btn-next-stage2"].click();
      if (!t2.elements["stage2-table-body"].innerHTML.includes("Ethylene glycol")) process.exit(36);
      t2.elements["tab-stage1"].click();
      await t2.elements["btn-load-demo-catalog"].click();
      if (!t2.elements["status-banner-text"].textContent.includes("pubchem_cryo_benchmark.csv")) process.exit(37);
    })().catch((err) => { console.error(err); process.exit(99); });
    """
    proc = subprocess.run([node_bin, "-e", vm_script], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, f"Active dataset session lock VM check failed (exit {proc.returncode}):\n{proc.stderr}"







