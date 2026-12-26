# Copyright 2026 Sujal Gupta
# SPDX-License-Identifier: AGPL-3.0-only

"""Experiment 5: Security isolation, CSV/path sanitization, non-finite JSON rejection, physics gates, and 4-stage SHA-256 determinism."""

from __future__ import annotations

import csv
import io
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from common import (
    ORCA_CPCM_ZIP_PATH,
    ORCA_LOCAL_CACHE_DIR,
    RESULTS_DIR,
    TUHH_ORCACOSMO_DIR,
    VCW_DATA_DIR,
    VT2005_DIR_DEFAULT,
    ensure_output_dirs,
    ensure_vcw_on_path,
    sha256_canonical_json,
    write_csv,
    write_json,
)


def _populate_orca_dir(dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    if ORCA_CPCM_ZIP_PATH.is_file():
        with zipfile.ZipFile(ORCA_CPCM_ZIP_PATH, "r") as zf:
            for nm in zf.namelist():
                if nm.endswith(".orcacosmo"):
                    (dest_dir / Path(nm).name).write_bytes(zf.read(nm))
        return
    if ORCA_LOCAL_CACHE_DIR.is_dir():
        copied = 0
        for src in sorted(ORCA_LOCAL_CACHE_DIR.glob("*.orcacosmo")):
            (dest_dir / src.name).write_bytes(src.read_bytes())
            copied += 1
        if copied > 0:
            return
    raise FileNotFoundError(
        f"ORCA 6.1.1 CPCM profile archive not found at {ORCA_CPCM_ZIP_PATH} or {ORCA_LOCAL_CACHE_DIR}. "
        "Download vcw_orca611_cpcm_26profiles_zenodo.zip from https://doi.org/10.5281/zenodo.25648234 "
        "and place it beside the repository folder or set VCW_ORCA_CPCM_ZIP."
    )


def run_experiment_5() -> dict[str, Any]:
    ensure_vcw_on_path()
    ensure_output_dirs()

    from rdkit import Chem
    from vcw import app as vcw_app_mod
    from vcw import stage2_solvation as s2
    from vcw.pipeline_al import (
        estimate_critical_warming_rate,
        run_active_learning_plate,
    )
    from vcw.schemas import validate_mass_balance_wt_pct
    from vcw.stage1_curation import _sanitize_csv_cell, curate_catalog_csv
    from vcw.stage3_gromacs import (
        _sanitize_gmx_log,
        prepare_3d_solvation_stage,
        simulate_cocktail_md_box,
    )

    probes: list[dict[str, Any]] = []

    def _rec(category: str, probe_id: str, description: str, expected: str, observed: str, passed: bool) -> None:
        probes.append(
            {
                "category": category,
                "probe_id": probe_id,
                "description": description,
                "expected": expected,
                "observed": observed,
                "passed": bool(passed),
            }
        )

    # 1. Localhost, Host allowlist, Origin/CSRF, Tunnel 403 isolation, and Security Headers
    with tempfile.TemporaryDirectory(prefix="vcw_exp5_sec_") as tmp_sec:
        app = vcw_app_mod.create_app(runtime_dir=Path(tmp_sec))
        client = TestClient(app, base_url="http://127.0.0.1:8765")

        # 1a. Baseline localhost status & security headers
        r_ok = client.get("/api/system/status")
        sec_hdrs = {
            "x-content-type-options": r_ok.headers.get("x-content-type-options"),
            "x-frame-options": r_ok.headers.get("x-frame-options"),
            "referrer-policy": r_ok.headers.get("referrer-policy"),
            "content-security-policy": bool(r_ok.headers.get("content-security-policy")),
        }
        _rec(
            "http_security",
            "SEC_01_HEADERS",
            "Localhost GET /api/system/status emits strict browser security headers",
            "200 + nosniff + DENY + CSP",
            f"{r_ok.status_code} | {sec_hdrs}",
            r_ok.status_code == 200
            and sec_hdrs["x-content-type-options"] == "nosniff"
            and sec_hdrs["x-frame-options"] == "DENY"
            and sec_hdrs["content-security-policy"],
        )

        # 1b. Host header spoofing (DNS rebinding guard)
        r_host = client.get("/api/system/status", headers={"Host": "evil.example:8765"})
        _rec(
            "http_security",
            "SEC_02_HOST_REBIND",
            "Reject spoofed non-localhost Host header (DNS rebinding protection)",
            "HTTP 400 or 403",
            f"HTTP {r_host.status_code}",
            r_host.status_code in {400, 403},
        )

        # 1c. Cross-origin POST CSRF guard
        r_cors = client.post(
            "/api/pipeline/stage1",
            json={"csv_text": "catalog_id,chemical_name,smiles\nA1,DMSO,CS(C)=O\n"},
            headers={"Origin": "https://attacker.example"},
        )
        _rec(
            "http_security",
            "SEC_03_CROSS_ORIGIN",
            "Block cross-origin POST to /api/pipeline/stage1",
            "HTTP 403",
            f"HTTP {r_cors.status_code}",
            r_cors.status_code == 403,
        )

        # 1d. Cross-port localhost POST CSRF guard
        r_cport = client.post(
            "/api/pipeline/stage1",
            json={"csv_text": "catalog_id,chemical_name,smiles\nA1,DMSO,CS(C)=O\n"},
            headers={"Origin": "http://127.0.0.1:9999"},
        )
        _rec(
            "http_security",
            "SEC_04_CROSS_PORT",
            "Block cross-port localhost Origin POST to /api/pipeline/stage1",
            "HTTP 403",
            f"HTTP {r_cport.status_code}",
            r_cport.status_code == 403,
        )

        # 1e. Simple HTML form CSRF (application/x-www-form-urlencoded)
        r_form = client.post(
            "/api/pipeline/stage1",
            content="csv_text=catalog_id,smiles%0AA1,OCCO",
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        _rec(
            "http_security",
            "SEC_05_FORM_CSRF",
            "Reject HTML form POST without JSON Content-Type",
            "HTTP 403 or 415",
            f"HTTP {r_form.status_code}",
            r_form.status_code in {403, 415},
        )

        # 1f. Tunnel/proxy isolation on all host-privileged execution endpoints
        proxy_hdrs = {"X-Forwarded-For": "203.0.113.42", "CF-Connecting-IP": "203.0.113.42"}
        tunnel_targets_pre = [
            ("SEC_06_TUNNEL_TERMINAL", "/api/code/open-terminal", {"stage": "stage1"}),
            ("SEC_07_TUNNEL_SHUTDOWN", "/api/system/shutdown", {}),
            (
                "SEC_08_TUNNEL_ORCA_SINGLE",
                "/api/pipeline/stage2/run-orca-one",
                {"catalog_id": "X1", "chemical_name": "Water", "canonical_smiles": "O"},
            ),
            (
                "SEC_09_TUNNEL_ORCA_STAGE2",
                "/api/pipeline/stage2",
                {"candidates": [{"catalog_id": "X1", "chemical_name": "DMSO", "canonical_smiles": "CS(C)=O"}], "run_orca": True},
            ),
            (
                "SEC_09B_TUNNEL_ORCA_JOB_START",
                "/api/orca-job/start",
                {"candidates": [{"catalog_id": "X1", "chemical_name": "DMSO", "canonical_smiles": "CS(C)=O"}]},
            ),
        ]
        for pid, route, body in tunnel_targets_pre:
            resp = client.post(route, json=body, headers=proxy_hdrs)
            _rec(
                "tunnel_isolation",
                pid,
                f"Block proxied remote visitor on {route}",
                "HTTP 403",
                f"HTTP {resp.status_code}",
                resp.status_code == 403,
            )

        r_job_stat = client.get("/api/orca-job/status", headers=proxy_hdrs)
        jbody = r_job_stat.json() if r_job_stat.status_code == 200 else {}
        job_stat_safe = (
            r_job_stat.status_code == 200
            and jbody.get("job_id") == 0
            and jbody.get("status") == "idle"
            and jbody.get("completed_molecules") == []
            and "/Users/" not in r_job_stat.text
            and "/home/" not in r_job_stat.text
        )
        _rec(
            "tunnel_isolation",
            "SEC_09C_TUNNEL_ORCA_JOB_STATUS",
            "Proxied GET /api/orca-job/status returns inert idle stub without host job state",
            "HTTP 200 idle stub (job_id=0)",
            f"HTTP {r_job_stat.status_code}, status={jbody.get('status')}, job_id={jbody.get('job_id')}",
            job_stat_safe,
        )

        # Stage 3 single-solute endpoint downgrades proxied visitors to static pre-MD without running gmx
        r_s3_tun = client.post(
            "/api/pipeline/stage3",
            json={"candidates": [{"catalog_id": "X1", "chemical_name": "DMSO", "canonical_smiles": "CS(C)=O"}], "run_gmx_solvate": True},
            headers=proxy_hdrs,
        )
        s3_body = r_s3_tun.json() if r_s3_tun.status_code == 200 else {}
        s3_rec = (s3_body.get("records") or [{}])[0]
        s3_safe = (
            r_s3_tun.status_code == 200
            and s3_rec.get("gmx_solvated") is False
            and s3_rec.get("gmx_em_executed") is False
            and "gmx_binary" not in s3_body
        )
        _rec(
            "tunnel_isolation",
            "SEC_10_TUNNEL_GMX_STAGE3",
            "Force gmx_solvated=False and gmx_em_executed=False for proxied visitor on /api/pipeline/stage3",
            "HTTP 200 with gmx disabled and no gmx_binary",
            f"HTTP {r_s3_tun.status_code}, gmx_solvated={s3_rec.get('gmx_solvated')}, gmx_em={s3_rec.get('gmx_em_executed')}",
            s3_safe,
        )

        resp_ck_tun = client.post(
            "/api/pipeline/stage3/cocktail-md",
            json={
                "penetrating_cpa_name": "DMSO",
                "penetrating_cpa_smiles": "CS(C)=O",
                "penetrating_cpa_pct": 40.0,
                "amide_modulator_pct": 0.0,
                "extracellular_sugar_pct": 0.0,
                "water_pct": 60.0,
                "run_gmx_md": True,
            },
            headers=proxy_hdrs,
        )
        _rec(
            "tunnel_isolation",
            "SEC_11_TUNNEL_GMX_COCKTAIL",
            "Block proxied remote visitor on /api/pipeline/stage3/cocktail-md",
            "HTTP 403",
            f"HTTP {resp_ck_tun.status_code}",
            resp_ck_tun.status_code == 403,
        )

        # 1g. Tunnel status response scrubs all host filesystem paths
        r_tstat = client.get("/api/system/status", headers=proxy_hdrs)
        tstat_text = r_tstat.text
        leaked_path = ("/Users/" in tstat_text) or ("/home/" in tstat_text) or ("/opt/homebrew" in tstat_text)
        _rec(
            "tunnel_isolation",
            "SEC_12_TUNNEL_STATUS_SCRUB",
            "Remote tunnel GET /api/system/status scrubs all workstation filesystem paths",
            "HTTP 200 and zero host paths",
            f"HTTP {r_tstat.status_code}, path_leaked={leaked_path}",
            r_tstat.status_code == 200 and not leaked_path,
        )

        # 2. Non-finite JSON (NaN, Infinity, -Infinity) rejection across API stages
        nonfinite_probes = [
            ("JSON_01_STAGE1_NAN", "/api/pipeline/stage1", '{"max_penetrating_mw": NaN}'),
            ("JSON_02_STAGE2_INF", "/api/pipeline/stage2", '{"solute_mole_fraction": Infinity}'),
            ("JSON_03_STAGE3_NEG_INF", "/api/pipeline/stage3", '{"box_nm": -Infinity}'),
            ("JSON_04_STAGE4_NAN", "/api/pipeline/stage4", '{"exploration_beta": NaN}'),
        ]
        for pid, route, raw_json in nonfinite_probes:
            resp = client.post(route, content=raw_json, headers={"Content-Type": "application/json"})
            _rec(
                "input_validation",
                pid,
                f"Reject non-finite JSON token on {route}",
                "HTTP 400 or 422",
                f"HTTP {resp.status_code}",
                resp.status_code in {400, 422},
            )

    # 3. CSV formula / DDE injection neutralization (including leading whitespace, \t, \r, \n)
    formula_payloads = [
        "=CMD|' /C calc'!A0",
        "+2+3",
        "-1+1",
        "@SUM(1+1)",
        "\t=1+1",
        "\r=1+1",
        "\n=1+1",
        "  =HYPERLINK(\"http://evil\")",
        " \n+CMD|calc",
    ]
    all_cells_neutralized = True
    failed_cells: list[str] = []
    for p in formula_payloads:
        out_c = _sanitize_csv_cell(p)
        if not (isinstance(out_c, str) and out_c.startswith("'")):
            all_cells_neutralized = False
            failed_cells.append(repr(p))
    _rec(
        "csv_sanitization",
        "CSV_01_CELL_PREFIXES",
        "Neutralize =, +, -, @, \\t, \\r, \\n and whitespace-prefixed CSV formula payloads",
        f"{len(formula_payloads)}/{len(formula_payloads)} prefixed with single quote",
        f"failed={failed_cells}",
        all_cells_neutralized,
    )

    # End-to-end CSV neutralization in Stage 1 clean_csv and quarantined_csv
    evil_csv = (
        "catalog_id,chemical_name,smiles\n"
        "\"=1+1\",\"=CMD|'calc'!A0\",OCCO\n"
        "\"+BAD\",\"@SUM(A1:A2)\",COO\n"
    )
    evil_out = curate_catalog_csv(evil_csv)
    clean_lines = evil_out["clean_csv"].splitlines()
    quar_lines = evil_out["quarantined_csv"].splitlines()
    clean_ok = len(clean_lines) >= 2 and ("'=1+1" in clean_lines[1]) and ("'=CMD" in clean_lines[1])
    quar_ok = len(quar_lines) >= 2 and ("'+BAD" in quar_lines[1]) and ("'@SUM" in quar_lines[1])
    _rec(
        "csv_sanitization",
        "CSV_02_STAGE1_EXPORTS",
        "Stage 1 clean_csv and quarantined_csv neutralize formula injection end-to-end",
        "Both exports quote-escaped",
        f"clean_ok={clean_ok}, quar_ok={quar_ok}",
        clean_ok and quar_ok,
    )

    # End-to-end Stage 4 plate_csv formula neutralization on injected candidate chemical names
    s4_evil_cands = [
        {"catalog_id": "E1", "chemical_name": "=CMD|'calc'!A0", "canonical_smiles": "CS(C)=O", "cryo_role": "penetrating_solute"},
        {"catalog_id": "E2", "chemical_name": "\t+HYPERLINK(\"http://evil\")", "canonical_smiles": "NC=O", "cryo_role": "penetrating_solute"},
    ]
    s4_evil_plate = run_active_learning_plate(candidates=s4_evil_cands)
    plate_rows = list(csv.DictReader(io.StringIO(s4_evil_plate["plate_csv"])))
    cmd_cells = [r["penetrating_cpa_name"] for r in plate_rows if "CMD" in (r.get("penetrating_cpa_name") or "")]
    hyp_cells = [
        v
        for r in plate_rows
        for col in ("penetrating_cpa_name", "amide_modulator_name")
        for v in [r.get(col) or ""]
        if "HYPERLINK" in v
    ]
    s4_escaped_cmd = bool(cmd_cells) and all(c.startswith("'") for c in cmd_cells)
    s4_escaped_hyp = bool(hyp_cells) and all(c.startswith("'") for c in hyp_cells)
    _rec(
        "csv_sanitization",
        "CSV_03_STAGE4_PLATE_CSV",
        "Stage 4 plate_csv neutralizes = and tab/+-prefixed formula payloads in candidate names",
        "All injected name cells start with single quote",
        f"cmd_cells={len(cmd_cells)} (all_quoted={s4_escaped_cmd}), hyp_cells={len(hyp_cells)} (all_quoted={s4_escaped_hyp})",
        s4_escaped_cmd and s4_escaped_hyp,
    )

    # 4. Host path scrubbing across POSIX and Windows paths (Stage 2 and Stage 3)
    raw_log = (
        "Executable:   /opt/homebrew/bin/gmx\n"
        "Working dir:  /private/var/folders/ab/cd1234/T/vcw_cocktail_xyz\n"
        "File: /Users/researcher/secret/file.gro and /home/alice/work/test.inp\n"
        "Win: C:\\Users\\bob\\AppData\\Local\\Temp\\orca_99\\run.inp and C:\\Users\\bob\\Desktop\\secret.csv\n"
        "Hardware detected on host MacBook-Pro.local:\n"
    )
    scrub_gmx = _sanitize_gmx_log(raw_log)
    scrub_s2 = s2._sanitize_stage2_text(raw_log)
    forbidden_tokens = ("/Users/researcher", "/home/alice", "/private/var/folders", "C:\\Users\\bob", "/opt/homebrew/bin/gmx", "MacBook-Pro.local")
    gmx_clean = all(tok not in scrub_gmx for tok in forbidden_tokens)
    s2_clean = all(tok not in scrub_s2 for tok in ("/Users/researcher", "/home/alice", "/private/var/folders", "C:\\Users\\bob"))
    _rec(
        "path_scrubbing",
        "PATH_01_POSIX_WIN_SCRUB",
        "Stage 3 GROMACS sanitizer strips paths, binary, and hostname; Stage 2 strips POSIX/macOS/Windows paths",
        "Zero sensitive path leaks (plus hostname/binary in Stage 3)",
        f"gmx_clean={gmx_clean}, s2_clean={s2_clean}",
        gmx_clean and s2_clean,
    )

    # 5. Physics and stereochemical gates
    # 5a. Diastereomer rejection (tetrahedral and E/Z)
    tet_block = not s2._orca_geometry_matches_key("C[C@H](O)[C@H](C)O", Chem.MolFromSmiles("C[C@H](O)[C@@H](C)O"))
    ez_block = not s2._orca_geometry_matches_key("OC/C=C/CO", Chem.MolFromSmiles("OC/C=C\\CO"))
    _rec(
        "physics_gates",
        "GATE_01_STEREO_GUARD",
        "Block tetrahedral (R,R vs meso) and E/Z diastereomer cache cross-matching",
        "Both cross-matches rejected",
        f"tet_block={tet_block}, ez_block={ez_block}",
        tet_block and ez_block,
    )

    # 5b. Uncached disaccharide returns pending_external_qc with ln_gamma=None (zero synthetic estimation)
    old_vt = os.environ.get("VCW_VT2005_DIR")
    old_orca = os.environ.get("VCW_ORCACOSMO_DIR")
    with tempfile.TemporaryDirectory(prefix="vcw_exp5_empty_") as empty_d:
        try:
            os.environ["VCW_VT2005_DIR"] = str(VT2005_DIR_DEFAULT)
            os.environ["VCW_ORCACOSMO_DIR"] = empty_d
            s2._ORCACOSMO_DIR_CACHE.clear()
            tre_out = s2.evaluate_solvation_stage(
                [
                    {
                        "catalog_id": "TRE_1",
                        "chemical_name": "D-(+)-Trehalose",
                        "canonical_smiles": "OC[C@H]1O[C@H](O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O",
                    }
                ]
            )
            tre_rec = tre_out["records"][0]
            tre_honest = (
                tre_rec["status"] == "pending_external_qc"
                and tre_rec["ln_gamma_253k"] is None
                and tre_rec["ln_gamma_298k"] is None
                and "! DFT BP86 def2-TZVPD CPCM TightSCF" in tre_rec["orca_inp_content"]
            )
            _rec(
                "physics_gates",
                "GATE_02_NO_SYNTHETIC_LNGAMMA",
                "Uncached non-volatile disaccharide stays pending_external_qc with null ln(gamma) and valid ORCA deck",
                "status=pending_external_qc, ln_gamma=None",
                f"status={tre_rec['status']}, ln253={tre_rec['ln_gamma_253k']}",
                tre_honest,
            )

            # 5c. CPCM vs COSMO mismatch refused
            mm_dir = Path(empty_d) / "mm"
            mm_dir.mkdir(parents=True, exist_ok=True)
            (mm_dir / "H2O_cosmo.orcacosmo").write_bytes(
                (TUHH_ORCACOSMO_DIR / "H2O" / "COSMO_TZVPD" / "H2O_c000.orcacosmo").read_bytes()
            )
            cpcm_stage = Path(empty_d) / "cpcm_all"
            _populate_orca_dir(cpcm_stage)
            dmso_file = next(p for p in cpcm_stage.glob("*.orcacosmo") if "iazdpxiomuyvgz" in p.name.lower())
            (mm_dir / dmso_file.name).write_bytes(dmso_file.read_bytes())
            os.environ["VCW_VT2005_DIR"] = str(Path(empty_d) / "no_vt")
            os.environ["VCW_ORCACOSMO_DIR"] = str(mm_dir)
            s2._ORCACOSMO_DIR_CACHE.clear()
            mm_out = s2.evaluate_solvation_stage(
                [{"catalog_id": "PC_001", "chemical_name": "DMSO", "canonical_smiles": "CS(C)=O"}]
            )
            mm_blocked = mm_out["records"][0]["opencosmors"]["available"] is False
            _rec(
                "physics_gates",
                "GATE_03_QC_PAIRING_GUARD",
                "Refuse openCOSMO-RS calculation when CPCM solute is paired with COSMO water",
                "opencosmors.available=False",
                f"available={mm_out['records'][0]['opencosmors']['available']}",
                mm_blocked,
            )
        finally:
            if old_vt is None:
                os.environ.pop("VCW_VT2005_DIR", None)
            else:
                os.environ["VCW_VT2005_DIR"] = old_vt
            if old_orca is None:
                os.environ.pop("VCW_ORCACOSMO_DIR", None)
            else:
                os.environ["VCW_ORCACOSMO_DIR"] = old_orca
            s2._ORCACOSMO_DIR_CACHE.clear()

    # 5d. Literature plate without measured viability emits null viability across all 96 wells
    al_lit = run_active_learning_plate()
    all_null_viab = all(w["pred_viability_pct"] is None for w in al_lit["wells"]) and al_lit["viability_model_status"] == "no_viability_data"
    _rec(
        "physics_gates",
        "GATE_04_NO_FABRICATED_VIABILITY",
        "Stage 4 literature seed emits null pred_viability_pct across all 96 wells when viability is unmeasured",
        "96/96 null viability + no_viability_data",
        f"null_count={sum(1 for w in al_lit['wells'] if w['pred_viability_pct'] is None)}/96, status={al_lit['viability_model_status']}",
        all_null_viab,
    )

    # 5e. Out-of-range CWR returns None / unknown
    cwr_val, cwr_risk, _ = estimate_critical_warming_rate(
        {"penetrating_cpa_smiles": "CS(C)=O", "penetrating_cpa_pct": 25.0, "amide_modulator_smiles": "", "amide_modulator_pct": 0.0, "extracellular_sugar_smiles": "", "extracellular_sugar_pct": 0.0, "water_pct": 75.0}
    )
    _rec(
        "physics_gates",
        "GATE_05_CWR_RANGE_GATE",
        "Out-of-range DMSO 25 wt% returns null CWR instead of exponential extrapolation",
        "cwr=None, risk=unknown",
        f"cwr={cwr_val}, risk={cwr_risk}",
        cwr_val is None and cwr_risk == "unknown",
    )

    # 5f. Mass-balance guard rejects non-100 wt% formulation
    mass_rejected = False
    try:
        validate_mass_balance_wt_pct(
            {"penetrating_cpa_pct": 40.0, "amide_modulator_pct": 20.0, "extracellular_sugar_pct": 10.0, "water_pct": 40.0}
        )
    except ValueError:
        mass_rejected = True
    _rec(
        "physics_gates",
        "GATE_06_MASS_BALANCE",
        "Reject formulation summing to 110.0 wt% outside 100.0 \u00b1 0.1 wt%",
        "ValueError raised",
        f"raised={mass_rejected}",
        mass_rejected,
    )

    # 6. Cross-stage repeated-run SHA-256 determinism audit (3 repeats per stage)
    demo_csv = (VCW_DATA_DIR / "demo_vendor_catalog.csv").read_text(encoding="utf-8")
    stage_determinism: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="vcw_exp5_det_") as det_dir:
        orca_dir = Path(det_dir) / "orca_cpcm"
        _populate_orca_dir(orca_dir)

        old_vt2 = os.environ.get("VCW_VT2005_DIR")
        old_orca2 = os.environ.get("VCW_ORCACOSMO_DIR")
        try:
            os.environ["VCW_VT2005_DIR"] = str(VT2005_DIR_DEFAULT)
            os.environ["VCW_ORCACOSMO_DIR"] = str(orca_dir)
            s2._ORCACOSMO_DIR_CACHE.clear()

            # Stage 1 x3
            s1_hashes: list[str] = []
            s1_cands: list[dict[str, Any]] = []
            for _ in range(3):
                o1 = curate_catalog_csv(demo_csv)
                s1_cands = o1["candidates"]
                s1_hashes.append(sha256_canonical_json({"candidates": o1["candidates"], "quarantined": o1["quarantined"]}))
            stage_determinism.append(
                {"stage": "Stage 1 (RDKit curation)", "replicates": 3, "unique_hashes": len(set(s1_hashes)), "deterministic": len(set(s1_hashes)) == 1, "sha256": s1_hashes[0]}
            )

            # Stage 2 x3
            s2_hashes: list[str] = []
            s2_recs: list[dict[str, Any]] = []
            for _ in range(3):
                o2 = s2.evaluate_solvation_stage(s1_cands, temps_k=[298.15, 253.15])
                s2_recs = o2["records"]
                s2_hashes.append(sha256_canonical_json({"records": o2["records"], "ternary_cocktails": o2["ternary_cocktails"]}))
            stage_determinism.append(
                {"stage": "Stage 2 (COSMO-SAC + openCOSMO-RS)", "replicates": 3, "unique_hashes": len(set(s2_hashes)), "deterministic": len(set(s2_hashes)) == 1, "sha256": s2_hashes[0]}
            )

            # Stage 3 deterministic 3D conformers, rheology/Tg, topologies & lattice box x3
            s3_hashes: list[str] = []
            for _ in range(3):
                o3 = prepare_3d_solvation_stage(s1_cands[:4], run_gmx_solvate=False)
                o3_ck = simulate_cocktail_md_box(
                    penetrating_cpa_name="Dimethyl sulfoxide",
                    penetrating_cpa_smiles="CS(C)=O",
                    penetrating_cpa_pct=25.0,
                    amide_modulator_name="Formamide",
                    amide_modulator_smiles="NC=O",
                    amide_modulator_pct=15.0,
                    extracellular_sugar_name="D-(+)-Trehalose",
                    extracellular_sugar_smiles="OC[C@H]1O[C@H](O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O",
                    extracellular_sugar_pct=6.0,
                    water_pct=54.0,
                    run_gmx_md=False,
                )
                s3_hashes.append(sha256_canonical_json({"records": o3["records"], "cocktail_itp": o3_ck["itp_content"], "cocktail_tg": o3_ck["est_tg_c"]}))
            stage_determinism.append(
                {
                    "stage": "Stage 3 pre-MD (conformer/topology/rheology, gmx off)",
                    "replicates": 3,
                    "unique_hashes": len(set(s3_hashes)),
                    "deterministic": len(set(s3_hashes)) == 1,
                    "sha256": s3_hashes[0],
                }
            )

            # Stage 4 x3 (full 96-well plate + CV + Kleinhans 2P + CWR + CSV)
            s4_hashes: list[str] = []
            for _ in range(3):
                o4 = run_active_learning_plate(candidates=s1_cands, solvation_records=s2_recs)
                s4_hashes.append(sha256_canonical_json({"cv_metrics": o4["cv_metrics"], "wells": o4["wells"], "plate_csv": o4["plate_csv"]}))
            stage_determinism.append(
                {"stage": "Stage 4 (LightGBM 96-well plate + 2P + CWR)", "replicates": 3, "unique_hashes": len(set(s4_hashes)), "deterministic": len(set(s4_hashes)) == 1, "sha256": s4_hashes[0]}
            )
        finally:
            if old_vt2 is None:
                os.environ.pop("VCW_VT2005_DIR", None)
            else:
                os.environ["VCW_VT2005_DIR"] = old_vt2
            if old_orca2 is None:
                os.environ.pop("VCW_ORCACOSMO_DIR", None)
            else:
                os.environ["VCW_ORCACOSMO_DIR"] = old_orca2
            s2._ORCACOSMO_DIR_CACHE.clear()

    for sd in stage_determinism:
        _rec(
            "determinism",
            f"DET_{sd['stage'][:7].upper().replace(' ', '_')}",
            f"3 repeated runs of {sd['stage']} yield identical canonical SHA-256",
            "unique_hashes=1",
            f"unique_hashes={sd['unique_hashes']}, sha256={sd['sha256'][:12]}",
            sd["deterministic"],
        )

    passed_n = sum(1 for p in probes if p["passed"])
    payload = {
        "experiment": "exp5_security_determinism_audit",
        "total_probes": len(probes),
        "passed_probes": passed_n,
        "failed_probes": len(probes) - passed_n,
        "pass_rate": round(passed_n / max(len(probes), 1), 4),
        "stage_determinism": stage_determinism,
        "probes": probes,
    }

    write_json(RESULTS_DIR / "exp5_security_determinism_audit.json", payload)
    write_csv(RESULTS_DIR / "exp5_security_audit_probes.csv", list(probes[0].keys()), probes)
    write_csv(RESULTS_DIR / "exp5_stage_determinism.csv", list(stage_determinism[0].keys()), stage_determinism)
    return payload


if __name__ == "__main__":
    res = run_experiment_5()
    print(f"Exp 5 complete: {res['passed_probes']}/{res['total_probes']} security, physics-gate, and determinism probes passed.")
