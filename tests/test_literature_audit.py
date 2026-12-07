# Copyright 2026 Sujal Gupta
# SPDX-License-Identifier: AGPL-3.0-only (see LICENSE)

"""Independent audit of data/literature_vitrification.csv and Stage 4 honest active learning."""

from __future__ import annotations

import csv
import io
import math

import pytest

from tests.conftest import REPO_ROOT
from vcw.pipeline_al import (
    assess_well_domain,
    build_training_domain,
    load_literature_table,
    load_literature_vitrification_records,
    load_sample_96well_upload_csv,
    parse_formulation_csv,
    run_active_learning_plate,
)
from vcw.schemas import DataOrigin


def test_literature_csv_sources_dois_units_and_viability_provenance() -> None:
    lit_path = REPO_ROOT / "data" / "literature_vitrification.csv"
    assert lit_path.is_file()

    rows = list(csv.DictReader(io.StringIO(lit_path.read_text(encoding="utf-8"))))
    assert 12 <= len(rows) <= 60

    by_id: dict[str, dict[str, str]] = {}
    for idx, row in enumerate(rows, start=1):
        rid = (row.get("record_id") or f"ROW_{idx}").strip()
        by_id[rid] = row
        citation = (row.get("citation") or "").strip()
        doi = (row.get("doi") or "").strip()
        units = (row.get("units") or "").strip()
        source_note = (row.get("source_note") or "").strip()
        source_url = (row.get("source_url") or "").strip()

        assert len(citation) > 20, f"{rid} missing full citation"
        assert units != "", f"{rid} missing units column"
        assert source_note or source_url, f"{rid} must document source_note or source_url"
        if doi:
            assert doi.startswith("10."), f"{rid} has malformed DOI {doi!r}"

        # Hard honesty rule: viability must be blank OR accompanied by cell_type and assay
        viab_raw = (row.get("viability_pct") or "").strip()
        cell_type = (row.get("cell_type") or "").strip()
        assay = (row.get("assay") or "").strip()
        if viab_raw != "":
            viab_val = float(viab_raw)
            assert 0.0 <= viab_val <= 100.0
            assert cell_type != "" and assay != "", (
                f"{rid} reports viability_pct={viab_val} without both cell_type and assay"
            )

        # Rows marked in_wt_pct_model=true must sum to 100.0 +/- 0.1 wt%
        in_model = (row.get("in_wt_pct_model") or "true").strip().lower() not in {"false", "no", "0", "n"}
        if in_model:
            pen = float(row.get("penetrating_cpa_pct") or 0.0)
            am = float(row.get("amide_modulator_pct") or 0.0)
            sug = float(row.get("extracellular_sugar_pct") or 0.0)
            wat = float(row.get("water_pct") or 0.0)
            assert abs((pen + am + sug + wat) - 100.0) <= 0.1, f"{rid} violates wt% mass balance"

    # Spot-check > 8 independently web-verified rows across Hopkins 2012, Sampaio-Pinto 2021, and Ehrlich 2020
    # 1-3: Hopkins et al. Cryobiology 2012 (DOI 10.1016/j.cryobiol.2012.05.010, PMC3500404) Table 2 DMSO
    if "LIT_001" in by_id:
        assert by_id["LIT_001"]["doi"] == "10.1016/j.cryobiol.2012.05.010"
        assert float(by_id["LIT_001"]["penetrating_cpa_pct"]) == 39.0
        assert math.isclose(float(by_id["LIT_001"]["critical_cooling_rate_c_min"]), 17.7 * 60.0, rel_tol=1e-3)
    if "LIT_002" in by_id:
        assert float(by_id["LIT_002"]["penetrating_cpa_pct"]) == 37.0
        assert math.isclose(float(by_id["LIT_002"]["critical_cooling_rate_c_min"]), 35.8 * 60.0, rel_tol=1e-3)
    if "LIT_007" in by_id:
        assert float(by_id["LIT_007"]["penetrating_cpa_pct"]) == 27.0
        assert math.isclose(float(by_id["LIT_007"]["critical_cooling_rate_c_min"]), 784.0 * 60.0, rel_tol=1e-3)

    # 4-5: Hopkins et al. 2012 Table 2 Ethylene glycol & Table 1 Glycerol
    if "LIT_008" in by_id:
        assert float(by_id["LIT_008"]["penetrating_cpa_pct"]) == 42.0
        assert math.isclose(float(by_id["LIT_008"]["critical_cooling_rate_c_min"]), 17.7 * 60.0, rel_tol=1e-3)
    if "LIT_014" in by_id:
        assert float(by_id["LIT_014"]["penetrating_cpa_pct"]) == 48.0
        assert math.isclose(float(by_id["LIT_014"]["critical_cooling_rate_c_min"]), 2.3 * 60.0, rel_tol=1e-3)

    # 6-9: Sampaio-Pinto et al. Adv Mater 2021 (DOI 10.1002/adma.202008517) Table 1 cocktails
    by_formulation = {(r.get("formulation_name") or "").strip(): r for r in rows}
    if "DP6" in by_formulation:
        dp6 = by_formulation["DP6"]
        assert dp6["in_wt_pct_model"].strip().lower() == "false"
        assert float(dp6["tg_celsius"]) == -119.0
    if "VS55" in by_formulation:
        vs55 = by_formulation["VS55"]
        assert vs55["in_wt_pct_model"].strip().lower() == "false"
        assert float(vs55["tg_celsius"]) == -123.0
        assert float(vs55["critical_cooling_rate_c_min"]) == 2.5
    if "VS83" in by_formulation:
        vs83 = by_formulation["VS83"]
        assert "363.2" in vs83["composition_as_published"]
        assert float(vs83["tg_celsius"]) == -119.0

    # 10: Ehrlich et al. PLoS One 2020 (DOI 10.1371/journal.pone.0238941) M22
    ehrlich_rows = [r for r in rows if r.get("doi") == "10.1371/journal.pone.0238941"]
    assert len(ehrlich_rows) >= 1
    assert "22.3%" in ehrlich_rows[0]["composition_as_published"]
    assert "9.345" in ehrlich_rows[0]["composition_as_published"]

    table = load_literature_table()
    assert len(table) == len(rows)
    wt_records = load_literature_vitrification_records()
    assert len(wt_records) >= 10


def test_stage4_null_viability_on_literature_cv_gating_and_uploaded_plate() -> None:
    # 1. Literature seed has no viability measurements -> viability_model_status == "no_viability_data"
    lit_out = run_active_learning_plate(exploration_beta=1.2, viability_floor_pct=70.0)
    assert lit_out["data_source"] == "literature_measured"
    assert lit_out.get("n_training_rows", lit_out["training_rows_used"]) == lit_out["training_rows_used"]
    assert lit_out["viability_model_status"] == "no_viability_data"

    wells = lit_out["wells"]
    assert len(wells) == 96
    assert [w["well_id"] for w in wells] == [f"{r}{c}" for r in "ABCDEFGH" for c in range(1, 13)]

    unique_recipes = set()
    for w in wells:
        assert w["pred_viability_pct"] is None
        assert w["pred_cell_viability_pct"] is None
        assert w["meets_viability_floor"] is None
        assert w.get("data_origin") == "model_prediction"
        wt_sum = (
            w["penetrating_cpa_pct"]
            + w["amide_modulator_pct"]
            + w["extracellular_sugar_pct"]
            + w["water_pct"]
        )
        assert abs(wt_sum - 100.0) <= 0.1
        unique_recipes.add(w["recipe_id"])
    assert len(unique_recipes) == 96

    # 2. Small training set (< 20 rows) must report null CV metrics + reason rather than misleading AUC
    small_csv = "\n".join(
        [
            "well_id,penetrating_cpa_name,penetrating_cpa_pct,amide_modulator_name,amide_modulator_pct,extracellular_sugar_name,extracellular_sugar_pct,water_pct,state",
            "A1,DMSO,20.0,None,0.0,None,0.0,80.0,ice",
            "A2,DMSO,28.0,None,0.0,None,0.0,72.0,ice",
            "A3,DMSO,48.0,None,0.0,None,0.0,52.0,glass",
            "A4,Ethylene glycol,50.0,None,0.0,None,0.0,50.0,glass",
            "A5,Ethylene glycol,24.0,None,0.0,None,0.0,76.0,ice",
            "A6,Glycerol,52.0,None,0.0,None,0.0,48.0,glass",
        ]
    )
    small_out = run_active_learning_plate(uploaded_plate_csv=small_csv)
    assert small_out["training_rows_used"] == 6
    assert small_out["cv_metrics"]["oof_roc_auc"] is None
    assert small_out["cv_metrics"]["oof_brier"] is None
    cv_reason = small_out.get("cv_reason") or small_out["cv_metrics"].get("reason") or ""
    assert len(cv_reason) > 5

    # 3. Sample 24-well uploaded plate CSV carries illustrative note, masks 2 empty wells, and enables viability
    sample_csv = load_sample_96well_upload_csv()
    assert "illustrative" in sample_csv.lower() or "example" in sample_csv.lower()
    up_out = run_active_learning_plate(uploaded_plate_csv=sample_csv, viability_floor_pct=70.0)
    assert up_out["data_source"] == "uploaded_assay"
    assert up_out["empty_wells_masked"] == 2
    assert up_out["training_rows_used"] == 22
    assert up_out["viability_model_status"] != "no_viability_data"
    assert all(w["pred_viability_pct"] is not None for w in up_out["wells"])

    # 4. Mass balance violation still raises ValueError
    bad_csv = "\n".join(
        [
            "well_id,penetrating_cpa_name,penetrating_cpa_pct,amide_modulator_name,amide_modulator_pct,extracellular_sugar_name,extracellular_sugar_pct,water_pct,state",
            "A1,DMSO,25.0,None,0.0,None,0.0,70.0,ice",
            "A2,DMSO,48.0,None,0.0,None,0.0,52.0,glass",
            "A3,Ethylene glycol,50.0,None,0.0,None,0.0,50.0,glass",
            "A4,Propylene glycol,30.0,None,0.0,None,0.0,70.0,ice",
        ]
    )
    with pytest.raises(ValueError, match="Mass balance violation"):
        parse_formulation_csv(bad_csv, origin=DataOrigin.uploaded_assay)


def test_literature_parser_rejects_viability_without_cell_type_and_assay() -> None:
    unverified_viab_csv = "\n".join(
        [
            "record_id,penetrating_cpa_name,penetrating_cpa_pct,amide_modulator_name,amide_modulator_pct,extracellular_sugar_name,extracellular_sugar_pct,water_pct,units,state,viability_pct,cell_type,assay,citation",
            "BAD_1,DMSO,39.0,None,0.0,None,0.0,61.0,% w/w,glass,88.0,,,Hopkins et al. Cryobiology 2012",
        ]
    )
    with pytest.raises(ValueError, match="cell type and assay"):
        parse_formulation_csv(unverified_viab_csv, origin=DataOrigin.literature_measured)


def test_stage4_applicability_domain_flags_extrapolation_and_retains_in_domain_wells() -> None:
    lit_rows = load_literature_vitrification_records()
    domain = build_training_domain(lit_rows)

    # 1. Direct unit checks on binary training-range wells vs extrapolated wells
    in_range_dmso = {
        "penetrating_cpa_name": "Dimethyl sulfoxide",
        "penetrating_cpa_smiles": "CS(C)=O",
        "penetrating_cpa_pct": 35.0,
        "amide_modulator_name": "None",
        "amide_modulator_smiles": "",
        "amide_modulator_pct": 0.0,
        "extracellular_sugar_name": "None",
        "extracellular_sugar_smiles": "",
        "extracellular_sugar_pct": 0.0,
        "water_pct": 65.0,
    }
    ok_flag, ok_note = assess_well_domain(in_range_dmso, domain)
    assert ok_flag is True
    assert isinstance(ok_note, str) and len(ok_note.strip()) > 10

    out_of_range_dmso = dict(in_range_dmso, penetrating_cpa_pct=55.0, water_pct=45.0)
    oor_flag, oor_note = assess_well_domain(out_of_range_dmso, domain)
    assert oor_flag is False
    assert isinstance(oor_note, str) and "55.0" in oor_note

    unseen_amide_trehalose = {
        "penetrating_cpa_name": "Glycerol",
        "penetrating_cpa_smiles": "OCC(O)CO",
        "penetrating_cpa_pct": 24.5,
        "amide_modulator_name": "N-Methylformamide",
        "amide_modulator_smiles": "CNC=O",
        "amide_modulator_pct": 17.5,
        "extracellular_sugar_name": "D-(+)-Trehalose",
        "extracellular_sugar_smiles": "OC[C@H]1O[C@H](O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O",
        "extracellular_sugar_pct": 7.5,
        "water_pct": 50.5,
    }
    ext_flag, ext_note = assess_well_domain(unseen_amide_trehalose, domain)
    assert ext_flag is False
    assert isinstance(ext_note, str) and len(ext_note.strip()) > 10

    # 2. Full 96-well plate run on the literature seed
    lit_out = run_active_learning_plate(exploration_beta=1.2, viability_floor_pct=70.0)
    wells = lit_out["wells"]
    assert len(wells) == 96
    assert isinstance(lit_out.get("n_wells_in_domain"), int)
    assert 1 <= lit_out["n_wells_in_domain"] < 96
    assert isinstance(lit_out.get("domain_summary"), str) and len(lit_out["domain_summary"].strip()) > 15

    in_domain_wells = [w for w in wells if w["in_training_domain"] is True]
    extrapolated_wells = [w for w in wells if w["in_training_domain"] is False]
    assert len(in_domain_wells) == lit_out["n_wells_in_domain"]
    assert len(in_domain_wells) + len(extrapolated_wells) == 96

    # Every well containing N-methylformamide or trehalose must carry in_training_domain=False + non-empty note
    nmf_or_trehalose_wells = [
        w
        for w in wells
        if (w["amide_modulator_pct"] > 0.0 and "methylformamide" in w["amide_modulator_name"].lower())
        or (w["extracellular_sugar_pct"] > 0.0 and "trehalose" in w["extracellular_sugar_name"].lower())
    ]
    assert len(nmf_or_trehalose_wells) >= 10
    for w in nmf_or_trehalose_wells:
        assert w["in_training_domain"] is False, f"{w['well_id']} with NMF/trehalose marked in-domain"
        assert isinstance(w["domain_note"], str) and len(w["domain_note"].strip()) > 10

    # Every well marked in_training_domain=True must use only observed literature solutes within training bounds
    for w in in_domain_wells:
        assert isinstance(w["domain_note"], str) and len(w["domain_note"].strip()) > 10
        check_flag, _ = assess_well_domain(w, domain)
        assert check_flag is True


