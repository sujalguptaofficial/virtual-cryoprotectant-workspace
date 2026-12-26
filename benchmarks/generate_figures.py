# Copyright 2026 Sujal Gupta
# SPDX-License-Identifier: AGPL-3.0-only

"""Data-driven publication figure generator (300+ DPI PNG + vector PDF + ACS JCIM TOC graphic).

Every numeric value, curve, bar height, error bar, and annotation is read dynamically from
results/exp*.json and results/exp*.csv with zero hardcoded measurements and zero AI-generated imagery.
"""

from __future__ import annotations

import csv
import json
import math
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

from common import FIGURES_DIR, RESULTS_DIR, ensure_output_dirs

# Colorblind-safe Okabe-Ito / ColorBrewer diverging palette
C_GREEN = "#1B7837"
C_BLUE = "#2166AC"
C_AMBER = "#E69F00"
C_ORANGE = "#D95F02"
C_RED = "#B2182B"
C_SLATE = "#4D4D4D"
C_LIGHT = "#D9D9D9"
C_PURPLE = "#7570B3"


def _configure_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.6,
            "axes.titlesize": 8.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.5,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "grid.linewidth": 0.55,
            "grid.alpha": 0.35,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save_fig(fig: plt.Figure, stem: str, dpi: int = 300) -> list[str]:
    png_path = FIGURES_DIR / f"{stem}.png"
    pdf_path = FIGURES_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=dpi, facecolor="white")
    fig.savefig(pdf_path, dpi=dpi, facecolor="white")
    plt.close(fig)
    return [png_path.name, pdf_path.name]


def _load_json(filename: str) -> dict[str, Any]:
    return json.loads((RESULTS_DIR / filename).read_text(encoding="utf-8"))


def _load_csv(filename: str) -> list[dict[str, str]]:
    with (RESULTS_DIR / filename).open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def build_figure_1(exp1: dict[str, Any]) -> list[str]:
    """Figure 1: Stage 1 chemical safety ablation, 1,000-compound breakdown, and throughput scaling."""
    fig = plt.figure(figsize=(7.0, 5.6), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.08, wspace=0.06, hspace=0.08)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.05, 1.0], width_ratios=[1.12, 1.0])

    # Panel A: Rule-by-rule safety ablation on curated hazard challenge panel
    ax_a = fig.add_subplot(gs[0, :])
    ab = exp1["hazard_panel_ablation"]
    n_panel = exp1.get("hazard_panel_total_entries", ab[0].get("panel_total_entries", 29))
    short_labels = [
        "Naive MW/LogP",
        "MW/LogP +\nPAINS only",
        "+ Salt/Net-Charge/\nElement",
        "VCW 11 SMARTS\n(no dipolar norm)",
        "VCW Full Stage 1\n(11 SMARTS + Dipolar)",
    ]
    x = np.arange(len(ab))
    w = 0.34
    benign_pct = [100.0 * r["benign_retention_rate"] for r in ab]
    hazard_pct = [100.0 * r["hazard_block_rate"] for r in ab]

    b1 = ax_a.bar(x - w / 2, benign_pct, width=w, color=C_BLUE, edgecolor="white", linewidth=0.6, label="Benign CPA retention (%)")
    b2 = ax_a.bar(x + w / 2, hazard_pct, width=w, color=C_GREEN, edgecolor="white", linewidth=0.6, label="Hazard quarantine rate (%)")
    for rect, r in zip(b1, ab):
        ax_a.text(
            rect.get_x() + rect.get_width() / 2,
            rect.get_height() + 2.0,
            f"{r['benign_cpa_retained']}/{r['benign_cpa_total']}",
            ha="center",
            va="bottom",
            fontsize=6.8,
            color=C_BLUE,
            fontweight="bold",
        )
    for rect, r in zip(b2, ab):
        ax_a.text(
            rect.get_x() + rect.get_width() / 2,
            rect.get_height() + 2.0,
            f"{r['hazards_blocked']}/{r['hazards_total']}",
            ha="center",
            va="bottom",
            fontsize=6.8,
            color=C_GREEN,
            fontweight="bold",
        )
    for i, r in enumerate(ab):
        tag = "Dipolar DMSO OK" if r["dipolar_dmso_dedup_matched"] else "Dipolar DMSO fail"
        col = C_GREEN if r["dipolar_dmso_dedup_matched"] else C_RED
        ax_a.text(
            i,
            113.0,
            tag,
            ha="center",
            va="bottom",
            fontsize=6.0,
            color="white",
            bbox=dict(boxstyle="round,pad=0.22", fc=col, ec="none", alpha=0.90),
        )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(short_labels, fontsize=7.0)
    ax_a.set_ylim(0, 128)
    ax_a.set_yticks([0, 20, 40, 60, 80, 100])
    ax_a.set_ylabel("Rate (%)")
    ax_a.set_title(f"A. Stage 1 safety ablation ({n_panel}-entry panel)", loc="left", pad=12)
    ax_a.grid(axis="y", linestyle="--")
    ax_a.legend(loc="upper right", bbox_to_anchor=(1.0, 1.15), frameon=True, framealpha=0.95, ncol=2)

    # Panel B: 1,000-compound catalog curation breakdown
    ax_b = fig.add_subplot(gs[1, 0])
    bd = exp1["catalog_1000_breakdown"]
    rc = bd["reason_counts"]
    reactive_sum = sum(v for k, v in rc.items() if k.startswith("REACTIVE_") or k == "PAINS_ALERT")
    cats = [
        ("Outside CPA window", rc.get("OUTSIDE_CPA_WINDOW", 0), C_SLATE),
        ("Reactive electrophiles", reactive_sum, C_RED),
        ("Salts / mixtures", rc.get("SALT_OR_MIXTURE", 0), C_ORANGE),
        ("Duplicate structures", rc.get("DUPLICATE_STRUCTURE", 0), C_AMBER),
        ("Retained penetrating", bd["role_counts"].get("penetrating_solute", 0), C_GREEN),
        ("Retained extracellular", bd["role_counts"].get("extracellular_protectant", 0), C_BLUE),
        ("Invalid SMILES", rc.get("INVALID_SMILES", 0), "#8C510A"),
    ]
    cats.reverse()
    y_pos = np.arange(len(cats))
    vals = [c[1] for c in cats]
    cols = [c[2] for c in cats]
    ax_b.barh(y_pos, vals, color=cols, height=0.66, edgecolor="white")
    for yi, v in enumerate(vals):
        ax_b.text(v + 12, yi, f"{v}", va="center", ha="left", fontsize=6.9, fontweight="bold", color=C_SLATE)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([c[0] for c in cats], fontsize=6.9)
    ax_b.set_xlim(0, max(vals) * 1.20)
    ax_b.set_xlabel("Compound count (n = 1,000 catalog)")
    ax_b.set_title("B. 1,000-compound catalog disposition", loc="left")
    ax_b.grid(axis="x", linestyle="--")

    # Panel C: End-to-end deterministic throughput scaling (balanced fixed-seed catalog slices)
    ax_c = fig.add_subplot(gs[1, 1])
    tp = exp1["throughput_scaling"]
    n_rows = [r["n_rows"] for r in tp]
    mean_t = [r["mean_time_s"] for r in tp]
    std_t = [r["std_time_s"] for r in tp]
    rps = [r["rows_per_sec_mean"] for r in tp]
    lin_info = exp1.get("throughput_linear_scaling", {})

    ax_c.errorbar(
        n_rows,
        mean_t,
        yerr=std_t,
        fmt="o-",
        color=C_BLUE,
        linewidth=1.6,
        markersize=4.8,
        capsize=3,
        label="Mean runtime +/- SD (n=5)",
    )
    ann_offsets = {
        100: (14, -14, "left"),
        250: (0, 14, "center"),
        500: (-10, 14, "right"),
        1000: (-14, 12, "right"),
    }
    for nr, mt, rate in zip(n_rows, mean_t, rps):
        if nr in ann_offsets:
            dx, dy, ha = ann_offsets[nr]
            ax_c.annotate(
                f"{rate:.0f} rows/s",
                xy=(nr, mt),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=6.4,
                color=C_BLUE,
                ha=ha,
                fontweight="bold",
                arrowprops=dict(arrowstyle="-", lw=0.6, color=C_BLUE, alpha=0.7),
            )
    if "r2_linear" in lin_info:
        ax_c.text(
            0.97,
            0.06,
            f"O(N) slice fit: R^2 = {lin_info['r2_linear']:.4f}\nSlope = {lin_info['slope_ms_per_row']:.3f} ms/row",
            transform=ax_c.transAxes,
            ha="right",
            va="bottom",
            fontsize=6.2,
            color=C_SLATE,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_LIGHT, alpha=0.94),
        )
    ax_c.set_xlabel("Catalog size (rows)")
    ax_c.set_ylabel("Wall-clock curation time (s)")
    ax_c.set_title("C. Balanced throughput (n=5)", loc="left")
    ax_c.set_xlim(-30, max(n_rows) * 1.09)
    ax_c.set_ylim(-0.08, max(mean_t) * 1.28)
    ax_c.grid(True, linestyle="--")
    ax_c.legend(loc="upper left", frameon=True, framealpha=0.92)

    return _save_fig(fig, "Figure_1_Stage1_Curation_Safety_Throughput")


def build_figure_2(exp2: dict[str, Any]) -> list[str]:
    """Figure 2: Stage 2 continuum solvation head-to-head, ternary cocktails, sigma profiles, and QC mismatch error."""
    fig = plt.figure(figsize=(7.0, 6.3), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.08, wspace=0.08, hspace=0.08)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.05])

    # Panel A: Binary aqueous ln(gamma) at 253.15 K (COSMO-SAC vs ORCA 6.1.1 CPCM openCOSMORS24a)
    ax_a = fig.add_subplot(gs[0, 0])
    bin_rows = exp2["binary_solutes"]
    both_rows = [r for r in bin_rows if r["cosmo_sac_ln_gamma_253k"] is not None and r["opencosmors_cpcm_ln_gamma_253k"] is not None]
    orca_only = [r for r in bin_rows if r["cosmo_sac_ln_gamma_253k"] is None and r["opencosmors_cpcm_ln_gamma_253k"] is not None]

    xs = [r["cosmo_sac_ln_gamma_253k"] for r in both_rows]
    ys = [r["opencosmors_cpcm_ln_gamma_253k"] for r in both_rows]
    lo = min(min(xs), min(ys)) - 0.35
    hi = max(max(xs), max(ys)) + 0.35
    ax_a.plot([lo, hi], [lo, hi], "--", color=C_SLATE, linewidth=1.0)
    ax_a.scatter(xs, ys, s=34, color=C_BLUE, edgecolor="white", linewidth=0.5, zorder=3)

    label_targets = {
        "Dimethyl sulfoxide": (-1.15, -2.75, "left"),
        "Sulfolane": (0.88, 0.42, "left"),
        "Formamide": (-1.15, -0.05, "right"),
        "Glycerol": (0.75, -0.55, "left"),
        "N,N-Dimethylacetamide": (-1.15, -2.25, "left"),
    }
    for r in both_rows:
        nm = r["chemical_name"]
        if nm in label_targets:
            tx, ty, ha = label_targets[nm]
            short = "DMSO" if nm == "Dimethyl sulfoxide" else ("DMAc" if nm == "N,N-Dimethylacetamide" else nm)
            ax_a.annotate(
                short,
                xy=(r["cosmo_sac_ln_gamma_253k"], r["opencosmors_cpcm_ln_gamma_253k"]),
                xytext=(tx, ty),
                ha=ha,
                fontsize=6.3,
                color=C_SLATE,
                arrowprops=dict(arrowstyle="-", lw=0.6, color=C_SLATE),
            )

    st = exp2["binary_head_to_head_stats"]["ln_gamma_253k"]
    stats_box = (
        f"r = {st['pearson_r']:.3f}, rho = {st['spearman_rho']:.3f}\n"
        f"MAE = {st['mae']:.3f}, RMSE = {st['rmse']:.3f}\n"
        f"ORCA-only sugars/ether: n = {len(orca_only)}"
    )
    ax_a.text(
        0.04,
        0.96,
        stats_box,
        transform=ax_a.transAxes,
        va="top",
        ha="left",
        fontsize=6.4,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=C_LIGHT, alpha=0.95),
    )
    ax_a.set_xlim(lo, hi)
    ax_a.set_ylim(lo, hi)
    ax_a.set_xlabel("COSMO-SAC (VT-2005 / UD-2017) ln(gamma)")
    ax_a.set_ylabel("openCOSMORS24a (ORCA CPCM) ln(gamma)")
    ax_a.set_title("A. Binary aqueous solvation (253.15 K)", loc="left")
    ax_a.grid(True, linestyle="--")

    # Panel B: 50 wt% ternary CPA + amide + water excess Gibbs energy G^E/RT at 253.15 K
    ax_b = fig.add_subplot(gs[0, 1])
    tern_ov = [t for t in exp2["ternary_cocktails"] if t["sac_ge_rt_253k"] is not None and t["orca_cpcm_ge_rt_253k"] is not None]
    tx = [t["sac_ge_rt_253k"] for t in tern_ov]
    ty = [t["orca_cpcm_ge_rt_253k"] for t in tern_ov]
    taw = [t["orca_cpcm_water_activity_253k"] for t in tern_ov]
    tlo = min(min(tx), min(ty)) - 0.04
    thi = max(max(tx), max(ty)) + 0.04
    ax_b.plot([tlo, thi], [tlo, thi], "--", color=C_SLATE, linewidth=1.0)
    sc = ax_b.scatter(tx, ty, c=taw, cmap="viridis", s=25, edgecolor="white", linewidth=0.5, zorder=3)
    cb = fig.colorbar(sc, ax=ax_b, pad=0.02, aspect=24)
    cb.set_label("Water activity a_w (253.15 K)", fontsize=6.6)
    cb.ax.tick_params(labelsize=6.3)

    tst = exp2["ternary_head_to_head_stats_253k"]["excess_gibbs_ge_rt_253k"]
    awst = exp2["ternary_head_to_head_stats_253k"]["water_activity_253k"]
    ax_b.text(
        0.04,
        0.96,
        f"n = {tst['n']} ternary pairs (30/20/50 wt%)\n"
        f"G^E/RT: r = {tst['pearson_r']:.3f}, MAE = {tst['mae']:.3f}\n"
        f"a_w: r = {awst['pearson_r']:.3f}, MAE = {awst['mae']:.3f}",
        transform=ax_b.transAxes,
        va="top",
        ha="left",
        fontsize=6.3,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=C_LIGHT, alpha=0.95),
    )
    ax_b.set_xlim(tlo, thi)
    ax_b.set_ylim(tlo, thi)
    ax_b.set_xlabel("COSMO-SAC ternary G^E / RT (253.15 K)")
    ax_b.set_ylabel("openCOSMORS24a CPCM G^E / RT")
    ax_b.set_title("B. Ternary 50 wt% CPA-amide-water", loc="left")
    ax_b.grid(True, linestyle="--")

    # Panel C: Screening-charge sigma profiles P(sigma)
    ax_c = fig.add_subplot(gs[1, 0])
    sp = exp2["sigma_profiles_featured"]
    grid = np.array(sp["sigma_grid"], dtype=float)
    ax_c.axvspan(-0.025, -0.010, color="#FEE0D2", alpha=0.38, label="HBD area (< -0.010)")
    ax_c.axvspan(0.010, 0.025, color="#DEEBF7", alpha=0.45, label="HBA area (> +0.010)")
    ax_c.axvline(-0.0084, color=C_RED, linestyle=":", linewidth=0.8, label="sigma_hb (+/-0.0084)")
    ax_c.axvline(0.0084, color=C_BLUE, linestyle=":", linewidth=0.8)

    curves = [
        ("Water (VT-2005)", sp["water_vt2005"], C_SLATE, "--", 1.25),
        ("DMSO (VT-2005)", sp["solutes"]["Dimethyl sulfoxide"]["cosmo_sac_sigma_profile"], C_GREEN, "-", 1.55),
        ("Formamide (VT-2005)", sp["solutes"]["Formamide"]["cosmo_sac_sigma_profile"], C_ORANGE, "-", 1.35),
        ("Trehalose (ORCA CPCM)", sp["solutes"]["D-(+)-Trehalose"]["orca_cpcm_sigma_profile"], C_BLUE, "-", 1.65),
    ]
    for lbl, prof, col, ls, lw in curves:
        if prof is not None:
            arr = np.array(prof, dtype=float)
            norm = 100.0 * arr / max(float(arr.sum()), 1e-9)
            ax_c.plot(grid, norm, label=lbl, color=col, linestyle=ls, linewidth=lw)

    ax_c.set_xlim(-0.023, 0.023)
    ax_c.set_ylim(0, 13.5)
    ax_c.set_xlabel("Screening charge density sigma (e / A^2)")
    ax_c.set_ylabel("Normalized surface area P(sigma) (%)")
    ax_c.set_title("C. Quantum surface profiles P(sigma)", loc="left")
    ax_c.grid(True, linestyle="--")
    leg_c = ax_c.legend(loc="upper right", fontsize=5.8, frameon=True, framealpha=0.97)
    leg_c.set_zorder(10)

    # Panel D: Error prevented by strict CPCM vs COSMO QC-level pairing guard
    ax_d = fig.add_subplot(gs[1, 1])
    qcm = exp2["qc_level_mismatch_audit"]
    qrows = sorted(qcm["rows"], key=lambda r: r["error_253k"])
    top_q = qrows[:12]
    top_q.reverse()
    y_q = np.arange(len(top_q))
    errs = [r["error_253k"] for r in top_q]
    q_cols = [C_RED if r["sign_inversion_253k"] else C_AMBER for r in top_q]
    short_names = [
        r["chemical_name"]
        .replace("Dimethyl sulfoxide", "DMSO")
        .replace("N,N-Dimethylacetamide", "DMAc")
        .replace("N,N-Dimethylformamide", "DMF")
        .replace("N-Methyl-2-pyrrolidone", "NMP")
        .replace("3-Methoxy-1,2-propanediol", "3-MPD")
        .replace("D-(+)-Trehalose", "Trehalose")
        .replace("Diethylene glycol", "DEG")
        .replace("Triethylene glycol", "TEG")
        for r in top_q
    ]
    ax_d.barh(y_q, errs, color=q_cols, height=0.66, edgecolor="white")
    ax_d.axvline(0.0, color=C_SLATE, linewidth=0.8)
    ax_d.set_yticks(y_q)
    ax_d.set_yticklabels(short_names, fontsize=6.5)
    ax_d.set_ylim(-2.1, len(top_q) - 0.3)
    ax_d.set_xlabel("Mismatched - Paired ln(gamma, 253.15 K)")
    ax_d.set_title("D. CPCM/COSMO mismatch error prevented", loc="left")
    ax_d.grid(axis="x", linestyle="--")

    leg_patches = [
        mpatches.Patch(color=C_RED, label=f"Sign inversion ({qcm['sign_inversions_at_253k']}/{qcm['n_solutes_tested']})"),
        mpatches.Patch(color=C_AMBER, label=f"Systematic bias (MAE={qcm['mae_253k']:.3f})"),
    ]
    ax_d.legend(handles=leg_patches, loc="lower left", fontsize=6.1, frameon=True, framealpha=0.95)

    return _save_fig(fig, "Figure_2_Stage2_Continuum_Solvation")


def build_figure_3(exp3: dict[str, Any]) -> list[str]:
    """Figure 3: Stage 3 Gordon-Taylor Tg, sub-zero VFT rheology, single-solute PME EM, and cocktail MD packing."""
    fig = plt.figure(figsize=(7.0, 6.2), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.08, wspace=0.08, hspace=0.08)
    gs = GridSpec(2, 2, figure=fig)

    # Panel A: Experimental vs VCW Gordon-Taylor Tg vs Naive Linear Tg (separating in-sample trehalose from 4 OOS cocktails)
    ax_a = fig.add_subplot(gs[0, 0])
    tg_rows = [r for r in exp3["literature_rheology_tg_benchmarks"] if r["lit_tg_c"] is not None and r["formulation"] != "Pure supercooled water"]
    labels_a = []
    for r in tg_rows:
        fm = r["formulation"]
        if "Trehalose 40" in fm:
            labels_a.append("Tre 40%*")
        elif "Trehalose 80" in fm:
            labels_a.append("Tre 80%*")
        elif fm.startswith("DP6"):
            labels_a.append("DP6")
        elif fm.startswith("VS4"):
            labels_a.append("VS4")
        elif fm.startswith("VS55"):
            labels_a.append("VS55")
        elif fm.startswith("M22"):
            labels_a.append("M22 core")
        else:
            labels_a.append(fm[:10])
    x_a = np.arange(len(tg_rows))
    w = 0.26
    tgs = exp3["tg_benchmark_summary"]
    ax_a.bar(x_a - w, [r["lit_tg_c"] for r in tg_rows], width=w, color=C_SLATE, label="Literature Tg (*in-sample)")
    ax_a.bar(
        x_a,
        [r["vcw_gt_tg_c"] for r in tg_rows],
        width=w,
        color=C_GREEN,
        label=f"VCW GT (OOS {tgs['out_of_sample_cocktails_gt_mae_c']:.2f} C; all {tgs['vcw_gt_mae_c']:.2f} C)",
    )
    ax_a.bar(
        x_a + w,
        [r["naive_linear_tg_c"] for r in tg_rows],
        width=w,
        color=C_RED,
        label=f"Linear (OOS {tgs['out_of_sample_cocktails_linear_mae_c']:.2f} C; all {tgs['naive_linear_mae_c']:.2f} C)",
    )
    ax_a.axhline(0.0, color=C_SLATE, linewidth=0.7)
    ax_a.axvline(1.5, color=C_LIGHT, linestyle="--", linewidth=0.9)
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(labels_a, fontsize=6.5)
    ax_a.set_ylim(-142, 78)
    ax_a.set_ylabel("Glass transition temperature Tg (deg C)")
    ax_a.set_title("A. Gordon-Taylor Tg (*in-sample vs 4 OOS)", loc="left")
    ax_a.grid(axis="y", linestyle="--")
    ax_a.legend(loc="upper right", fontsize=5.3, frameon=True, framealpha=0.94)

    # Panel B: Sub-zero (253.15 K) vs 298.15 K viscosity sweeps (VCW VFT vs Arrhenius)
    ax_b = fig.add_subplot(gs[0, 1])
    sweeps = exp3["binary_rheology_sweeps"]
    for sol_name, col, mk in (
        ("Glycerol", C_BLUE, "o"),
        ("Dimethyl sulfoxide", C_GREEN, "s"),
        ("D-(+)-Trehalose", C_ORANGE, "^"),
    ):
        sub = [r for r in sweeps if r["solute_name"] == sol_name]
        wt = [r["solute_wt_pct"] for r in sub]
        vft = [r["vcw_vft_eta_253k_mpas"] for r in sub]
        arr = [r["arrhenius_eta_253k_mpas"] for r in sub]
        short = "DMSO" if sol_name == "Dimethyl sulfoxide" else ("Trehalose" if "Trehalose" in sol_name else sol_name)
        ax_b.plot(wt, vft, f"{mk}-", color=col, linewidth=1.6, markersize=4, label=f"{short} VFT (-20 C)")
        ax_b.plot(wt, arr, "--", color=col, linewidth=1.0, alpha=0.75, label=f"{short} Arrhenius")
    water_row = next(r for r in exp3["literature_rheology_tg_benchmarks"] if r["lit_eta_253k_mpas"] is not None)
    water_lit_253 = float(water_row["lit_eta_253k_mpas"])
    ax_b.scatter([0.0], [water_lit_253], s=42, color=C_RED, zorder=5, label=f"Water exp. -20 C ({water_lit_253:.2f})")
    ax_b.set_yscale("log")
    ax_b.set_xlabel("Aqueous solute concentration (wt%)")
    ax_b.set_ylabel("Dynamic viscosity at -20 C (mPa.s)")
    ax_b.set_title("B. Sub-zero VFT vs Arrhenius viscosity", loc="left")
    ax_b.grid(True, which="both", linestyle="--", alpha=0.35)
    ax_b.legend(loc="upper left", fontsize=5.7, ncol=1, frameon=True, framealpha=0.92)

    # Panel C: Live GROMACS TIP4P/Ice single-solute PME EM real-space solute-water E_SR
    ax_c = fig.add_subplot(gs[1, 0])
    s3_rows = sorted(exp3["single_solute_gromacs_em"], key=lambda r: r["gmx_solute_water_sr_kj_mol"])
    y_c = np.arange(len(s3_rows))
    coul = [abs(float(r["gmx_solute_water_coul_kj_mol"])) for r in s3_rows]
    lj = [abs(float(r["gmx_solute_water_lj_kj_mol"])) for r in s3_rows]
    names_c = [r["chemical_name"].replace("Dimethyl sulfoxide", "DMSO").replace("D-(+)-Trehalose", "Trehalose") for r in s3_rows]
    ax_c.barh(y_c, coul, color=C_BLUE, height=0.62, label="|Coul-SR| (kJ/mol)")
    ax_c.barh(y_c, lj, left=coul, color=C_AMBER, height=0.62, label="|LJ-SR| (kJ/mol)")
    for yi, (c_v, l_v, r) in enumerate(zip(coul, lj, s3_rows)):
        ax_c.text(c_v + l_v + 4.0, yi, f"C={r['hbond_contacts_2p9a']}", va="center", ha="left", fontsize=6.4, color=C_SLATE)
    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels(names_c, fontsize=6.8)
    ax_c.set_xlim(0, max(c + l for c, l in zip(coul, lj)) * 1.28)
    ax_c.set_xlabel("EM-snapshot solute-water |E_SR| (kJ/mol)")
    ax_c.set_title("C. Live GROMACS single-solute PME EM", loc="left")
    ax_c.grid(axis="x", linestyle="--")
    ax_c.legend(loc="upper right", fontsize=6.2, frameon=True, framealpha=0.94)

    # Panel D: Concentrated 253.15 K cocktail box packing parity (target vs packed wt%)
    ax_d = fig.add_subplot(gs[1, 1])
    pk = exp3["cocktail_stoichiometry_detail"]
    ck_colors = {
        "CK_DMSO_FORM_TRE": C_GREEN,
        "CK_EG_FORM_SUC": C_BLUE,
        "CK_PG_ACET": C_ORANGE,
        "CK_GLY_40": C_PURPLE,
    }
    ck_labels = {
        "CK_DMSO_FORM_TRE": "DMSO/Form/Tre",
        "CK_EG_FORM_SUC": "EG/Form/Suc",
        "CK_PG_ACET": "PG/Acetamide",
        "CK_GLY_40": "Glycerol 40%",
    }
    ax_d.plot([0, 65], [0, 65], "--", color=C_SLATE, linewidth=1.0, label="Exact stoichiometry")
    for cid, col in ck_colors.items():
        sub = [p for p in pk if p["cocktail_id"] == cid]
        ax_d.scatter(
            [p["target_wt_pct"] for p in sub],
            [p["packed_wt_pct"] for p in sub],
            s=40,
            color=col,
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
            label=ck_labels[cid],
        )
    rep = exp3["cocktail_reproducibility"]
    max_pk_err = max(p["abs_err_wt_pct"] for p in pk)
    n_boxes = len(exp3["cocktail_gromacs_253k"])
    traj_rows = exp3.get("cocktail_density_trajectory", [])
    traj_span = (
        f"4 indep. NPT boxes: {traj_rows[0]['npt_duration_ps']:.1f}-{traj_rows[-1]['npt_duration_ps']:.1f} ps"
        if traj_rows
        else ""
    )
    info_lines = [
        f"{n_boxes} live 253.15 K boxes (all EM conv.)",
        f"Max packing error: {max_pk_err:.1f} wt%",
        f"Repro (n={rep['n_replicates']}): {rep['density_mean_kg_m3']:.1f} +/- {rep['density_std_kg_m3']:.2f} kg/m^3",
        f"Runtime: {rep['wall_time_mean_s']:.2f} +/- {rep['wall_time_std_s']:.2f} s",
    ]
    if traj_span:
        info_lines.append(traj_span)
    ax_d.text(
        0.04,
        0.96,
        "\n".join(info_lines),
        transform=ax_d.transAxes,
        va="top",
        ha="left",
        fontsize=5.9,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=C_LIGHT, alpha=0.95),
    )
    ax_d.set_xlim(0, 65)
    ax_d.set_ylim(0, 65)
    ax_d.set_xlabel("Target component mass fraction (wt%)")
    ax_d.set_ylabel("Packed GROMACS box mass fraction (wt%)")
    ax_d.set_title("D. 253.15 K cocktail stoichiometry", loc="left")
    ax_d.grid(True, linestyle="--")
    ax_d.legend(loc="lower right", fontsize=5.9, frameon=True, framealpha=0.92)

    return _save_fig(fig, "Figure_3_Stage3_Rheology_Tg_GROMACS")


def build_figure_4(exp4: dict[str, Any]) -> list[str]:
    """Figure 4: Leak-free nested-CV surrogate head-to-head, monotonicity audit, and retrospective active learning."""
    fig = plt.figure(figsize=(7.0, 6.2), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.08, wspace=0.08, hspace=0.08)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.15, 1.0])

    hop_models = exp4["surrogate_benchmarks"]["hopkins2012_cwr_benchmark"]["models"]
    short_m = {
        "vcw_monotone_lgbm_default": "VCW Monotone LGBM",
        "vcw_monotone_lgbm_tuned": "VCW Monotone LGBM (tuned)",
        "lgbm_unconstrained_ablation": "Unconstrained LGBM",
        "lr_2feat_vcw_baseline": "LogReg (VCW 2-feat)",
        "lr_full_tuned": "LogReg (full, tuned)",
        "closed_form_rbf_krr_tuned": "RBF-Kernel Ridge (tuned)",
        "random_forest_tuned": "Random Forest (tuned)",
        "gradient_boosting_tuned": "Grad. Boosting (tuned)",
        "svc_rbf_tuned": "SVC RBF (tuned)",
        "mlp_tuned": "MLP (tuned)",
    }

    # Panel A: Grouped nested-CV ROC-AUC with 95% bootstrap CI
    ax_a = fig.add_subplot(gs[0, 0])
    sorted_m = sorted(hop_models, key=lambda m: m["oof_roc_auc"])
    y_a = np.arange(len(sorted_m))
    aucs = [m["oof_roc_auc"] for m in sorted_m]
    err_lo = [max(0.0, m["oof_roc_auc"] - m["roc_auc_ci95_lo"]) for m in sorted_m]
    err_hi = [max(0.0, m["roc_auc_ci95_hi"] - m["oof_roc_auc"]) for m in sorted_m]
    cols_a = [
        C_GREEN if "vcw_monotone" in m["model_key"] else (C_BLUE if m["model_key"] in {"closed_form_rbf_krr_tuned", "lr_2feat_vcw_baseline", "lr_full_tuned"} else C_ORANGE)
        for m in sorted_m
    ]
    ax_a.barh(y_a, aucs, color=cols_a, height=0.66, alpha=0.88, edgecolor="white")
    ax_a.errorbar(aucs, y_a, xerr=[err_lo, err_hi], fmt="none", ecolor=C_SLATE, elinewidth=0.9, capsize=2.2)
    for yi, m in enumerate(sorted_m):
        ax_a.text(min(1.015, m["roc_auc_ci95_hi"] + 0.012), yi, f"{m['oof_roc_auc']:.3f}", va="center", ha="left", fontsize=6.3, color=C_SLATE)
    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels([short_m[m["model_key"]] for m in sorted_m], fontsize=6.4)
    ax_a.set_xlim(0.5, 1.13)
    ax_a.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax_a.set_xlabel("Grouped OOF ROC-AUC (95% bootstrap CI)")
    ax_a.set_title("A. Hopkins 2012 nested-CV ROC-AUC", loc="left")
    ax_a.grid(axis="x", linestyle="--")

    # Panel B: OOF Brier Score vs Physical Monotonicity Violation Rate (fold-averaged)
    ax_b = fig.add_subplot(gs[0, 1])
    briers = [m["oof_brier"] for m in hop_models]
    mviols = [100.0 * m["monotonicity_violation_rate"] for m in hop_models]
    for m in hop_models:
        brier = m["oof_brier"]
        mviol = 100.0 * m["monotonicity_violation_rate"]
        is_vcw = "vcw_monotone" in m["model_key"]
        col = C_GREEN if is_vcw else (C_RED if mviol > 10.0 else C_BLUE)
        mk = "D" if is_vcw else ("s" if mviol <= 1e-6 else "o")
        ax_b.scatter([brier], [mviol], s=56 if is_vcw else 38, color=col, marker=mk, edgecolor="white", linewidth=0.5, zorder=4)
    # Non-crossing radial fan layout: left side fans upward, right side fans monotonically from y=0.04 to y=0.90
    max_br = max(briers) if briers else 0.05
    max_mv = max(mviols) if mviols else 50.0
    x_hi = max(max_br * 1.85, 0.082)
    y_hi = max(max_mv * 1.20, 24.0)
    label_frac_pos = {
        "gradient_boosting_tuned": (0.02, 0.19, "left"),
        "lr_full_tuned": (0.04, 0.41, "left"),
        "closed_form_rbf_krr_tuned": (0.04, 0.65, "left"),
        "mlp_tuned": (0.44, 0.56, "center"),
        "lr_2feat_vcw_baseline": (0.97, 0.03, "right"),
        "vcw_monotone_lgbm_default": (0.97, 0.17, "right"),
        "lgbm_unconstrained_ablation": (0.97, 0.35, "right"),
        "random_forest_tuned": (0.95, 0.61, "right"),
        "svc_rbf_tuned": (0.56, 0.88, "left"),
    }
    for m in hop_models:
        if m["model_key"] in label_frac_pos:
            fx, fy, ha = label_frac_pos[m["model_key"]]
            ax_b.annotate(
                short_m[m["model_key"]].replace(" (tuned)", ""),
                xy=(m["oof_brier"], 100.0 * m["monotonicity_violation_rate"]),
                xytext=(fx * x_hi, fy * y_hi),
                ha=ha,
                fontsize=5.5,
                color=C_SLATE,
                arrowprops=dict(arrowstyle="-", lw=0.6, color=C_SLATE, alpha=0.8),
            )
    ax_b.axhline(0.0, color=C_GREEN, linestyle=":", linewidth=0.9)
    ax_b.set_xlim(-0.004, x_hi)
    ax_b.set_ylim(-3.5, y_hi)
    ax_b.set_xlabel("Grouped OOF Brier score (lower is better)")
    ax_b.set_ylabel("Fold-mean monotonicity violations (%)")
    ax_b.set_title("B. Calibration vs monotonicity", loc="left")
    ax_b.grid(True, linestyle="--")

    # Panel C: Group-disjoint retrospective active learning cumulative stable-glass hits (20 seeds)
    ax_c = fig.add_subplot(gs[1, 0])
    traj = exp4["active_learning_simulation"]["trajectories"]
    pol_style = [
        ("vcw_ucb_solvation_l2", "VCW (UCB + Solv + L2)", C_GREEN, "o-", 1.85),
        ("vcw_production_tiered", "VCW Prod. (Tiered)", "#009E73", "P-", 1.55),
        ("ucb_only", "UCB only", C_PURPLE, "v--", 1.35),
        ("pure_greedy", "Pure Greedy", C_BLUE, "s--", 1.3),
        ("pure_uncertainty", "Pure Uncertainty", C_ORANGE, "^-.", 1.3),
        ("random", "Random", C_SLATE, "d:", 1.2),
    ]
    for pkey, plbl, pcol, pfmt, plw in pol_style:
        sub = [t for t in traj if t["policy"] == pkey]
        if not sub:
            continue
        nl = np.array([t["n_labeled"] for t in sub], dtype=float)
        ym = np.array([t["cum_stable_glass_mean"] for t in sub], dtype=float)
        yse = np.array([t["cum_stable_glass_se"] for t in sub], dtype=float)
        ax_c.plot(nl, ym, pfmt, color=pcol, linewidth=plw, markersize=4.0, label=plbl)
        ax_c.fill_between(nl, ym - yse, ym + yse, color=pcol, alpha=0.10)
    ax_c.set_xticks([6, 10, 14, 18, 22])
    ax_c.set_xlabel("Cumulative labeled formulations (wells)")
    ax_c.set_ylabel("Stable-glass hits (CWR <= 60k C/min)")
    ax_c.set_title("C. Group-disjoint AL stable-glass hits", loc="left")
    ax_c.grid(True, linestyle="--")
    ax_c.legend(loc="upper left", fontsize=5.2, frameon=True, framealpha=0.92)

    # Panel D: Feature-space nearest-neighbor coverage across group-disjoint AL rounds (20 seeds)
    ax_d = fig.add_subplot(gs[1, 1])
    for pkey, plbl, pcol, pfmt, plw in pol_style:
        sub = [t for t in traj if t["policy"] == pkey]
        if not sub:
            continue
        nl = np.array([t["n_labeled"] for t in sub], dtype=float)
        cm = np.array([t["coverage_nn_dist_mean"] for t in sub], dtype=float)
        cse = np.array([t["coverage_nn_dist_se"] for t in sub], dtype=float)
        ax_d.plot(nl, cm, pfmt, color=pcol, linewidth=plw, markersize=4.0, label=plbl)
        ax_d.fill_between(nl, cm - cse, cm + cse, color=pcol, alpha=0.10)
    ax_d.set_xticks([6, 10, 14, 18, 22])
    ax_d.set_xlabel("Cumulative labeled formulations (wells)")
    ax_d.set_ylabel("Unlabeled + test NN dist (lower = better)")
    ax_d.set_title("D. Feature-space coverage (20 seeds)", loc="left")
    ax_d.grid(True, linestyle="--")
    ax_d.legend(loc="upper right", fontsize=5.2, frameon=True, framealpha=0.92)

    return _save_fig(fig, "Figure_4_Stage4_Surrogates_ActiveLearning")


def build_figure_5(exp4: dict[str, Any]) -> list[str]:
    """Figure 5: Hopkins 2012 CWR parity and implicit Kleinhans 2P ODE convergence and speedup."""
    fig = plt.figure(figsize=(7.0, 3.2), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.06, wspace=0.08, hspace=0.06)
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.08, 1.0, 1.0])

    # Panel A: Hopkins 2012 Table 1 CWR observed vs predicted
    ax_a = fig.add_subplot(gs[0, 0])
    cwr = exp4["hopkins_cwr_audit"]
    sol_cols = {
        "DMSO": C_GREEN,
        "Ethylene glycol": C_BLUE,
        "Glycerol": C_ORANGE,
        "PEG 200": C_AMBER,
        "Sucrose": C_PURPLE,
    }
    x_all = [r["obs_cwr_c_min"] for r in cwr["rows"]]
    y_all = [r["pred_cwr_c_min"] for r in cwr["rows"]]
    lo, hi = min(min(x_all), min(y_all)) * 0.5, max(max(x_all), max(y_all)) * 2.0
    grid_line = np.logspace(math.log10(lo), math.log10(hi), 100)
    ax_a.fill_between(grid_line, grid_line / 2.0, grid_line * 2.0, color=C_LIGHT, alpha=0.45, label="2x error band")
    ax_a.plot(grid_line, grid_line, "--", color=C_SLATE, linewidth=1.0)
    for sol_k, col in sol_cols.items():
        sub = [r for r in cwr["rows"] if r["solute_name"] == sol_k]
        ax_a.scatter(
            [r["obs_cwr_c_min"] for r in sub],
            [r["pred_cwr_c_min"] for r in sub],
            s=30,
            color=col,
            edgecolor="white",
            linewidth=0.5,
            zorder=4,
            label=sol_k,
        )
    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlim(lo, hi)
    ax_a.set_ylim(lo, hi)
    ax_a.text(
        0.04,
        0.96,
        f"OLS R^2 = {cwr['overall_r2_log10']:.4f} (in-sample)\n"
        f"LOO-CV R^2 = {cwr['loo_cv_r2_log10']:.4f} (max {cwr['loo_cv_max_error_ratio']:.2f}x)\n"
        f"OOR gate: {cwr['out_of_range_gating_passed']}/{cwr['out_of_range_gating_total']}",
        transform=ax_a.transAxes,
        va="top",
        ha="left",
        fontsize=5.6,
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=C_LIGHT, alpha=0.95),
    )
    ax_a.set_xlabel("Observed CWR (deg C/min)")
    ax_a.set_ylabel("Predicted CWR (deg C/min)")
    ax_a.set_title(f"A. Hopkins 2012 CWR (n={cwr['n_measured_rows']})", loc="left")
    ax_a.grid(True, which="both", linestyle="--", alpha=0.35)
    ax_a.legend(loc="lower right", fontsize=5.6, frameon=True, framealpha=0.9)

    # Panel B: Kleinhans 2P ODE step-size convergence
    ax_b = fig.add_subplot(gs[0, 1])
    ode = exp4["kleinhans_2p_ode_audit"]
    conv = ode["step_size_convergence"]
    for sc_name, lbl, col, mk in (
        ("DMSO_40wt_1step", "40 wt% DMSO", C_BLUE, "o-"),
        ("Cocktail_DMSO25_Form15_Tre6_1step", "DMSO/Form/Tre", C_GREEN, "s-"),
    ):
        sub = [r for r in conv if r["scenario"] == sc_name]
        dts = [r["dt_s"] for r in sub]
        errs = [r["abs_err_vmin"] for r in sub]
        ax_b.loglog(dts, errs, mk, color=col, linewidth=1.5, markersize=4.3, label=lbl)
    p_dm = float(ode["asymptotic_order_vmin_dmso"])
    p_ck = float(ode["asymptotic_order_vmin_cocktail"])
    dt_lo, dt_hi = ode["asymptotic_dt_window_s"]
    ax_b.axvline(0.02, color=C_RED, linestyle="--", linewidth=1.0, label="VCW dt = 0.02 s")
    ax_b.text(
        0.04,
        0.95,
        f"Order ({dt_lo}-{dt_hi} s):\nDMSO p={p_dm:.2f}, Mix p={p_ck:.2f}",
        transform=ax_b.transAxes,
        va="top",
        ha="left",
        fontsize=5.8,
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=C_LIGHT, alpha=0.95),
    )
    ax_b.set_xlabel("Time step dt (s)")
    ax_b.set_ylabel("|V_min - V_min,ref| (V/V_0)")
    ax_b.set_title("B. Kleinhans 2P convergence", loc="left")
    ax_b.grid(True, which="both", linestyle="--", alpha=0.35)
    ax_b.legend(loc="lower right", fontsize=5.6, frameon=True, framealpha=0.92)

    # Panel C: Iso-accuracy (rtol=1e-4, no dense t_eval) single-stage runtime & speedup vs SciPy solve_ivp
    ax_c = fig.add_subplot(gs[0, 2])
    iso_keys = (
        "VCW_implicit_split_dt0.02s",
        "scipy_Radau_rtol1e-4_nodense",
        "scipy_BDF_rtol1e-4_nodense",
        "scipy_RK45_rtol1e-4_nodense",
    )
    sh = [
        next(
            r
            for r in ode["solver_head_to_head"]
            if r["scenario"] == "Cocktail_DMSO25_Form15_Tre6_1step" and r["solver"] == sk
        )
        for sk in iso_keys
    ]
    s_labels = [
        "VCW\n(dt=0.02s)",
        "Radau\n(1e-4 iso)",
        "BDF\n(1e-4 iso)",
        "RK45\n(1e-4 iso)",
    ]
    ms_vals = [r["single_stage_ms"] for r in sh]
    cols_c = [C_GREEN, C_BLUE, C_ORANGE, C_AMBER]
    x_c = np.arange(len(sh))
    bars = ax_c.bar(x_c, ms_vals, color=cols_c, width=0.58, edgecolor="white")
    ax_c.set_yscale("log")
    for rect, r in zip(bars, sh):
        sp_txt = f"{r['speedup_vs_radau_iso_1e4']:.2f}x" if r.get("speedup_vs_radau_iso_1e4") else ""
        ax_c.text(
            rect.get_x() + rect.get_width() / 2,
            rect.get_height() * 1.18,
            f"{r['single_stage_ms']:.2f} ms\n({sp_txt})",
            ha="center",
            va="bottom",
            fontsize=5.6,
            color=C_SLATE,
            fontweight="bold",
        )
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(s_labels, fontsize=6.0)
    ax_c.set_ylim(min(ms_vals) * 0.4, max(ms_vals) * 4.2)
    ax_c.set_ylabel("Single-stage time (ms, log)")
    ax_c.set_title("C. Iso-accuracy 2P speedup", loc="left")
    ax_c.grid(axis="y", which="both", linestyle="--", alpha=0.35)

    return _save_fig(fig, "Figure_5_Biophysics_CWR_Kleinhans2P")


def build_figure_6(exp1: dict[str, Any], exp2: dict[str, Any], exp3: dict[str, Any], exp4: dict[str, Any], exp5: dict[str, Any]) -> list[str]:
    """Figure 6: Security, physics gates, and cross-stage SHA-256 determinism verification summary."""
    fig = plt.figure(figsize=(7.0, 3.7), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.06, wspace=0.08, hspace=0.06)
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.02, 1.18])

    # Panel A: Verification pass/fail scorecard by category
    ax_a = fig.add_subplot(gs[0, 0])
    cat_order = [
        ("http_security", "HTTP / Host / CSRF"),
        ("tunnel_isolation", "Tunnel isolation"),
        ("input_validation", "Non-finite JSON 422"),
        ("csv_sanitization", "CSV formula escape"),
        ("path_scrubbing", "Host path scrubbing"),
        ("physics_gates", "Stereo & null-gate"),
        ("determinism", "4-stage SHA-256"),
    ]
    cat_labels = []
    pass_rates = []
    counts_txt = []
    for key, lbl in cat_order:
        sub = [p for p in exp5["probes"] if p["category"] == key]
        n_ok = sum(1 for p in sub if p["passed"])
        cat_labels.append(lbl)
        pass_rates.append(100.0 * n_ok / max(len(sub), 1))
        counts_txt.append(f"{n_ok}/{len(sub)}")

    cat_labels.reverse()
    pass_rates.reverse()
    counts_txt.reverse()
    y_a = np.arange(len(cat_labels))
    cols_a = [C_GREEN if pr >= 99.9 else C_RED for pr in pass_rates]
    ax_a.barh(y_a, pass_rates, color=cols_a, height=0.62, edgecolor="white")
    for yi, (pr, ct) in enumerate(zip(pass_rates, counts_txt)):
        ax_a.text(pr + 2.5, yi, f"{ct} ({pr:.0f}%)", va="center", ha="left", fontsize=6.6, fontweight="bold", color=C_SLATE)
    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels(cat_labels, fontsize=6.9)
    ax_a.set_xlim(0, 134)
    ax_a.set_xticks([0, 20, 40, 60, 80, 100])
    ax_a.set_xlabel("Audit pass rate (%)")
    ax_a.set_title(f"A. Security & physics-gate audit ({exp5['passed_probes']}/{exp5['total_probes']})", loc="left")
    ax_a.grid(axis="x", linestyle="--")

    # Panel B: 4-stage deterministic architecture summary card
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_xlim(0, 10)
    ax_b.set_ylim(0, 10)
    ax_b.axis("off")
    ax_b.set_title("B. Four-stage deterministic pipeline", loc="left")

    s1_rps = exp1["throughput_scaling"][-1]["rows_per_sec_mean"]
    s1_hb = exp1["hazard_panel_ablation"][-1]["hazards_blocked"]
    s1_ht = exp1["hazard_panel_ablation"][-1]["hazards_total"]
    s2_err = exp2["nist_cosmo_sac_parity"]["max_abs_err_vs_nist_python"]
    s2_orca = exp2["coverage"]["orca_cpcm_total_covered"]
    s2_tern = exp2["coverage"]["ternary_orca_cpcm_total"]
    s3_oos_mae = exp3["tg_benchmark_summary"]["out_of_sample_cocktails_gt_mae_c"]
    s3_em = sum(1 for r in exp3["single_solute_gromacs_em"] if r["gmx_em_converged"])
    s3_tot = len(exp3["single_solute_gromacs_em"])
    s4_hop_auc = next(
        m["oof_roc_auc"]
        for m in exp4["surrogate_benchmarks"]["hopkins2012_cwr_benchmark"]["models"]
        if m["model_key"] == "vcw_monotone_lgbm_default"
    )
    s4_cwr_loo = exp4["hopkins_cwr_audit"]["loo_cv_r2_log10"]
    s_hashes = [d["sha256"][:12] for d in exp5["stage_determinism"]]

    boxes = [
        (7.75, C_GREEN, "Stage 1: RDKit Catalog Curation",
         f"{s1_hb}/{s1_ht} hazards blocked | {s1_rps:.0f} rows/s | SHA: {s_hashes[0]}"),
        (5.35, C_BLUE, "Stage 2: Sub-Zero Continuum Solvation",
         f"NIST {s2_err:.1e} | {s2_orca} ORCA + {s2_tern} ternaries | SHA: {s_hashes[1]}"),
        (2.95, C_ORANGE, "Stage 3: Pre-MD (gmx off) + TIP4P/Ice",
         f"OOS Tg MAE {s3_oos_mae:.2f} C | {s3_em}/{s3_tot} EM | Pre-MD SHA: {s_hashes[2]}"),
        (0.55, C_PURPLE, "Stage 4: Monotone LGBM + 2P + CWR",
         f"Hopkins AUC {s4_hop_auc:.3f} | CWR LOO {s4_cwr_loo:.3f} | SHA: {s_hashes[3]}"),
    ]
    for y0, col, title, sub in boxes:
        rect = mpatches.FancyBboxPatch(
            (0.15, y0),
            9.7,
            1.70,
            boxstyle="round,pad=0.12,rounding_size=0.22",
            facecolor="white",
            edgecolor=col,
            linewidth=1.4,
        )
        ax_b.add_patch(rect)
        bar = mpatches.FancyBboxPatch(
            (0.15, y0),
            0.28,
            1.70,
            boxstyle="round,pad=0.0,rounding_size=0.10",
            facecolor=col,
            edgecolor="none",
        )
        ax_b.add_patch(bar)
        ax_b.text(0.68, y0 + 1.14, title, fontsize=7.1, fontweight="bold", color=col, va="center")
        ax_b.text(0.68, y0 + 0.48, sub, fontsize=5.9, color=C_SLATE, va="center")

    for y_arrow in (7.68, 5.28, 2.88):
        ax_b.annotate(
            "",
            xy=(5.0, y_arrow - 0.50),
            xytext=(5.0, y_arrow),
            arrowprops=dict(arrowstyle="-|>", color=C_SLATE, lw=1.1),
        )

    return _save_fig(fig, "Figure_6_Security_Determinism_Guardrails")


def build_toc_graphic(exp1: dict[str, Any], exp2: dict[str, Any], exp3: dict[str, Any], exp4: dict[str, Any]) -> list[str]:
    """ACS JCIM Table of Contents Graphic: exact 3.25 in x 1.75 in (8.255 cm x 4.445 cm) at 600 DPI."""
    fig = plt.figure(figsize=(3.25, 1.75))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.4)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Header band
    hdr = mpatches.Rectangle((0.0, 4.45), 10.0, 0.95, facecolor="#1B2A41", edgecolor="none")
    ax.add_patch(hdr)
    ax.text(5.0, 4.92, "Virtual Cryoprotectant Workspace (VCW)", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color="white")

    s1_ok = exp1["hazard_panel_ablation"][-1]["hazards_blocked"]
    s1_tot = exp1["hazard_panel_ablation"][-1]["hazards_total"]
    s2_r = exp2["binary_head_to_head_stats"]["ln_gamma_253k"]["pearson_r"]
    s2_rho = exp2["binary_head_to_head_stats"]["ln_gamma_253k"]["spearman_rho"]
    s3_oos_mae = exp3["tg_benchmark_summary"]["out_of_sample_cocktails_gt_mae_c"]
    s4_loo_r2 = exp4["hopkins_cwr_audit"]["loo_cv_r2_log10"]

    card_w = 2.16
    xs = [0.14, 2.66, 5.18, 7.70]
    cards = [
        (xs[0], C_GREEN, "1. Curation", f"11 SMARTS\n{s1_ok}/{s1_tot} hazards\nblocked"),
        (xs[1], C_BLUE, "2. Solvation", f"COSMO/ORCA\n253 K r={s2_r:.3f}\nrho={s2_rho:.3f}"),
        (xs[2], C_ORANGE, "3. MD & Tg", f"TIP4P/Ice\nOOS Tg {s3_oos_mae:.2f} C\n253 K NPT"),
        (xs[3], C_PURPLE, "4. 96-Well", f"Monotone ML\n2P ODE + CWR\nLOO R^2={s4_loo_r2:.3f}"),
    ]
    for x0, col, title, body in cards:
        box = mpatches.FancyBboxPatch(
            (x0, 1.04),
            card_w,
            3.08,
            boxstyle="round,pad=0.04,rounding_size=0.14",
            facecolor="#F8FAFC",
            edgecolor=col,
            linewidth=1.25,
        )
        ax.add_patch(box)
        top = mpatches.FancyBboxPatch(
            (x0, 3.40),
            card_w,
            0.72,
            boxstyle="round,pad=0.02,rounding_size=0.10",
            facecolor=col,
            edgecolor="none",
        )
        ax.add_patch(top)
        ax.text(x0 + card_w / 2, 3.76, title, ha="center", va="center", fontsize=5.8, fontweight="bold", color="white")
        ax.text(x0 + card_w / 2, 2.20, body, ha="center", va="center", fontsize=5.5, color="#1F2937", linespacing=1.34)

    for i in range(3):
        x_start = xs[i] + card_w + 0.05
        x_end = xs[i + 1] - 0.05
        ax.annotate(
            "",
            xy=(x_end, 2.55),
            xytext=(x_start, 2.55),
            arrowprops=dict(arrowstyle="-|>", color=C_SLATE, lw=0.9, shrinkA=0, shrinkB=0),
        )

    ax.text(
        5.0,
        0.46,
        "Local-first (127.0.0.1) | Zero fabricated chemistry | Deterministic",
        ha="center",
        va="center",
        fontsize=5.5,
        color=C_SLATE,
        fontweight="bold",
    )

    return _save_fig(fig, "TOC_Graphic", dpi=600)


def build_figure_7(exp6: dict[str, Any]) -> list[str]:
    """Figure 7: Primary-literature experimental validation across Stages 2, 3 (viscometry + 100 ps NPT), and 4."""
    fig = plt.figure(figsize=(7.0, 6.3), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.08, wspace=0.08, hspace=0.09)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.05])

    s6a = exp6["exp6a_stage2_thermodynamics"]
    s6b = exp6["exp6b_stage3_viscometry_and_md"]
    s6c = exp6["exp6c_stage4_expanded_real_benchmarks"]

    # Panel A: Stage 2 experimental ice freezing-point depression T_m parity (COSMO-SAC vs ORCA CPCM vs Ideal Raoult)
    ax_a = fig.add_subplot(gs[0, 0])
    tm_rows = _load_csv("exp6a_stage2_tm_validation.csv")
    obs_all = [float(r["tm_obs_c"]) for r in tm_rows]
    lo_t = min(obs_all) - 4.0
    hi_t = 3.0
    ax_a.plot([lo_t, hi_t], [lo_t, hi_t], "--", color=C_SLATE, linewidth=1.0, label="Exact parity")

    r_obs, r_pred = [], []
    sac_obs, sac_pred = [], []
    orca_obs, orca_pred = [], []
    for r in tm_rows:
        o_c = float(r["tm_obs_c"])
        if r["tm_raoult_k"]:
            r_obs.append(o_c)
            r_pred.append(float(r["tm_raoult_k"]) - 273.15)
        if r["tm_cosmo_sac_k"]:
            sac_obs.append(o_c)
            sac_pred.append(float(r["tm_cosmo_sac_k"]) - 273.15)
        if r["tm_orca_cpcm_k"]:
            orca_obs.append(o_c)
            orca_pred.append(float(r["tm_orca_cpcm_k"]) - 273.15)

    ax_a.scatter(r_obs, r_pred, s=16, color=C_SLATE, alpha=0.45, marker="^", label="Ideal Raoult")
    ax_a.scatter(sac_obs, sac_pred, s=22, color=C_BLUE, alpha=0.85, marker="o", edgecolor="white", linewidth=0.35, label="COSMO-SAC")
    ax_a.scatter(orca_obs, orca_pred, s=22, color=C_ORANGE, alpha=0.82, marker="s", edgecolor="white", linewidth=0.35, label="ORCA CPCM")

    dmso_st = s6a["tm_primary_binary_dmso_summary"]
    dmso_h2h = dmso_st.get("head_to_head_both_engines_tm_k", {})
    iir_h2h = s6a["tm_iir_handbook_melinder_summary"].get("head_to_head_both_engines_tm_k", {})
    if dmso_h2h and iir_h2h:
        box_a = (
            f"DMSO T_m MAE (n={dmso_h2h['n']}, \u221233 to \u22122 \u00b0C):\n"
            f"  Raoult {dmso_h2h['ideal_raoult']['mae']:.2f} K | SAC {dmso_h2h['cosmo_sac']['mae']:.2f} K | ORCA {dmso_h2h['orca_cpcm']['mae']:.2f} K\n"
            f"Melinder IIR MAE (n={iir_h2h['n']}):\n"
            f"  Raoult {iir_h2h['ideal_raoult']['mae']:.2f} K | SAC {iir_h2h['cosmo_sac']['mae']:.2f} K | ORCA {iir_h2h['orca_cpcm']['mae']:.2f} K"
        )
        ax_a.text(
            0.03, 0.97, box_a, transform=ax_a.transAxes, va="top", ha="left", fontsize=5.3,
            bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=C_LIGHT, alpha=0.95),
        )
    ax_a.set_xlim(lo_t, hi_t)
    ax_a.set_ylim(lo_t, hi_t)
    ax_a.set_xlabel("Observed ice freezing point (\u00b0C)")
    ax_a.set_ylabel("Predicted ice freezing point (\u00b0C)")
    ax_a.set_title(f"A. Stage 2 ice freezing-point validation (n={len(tm_rows)})", loc="left")
    ax_a.grid(True, linestyle="--")
    ax_a.legend(loc="lower right", fontsize=5.5, frameon=True, framealpha=0.93)

    # Panel B: Stage 3 experimental sub-zero & ambient viscosity parity (VCW VFT vs Arrhenius)
    ax_b = fig.add_subplot(gs[0, 1])
    v_rows = _load_csv("exp6b_stage3_viscosity_validation.csv")
    sub_v = [r for r in v_rows if r["provenance_tier"] in {"iir_handbook_subzero", "primary_thermoml_subzero"}]
    amb_v = [r for r in v_rows if r["provenance_tier"] in {"primary_thermoml_298k", "iir_handbook_298k"}]
    all_obs_v = [float(r["eta_obs_mpas"]) for r in v_rows]
    all_vcw_v = [float(r["eta_vcw_mpas"]) for r in v_rows]
    vlo = min(min(all_obs_v), min(all_vcw_v)) * 0.6
    vhi = max(max(all_obs_v), max(all_vcw_v)) * 1.6
    gline = np.logspace(math.log10(vlo), math.log10(vhi), 80)
    ax_b.fill_between(gline, gline / 2.0, gline * 2.0, color=C_LIGHT, alpha=0.45, label="2\u00d7 band")
    ax_b.plot(gline, gline, "--", color=C_SLATE, linewidth=0.9)
    ax_b.scatter([float(r["eta_obs_mpas"]) for r in amb_v], [float(r["eta_vcw_mpas"]) for r in amb_v], s=14, color=C_BLUE, alpha=0.65, label="25 \u00b0C ThermoML/IIR")
    ax_b.scatter([float(r["eta_obs_mpas"]) for r in sub_v], [float(r["eta_vcw_mpas"]) for r in sub_v], s=22, color=C_GREEN, marker="o", edgecolor="white", linewidth=0.35, label="Sub-zero VCW VFT")
    ax_b.scatter([float(r["eta_obs_mpas"]) for r in sub_v], [float(r["eta_arrhenius_mpas"]) for r in sub_v], s=16, color=C_RED, alpha=0.65, marker="x", label="Sub-zero Arrhenius")
    vt_sub = s6b["viscosity_by_tier"]["iir_handbook_subzero_all"]
    dmso_aud = s6b["dmso_298k_anchor_bias_audit"]
    ax_b.text(
        0.03, 0.97,
        f"Sub-zero IIR (n={vt_sub['n']}):\n"
        f"  VCW VFT med {vt_sub['vcw_median_fold_err']:.2f}\u00d7 (MAE {vt_sub['vcw_mae_log10']:.3f} dex)\n"
        f"  Arrhenius med {vt_sub['arrhenius_median_fold_err']:.2f}\u00d7 ({vt_sub['arrhenius_mae_log10']:.3f} dex)\n"
        f"DMSO 25 \u00b0C err: {dmso_aud['at_40wt_vcw_overestimate_pct']:+.1f}% (40%), {dmso_aud['at_50wt_vcw_overestimate_pct']:+.1f}% (50%)",
        transform=ax_b.transAxes, va="top", ha="left", fontsize=5.3,
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=C_LIGHT, alpha=0.95),
    )
    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlim(vlo, vhi)
    ax_b.set_ylim(vlo, vhi)
    ax_b.set_xlabel("Observed viscosity (mPa\u00b7s)")
    ax_b.set_ylabel("Predicted viscosity (mPa\u00b7s)")
    ax_b.set_title(f"B. Stage 3 viscometry (n={len(v_rows)})", loc="left")
    ax_b.grid(True, which="both", linestyle="--", alpha=0.35)
    ax_b.legend(loc="lower right", fontsize=5.2, frameon=True, framealpha=0.92)

    # Panel C: Live 100 ps (50,000-step) 253.15 K TIP4P/Ice NPT density equilibration vs Melinder -20 C
    ax_c = fig.add_subplot(gs[1, 0])
    box_styles = {
        "GLY48_MELINDER": ("Glycerol 48%", C_PURPLE, "o-"),
        "CK4_GLY40": ("CK4 Glycerol 40%", C_BLUE, "s-"),
        "EG41_MELINDER": ("EG 41%", C_ORANGE, "^-"),
        "CK1_DMSO_FORM_TRE": ("CK1 DMSO/Form/Tre", C_GREEN, "d-"),
    }
    for box in s6b["gromacs_100ps_npt_boxes"]:
        bid = box["box_id"]
        if bid not in box_styles:
            continue
        lbl, col, fmt = box_styles[bid]
        ts = [pt["time_ps"] for pt in box["sampled_trajectory"]]
        rhos = [pt["density_kg_m3"] for pt in box["sampled_trajectory"]]
        eq_m = box["eq_50_100ps_density_mean_kg_m3"]
        ax_c.plot(ts, rhos, fmt, color=col, linewidth=1.35, markersize=3.2, label=f"{lbl} ({eq_m:.0f})")
        if box["ref_density_253k_kg_m3"] is not None and bid in {"GLY48_MELINDER", "EG41_MELINDER"}:
            ref_v = box["ref_density_253k_kg_m3"]
            ax_c.axhline(ref_v, color=col, linestyle=":", linewidth=1.0, alpha=0.85)
            if bid == "GLY48_MELINDER":
                ax_c.text(2.0, ref_v + 2.2, f"Melinder GLY48 ({ref_v:.0f})", fontsize=5.0, color=col, va="bottom", ha="left")
            else:
                ax_c.text(
                    99.5,
                    ref_v - 2.2,
                    f"Melinder EG41 ({ref_v:.0f})",
                    fontsize=5.0,
                    color=col,
                    va="top",
                    ha="right",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85),
                )
    ax_c.axvspan(50.0, 100.0, color=C_LIGHT, alpha=0.28, label="50-100 ps avg window")
    ax_c.set_xlim(-2, 103)
    ax_c.set_ylim(976, 1152)
    ax_c.set_xlabel("Continuous 253.15 K NPT time (ps)")
    ax_c.set_ylabel("Liquid box density (kg/m\u00b3)")
    ax_c.set_title("C. 100 ps TIP4P/Ice NPT vs Melinder \u221220 \u00b0C", loc="left")
    ax_c.grid(True, linestyle="--")
    ax_c.legend(loc="lower center", fontsize=5.0, ncol=2, frameon=True, framealpha=0.94, columnspacing=0.9)

    # Panel D: Stage 4 expanded real binary + multi-solute ML nested-CV vs Binary->Multi-Solute transfer
    ax_d = fig.add_subplot(gs[1, 1])
    ml_models = s6c["expanded_surrogate_models"]
    short_m = {
        "vcw_monotone_lgbm_default": "VCW Mono LGBM",
        "vcw_monotone_lgbm_tuned": "VCW LGBM (tuned)",
        "lgbm_unconstrained_ablation": "Unconst. LGBM",
        "lr_2feat_vcw_baseline": "LogReg (2-feat)",
        "lr_full_tuned": "LogReg (full)",
        "closed_form_rbf_krr_tuned": "RBF-KRR",
        "random_forest_tuned": "Random Forest",
        "gradient_boosting_tuned": "Grad. Boosting",
        "svc_rbf_tuned": "SVC RBF",
        "mlp_tuned": "MLP",
    }
    ordered = sorted(ml_models, key=lambda m: m["oof_roc_auc"])
    y_d = np.arange(len(ordered))
    h = 0.36
    oof_aucs = [m["oof_roc_auc"] for m in ordered]
    tr_aucs = [m["transfer_bin2multi_auc"] for m in ordered]
    ax_d.barh(y_d + h / 2, oof_aucs, height=h, color=C_BLUE, alpha=0.90, edgecolor="white", label="5-fold OOF ROC-AUC (all real)")
    ax_d.barh(y_d - h / 2, tr_aucs, height=h, color=C_GREEN, alpha=0.88, edgecolor="white", label="Binary\u2192Multi-solute transfer")
    for yi, m in enumerate(ordered):
        ax_d.text(max(m["oof_roc_auc"], m["transfer_bin2multi_auc"]) + 0.012, yi, f"{m['oof_roc_auc']:.2f}/{m['transfer_bin2multi_auc']:.2f}", va="center", ha="left", fontsize=5.4, color=C_SLATE)
    ds_s = s6c["expanded_vitrification_dataset_summary"]
    ax_d.set_yticks(y_d)
    ax_d.set_yticklabels([short_m[m["model_key"]] for m in ordered], fontsize=6.0)
    ax_d.set_xlim(0.45, 1.20)
    ax_d.set_ylim(-1.65, len(ordered) - 0.35)
    ax_d.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax_d.set_xlabel("ROC-AUC (OOF / Binary-to-Multi Transfer)")
    ax_d.set_title(f"D. Real vitrification (n={ds_s['n_total_rows']}; {ds_s['n_multisolute_rows']} multi)", loc="left")
    ax_d.grid(axis="x", linestyle="--")
    ax_d.legend(loc="lower right", fontsize=5.1, frameon=True, framealpha=0.94)

    return _save_fig(fig, "Figure_7_Experimental_Physical_Validation")


def generate_all_figures() -> dict[str, Any]:
    ensure_output_dirs()
    _configure_rc()

    exp1 = _load_json("exp1_stage1_curation.json")
    exp2 = _load_json("exp2_stage2_solvation.json")
    exp3 = _load_json("exp3_stage3_rheology_md.json")
    exp4 = _load_json("exp4_stage4_surrogate_biophysics.json")
    exp5 = _load_json("exp5_security_determinism_audit.json")
    exp6 = _load_json("exp6_experimental_ground_truth.json")

    generated: list[str] = []
    generated.extend(build_figure_1(exp1))
    generated.extend(build_figure_2(exp2))
    generated.extend(build_figure_3(exp3))
    generated.extend(build_figure_4(exp4))
    generated.extend(build_figure_5(exp4))
    generated.extend(build_figure_6(exp1, exp2, exp3, exp4, exp5))
    generated.extend(build_figure_7(exp6))
    generated.extend(build_toc_graphic(exp1, exp2, exp3, exp4))

    return {"generated_files": generated, "figures_dir": str(FIGURES_DIR)}


if __name__ == "__main__":
    summary = generate_all_figures()
    print(f"Generated {len(summary['generated_files'])} files: {', '.join(summary['generated_files'])}")
