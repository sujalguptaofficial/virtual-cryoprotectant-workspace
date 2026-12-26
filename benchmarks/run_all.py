# Copyright 2026 Sujal Gupta
# SPDX-License-Identifier: AGPL-3.0-only

"""Master deterministic runner for the VCW experimental benchmark suite (Experiments 1 to 6 + publication figures)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from common import (
    EXPERIMENTS_DIR,
    RESULTS_DIR,
    collect_environment_manifest,
    ensure_output_dirs,
    write_json,
    write_sha256_manifest,
)
from generate_figures import generate_all_figures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Execute all Virtual Cryoprotectant Workspace (VCW) benchmark experiments and generate figures."
    )
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="Skip experiment re-execution and rebuild figures + SHA256SUMS from existing results/.",
    )
    args = parser.parse_args(argv)

    ensure_output_dirs()
    t_start = time.perf_counter()

    if not args.figures_only:
        from exp1_stage1_curation import run_experiment_1
        from exp2_stage2_solvation import run_experiment_2
        from exp3_stage3_rheology_md import run_experiment_3
        from exp4_stage4_surrogate_biophysics import run_experiment_4
        from exp5_security_determinism_audit import run_experiment_5
        from exp6_experimental_ground_truth import run_experiment_6

        manifest = collect_environment_manifest()
        write_json(RESULTS_DIR / "environment_manifest.json", manifest)
        commit_tag = (manifest.get("vcw_git_commit") or "archive")[:8]
        print(
            f"[ENV] VCW {manifest['vcw_version']} ({commit_tag}) | "
            f"Python {manifest['python']['version']} | RDKit {manifest['packages']['rdkit']} | "
            f"GROMACS {manifest['external_engines']['gromacs_version']}"
        )

        for label, fn in (
            ("Experiment 1 (Stage 1 Curation)", run_experiment_1),
            ("Experiment 2 (Stage 2 Solvation)", run_experiment_2),
            ("Experiment 3 (Stage 3 Rheology & GROMACS)", run_experiment_3),
            ("Experiment 4 (Stage 4 Surrogates, AL, CWR, ODE)", run_experiment_4),
            ("Experiment 5 (Security & Determinism Audit)", run_experiment_5),
            ("Experiment 6 (Primary-Literature Experimental Validation)", run_experiment_6),
        ):
            t0 = time.perf_counter()
            print(f"[RUN] {label} ...")
            fn()
            print(f"[OK]  {label} finished in {time.perf_counter() - t0:.2f} s")

    t_fig = time.perf_counter()
    print("[RUN] Generating 300+ DPI publication figures (PNG + PDF + TOC) ...")
    fig_summary = generate_all_figures()
    print(f"[OK]  Generated {len(fig_summary['generated_files'])} figure files in {time.perf_counter() - t_fig:.2f} s")

    checksums = write_sha256_manifest(EXPERIMENTS_DIR, RESULTS_DIR / "SHA256SUMS.txt")
    print(
        f"[DONE] Wrote {len(checksums)} SHA-256 digests to {RESULTS_DIR / 'SHA256SUMS.txt'} "
        f"in {time.perf_counter() - t_start:.2f} s total."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
