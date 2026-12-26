# Virtual Cryoprotectant Workspace (VCW) Experimental Benchmark Suite

Author: Sujal Gupta (Independent Researcher, New Delhi, India; ORCID: `0009-0000-6128-7488`)  
Software version tested: `virtual-cryoprotectant-workspace` `v1.9.4`  
Archival Zenodo DOI: `https://doi.org/10.5281/zenodo.25648234`  
License: `AGPL-3.0-only`

This directory holds the deterministic Python scripts, synthetic stress catalog, raw JSON/CSV outputs, environment manifest, SHA-256 data verification ledger, and data-driven plotting script (`generate_figures.py`, which renders 300+ DPI `PNG` and vector `PDF` figures locally on demand into gitignored `benchmarks/figures/`) used to evaluate all four computational stages and local-security controls of Virtual Cryoprotectant Workspace (`VCW`). Pre-rendered manuscript figure binaries and the unpublished ACS *JCIM* TOC graphic are intentionally excluded from Git tracking so they are not redistributed as binary images; no images are AI-generated, and no plotting script contains hardcoded experimental numbers.

## Directory layout

```text
benchmarks/
|-- README.md                                  # This reproducibility guide and benchmark summary
|-- common.py                                  # Shared paths, SHA-256 utilities, and environment capture
|-- data/
|   `-- 1000_compound_catalog.csv              # Synthetic 1,000-entry Stage 1 stress-testing catalog
|-- exp1_stage1_curation.py                    # Stage 1 determinism, O(N) throughput scaling, and safety ablation
|-- exp2_stage2_solvation.py                   # Stage 2 NIST parity, COSMO-SAC vs ORCA CPCM, stereo & QC checks
|-- exp3_stage3_rheology_md.py                 # Stage 3 Gordon-Taylor Tg, VFT rheology, and live GROMACS MD
|-- exp4_stage4_surrogate_biophysics.py        # Stage 4 nested-CV surrogates, group-disjoint AL, CWR, and molar 2P ODE
|-- exp5_security_determinism_audit.py         # Security isolation, sanitization, physics gates, and 4-stage hashes
|-- exp6_experimental_ground_truth.py          # Primary-literature validation: a_w, T_m, viscometry, 100 ps MD, 40-pt Tg, 132-row ML
|-- generate_figures.py                        # Data-driven Matplotlib figure generator (Figures 1-7 + TOC)
|-- run_all.py                                 # Master end-to-end runner writing results, figures, and SHA256SUMS
|-- verify_suite.py                            # Automated integrity, invariant, DPI, AST, and SHA-256 verifier
|-- results/                                   # Raw JSON/CSV tables, environment_manifest.json, SHA256SUMS.txt
`-- figures/                                   # Gitignored; generated locally on demand via generate_figures.py
```

## Execution environment

Recorded automatically in `results/environment_manifest.json`:

| Component | Exact version / specification |
| :--- | :--- |
| Operating system & CPU | `macOS-27.3.1-arm64` (Darwin `27.3.0`), `Apple M5` (`10` logical cores) |
| Python runtime | `CPython 3.11.18` (`Clang 23.1.3`) |
| Cheminformatics & arrays | `RDKit 2026.09.3`, `NumPy 2.4.6`, `SciPy 1.17.1`, `pandas 3.1.2` |
| Solvation & ML engines | `opencosmorspy 1.0.0`, `LightGBM 4.7.0`, `scikit-learn 1.9.1` |
| Molecular dynamics | `GROMACS 2026.4-Homebrew` (`TIP4P/Ice` 4-site water) |
| Quantum surface archive | `26` self-computed `ORCA 6.1.1 BP86/def2-TZVPD CPCM` `.orcacosmo` profiles |
| Web & plotting stack | `FastAPI 0.165.1`, `Pydantic 2.14.4`, `Matplotlib 3.11.2` |
| Global random seed | `42` |

## How to reproduce

From the repository root using `uv` (or `.venv/bin/python`):

```bash
# Re-run all six benchmark experiments, rebuild all figures, and update SHA256SUMS.txt
uv run --extra cosmors --extra dev python benchmarks/run_all.py

# Rebuild figures and SHA-256 checksums only from saved results/
uv run --extra cosmors python benchmarks/run_all.py --figures-only

# Verify all JSON finiteness, scientific invariants, CSV schemas, figure dimensions, AST syntax, and SHA-256 digests
uv run python benchmarks/verify_suite.py
```

`common.py` resolves the repository root automatically, auto-discovers `vcw_orca611_cpcm_26profiles_zenodo.zip` (from Zenodo DOI `10.5281/zenodo.25648234`) when placed beside or inside the repository folder (or in `~/.vcw_local/`), and honors `VCW_REPO_ROOT`, `VCW_CATALOG_1000`, `VCW_ORCA_CPCM_ZIP`, `VCW_VT2005_DIR`, and `VCW_TUHH_ORCACOSMO_DIR`.

## Summary of verified `v1.9.4` results

### Experiment 1: Stage 1 RDKit curation, safety ablation, and throughput (`exp1_stage1_curation.py`)

- **Determinism:** Five repeated runs produced `1` unique canonical SHA-256 digest across candidate structures, quarantined records, `clean_csv`, and `quarantined_csv` on `demo_vendor_catalog.csv` (`22` rows -> `11` retained), `pubchem_cryo_benchmark.csv` (`32` rows -> `25` retained, `25/25` exact PubChem `InChIKey` parity, max MW difference `0.04 Da`), and `benchmarks/data/1000_compound_catalog.csv` (`1,000` rows -> `47` retained: `39` penetrating, `8` extracellular; `953` quarantined).
- **Balanced `O(N)` throughput scaling:** On fixed-seed (`seed = 42`) permuted slices of `1000_compound_catalog.csv` (`N = 100, 250, 500, 1,000`), end-to-end curation with 2D SVG rendering scaled linearly (`R^2 = 0.9999`, slope `0.735 ms/row`), sustaining `1,348.8 rows/s` (`0.741 +/- 0.013 s`) at `N = 1,000` (`1,298.4`, `1,287.7`, and `1,344.6 rows/s` at `N = 100, 250, 500`).
- **Unconfounded safety ablation (29-entry in-window CPA + hazard panel):** `VCW Full Stage 1` retained `9/9` benign CPAs (`100%`), blocked `19/19` hydrophilic hazards (`100%`), normalized dipolar DMSO (`C[S+](C)[O-] -> CS(C)=O`) and deduplicated it, and leaked `0` hazards or duplicates across all `1,000` catalog rows (vs `16` reactive hazards, `71` salts/ions/metals, and `1` dipolar duplicate leaked by naive filtering with constant canonical deduplication).

### Experiment 2: Stage 2 sub-zero continuum solvation (`exp2_stage2_solvation.py`)

- **NIST COSMO-SAC reference parity:** Across `20` binary solute-temperature reference cases (`10` solutes at `298.15 K` and `253.15 K`, `x = 0.20`), `vcw/cosmo_sac.py` matched the NIST pure-Python reference to `1.78e-15` max absolute error and the NIST Fortran reference to `2.06e-5`.
- **COSMO-SAC vs ORCA 6.1.1 CPCM `openCOSMORS24a` head-to-head (`pubchem_cryo_benchmark.csv`):** `25/25` binary coverage and `104/104` ternary coverage via `20` `VT-2005`, `1` `UD-2017` (`Urea`), and `26` self-computed single-conformer `ORCA 6.1.1 BP86/def2-TZVPD CPCM` profiles. Binary overlap (`n = 21`): `r = 0.939`, `rho = 0.888`, `MAE = 0.2045` at `298.15 K`; `r = 0.945`, `rho = 0.810`, `MAE = 0.3509` at `253.15 K` (`r = 0.444` within the `11` polyols/alcohols/ethers). Ternary overlap (`n = 96` at `253.15 K`): `G^E/RT` `r = 0.932` (`MAE = 0.0524`), `a_w` `r = 0.926` (`MAE = 0.0196`).
- **End-to-end stereochemical & QC-level pairing checks:** Diastereomer cross-matches (`(2R,3R)`/`(2S,3S)` vs meso `VT-2005 #569` and `E/Z` alkenes) fail closed to `pending_external_qc` (`None`); CPCM-solute vs legacy COSMO-water pairing (blocked in VCW) induces `MAE = 0.474` at `253.15 K` (max `1.062` on DMSO) and `5/25` sign inversions.

### Experiment 3: Stage 3 rheology, Gordon-Taylor `Tg`, and live GROMACS `TIP4P/Ice` (`exp3_stage3_rheology_md.py`)

- **Gordon-Taylor `Tg` & sub-zero VFT rheology:** On the `2` in-sample `Chen, Fowler & Toner (2000)` aqueous trehalose calibration points (`40/80 wt%`), Gordon-Taylor achieved `MAE = 3.45 C` vs linear `75.74 C`; on `4` out-of-sample small-molecule cocktail cores (`DP6`, `VS4`, `VS55`, `M22`), Gordon-Taylor gave `OOS MAE = 4.65 C` vs linear `3.37 C` (overall `n = 6` `MAE = 4.25 C` vs `27.49 C`). VCW `v1.9.4` holds `30` rheology entries (adding `PEG 200`, `19` tagged unreferenced `Tg` defaults), matches `Grande et al. (2007)` `25 C` DMSO at `50 wt%` (`2.86 mPa.s`) and the `71.3 wt%` binary peak (`3.74 mPa.s`), matches `Segur & Oberstar (1951)` `80 wt%` glycerol (`45.14 mPa.s`), and matches `-20 C` supercooled water (`4.33 mPa.s`).
- **Live GROMACS `TIP4P/Ice` boxes:** All `8/8` single-solute PME EM boxes converged in `0.25` to `0.60 s`; all `4/4` concentrated `253.15 K` cocktail boxes converged in EM and completed `1.0 ps` NPT in `1.96` to `2.82 s` (`max packing error <= 1.5 wt%`; `CK4 40 wt%` glycerol `1,081.2 kg/m^3` at `258.6 K`). Three `1.0 ps` replicates of `DMSO 25% + Formamide 15% + Trehalose 6% + H2O 54%` gave `1,038.0 +/- 3.46 kg/m^3` in `2.41 +/- 0.47 s`; four independent fresh-box short-NPT runs (`0.5` to `5.0 ps`) gave `1,034.6` to `1,049.8 kg/m^3` (`-512.0` to `+1,428.0 bar`).

### Experiment 4: Stage 4 surrogates, group-disjoint active learning, CWR, and molar Kleinhans `2P` ODE (`exp4_stage4_surrogate_biophysics.py`)

- **Leak-free `StratifiedGroupKFold` nested-CV (`10` models, `2,000` bootstrap resamples):** On the expanded `49`-row (`44`-group) Hopkins 2012 dataset including all `13` verbatim `PEG 200` rows, `VCW Monotone 5-Seed LightGBM` achieved `OOF ROC-AUC = 0.9785` (`Brier = 0.0586`, tuned `0.0528`, `MonoV = 10.27%` vs `13.87%` unconstrained), while smooth parametric models (`MLP` `1.0000` / `0.0196`, `Full tuned LogisticRegression` `0.9964` / `0.0270`, `VCW 2-feature LogisticRegression` `0.9964` / `0.0378`, `0.00%` `MonoV`) ranked highest.
- **Group-disjoint retrospective active learning (`20` seeds, `6 -> 22` wells, `0` Round 0 leaks):** Both `vcw_ucb_solvation_l2` and `vcw_production_tiered` tightened feature-space coverage significantly over `ucb_only` across all four rounds (`Rounds 1-4`, `paired t p <= 0.0011`, `Wilcoxon p <= 0.0012`), with `vcw_production_tiered` reaching `1.000` fixed-test ROC-AUC at Round 4 (`0.995` for `vcw_ucb_solvation_l2` vs `0.992` for `ucb_only`); cumulative glass and stable-glass hit differences vs `ucb_only` were not statistically significant (`p >= 0.12`).
- **Hopkins (2012) Table 1 `CWR` & LOO-CV:** Across all `28` measured rows (`5` solutes including `PEG 200`, `10` OLS parameters), in-sample `R^2 (log10) = 0.9671` (median `1.26x`, max `2.17x`, `26/28` tier concordance) and leave-one-out CV gave `R^2 (log10) = 0.8898` (`MAE = 0.2225`, median `1.63x`, max `5.12x` on curved `PEG 200`; `0.894-0.957` on DMSO/EG/Glycerol/Sucrose), with `14/14` (`100%`) out-of-range rejections.
- **Molar implicit Kleinhans (1998) `2P` ODE solver:** In `v1.9.4`, solute flux uses consistent molar concentration differences (`C_ext = f_w * m_ext`, `C_int = n / v_liq`), achieving first-order convergence (`p = 1.025` DMSO, `p = 1.002` cocktail for `V_min`; `1.000` / `1.011` for `w_end`), `1.93e-4` / `2.46e-4 V_0` accuracy at `dt = 0.02 s` against molar `Radau (rtol = 1e-11)`, and `1.95x` (`cocktail`, `2.02 ms`) / `2.80x` (`DMSO`, `1.39 ms`) iso-accuracy speedup over `SciPy Radau (rtol = 1e-4)`.

### Experiment 5: Security, sanitization, physics gates, and determinism (`exp5_security_determinism_audit.py`)

- **Audit pass rate:** `32/32` (`100%`) probes passed across HTTP/Host/Origin/CSRF (`5/5`), proxied tunnel isolation (`9/9`), non-finite JSON `422` (`4/4`), CSV formula escaping (`3/3`), host path scrubbing (`1/1`), stereo/null physics gates (`6/6`), and `3`-replicate canonical SHA-256 determinism (`4/4`).

### Experiment 6: Primary-literature experimental ground-truth validation (`exp6_experimental_ground_truth.py`)

- **Exp 6A (Stage 2 experimental `a_w` and ice `T_m`):** Across `129` primary isothermal `a_w` points and `88` ice freezing-point curves, `COSMO-SAC` (`MAE = 1.21 K`) and `ORCA CPCM` (`1.19 K`) beat Ideal Raoult (`4.65 K`) on primary DMSO `T_m` (`n = 9`, `-32.8` to `-1.6 C`), while positive polyol `a_w` bias leaves Raoult ahead on isothermal polyols (`0.0188` vs `0.0403` / `0.0872`) and Melinder IIR curves (`4.47 K` vs `8.48 K` / `10.82 K`).
- **Exp 6B (Stage 3 viscometry & live `100 ps` `253.15 K` NPT MD):** Across `229` viscosity rows (`134` primary `298.15 K` ThermoML points: median error improved to `1.059x`, `MAE = 0.0552 log10`; `Grande et al. 2007` `23`-point DMSO curve now matches within `+0.20%` at `40 wt%`, `+0.44%` at `50 wt%`, median `1.013x`, max `1.074x`). Below `0 C`, VCW VFT beats Arrhenius on primary sucrose (`1.84x` vs `3.31x`) and `71` Melinder IIR sub-zero rows (`1.39x` / `0.179 dex` vs `2.04x` / `0.359 dex`). Four continuous `100 ps` `253.15 K` `TIP4P/Ice` NPT trajectories show a `-3.53%` to `-4.31%` force-field density offset against verbatim Melinder `-20 C` densities (`GLY48`: `1,097.9` vs `1,138.08`; `EG41`: `1,023.1` vs `1,069.16 kg/m^3`).
- **Exp 6C (Expanded `40`-pt `T_g`, calibrated `PEG 200` + clinical CWR, native `132`-row binary+multi-solute ML & AL):** Across `38` out-of-sample `T_g` curves, Gordon-Taylor achieved `MAE = 7.32 C` vs linear `22.82 C` (`6.22` vs `51.68 C` on Zobrist sugars; `8.10` vs `6.10 C` on `20` small-molecule cocktail cores). All `12/12` calibrated `PEG 200`, `VS55`, `VMP`, and `DP6` CWR probes matched experiment with `1.14x` median fold error (max `2.17x`), while `4/4` unfitted cocktails (`DP6+2,3-BD`, `DP6+1,3-CHD`, `DP6+PEG400`, `M22`) gated honestly to `None`. Native `vcw.pipeline_al.parse_formulation_csv` and `_featurize_rows` ingested all `132` real binary (`98`) and multi-solute (`34`) rows (`121` groups, `0` synthetic rows, `0.0` featurizer parity error): `VCW Monotone LGBM` reached `OOF ROC-AUC = 0.9764` (`91.7%` acc, transfer `0.8589` / `79.4%`), while full tuned `LogisticRegression` (`0.9937`, transfer `0.9893`) and `MLP` (`0.9978`, transfer `0.9714`) ranked strongest. In `20`-seed AL, `VCW Production Tiered` found `10.50` vs `5.25` multi-solute glasses (`p < 0.0001`) and tightened coverage (`1.136` vs `1.340`, `p = 0.0006`) while trading `2.15` fewer total glasses than `UCB-only` (`p = 0.0016`).

## Publication figures (rendered locally on demand into `figures/`)

Pre-rendered manuscript figure binaries and the unpublished ACS *JCIM* TOC graphic are excluded from Git tracking via `.gitignore` (`benchmarks/figures/`). Running `uv run --extra cosmors python benchmarks/generate_figures.py` (or `uv run --extra cosmors python benchmarks/run_all.py --figures-only`) deterministically renders all 16 figure files in ~3 s from raw JSON/CSV results in `results/` with zero hardcoded numbers using ACS Appendix 2 typography (`Arial`/`Helvetica`) and geometry (`7.0 in` double-column width at `300 DPI`; `3.25 in x 1.75 in` `TOC_Graphic` at `600 DPI` = `1950 x 1050 px`) in both `PNG` and vector `PDF` formats:

1. `Figure_1_Stage1_Curation_Safety_Throughput` (`2100 x 1680 px`, `7.0 x 5.6 in`)
2. `Figure_2_Stage2_Continuum_Solvation` (`2100 x 1890 px`, `7.0 x 6.3 in`)
3. `Figure_3_Stage3_Rheology_Tg_GROMACS` (`2100 x 1860 px`, `7.0 x 6.2 in`)
4. `Figure_4_Stage4_Surrogates_ActiveLearning` (`2100 x 1860 px`, `7.0 x 6.2 in`)
5. `Figure_5_Biophysics_CWR_Kleinhans2P` (`2100 x 960 px`, `7.0 x 3.2 in`)
6. `Figure_6_Security_Determinism_Guardrails` (`2100 x 1110 px`, `7.0 x 3.7 in`)
7. `Figure_7_Experimental_Physical_Validation` (`2100 x 1890 px`, `7.0 x 6.3 in`)
8. `TOC_Graphic` (`1950 x 1050 px`, `3.25 x 1.75 in` at `600 DPI`)
