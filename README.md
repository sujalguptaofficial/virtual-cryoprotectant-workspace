# Virtual Cryoprotectant Workspace

[![License: AGPL-3.0-only](https://img.shields.io/badge/License-AGPL--3.0--only-0f766e.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-1f2937.svg)](pyproject.toml)
[![Runtime: Local-First 127.0.0.1](https://img.shields.io/badge/Runtime-Local--First%20127.0.0.1-b45309.svg)](vcw/cli.py)
[![Engines: RDKit | COSMO-SAC | GROMACS | LightGBM](https://img.shields.io/badge/Engines-RDKit%20%7C%20COSMO--SAC%20%7C%20GROMACS%20%7C%20LightGBM-374151.svg)](NOTICE)

Author: [Sujal Gupta](https://sujalgupta.vercel.app) (`sujalguptaofficial@gmail.com`) | GitHub: [sujalguptaofficial](https://github.com/sujalguptaofficial)  
License: GNU Affero General Public License v3.0 (`AGPL-3.0-only`, see `LICENSE` and `NOTICE`)

Virtual Cryoprotectant Workspace (`VCW`) is a local-first computational cryobiology workbench for aqueous cryoprotectant discovery, continuum solvation thermodynamics, sub-zero rheology and `TIP4P/Ice` molecular dynamics, and 96-well formulation synthesis. All chemical structures, quantum profiles, GROMACS boxes, and assay CSVs execute locally on `127.0.0.1` with zero cloud uploads and zero login gates.

## Quick start

Copy and paste the commands below into Terminal (macOS, Linux, or WSL2) or Command Prompt / PowerShell (Windows). Requires [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/) (if you downloaded a GitHub ZIP archive instead of `git clone`, `cd` into `virtual-cryoprotectant-workspace-1.9.4` for the release tag ZIP or `virtual-cryoprotectant-workspace-main` for the branch ZIP).

### Step 1: install and switch on

```bash
git clone https://github.com/sujalguptaofficial/virtual-cryoprotectant-workspace.git
cd virtual-cryoprotectant-workspace
uv sync --extra cosmors
uv run vcw on
```

### Step 2: automatic system check and setup

Running the commands above sets up and verifies every requirement before starting the local server:

1. Clones the repository, creates a local Python `3.11+` virtual environment (`.venv`), and installs `RDKit`, `LightGBM`, `scikit-learn`, `SciPy`, `NumPy`, `pandas`, `FastAPI`, and `openCOSMO-RS` (`opencosmorspy`).
2. Displays the welcome banner (`Welcome to Virtual Cryoprotectant Workspace by Sujal Gupta`) and verifies the OpenMP runtime (`libomp` on macOS, `libgomp1` on Linux).
3. Checks `COSMO-SAC` (`NIST VT-2005` + `UD-2017`) sigma profiles and `TU Hamburg ORCA` `.orcacosmo` reference profiles under `~/.vcw_local/`, downloading any missing profile sets automatically.
4. Checks `GROMACS` (`gmx`) on `PATH` (installed automatically with `brew` on macOS or `apt-get` on Linux; on Windows, live MD runs inside WSL2 Ubuntu), prints the `--layer` readiness summary listing every component that was downloaded, starts the local background server, and opens `http://127.0.0.1:8765` in your browser.

### Step 3: work in the browser (`http://127.0.0.1:8765`)

- If your browser does not open automatically, paste `http://127.0.0.1:8765` into your address bar.
- Upload your own vendor `.csv` catalog or lab plate `.csv`, or click any **Stage 01** to **Stage 04** execution button right away to run the built-in demo datasets (`data/demo_vendor_catalog.csv`, `data/pubchem_cryo_benchmark.csv`, and `data/sample_96well_upload.csv`).
- Changing any parameter in Stage 1 to Stage 4 updates that stage's **Preview Stage Python script** (`Live run script (.py)`) in real time and carries your Stage 1 curated molecules and bounds forward across Stages 2, 3, and 4.
- Opening a new browser window or restarting the server opens fresh on Stage 1 with nothing pre-run, while refreshing an active tab (`Cmd+R` / `Ctrl+R`) keeps your current work.
- Once a dataset moves into Stage 2, it stays locked as the active dataset so later stages never lose its results: Stage 1 will not load, edit, or run another catalog until you click **Start new run** (shown in Stage 1 below **Preview Stage 1 Python script** as soon as Stage 2 has results, and in Stage 4 after all four stages run).
- Click **System check** in the fixed top header at any time to inspect live runtime engine status and copy-paste recovery commands.

## Switch on and switch off (daily use)

Because Virtual Cryoprotectant Workspace runs privately on your own computer (`127.0.0.1:8765`) with zero cloud uploads, use the two commands below in Terminal (macOS / Linux) or Command Prompt / PowerShell (Windows) whenever you restart your computer or finish working:

**Switch on** (starts `http://127.0.0.1:8765` in the background and opens your browser; stays on even if you close Terminal):

```bash
cd virtual-cryoprotectant-workspace
uv run vcw on
```

**Switch off** (turns the local server off cleanly):

```bash
cd virtual-cryoprotectant-workspace
uv run vcw off
```

- Check whether the local server is online at any time with `uv run vcw status` (or run `uv run vcw` without `on` to keep the server attached to an open terminal window until `Ctrl+C`).
- Running `uv run vcw on` while the server is already online simply opens `http://127.0.0.1:8765` in your browser without starting a duplicate copy.

## Four-stage computational workflow

### Stage 1: catalog curation (`vcw/stage1_curation.py`)

`curate_catalog_csv` normalizes vendor CSV catalogs in `RDKit` (with delimiter sniffing and header validation), deduplicates structures by canonical `SMILES` and stereochemical `InChIKey`, enforces a `{H,C,N,O,S,P,F,Cl,Br,I}` organic element allowlist and heavy-atom limit (`<= 100`), and quarantines malformed strings, salts or mixtures (`SALT_OR_MIXTURE`), charged or radical species, `PAINS` alerts, peroxides, epoxides, aziridines, thiiranes, acyl halides, free aldehydes (including formaldehyde and terminal aldehyde enols), Michael acceptors, primary alkyl halides, anhydrides, and isocyanates/isothiocyanates. Unreactive amides (`Formamide`, `Acetamide`) pass cleanly. Retained molecules are split into `penetrating_solute` and `extracellular_protectant` (`D-(+)-Trehalose`, `Sucrose`, `D-Sorbitol`, `D-Raffinose`).

### Stage 2: sigma-profile and ternary solvation (`vcw/stage2_solvation.py`)

`evaluate_solvation_stage` computes screening-charge histograms `P(sigma)`, binary aqueous activity coefficients `ln(gamma)` at `x = 0.20` (`298.15 K` and `253.15 K`), and `50 wt%` ternary `CPA + amide + water` solvation (`Delta ln(gamma_CPA)` on amide addition relative to the amide-free binary at constant `CPA:water` molar ratio, water activity `a_w`, and excess Gibbs energy `G^E / RT` at `253.15 K` using the pure supercooled-liquid reference state):

1. `COSMO-SAC` (`vcw/cosmo_sac.py`): pure-Python Lin and Sandler (2002) solver resolving NIST `VT-2005` (`1,432` CAS entries, Mullins et al. 2006) and sibling University of Delaware `UD-2017` (`2,260` `InChIKey` `.sigma` files, Fingerhut et al. 2017, including protonation-checked enantiomer `InChIKey` matching without cross-matching diastereomers) DMol3 quantum surface profiles from `~/.vcw_local/COSMOSAC` or `VCW_VT2005_DIR`.
2. `openCOSMO-RS` (optional): computes `openCOSMORS24a` `ln(gamma)` with strict solute/water QC-level pairing (`DFT_CPCM` with `CPCM` water, `DFT_COSMO` with `COSMO` water) when `opencosmorspy` and real `ORCA` `.orcacosmo` profiles (`~/.vcw_local/openCOSMO-RS_py/tests/COSMO_ORCA`, `VCW_ORCACOSMO_DIR`, or browser upload including water mapped to `O`) are present.
3. Uncached structures (`pending_external_qc`): molecules without a cached quantum surface profile (such as non-volatile disaccharides absent from gas-phase databases) leave `ln(gamma)` blank without synthetic estimates, export an `ORCA 6` `BP86 def2-TZVPD CPCM` `.inp` calculation deck, and can be solved interactively with live molecule-by-molecule progress via **Run ORCA locally (slow)** whenever `ORCA 6` is installed on the host.

### Stage 3: 3D conformers, viscosity & `Tg`, and live GROMACS `TIP4P/Ice` (`vcw/stage3_gromacs.py`)

1. Single-solute packing & PME minimization (`prepare_3d_solvation_stage`): embeds `ETKDGv3` conformers, generates `MMFF94`/`UFF`-derived `12-6` ligand `.itp` + `.top` topologies (`LB` mixing, `AMBER` `1-4` scaling; stretch-bend and out-of-plane terms omitted) in 4-site `TIP4P/Ice` cryogenic water (Abascal et al. 2005, `Tm = 272.2 K`), runs live `gmx solvate`, `gmx grompp`, Steepest-Descent PME `gmx mdrun`, and `gmx energy` (single-frame EM-snapshot solute-water real-space energy `Coul-SR + LJ-SR` in `kJ/mol`; PME reciprocal part excluded; not a hydration energy), and exposes the path-sanitized GROMACS console log in the UI.
2. Pure & aqueous rheology + Gordon-Taylor `Tg` (`compute_solute_rheology_and_tg`, `compute_mixture_rheology_and_tg`): compares pure (`25 C`, marking crystalline solids such as sulfolane appropriately) and standardized `40 wt%` aqueous viscosity (`25 C` via monotone `PCHIP` log-viscosity interpolation with Grande et al. 2007 DMSO `40/50/71.3 wt%` and Segur & Oberstar 1951 `80 wt%` glycerol knots, plus `-20 C` model estimates via `Tg`-anchored Vogel-Fulcher-Tammann scaling) and multi-component Couchman-Karasz / Gordon-Taylor `Tg` estimates across every candidate and recipe (including `PEG 200`).
3. Concentrated `100.0 wt%` multi-solute recipe MD (`simulate_cocktail_md_box`): packs stoichiometric multi-molecule `CPA + amide + sugar + optional extra_solutes + TIP4P/Ice` periodic boxes via `gmx insert-molecules` + `gmx solvate` and executes live `253.15 K` (`-20 C`) Steepest-Descent (`nsteps = 5000`) + short picosecond NVT/NPT relaxation (`V-rescale` + `C-rescale`), reporting packed vs target `wt%`, EM convergence, short-NPT box density (not equilibrated), density drift, and pressure explicitly.

### Stage 4: 96-well recipe synthesis, Kleinhans `2P` biophysics, and `CWR` (`vcw/pipeline_al.py`)

`run_active_learning_plate` synthesizes 96 mass-balanced `100.0 +/- 0.1 wt%` formulations (`A1..F12` multi-solute candidates, `G1..G12` haze boundary titration, `H1..H4` positive glass controls, `H5..H12` ice controls) using a monotone 5-seed bootstrap `LightGBM` ensemble (`Glass score (0-1)` evaluated via composition-grouped bagged out-of-fold CV alongside an identical-fold `StandardScaler + LogisticRegression` baseline) paired with Stage 2 `ln(gamma, 253.15 K)`, mixture viscosity and Gordon-Taylor `Tg`, native multi-solute CSV/UI support (`extra_solutes`, indexed columns `penetrating_cpa_2_*`, and 4th Co-CPA UI mixer for clinical cocktails such as `DP6`, `VS55`, `VMP`, and `M22`), calibrated critical warming rate (`CWR`) models covering all five Hopkins et al. (*Cryobiology* 2012, Table 1, `PMC3500404`) solutes (`DMSO`, `EG`, `Glycerol`, `Sucrose`, and `PEG 200`) plus ratio-gated clinical `VS55`, `VMP`, and `DP6` families (Han et al. 2024; Wowk et al. 2018; `Out of range` outside calibrated windows), and an implicit backward-Euler/exponential split Kleinhans (*Cryobiology* 1998) Two-Parameter (`2P`) coupled cell-water + molar-concentration permeable-CPA ODE integrator (`dt = 0.02 s`, `Vmin / V0` shrinkage and `Vmax / V0` washout swelling with illustrative reference-cell `Lp` and `Ps` parameters).

## Architecture and external profile licensing

All application code is licensed under `AGPL-3.0-only`, while third-party quantum profile databases and optional binaries stay outside the repository in `~/.vcw_local/`:

| Component | Location | License / Terms | Role |
| :--- | :--- | :--- | :--- |
| `vcw/` core, `COSMO-SAC`, `2P` solver, Web UI | Bundled in repository | `AGPL-3.0-only` (NIST math in `NOTICE`) | Stages 1 to 4 server, physics kernels, and UI |
| `RDKit`, `LightGBM`, `FastAPI`, `SciPy` | Installed via `uv sync` | `BSD-3-Clause` / `MIT` | Cheminformatics, tree ensembles, and HTTP API |
| `VT-2005` & `UD-2017` `.cosmo` / `.sigma` | External (`~/.vcw_local/COSMOSAC` or `VCW_VT2005_DIR`) | Upstream academic non-commercial (NIST) | Stage 2 & Stage 4 `COSMO-SAC` sigma profiles |
| `opencosmorspy` + `ORCA` `.orcacosmo` | Optional (`--extra cosmors`, `VCW_ORCACOSMO_DIR`) | `LGPL-3.0` / `ORCA` EULA | Stage 2 & Stage 4 `openCOSMORS24a` activity coefficients |
| `GROMACS` (`gmx`) | Optional host binary (`brew` / `apt` / `WSL2`) | `LGPL-2.1` | Stage 3 `TIP4P/Ice` solvation, PME EM, and `253 K` NPT |

```text
virtual-cryoprotectant-workspace/
|-- vcw/                  # FastAPI app, CLI (uv run vcw on/off), stage1..3 modules, cosmo_sac, pipeline_al, static UI
|-- data/                 # Cited literature vitrification seed, 51-row Hopkins 2012 CWR, PubChem & demo CSV catalogs
|-- tests/                # Full pytest + Node VM verification suite (science honesty, parity, security)
`-- benchmarks/           # Deterministic 6-experiment reproducibility suite, raw JSON/CSV results, SHA256SUMS, and figure generator
```

## Benchmarks and reproducibility (`benchmarks/`)

Click `benchmarks/` (see `benchmarks/README.md`) to inspect all six deterministic validation experiments, raw JSON/CSV outputs, `SHA256SUMS.txt`, and `generate_figures.py` (which renders all 300+ DPI figures locally on demand into gitignored `benchmarks/figures/`). Because `pyproject.toml` packages only `vcw/` and `data/`, keeping `benchmarks/` at the repository root does not affect `uv sync --extra cosmors` or `uv run vcw on`. Reproduce all benchmarks locally with `uv run --extra cosmors --extra dev python benchmarks/run_all.py` and verify all checksums and invariants with `uv run python benchmarks/verify_suite.py`.

## Tunnel sharing (`--share`)

```bash
uv run vcw --share --port 8765
cloudflared tunnel --url http://127.0.0.1:8765
```

`--share` binds strictly to `127.0.0.1`. Remote tunnel visitors cannot launch a host terminal, execute local `ORCA` binaries, or run live `GROMACS` processes, and all host filesystem paths are scrubbed.

## Known limitations

Stage 3 executes fast Steepest-Descent PME energy minimization (reporting single-frame real-space solute-water `E_SR`, not an ensemble hydration energy) and short picosecond `253.15 K` NVT/NPT relaxation (`< 2 s`; short-NPT box density is still relaxing, as full sub-zero glass-relaxation studies require microsecond trajectories), and assigns an automated `MMFF94`/`UFF`-derived `12-6` ligand approximation (publication free-energy workflows use `RESP` or `OpenFF Sage` parameterizations). Stage 2 continuum models evaluate equilibrium solvation against a supercooled-liquid reference state at `253.15 K` on single conformers and do not model crystal-growth kinetics. Stage 4 multi-solute `Glass score (0-1)` predictions, range-gated `CWR` fits (`Out of range` outside calibrated Hopkins Table 1 or clinical `VS55`/`VMP`/`DP6` windows), and illustrative reference-cell (`Lp = 0.65 um/(min*atm)`) molar `2P` volume bounds remain pre-lab model estimates (`in_training_domain = false`) until calibrated against experimental assay plates and cell-specific `Lp`/`Ps` parameters for your target biology.

## Verification, citation, and licensing

Run `uv run --extra dev --extra cosmors pytest -v` (or `.venv/bin/pytest -v`) to execute the full test suite. Cite this release using `CITATION.cff` (`v1.9.4`, archival Zenodo DOI `https://doi.org/10.5281/zenodo.25648234`). Copyright (c) 2026 [Sujal Gupta](https://sujalgupta.vercel.app) (`sujalguptaofficial@gmail.com`). Distributed under the **GNU Affero General Public License v3.0** (`AGPL-3.0-only`, see `LICENSE` and `NOTICE`). For separate commercial licensing of proprietary deployments outside `AGPL-3.0`, contact `sujalguptaofficial@gmail.com`.
