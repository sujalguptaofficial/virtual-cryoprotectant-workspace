# Virtual Cryoprotectant Workspace

[![License: AGPL-3.0-only](https://img.shields.io/badge/License-AGPL--3.0--only-0f766e.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-1f2937.svg)](pyproject.toml)
[![Runtime: Local-First 127.0.0.1](https://img.shields.io/badge/Runtime-Local--First%20127.0.0.1-b45309.svg)](run_workspace.py)
[![Engines: RDKit | COSMO-SAC | GROMACS | LightGBM](https://img.shields.io/badge/Engines-RDKit%20%7C%20COSMO--SAC%20%7C%20GROMACS%20%7C%20LightGBM-374151.svg)](NOTICE)

Author: [Sujal Gupta](https://sujalgupta.vercel.app) (`sujalguptaofficial@gmail.com`) | GitHub: [sujalguptaofficial-create](https://github.com/sujalguptaofficial-create)  
License: GNU Affero General Public License v3.0 (`AGPL-3.0-only`, see `LICENSE` and `NOTICE`)

Virtual Cryoprotectant Workspace (`VCW`) is a local-first computational cryobiology workbench for aqueous cryoprotectant discovery, continuum solvation thermodynamics, sub-zero rheology and `TIP4P/Ice` molecular dynamics, and 96-well formulation synthesis. All chemical structures, quantum profiles, GROMACS boxes, and assay CSVs execute locally on `127.0.0.1` with zero cloud uploads and zero login gates.

## Step-by-step download and automatic setup

To download, verify every scientific dependency, and launch Virtual Cryoprotectant Workspace automatically, follow the steps below.

### Step 1: paste one command into your terminal

Open **Terminal** (on macOS or Linux / WSL2) or **Command Prompt / PowerShell** (on Windows), paste the single command for your system, and press **Enter**:

**macOS or Linux / WSL2 (Terminal):**

```bash
printf '\n==============================================================================\n  ##### #   #   ###   #   # #   #   #   #  ###  #   #\n    #   #   #  #   #  ##  # #  #     # #  #   # #   #\n    #   #####  #####  # # # ###       #   #   # #   #\n    #   #   #  #   #  #  ## #  #      #   #   # #   #\n    #   #   #  #   #  #   # #   #     #    ###   ###\n\n  Welcome to Virtual Cryoprotectant Workspace by Sujal Gupta\n  https://github.com/sujalguptaofficial-create/virtual-cryoprotectant-workspace\n==============================================================================\n\nStarting automatic download and system requirement check...\n\n' && VCW_CLONED=0 && { [ -d virtual-cryoprotectant-workspace ] || { git clone https://github.com/sujalguptaofficial-create/virtual-cryoprotectant-workspace.git virtual-cryoprotectant-workspace && VCW_CLONED=1; }; } && cd virtual-cryoprotectant-workspace && if [ "$(uname -s)" = "Darwin" ]; then VCW_WELCOME_SHOWN=1 VCW_REPO_CLONED="$VCW_CLONED" ./start_mac.command; else VCW_WELCOME_SHOWN=1 VCW_REPO_CLONED="$VCW_CLONED" ./start_linux.sh; fi
```

**Windows (Command Prompt or PowerShell):**

```bat
cmd /v:on /c "echo. & echo ============================================================================== & echo   ##### #   #   ###   #   # #   #   #   #  ###  #   # & echo     #   #   #  #   #  ##  # #  #     # #  #   # #   # & echo     #   #####  #####  # # # ###       #   #   # #   # & echo     #   #   #  #   #  #  ## #  #      #   #   # #   # & echo     #   #   #  #   #  #   # #   #     #    ###   ### & echo. & echo   Welcome to Virtual Cryoprotectant Workspace by Sujal Gupta & echo   https://github.com/sujalguptaofficial-create/virtual-cryoprotectant-workspace & echo ============================================================================== & echo. & echo Starting automatic download and system requirement check... & echo. & set VCW_REPO_CLONED=0& (if not exist virtual-cryoprotectant-workspace (set VCW_REPO_CLONED=1& git clone https://github.com/sujalguptaofficial-create/virtual-cryoprotectant-workspace.git virtual-cryoprotectant-workspace)) && cd /d virtual-cryoprotectant-workspace && set VCW_WELCOME_SHOWN=1&& call start_windows.bat"
```

### Step 2: let the automatic system check finish

You do not need to install Python packages or quantum profile databases manually. As soon as you press Enter, the launcher executes six automated checks in order:

1. Displays the welcome banner (`Welcome to Virtual Cryoprotectant Workspace by Sujal Gupta`) and clones the repository if not already present.
2. Checks for `uv` and a local Python `3.11+` virtual environment (`.venv`), downloading them automatically if missing.
3. Checks core scientific engines (`RDKit`, `LightGBM`, `scikit-learn`, `SciPy`, `NumPy`, `pandas`, `FastAPI`, plus macOS `libomp`), installing any missing wheels automatically.
4. Checks `openCOSMO-RS` (`opencosmorspy`), installing the solver automatically if missing.
5. Checks `COSMO-SAC` (`NIST VT-2005` + `UD-2017`) sigma profiles and `TU Hamburg ORCA` `.orcacosmo` reference profiles under `~/.vcw_local/`, downloading any missing profile sets automatically.
6. Checks `GROMACS` (`gmx`) on `PATH` (`brew` on macOS, `apt-get` on Linux, `winget` on Windows), prints the `--layer` readiness summary listing every component that was downloaded, and opens `http://127.0.0.1:8765` in your browser.

### Step 3: work in the browser (`http://127.0.0.1:8765`)

- If your browser does not open automatically, paste `http://127.0.0.1:8765` into your address bar.
- To launch again later from inside `virtual-cryoprotectant-workspace`, run `./start_mac.command` (macOS), `./start_linux.sh` (Linux / WSL2), `.\start_windows.bat` (Windows), or `.venv/bin/python run_workspace.py --host 127.0.0.1 --port 8765`.
- You can upload your own vendor `.csv` catalog or lab plate `.csv`, or click any **Stage 01** to **Stage 04** execution button right away to run the built-in demo sample datasets (`data/demo_vendor_catalog.csv` and `data/sample_96well_upload.csv`).
- Click **System check** in the fixed top header at any time to inspect live runtime engine status and copy-paste recovery commands.

## Four-stage computational workflow

### Stage 1: catalog curation (`vcw/stage1_curation.py`)

`curate_catalog_csv` normalizes vendor CSV catalogs in `RDKit`, deduplicates structures by canonical `SMILES` and stereochemical `InChIKey`, and quarantines malformed strings, salts or mixtures (`SALT_OR_MIXTURE`), charged or radical species, `PAINS` alerts, peroxides, epoxides, acyl halides, free aldehydes, anhydrides, and isocyanates. Unreactive amides (`Formamide`, `Acetamide`) pass cleanly. Retained molecules are split into `penetrating_solute` and `extracellular_protectant` (`D-(+)-Trehalose`, `Sucrose`, `D-Raffinose`).

### Stage 2: sigma-profile and ternary solvation (`vcw/stage2_solvation.py`)

`evaluate_solvation_stage` computes screening-charge histograms `P(sigma)`, binary aqueous activity coefficients `ln(gamma)` at `x = 0.20` (`298.15 K` and `253.15 K`), and `50 wt%` ternary `CPA + amide + water` complexation (`Delta ln(gamma_CPA)`, water activity `a_w`, excess Gibbs energy `G^E / RT` at `253.15 K`):

1. `COSMO-SAC` (`vcw/cosmo_sac.py`): pure-Python Lin and Sandler (2002) solver resolving NIST `VT-2005` (`1,432` CAS entries, Mullins et al. 2006) and sibling University of Delaware `UD-2017` (`2,261` `InChIKey` entries, Fingerhut et al. 2017) DMol3 `.cosmo`/`.sigma` profiles from `~/.vcw_local/COSMOSAC` or `VCW_VT2005_DIR`.
2. `openCOSMO-RS` (optional): computes `openCOSMORS24a` `ln(gamma)` when `opencosmorspy` and real `ORCA` `.orcacosmo` profiles (`~/.vcw_local/openCOSMO-RS_py/tests/COSMO_ORCA`, `VCW_ORCACOSMO_DIR`, or browser upload including water mapped to `O`) are present.
3. Uncached structures (`pending_external_qc`): molecules without a cached quantum surface profile (such as non-volatile disaccharides absent from gas-phase databases) leave `ln(gamma)` blank rather than fabricating values, and export an `ORCA 6` `BP86 def2-TZVPD CPCM` `.inp` calculation deck.

### Stage 3: 3D conformers, viscosity & `Tg`, and live GROMACS `TIP4P/Ice` (`vcw/stage3_gromacs.py`)

1. Single-solute hydration & PME minimization (`prepare_3d_solvation_stage`): embeds `ETKDGv3` conformers, generates `MMFF94`/`UFF` ligand `.itp` + `.top` topologies in 4-site `TIP4P/Ice` cryogenic water (Abascal et al. 2005, `Tm = 272.2 K`), runs live `gmx solvate`, `gmx grompp`, Steepest-Descent PME `gmx mdrun`, and `gmx energy` (`Coul-SR` + `LJ-SR` solute-water interaction `kJ/mol`), and exposes the path-sanitized GROMACS console log in the UI.
2. Pure & aqueous rheology + Gordon-Taylor `Tg` (`compute_solute_rheology_and_tg`, `compute_mixture_rheology_and_tg`): compares pure (`25 C`) and standardized `40 wt%` aqueous viscosity (`25 C` and `-20 C` via `Tg`-anchored Vogel-Fulcher-Tammann scaling) plus multi-component Couchman-Karasz / Gordon-Taylor glass-transition temperature `Tg` across every candidate and recipe.
3. Concentrated `100.0 wt%` multi-solute recipe MD (`simulate_cocktail_md_box`): packs stoichiometric multi-molecule `CPA + amide + sugar + TIP4P/Ice` periodic boxes via `gmx insert-molecules` + `gmx solvate` and executes live `253.15 K` (`-20 C`) Steepest-Descent + NVT/NPT equilibration (`V-rescale` + `C-rescale`).

### Stage 4: 96-well recipe synthesis, Kleinhans `2P` biophysics, and `CWR` (`vcw/pipeline_al.py`)

`run_active_learning_plate` synthesizes 96 mass-balanced `100.0 +/- 0.1 wt%` formulations (`A1..F12` multi-solute candidates, `G1..G12` haze boundary titration, `H1..H4` positive glass controls, `H5..H12` ice controls) using a 5-seed bootstrap `LightGBM` ensemble paired with Stage 2 `ln(gamma, 253.15 K)`, mixture viscosity and Gordon-Taylor `Tg`, Hopkins et al. (*Cryobiology* 2012, Table 1, `PMC3500404`) critical warming rate (`CWR`) scaling with multi-solute `Tg` synergy, and an unconditionally A-stable Kleinhans (*Cryobiology* 1998) Two-Parameter (`2P`) coupled cell-water + permeable-CPA ODE solver (`Vmin / V0` shrinkage and `Vmax / V0` washout swelling).

## Architecture and external profile licensing

All application code is licensed under `AGPL-3.0-only`, while third-party quantum profile databases and optional binaries stay outside the repository in `~/.vcw_local/`:

| Component | Location | License / Terms | Role |
| :--- | :--- | :--- | :--- |
| `vcw/` core, `COSMO-SAC`, `2P` solver, Web UI | Bundled in repository | `AGPL-3.0-only` (NIST math in `NOTICE`) | Stages 1 to 4 server, physics kernels, and UI |
| `RDKit`, `LightGBM`, `FastAPI`, `SciPy` | Installed via `uv sync` | `BSD-3-Clause` / `MIT` | Cheminformatics, tree ensembles, and HTTP API |
| `VT-2005` & `UD-2017` `.cosmo` / `.sigma` | External (`~/.vcw_local/COSMOSAC` or `VCW_VT2005_DIR`) | Upstream academic non-commercial (NIST) | Stage 2 & Stage 4 `COSMO-SAC` sigma profiles |
| `opencosmorspy` + `ORCA` `.orcacosmo` | Optional (`--extra cosmors`, `VCW_ORCACOSMO_DIR`) | `LGPL-3.0` / `ORCA` EULA | Stage 2 `openCOSMORS24a` activity coefficients |
| `GROMACS` (`gmx`) | Optional host binary (`brew` / `apt` / `winget`) | `LGPL-2.1` | Stage 3 `TIP4P/Ice` solvation, PME EM, and `253 K` NPT |

```text
virtual-cryoprotectant-workspace/
|-- vcw/                  # FastAPI app, schemas, stage1..3 modules, cosmo_sac, pipeline_al, static UI
|-- data/                 # Cited literature vitrification seed, Hopkins 2012 CWR, PubChem & demo catalogs
|-- tests/                # Full pytest + Node VM verification suite (science honesty, parity, security)
|-- .github/              # CI workflow, CONTRIBUTING.md, and SECURITY.md
|-- run_workspace.py      # Local 127.0.0.1 launcher, auto-preflight setup, and --share tunnel guard
`-- CITATION.cff          # Machine-readable citation metadata (alongside LICENSE and NOTICE)
```

## Tunnel sharing (`--share`)

```bash
.venv/bin/python run_workspace.py --share --port 8765
cloudflared tunnel --url http://127.0.0.1:8765
```

`--share` binds strictly to `127.0.0.1`. Remote tunnel visitors cannot launch a host terminal, execute local `ORCA` binaries, or trigger heavy `GROMACS` cocktail MD (`HTTP 403`), and all host filesystem paths are scrubbed.

## Known limitations

Stage 3 executes fast Steepest-Descent PME energy minimization and short picosecond `253.15 K` NPT equilibration (`< 1 s`) rather than microsecond glass-relaxation trajectories, and uses automated `MMFF94`/`UFF` partial charges rather than `RESP` or `OpenFF Sage` free-energy charges. Stage 2 continuum models evaluate equilibrium solvation rather than crystal-growth kinetics. Stage 4 multi-solute glass probabilities, `Tg`-synergy `CWR` estimates, and reference-cell (`Lp = 0.65 um/(min*atm)`) `2P` volume bounds remain pre-lab model estimates (`in_training_domain = false`) until calibrated against assay plates and cell-specific `Lp`/`Ps` parameters for your target biology.

## Verification and licensing

Run `.venv/bin/pytest -v` to execute the full test suite. Copyright (c) 2026 [Sujal Gupta](https://sujalgupta.vercel.app) (`sujalguptaofficial@gmail.com`). Distributed under the **GNU Affero General Public License v3.0** (`AGPL-3.0-only`, see `LICENSE` and `NOTICE`). For separate commercial licensing of proprietary deployments outside `AGPL-3.0`, contact `sujalguptaofficial@gmail.com`.
