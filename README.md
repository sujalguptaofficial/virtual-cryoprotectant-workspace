# Virtual Cryoprotectant Workspace

Author: [Sujal Gupta](https://sujalgupta.vercel.app) (`sujalguptaofficial@gmail.com`)  
License: GNU Affero General Public License v3.0 (`AGPL-3.0-only`, see `LICENSE`)

Virtual Cryoprotectant Workspace (`VCW`) is a local-first computational cryobiology workbench for aqueous cryoprotectant discovery, continuum solvation thermodynamics, pre-MD 3D box preparation, and 96-well formulation synthesis. All chemical structures and assay CSVs execute locally on `127.0.0.1` with zero cloud uploads and zero login prompts. Executing each stage unlocks a progression button (`Move to Stage 2`, `Move to Stage 3`, and `Move to Stage 4`) that carries curated structures and solvation records forward into the next stage.

## Quickstart and automatic preflight verification

Requires Python `3.11+` (`uv` recommended). On first launch, `/api/system/preflight` runs a one-time check of all required Python packages (`RDKit`, `LightGBM`, `scikit-learn`, `SciPy`, `NumPy`, `pandas`), stage modules, and reference datasets before unlocking the workspace. If any required file or package is later deleted or removed, the diagnostic modal identifies the missing files and provides copy-paste terminal recovery commands.

macOS or Linux / WSL2:

```bash
git clone <repository-url> virtual-cryoprotectant-workspace
cd virtual-cryoprotectant-workspace
uv sync --extra dev
./start_mac.command      # macOS
./start_linux.sh         # Linux / WSL2
# or directly:
.venv/bin/python run_workspace.py --host 127.0.0.1 --port 8765
```

Windows (`PowerShell` or `Command Prompt`):

```powershell
git clone <repository-url> virtual-cryoprotectant-workspace
cd virtual-cryoprotectant-workspace
uv sync --extra dev
.\start_windows.bat
```

## Four-stage computational workflow

### Stage 1: catalog curation (`vcw/stage1_curation.py`)

`curate_catalog_csv` parses vendor CSV catalogs in `RDKit`, deduplicates structures by canonical `SMILES` and `InChIKey`, and quarantines malformed strings, disconnected salts or mixtures (`SALT_OR_MIXTURE`), charged or open-shell species, `PAINS` alerts, peroxides (`[OX2][OX2]`), epoxides (`C1OC1`), acyl halides (`[CX3](=O)[F,Cl,Br,I]`), free aldehydes, anhydrides, and isocyanates. Unreactive amides such as formamide (`NC=O`) and acetamide (`CC(N)=O`) pass cleanly. Survivors are split into `penetrating_solute` (low-MW polar solutes) and `extracellular_protectant` (disaccharides such as `D-(+)-Trehalose` and `Sucrose`) and rendered as 2D `RDKit` coordinates.

### Stage 2: sigma-profile and solvation (`vcw/stage2_solvation.py`)

`evaluate_solvation_stage` computes solute screening-charge histograms `P(sigma)` and aqueous activity coefficients `ln(gamma)` at solute mole fraction `x = 0.20` (`298.15 K` and `253.15 K`) from quantum-chemical surface profiles:

1. `COSMO-SAC` (`vcw/cosmo_sac.py`): pure-Python implementation of Lin and Sandler (2002) calibrated to the `VT-2005` constants (Mullins et al., *Ind. Eng. Chem. Res.* 2006). Because `VT-2005` DMol3 `.cosmo` profiles carry separate upstream academic terms (NIST/BioVia), no `VT-2005` files are bundled in this repository; `start_mac.command` / `start_linux.sh` / `start_windows.bat` or the in-app **Install guide** fetch them into `~/.vcw_local/COSMOSAC/profiles/VT2005` (or set `VCW_VT2005_DIR`).
2. `openCOSMO-RS` (optional): when `opencosmorspy` (`LGPL-3.0`, optional) is installed and real `ORCA` `.orcacosmo` files are supplied (via `~/.vcw_local/openCOSMO-RS_py/tests/COSMO_ORCA`, `VCW_ORCACOSMO_DIR`, or Stage 2 upload, including water mapped to `O`), `VCW` computes `openCOSMORS24a` `ln(gamma)` side by side with `COSMO-SAC`.
3. Ternary vitrification cocktails (`50 wt%` total solute at `253.15 K`): evaluates `30 wt%` penetrating solute + `20 wt%` amide modulator + `50 wt%` water to quantify cross-solute hydrogen-bond stabilization (`Delta ln(gamma_CPA)`), water activity `a_w`, and excess Gibbs energy `G^E / RT`.
4. Uncached structures (`pending_external_qc`): molecules without a cached surface profile leave `P(sigma)` and `ln(gamma)` blank and generate an `ORCA 6` `BP86 def2-TZVPD CPCM` `.inp` input deck.

### Stage 3: pre-MD 3D conformer, ligand `.itp`, and `TIP4P/Ice` box (`vcw/stage3_gromacs.py`)

`prepare_3d_solvation_stage` embeds 3D coordinates with `ETKDGv3`, relaxes intramolecular geometry under `MMFF94` (or `UFF`), and exports automated small-molecule `.itp` and system `.top` GROMACS topologies paired with 4-site `TIP4P/Ice` cryogenic water (Abascal et al., *J. Chem. Phys.* 2005, `Tm = 272.2 K`), a `3.0 x 3.0 x 3.0 nm` `.gro` box, and a `253.15 K` NPT `.mdp` file ready for `gmx grompp` and `gmx mdrun`. When `gmx` is detected on the host machine, explicit 4-site `TIP4P/Ice` water coordinates are packed automatically with `gmx solvate` (`gromacs_solvate`). Otherwise, the 3D viewer places non-overlapping rigid water molecules geometrically (`display_placement_not_md`) strictly for pre-MD steric inspection.

### Stage 4: 96-well recipe generator, osmolality, and CWR screening (`vcw/pipeline_al.py`)

`run_active_learning_plate` combines curated Stage 1 solutes and verified Stage 2 sub-zero solvation affinity (`ln(gamma, 253.15 K)` when available) into 96 diverse `100.0 +/- 0.1 wt%` formulations (`A1..H12`: 72 multi-component vitrification candidates in `A1..F12`, 12 boundary haze titration wells in `G1..G12`, 4 single-solute positive glass benchmarks in `H1..H4`, and 8 single-solute ice dilution controls in `H5..H12`). Each recipe reports stoichiometric osmolality (`Osm/kg H2O`), stepwise osmotic loading tiers (`1-step`, `2-step`, `3-step ramp`), and estimated critical warming rate (`CWR`, `deg C/min`) via log-linear ordinary least-squares fits to Hopkins et al. (*Cryobiology* 2012, Table 1, `PMC3500404`). Stage 4 places the interactive 96-well microplate and graduated volumetric cryovial directly beneath the plate controls, includes a custom `100.0 wt%` formulation scorer (`score_custom_formulation`), and displays all 30 published reference rows (`Hopkins et al. 2012`, `Sampaio-Pinto et al. 2021`, `Ehrlich et al. 2020`). Uploading a measured plate CSV re-fits the `LightGBM` ensemble and activates optional cell-viability gating.

## Copy-paste optional engine installation

Click **Install guide** in the top bar (or paste directly into your terminal; returning to your browser tab updates engine badges automatically):

```bash
# NIST VT-2005 sigma profiles for COSMO-SAC
mkdir -p "$HOME/.vcw_local" && rm -rf "$HOME/.vcw_local/COSMOSAC" && git clone --depth 1 --filter=blob:none --sparse https://github.com/usnistgov/COSMOSAC.git "$HOME/.vcw_local/COSMOSAC" && git -C "$HOME/.vcw_local/COSMOSAC" sparse-checkout set profiles/VT2005

# openCOSMO-RS solver + TU Hamburg ORCA .orcacosmo reference profiles
uv sync --extra cosmors --inexact && mkdir -p "$HOME/.vcw_local" && rm -rf "$HOME/.vcw_local/openCOSMO-RS_py" && git clone --depth 1 --filter=blob:none --sparse https://github.com/TUHH-TVT/openCOSMO-RS_py.git "$HOME/.vcw_local/openCOSMO-RS_py" && git -C "$HOME/.vcw_local/openCOSMO-RS_py" sparse-checkout set tests/COSMO_ORCA
```

Custom profile directories can also be supplied via `VCW_VT2005_DIR` and `VCW_ORCACOSMO_DIR`.

## Tunnel sharing (`--share`)

To share a running local instance temporarily over a reverse tunnel:

```bash
.venv/bin/python run_workspace.py --share --port 8765
# In a second terminal:
cloudflared tunnel --url http://127.0.0.1:8765
```

`--share` binds strictly to `127.0.0.1`. Remote tunnel visitors access the four-stage workspace directly without a login screen, cannot open a local terminal or run local `ORCA` binaries (`HTTP 403`), and never see host filesystem paths.

## Known limitations

Stage 3 prepares 3D conformers, `MMFF94`/`UFF` ligand `.itp` + `.top` topologies, and 4-site `TIP4P/Ice` `.gro` / `.mdp` inputs in milliseconds; it does not execute multi-nanosecond `gmx mdrun` trajectories inside the HTTP server, and production free-energy studies may replace `MMFF94` partial charges with `AM1-BCC` / `OpenFF Sage` charges. When `gmx` is not installed locally, Stage 3 viewer waters are static geometric placements for steric inspection only.

In Stage 2, binary and ternary continuum solvation models capture thermodynamic H-bond affinity rather than glass-transition viscosity kinetics. In Stage 4, pre-lab multi-component glass and analytical `CWR` estimates extrapolate from binary `wt%` literature data (`in_training_domain = false`) until measured 96-well assay plates from your target tissue or cell model are uploaded.

## Verification

```bash
.venv/bin/pytest -v
```

## Licensing

Copyright (c) 2026 [Sujal Gupta](https://sujalgupta.vercel.app) (`sujalguptaofficial@gmail.com`). Distributed under the **GNU Affero General Public License v3.0** (`AGPL-3.0-only`, see `LICENSE` and `NOTICE`). For separate commercial licensing of closed-source or proprietary network deployments, contact `sujalguptaofficial@gmail.com`.
