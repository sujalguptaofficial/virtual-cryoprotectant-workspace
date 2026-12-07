# Contributing to Virtual Cryoprotectant Workspace

Contributions that strengthen physical chemistry rigor, dataset provenance, or cross-platform reliability are welcome.

## Scientific honesty and data provenance rules

1. Never commit fabricated `.orcacosmo`, `.cosmo`, `.sigma`, or wet-lab assay files. Every row in `data/literature_vitrification.csv` and `data/hopkins2012_cwr_benchmark.csv` must cite a verifiable peer-reviewed paper, DOI, and exact published units.
2. Do not bundle third-party quantum profile databases (`VT-2005`, `UD-2017`, or `TUHH COSMO_ORCA`) inside git. External profiles belong in `~/.vcw_local/` or user-configured `VCW_VT2005_DIR` / `VCW_ORCACOSMO_DIR` paths.
3. Preserve strict `100.0 +/- 0.1 wt%` mass-balance validation across all formulation routes and CSV parsers.
4. Label every numerical output clearly with its provenance (`cosmo_sac_vt2005`, `opencosmors_orca`, `pending_external_qc`, `gromacs_solvate`, `display_placement_not_md`, `literature_measured`, `uploaded_assay`, or `model_prediction`).

## Local development and verification

```bash
uv sync --extra dev --extra cosmors
node --check vcw/static/app.js
PYTHONDONTWRITEBYTECODE=1 .venv/bin/pytest -v
```

All pull requests must pass the full pytest and Node VM verification suite without weakening existing tests, and must comply with the GNU Affero General Public License v3.0 (`AGPL-3.0-only`).
