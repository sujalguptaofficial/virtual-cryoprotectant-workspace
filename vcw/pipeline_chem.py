# Copyright 2026 Sujal Gupta
# SPDX-License-Identifier: AGPL-3.0-only (see LICENSE)

"""Stages 1-3 chemistry facade re-exporting stage1_curation, stage2_solvation, and stage3_gromacs."""

from __future__ import annotations

from vcw.stage1_curation import (
    DATA_DIR,
    PACKAGE_ROOT,
    _get_pains_catalog,
    _pick_column,
    _render_molecule_svg,
    curate_catalog_csv,
)
from vcw.stage2_solvation import (
    ANGSTROM_PER_BOHR,
    DEFAULT_SANDBOX_ORCACOSMO_DIR,
    DEFAULT_USER_ORCACOSMO_DIR,
    _averaged_sigma,
    _build_orca6_cpcm_input,
    _compute_rdkit_cavity_volume_a3,
    _find_orca_binary,
    _load_opencosmors_engine,
    _opencosmors_ln_gamma,
    _parse_orcacosmo_text,
    _parse_uploaded_vt2005_map,
    _profile_on_vt2005_grid,
    _run_orca_for_profile,
    _scan_orcacosmo_dir,
    _smiles_from_orcacosmo_atoms,
    _surface_area_split,
    build_orca_command,
    evaluate_solvation_stage,
    probe_orcacosmo_status,
    resolve_orcacosmo_dir,
)
from vcw.stage3_gromacs import (
    _build_equilibration_mdp,
    _build_ligand_gromacs_topology,
    _deterministic_hydration_shell,
    _find_gmx_binary,
    _format_solute_gro,
    _solvate_with_gromacs,
    prepare_3d_solvation_stage,
)

__all__ = [
    "ANGSTROM_PER_BOHR",
    "DATA_DIR",
    "DEFAULT_SANDBOX_ORCACOSMO_DIR",
    "DEFAULT_USER_ORCACOSMO_DIR",
    "PACKAGE_ROOT",
    "_averaged_sigma",
    "_build_equilibration_mdp",
    "_build_ligand_gromacs_topology",
    "_build_orca6_cpcm_input",
    "_compute_rdkit_cavity_volume_a3",
    "_deterministic_hydration_shell",
    "_find_gmx_binary",
    "_find_orca_binary",
    "_format_solute_gro",
    "_get_pains_catalog",
    "_load_opencosmors_engine",
    "_opencosmors_ln_gamma",
    "_parse_orcacosmo_text",
    "_parse_uploaded_vt2005_map",
    "_pick_column",
    "_profile_on_vt2005_grid",
    "_render_molecule_svg",
    "_run_orca_for_profile",
    "_scan_orcacosmo_dir",
    "_smiles_from_orcacosmo_atoms",
    "_solvate_with_gromacs",
    "_surface_area_split",
    "build_orca_command",
    "curate_catalog_csv",
    "evaluate_solvation_stage",
    "prepare_3d_solvation_stage",
    "probe_orcacosmo_status",
    "resolve_orcacosmo_dir",
]
