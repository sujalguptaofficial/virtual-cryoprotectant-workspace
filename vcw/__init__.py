# Copyright 2026 Sujal Gupta
# SPDX-License-Identifier: AGPL-3.0-only (see LICENSE)

"""Virtual Cryoprotectant Workspace (vcw) computational chemistry and active learning package."""

from __future__ import annotations

import importlib
from typing import Any

__title__ = "Virtual Cryoprotectant Workspace"
__version__ = "1.9.0"
__author__ = "Sujal Gupta"
__license__ = "AGPL-3.0-only"

_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {
        "app",
        "cosmo_sac",
        "pipeline_al",
        "pipeline_chem",
        "schemas",
        "stage1_curation",
        "stage2_solvation",
        "stage3_gromacs",
        "system_preflight",
    }
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "compute_recipe_osmotic_metrics": ("vcw.pipeline_al", "compute_recipe_osmotic_metrics"),
    "simulate_cell_osmotic_excursion": ("vcw.pipeline_al", "simulate_cell_osmotic_excursion"),
    "estimate_critical_warming_rate": ("vcw.pipeline_al", "estimate_critical_warming_rate"),
    "load_demo_vendor_catalog_csv": ("vcw.pipeline_al", "load_demo_vendor_catalog_csv"),
    "load_literature_vitrification_records": ("vcw.pipeline_al", "load_literature_vitrification_records"),
    "load_sample_96well_upload_csv": ("vcw.pipeline_al", "load_sample_96well_upload_csv"),
    "parse_formulation_csv": ("vcw.pipeline_al", "parse_formulation_csv"),
    "run_active_learning_plate": ("vcw.pipeline_al", "run_active_learning_plate"),
    "score_custom_formulation": ("vcw.pipeline_al", "score_custom_formulation"),
    "SMILES_TO_CAS": ("vcw.cosmo_sac", "SMILES_TO_CAS"),
    "VT2005_LICENSE_NOTE": ("vcw.cosmo_sac", "VT2005_LICENSE_NOTE"),
    "ln_gamma": ("vcw.cosmo_sac", "ln_gamma"),
    "ln_gamma_parts": ("vcw.cosmo_sac", "ln_gamma_parts"),
    "load_vt2005_profile": ("vcw.cosmo_sac", "load_vt2005_profile"),
    "resolve_vt2005_dir": ("vcw.cosmo_sac", "resolve_vt2005_dir"),
    "build_orca_command": ("vcw.pipeline_chem", "build_orca_command"),
    "compute_mixture_rheology_and_tg": ("vcw.pipeline_chem", "compute_mixture_rheology_and_tg"),
    "compute_solute_rheology_and_tg": ("vcw.pipeline_chem", "compute_solute_rheology_and_tg"),
    "curate_catalog_csv": ("vcw.pipeline_chem", "curate_catalog_csv"),
    "evaluate_solvation_stage": ("vcw.pipeline_chem", "evaluate_solvation_stage"),
    "prepare_3d_solvation_stage": ("vcw.pipeline_chem", "prepare_3d_solvation_stage"),
    "simulate_cocktail_md_box": ("vcw.pipeline_chem", "simulate_cocktail_md_box"),
    "CryoRole": ("vcw.schemas", "CryoRole"),
    "CuratedCandidate": ("vcw.schemas", "CuratedCandidate"),
    "DataOrigin": ("vcw.schemas", "DataOrigin"),
    "FormulationRecord": ("vcw.schemas", "FormulationRecord"),
    "PlateWellRecommendation": ("vcw.schemas", "PlateWellRecommendation"),
    "QuarantinedCompound": ("vcw.schemas", "QuarantinedCompound"),
    "SolvationRecord": ("vcw.schemas", "SolvationRecord"),
    "Stage1FilterRequest": ("vcw.schemas", "Stage1FilterRequest"),
    "Stage2SolvationRequest": ("vcw.schemas", "Stage2SolvationRequest"),
    "Stage3CocktailMDRequest": ("vcw.schemas", "Stage3CocktailMDRequest"),
    "Stage3ConformerRecord": ("vcw.schemas", "Stage3ConformerRecord"),
    "Stage3PrepRequest": ("vcw.schemas", "Stage3PrepRequest"),
    "Stage4ActiveLearningRequest": ("vcw.schemas", "Stage4ActiveLearningRequest"),
    "Stage4CustomMixRequest": ("vcw.schemas", "Stage4CustomMixRequest"),
    "TernaryCocktailRecord": ("vcw.schemas", "TernaryCocktailRecord"),
    "VitrificationState": ("vcw.schemas", "VitrificationState"),
    "compute_sha256": ("vcw.schemas", "compute_sha256"),
    "sha256_bytes": ("vcw.schemas", "sha256_bytes"),
    "sha256_file": ("vcw.schemas", "sha256_file"),
    "sha256_text": ("vcw.schemas", "sha256_text"),
    "validate_mass_balance_wt_pct": ("vcw.schemas", "validate_mass_balance_wt_pct"),
}

__all__ = [
    "__title__",
    "__version__",
    "__author__",
    "__license__",
    "SMILES_TO_CAS",
    "VT2005_LICENSE_NOTE",
    "build_orca_command",
    "compute_mixture_rheology_and_tg",
    "compute_recipe_osmotic_metrics",
    "compute_solute_rheology_and_tg",
    "estimate_critical_warming_rate",
    "ln_gamma",
    "ln_gamma_parts",
    "load_vt2005_profile",
    "resolve_vt2005_dir",
    "CryoRole",
    "CuratedCandidate",
    "DataOrigin",
    "FormulationRecord",
    "PlateWellRecommendation",
    "QuarantinedCompound",
    "SolvationRecord",
    "Stage1FilterRequest",
    "Stage2SolvationRequest",
    "Stage3CocktailMDRequest",
    "Stage3ConformerRecord",
    "Stage3PrepRequest",
    "Stage4ActiveLearningRequest",
    "Stage4CustomMixRequest",
    "TernaryCocktailRecord",
    "VitrificationState",
    "compute_sha256",
    "curate_catalog_csv",
    "evaluate_solvation_stage",
    "load_demo_vendor_catalog_csv",
    "load_literature_vitrification_records",
    "load_sample_96well_upload_csv",
    "parse_formulation_csv",
    "prepare_3d_solvation_stage",
    "run_active_learning_plate",
    "score_custom_formulation",
    "sha256_bytes",
    "sha256_file",
    "sha256_text",
    "simulate_cell_osmotic_excursion",
    "simulate_cocktail_md_box",
    "validate_mass_balance_wt_pct",
]


def __getattr__(name: str) -> Any:
    """Load scientific submodules on demand so startup preflight runs even if packages or files are missing."""
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        module_name, attr_name = target
        mod = importlib.import_module(module_name)
        return getattr(mod, attr_name)
    if name in _LAZY_SUBMODULES:
        return importlib.import_module(f"vcw.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__) | set(_LAZY_SUBMODULES))
