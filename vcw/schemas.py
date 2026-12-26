# Copyright 2026 Sujal Gupta
# SPDX-License-Identifier: AGPL-3.0-only (see LICENSE)

"""Data schemas, provenance tags, SHA-256 helpers, and mass-balance checks."""

from __future__ import annotations

import hashlib
import math
import re
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MASS_BALANCE_TARGET_WT_PCT: float = 100.0
MASS_BALANCE_TOLERANCE_WT_PCT: float = 0.1


class DataOrigin(str, Enum):
    """Explicit provenance tag attached to every scientific record."""

    computed_rdkit = "computed_rdkit"
    literature_measured = "literature_measured"
    uploaded_assay = "uploaded_assay"
    pending_external_qc = "pending_external_qc"
    model_prediction = "model_prediction"
    cosmo_sac_vt2005 = "cosmo_sac_vt2005"
    cosmo_sac_ud2017 = "cosmo_sac_ud2017"
    opencosmors_orca = "opencosmors_orca"
    display_placement_not_md = "display_placement_not_md"
    gromacs_solvate = "gromacs_solvate"


class CryoRole(str, Enum):
    """Functional class assigned during Stage 1 catalog screening."""

    penetrating_solute = "penetrating_solute"
    extracellular_protectant = "extracellular_protectant"


class VitrificationState(str, Enum):
    """Observed physical state upon cooling to cryogenic temperature."""

    glass = "glass"
    haze = "haze"
    ice = "ice"
    empty = "empty"


def sha256_bytes(data: bytes) -> str:
    """Return lowercase hexadecimal SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    """Return lowercase hexadecimal SHA-256 digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path | str) -> str:
    """Stream a file from disk in 64 KB blocks and return its SHA-256 digest."""
    file_path = Path(path)
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_sha256(value: bytes | str | Path) -> str:
    """Compute SHA-256 for bytes, a file path if Path is given, or text."""
    if isinstance(value, bytes):
        return sha256_bytes(value)
    if isinstance(value, Path):
        return sha256_file(value)
    if isinstance(value, str):
        return sha256_text(value)
    raise TypeError(f"Unsupported input type for SHA-256: {type(value)!r}")


def validate_mass_balance_wt_pct(
    components_wt_pct: Sequence[float] | Mapping[str, float],
    tolerance: float = MASS_BALANCE_TOLERANCE_WT_PCT,
) -> float:
    """Verify that component weight percentages are non-negative and sum to 100.0 +/- 0.1 wt%."""
    if isinstance(components_wt_pct, Mapping):
        items = list(components_wt_pct.items())
    else:
        items = [(f"component_{idx}", val) for idx, val in enumerate(components_wt_pct)]

    if not items:
        raise ValueError("Formulation mass balance requires at least one component.")

    total = 0.0
    for label, raw_val in items:
        val = float(raw_val)
        if not math.isfinite(val):
            raise ValueError(f"Component '{label}' has a non-finite wt% value: {raw_val!r}")
        if val < -1e-9 or val > 100.0 + tolerance:
            raise ValueError(
                f"Component '{label}' wt% ({val:.3f}) must lie between 0.0 and 100.0."
            )
        total += val

    if abs(total - MASS_BALANCE_TARGET_WT_PCT) > tolerance + 1e-9:
        detail = ", ".join(f"{k}={float(v):.2f}%" for k, v in items)
        raise ValueError(
            f"Mass balance violation: formulation components sum to {total:.3f} wt% "
            f"(expected {MASS_BALANCE_TARGET_WT_PCT:.1f} +/- {tolerance:.1f} wt%; {detail})."
        )
    return round(total, 4)


_CAS_CHECKSUM_RE = re.compile(r"^([1-9]\d{1,6})-(\d{2})-(\d)$")


def is_valid_cas_number(cas: str | None) -> bool:
    """Validate CAS Registry Number syntax and modulo-10 check digit."""
    if not cas:
        return False
    m = _CAS_CHECKSUM_RE.match(str(cas).strip())
    if not m:
        return False
    digits = m.group(1) + m.group(2)
    expected_check = int(m.group(3))
    checksum = sum(int(ch) * (idx + 1) for idx, ch in enumerate(reversed(digits))) % 10
    return checksum == expected_check


class Stage1FilterRequest(BaseModel):
    """Parameters for Stage 1 RDKit catalog curation."""

    model_config = ConfigDict(extra="ignore")

    csv_text: str | None = Field(default=None, max_length=2_000_000)
    max_penetrating_mw: float = Field(default=180.0, gt=20.0, le=500.0)
    max_penetrating_logp: float = Field(default=0.5, ge=-10.0, le=5.0)
    min_h_bonds: int = Field(default=1, ge=0, le=20)
    max_extracellular_mw: float = Field(default=600.0, gt=100.0, le=2000.0)

    @model_validator(mode="after")
    def _check_mw_bounds(self) -> Stage1FilterRequest:
        if self.max_penetrating_mw > self.max_extracellular_mw:
            raise ValueError(
                f"max_penetrating_mw ({self.max_penetrating_mw}) must not exceed max_extracellular_mw ({self.max_extracellular_mw})."
            )
        return self


def _validate_candidate_smiles_lengths(candidates: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    if not candidates:
        return candidates
    for idx, cand in enumerate(candidates):
        if not isinstance(cand, dict):
            raise ValueError(f"Candidate entry at index {idx} must be a JSON object.")
        for key in ("canonical_smiles", "smiles", "input_smiles"):
            val = cand.get(key)
            if val is not None and len(str(val)) > 500:
                raise ValueError(f"Candidate at index {idx} has {key} longer than 500 characters.")
    return candidates


class CuratedCandidate(BaseModel):
    """Validated cryoprotectant candidate output from Stage 1."""

    model_config = ConfigDict(extra="allow")

    catalog_id: str
    chemical_name: str
    cas_number: str | None = None
    input_smiles: str
    canonical_smiles: str
    inchikey: str
    cryo_role: Literal["penetrating_solute", "extracellular_protectant"]
    mw: float = Field(gt=0.0)
    logp: float
    tpsa: float = Field(ge=0.0)
    hbd: int = Field(ge=0)
    hba: int = Field(ge=0)
    rotatable_bonds: int = Field(ge=0)
    heavy_atoms: int = Field(ge=1)
    price_usd_per_100g: float | None = None
    svg_2d: str
    data_origin: DataOrigin = DataOrigin.computed_rdkit


class QuarantinedCompound(BaseModel):
    """Audit record for any compound rejected during Stage 1 curation."""

    model_config = ConfigDict(extra="allow")

    row_number: int = Field(ge=1)
    catalog_id: str
    chemical_name: str
    raw_smiles: str
    canonical_smiles: str | None = None
    reason_code: str
    reason_detail: str
    matched_rule: str


class Stage2SolvationRequest(BaseModel):
    """Parameters for Stage 2 sigma-profile and openCOSMO-RS evaluation."""

    model_config = ConfigDict(extra="ignore")

    candidates: list[dict[str, Any]] | None = Field(default=None, max_length=500)
    temps_k: list[float] = Field(default_factory=lambda: [298.15, 253.15])
    solute_mole_fraction: float = Field(default=0.20, gt=0.0, lt=1.0)
    ternary_cpa_wt_pct: float = Field(default=30.0, gt=0.0, lt=90.0)
    ternary_amide_wt_pct: float = Field(default=20.0, gt=0.0, lt=90.0)
    # Optional real ORCA .orcacosmo files keyed by SMILES; text is parsed only, never executed
    uploaded_orcacosmo: dict[str, str] | None = None
    # Optional two-column VT-2005 sigma profiles keyed by SMILES or CAS
    uploaded_vt2005: dict[str, str] | None = None
    uploaded_sigma_profiles: dict[str, str] | None = None
    # Experimental: run a local ORCA binary on the generated input deck (local requests only)
    run_orca: bool = False

    @field_validator("candidates")
    @classmethod
    def _check_candidates(cls, value: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
        return _validate_candidate_smiles_lengths(value)

    @field_validator("temps_k")
    @classmethod
    def _check_temps(cls, value: list[float]) -> list[float]:
        if not value:
            raise ValueError("At least one temperature in Kelvin is required.")
        cleaned: list[float] = []
        seen: set[float] = set()
        for temp in value:
            if not math.isfinite(temp) or temp < 150.0 or temp > 450.0:
                raise ValueError(f"Temperature {temp} K is outside physical liquid range.")
            rounded = round(float(temp), 2)
            if rounded not in seen:
                seen.add(rounded)
                cleaned.append(rounded)
        return cleaned

    @model_validator(mode="after")
    def _check_ternary_sum(self) -> Stage2SolvationRequest:
        if self.ternary_cpa_wt_pct + self.ternary_amide_wt_pct > 95.0:
            raise ValueError(
                "ternary_cpa_wt_pct + ternary_amide_wt_pct must not exceed 95.0 wt% (at least 5.0 wt% water is required)."
            )
        return self


class Stage2OrcaSingleRequest(BaseModel):
    """Parameters for running or loading a single local ORCA 6 CPCM profile during Stage 2."""

    model_config = ConfigDict(extra="ignore")

    catalog_id: str = Field(default="CAND_001", min_length=1, max_length=80)
    chemical_name: str = Field(default="Solute", min_length=1, max_length=160)
    canonical_smiles: str = Field(..., min_length=1, max_length=500)


class Stage2OrcaJobStartRequest(BaseModel):
    """Parameters for starting a server-side background Stage 2 ORCA 6 job that survives browser reloads."""

    model_config = ConfigDict(extra="ignore")

    candidates: list[dict[str, Any]] = Field(..., min_length=1, max_length=500)
    queue: list[Stage2OrcaSingleRequest] | None = Field(default=None, max_length=500)
    temps_k: list[float] = Field(default_factory=lambda: [298.15, 253.15], min_length=1, max_length=8)
    solute_mole_fraction: float = Field(default=0.20, gt=0.0, lt=1.0)
    ternary_cpa_wt_pct: float = Field(default=30.0, gt=0.0, lt=90.0)
    ternary_amide_wt_pct: float = Field(default=20.0, gt=0.0, lt=90.0)
    uploaded_orcacosmo: dict[str, str] | None = None
    uploaded_vt2005: dict[str, str] | None = None
    uploaded_sigma_profiles: dict[str, str] | None = None
    stage1_run_id: int = Field(default=1, ge=0)
    stage1_snapshot: dict[str, Any] | None = None

    @field_validator("candidates")
    @classmethod
    def _check_job_candidates(cls, value: list[dict[str, Any]]) -> list[dict[str, Any]]:
        checked = _validate_candidate_smiles_lengths(value)
        return checked if checked is not None else value

    @field_validator("temps_k")
    @classmethod
    def _validate_job_temps(cls, value: list[float]) -> list[float]:
        cleaned: list[float] = []
        seen: set[float] = set()
        for temp in value:
            if not math.isfinite(temp) or temp < 150.0 or temp > 450.0:
                raise ValueError(f"Temperature {temp} K is outside physical liquid range.")
            rounded = round(float(temp), 2)
            if rounded not in seen:
                seen.add(rounded)
                cleaned.append(rounded)
        return cleaned

    @model_validator(mode="after")
    def _check_job_ternary_sum(self) -> Stage2OrcaJobStartRequest:
        if self.ternary_cpa_wt_pct + self.ternary_amide_wt_pct > 95.0:
            raise ValueError(
                "ternary_cpa_wt_pct + ternary_amide_wt_pct must not exceed 95.0 wt% (at least 5.0 wt% water is required)."
            )
        return self


class SolvationRecord(BaseModel):
    """Solvation and surface charge record for a single candidate."""

    model_config = ConfigDict(extra="allow")

    catalog_id: str
    chemical_name: str
    canonical_smiles: str
    cryo_role: str = "penetrating_solute"
    # Engine that produced the headline ln(gamma) values; null numbers when pending_external_qc
    status: Literal["cosmo_sac_vt2005", "cosmo_sac_ud2017", "opencosmors_orca", "pending_external_qc"]
    provenance: Literal["cosmo_sac_vt2005", "cosmo_sac_ud2017", "opencosmors_orca", "pending_external_qc"]
    data_origin: DataOrigin
    headline_engine: Literal["cosmo_sac_vt2005", "cosmo_sac_ud2017", "opencosmors_orca"] | None = None
    ln_gamma_engine: str | None = None
    profile_source: str | None = None
    sigma_profile_source: str | None = None
    license_note: str | None = None
    reason: str | None = None
    total_area_a2: float | None = None
    total_volume_a3: float | None = None
    hbd_area_a2: float | None = None
    nonpolar_area_a2: float | None = None
    hba_area_a2: float | None = None
    sigma_profile: list[float] | None = None
    ln_gamma_298k: float | None = None
    ln_gamma_253k: float | None = None
    ln_gamma_by_temp_k: dict[str, float | None] = Field(default_factory=dict)
    cosmo_sac_ln_gamma_298k: float | None = None
    cosmo_sac_ln_gamma_253k: float | None = None
    cosmo_sac_reason: str | None = None
    opencosmors_ln_gamma_298k: float | None = None
    opencosmors_ln_gamma_253k: float | None = None
    opencosmors_reason: str | None = None
    cosmo_sac: dict[str, Any] = Field(default_factory=dict)
    opencosmors: dict[str, Any] = Field(default_factory=dict)
    orca_inp_filename: str
    orca_inp_content: str


class TernaryCocktailRecord(BaseModel):
    """Ternary CPA + amide modulator + water solvation record at sub-zero vitrification concentration."""

    model_config = ConfigDict(extra="allow")

    cocktail_id: str
    penetrating_cpa_name: str
    penetrating_cpa_smiles: str
    amide_modulator_name: str
    amide_modulator_smiles: str
    penetrating_cpa_wt_pct: float = Field(gt=0.0, lt=100.0)
    amide_modulator_wt_pct: float = Field(gt=0.0, lt=100.0)
    water_wt_pct: float = Field(gt=0.0, lt=100.0)
    mole_fractions: list[float] = Field(default_factory=list)
    status: Literal["cosmo_sac_vt2005", "cosmo_sac_ud2017", "opencosmors_orca", "pending_external_qc"]
    provenance: Literal["cosmo_sac_vt2005", "cosmo_sac_ud2017", "opencosmors_orca", "pending_external_qc"]
    engine: Literal["cosmo_sac_vt2005", "cosmo_sac_ud2017", "opencosmors_orca"] | None = None
    ln_gamma_cpa_253k: float | None = None
    ln_gamma_amide_253k: float | None = None
    ln_gamma_water_253k: float | None = None
    water_activity_253k: float | None = None
    excess_gibbs_ge_rt_253k: float | None = None
    synergy_delta_lng_cpa_253k: float | None = None
    cosmo_sac_ln_gamma_cpa_253k: float | None = None
    cosmo_sac_ln_gamma_amide_253k: float | None = None
    cosmo_sac_water_activity_253k: float | None = None
    cosmo_sac_ge_rt_253k: float | None = None
    cosmo_sac_synergy_delta_lng_cpa_253k: float | None = None
    opencosmors_ln_gamma_cpa_253k: float | None = None
    opencosmors_ln_gamma_amide_253k: float | None = None
    opencosmors_water_activity_253k: float | None = None
    opencosmors_ge_rt_253k: float | None = None
    opencosmors_synergy_delta_lng_cpa_253k: float | None = None
    reason: str | None = None


class Stage3PrepRequest(BaseModel):
    """Parameters for Stage 3 3D conformer relaxation and GROMACS box generation."""

    model_config = ConfigDict(extra="ignore")

    candidates: list[dict[str, Any]] | None = Field(default=None, max_length=100)
    run_gmx_solvate: bool = False
    run_gmx_em: bool = True
    box_nm: float = Field(default=3.0, ge=2.0, le=8.0)

    @field_validator("candidates")
    @classmethod
    def _check_candidates(cls, value: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
        return _validate_candidate_smiles_lengths(value)


class ExtraSoluteSlot(BaseModel):
    """Additional solute component beyond the three primary slots (enables 2+ penetrating solutes such as DP6, VS55, VMP, M22)."""

    model_config = ConfigDict(extra="ignore")

    name: str = Field(..., min_length=1, max_length=120)
    smiles: str = Field(default="", max_length=500)
    pct: float = Field(..., ge=0.0, le=100.0)
    role: Literal["penetrating", "amide", "sugar"] = "penetrating"


class Stage3CocktailMDRequest(BaseModel):
    """Parameters for Stage 3 multi-solute concentrated 100.0 wt% cocktail GROMACS simulation."""

    model_config = ConfigDict(extra="ignore")

    penetrating_cpa_name: str = Field(default="Dimethyl sulfoxide", max_length=120)
    penetrating_cpa_smiles: str = Field(default="", max_length=500)
    penetrating_cpa_pct: float = Field(default=24.0, ge=0.0, le=100.0)
    amide_modulator_name: str = Field(default="Formamide", max_length=120)
    amide_modulator_smiles: str = Field(default="", max_length=500)
    amide_modulator_pct: float = Field(default=14.0, ge=0.0, le=100.0)
    extracellular_sugar_name: str = Field(default="D-(+)-Trehalose", max_length=120)
    extracellular_sugar_smiles: str = Field(default="", max_length=500)
    extracellular_sugar_pct: float = Field(default=6.0, ge=0.0, le=100.0)
    extra_solutes: list[ExtraSoluteSlot] = Field(default_factory=list, max_length=12)
    water_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    box_nm: float = Field(default=2.4, ge=2.0, le=4.5)
    temp_k: float = Field(default=253.15, ge=180.0, le=340.0)
    npt_steps: int = Field(default=100, ge=0, le=2500)
    run_gmx_md: bool = True
    candidates: list[dict[str, Any]] | None = Field(default=None, max_length=100)

    @field_validator("candidates")
    @classmethod
    def _check_candidates(cls, value: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
        return _validate_candidate_smiles_lengths(value)


class Stage3ConformerRecord(BaseModel):
    """3D conformer, force-field relaxation, rheology/Tg, and GROMACS solvation/EM record."""

    model_config = ConfigDict(extra="allow")

    catalog_id: str
    chemical_name: str
    canonical_smiles: str
    atom_count_with_h: int = Field(ge=1)
    force_field: Literal["MMFF94", "UFF"]
    energy_initial: float
    energy_minimized: float
    energy_initial_kcal_mol: float
    energy_minimized_kcal_mol: float
    energy_delta_kcal_mol: float
    radius_of_gyration_a: float = Field(ge=0.0)
    box_nm: float = Field(gt=0.0)
    gmx_solvated: bool
    water_molecules_in_box: int = Field(ge=0)
    shell_provenance: Literal["display_placement_not_md", "gromacs_solvate"]
    shell_waters_provenance: Literal["display_placement_not_md", "gromacs_solvate"]
    gmx_em_executed: bool = False
    gmx_em_steps: int | None = None
    gmx_em_converged: bool | None = None
    gmx_em_potential_kj_mol: float | None = None
    gmx_em_fmax_kj_mol_nm: float | None = None
    gmx_solute_water_coul_kj_mol: float | None = None
    gmx_solute_water_lj_kj_mol: float | None = None
    gmx_solute_water_interaction_kj_mol: float | None = None
    gmx_em_snapshot_solute_water_sr_kj_mol: float | None = None
    gmx_box_density_g_l: float | None = None
    gmx_terminal_log: str = ""
    hbond_contacts_2p9a: int = Field(default=0, ge=0)
    first_shell_waters_3p6a: int = Field(default=0, ge=0)
    pure_state_298k: Literal["liquid", "crystalline_solid"] = "liquid"
    pure_viscosity_298k_mpas: float | None = None
    aq_viscosity_40wt_298k_mpas: float | None = None
    aq_viscosity_40wt_253k_mpas: float | None = None
    viscosity_tier: Literal["low", "moderate", "high", "very_high"] = "low"
    tg_pure_c: float | None = None
    tg_40wt_c: float | None = None
    rheology_source: str = ""
    gro_filename: str
    gro_content: str
    mdp_filename: str
    mdp_content: str
    itp_filename: str = ""
    itp_content: str = ""
    top_filename: str = ""
    top_content: str = ""
    water_model: str = "TIP4P/Ice (Abascal 2005)"
    ligand_charge_method: str = "MMFF94"
    force_field_note: str = ""
    viewer_3d: dict[str, Any]
    data_origin: DataOrigin = DataOrigin.computed_rdkit


class FormulationRecord(BaseModel):
    """Validated experimental or literature vitrification formulation row."""

    model_config = ConfigDict(extra="allow")

    record_id: str
    penetrating_cpa_name: str = "DMSO"
    penetrating_cpa_smiles: str = "CS(C)=O"
    penetrating_cpa_pct: float = Field(ge=0.0, le=100.0)
    amide_modulator_name: str = "None"
    amide_modulator_smiles: str = ""
    amide_modulator_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    extracellular_sugar_name: str = "None"
    extracellular_sugar_smiles: str = ""
    extracellular_sugar_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    extra_solutes: list[ExtraSoluteSlot] = Field(default_factory=list, max_length=12)
    water_pct: float = Field(ge=0.0, le=100.0)
    state: VitrificationState
    tg_celsius: float | None = None
    viability_pct: float | None = None
    cooling_rate_c_min: float | None = None
    citation: str | None = None
    doi: str | None = None
    data_origin: DataOrigin

    @model_validator(mode="after")
    def _enforce_mass_and_viability(self) -> FormulationRecord:
        extra_total = sum(float(item.pct) for item in self.extra_solutes)
        if self.state == VitrificationState.empty:
            total = (
                self.penetrating_cpa_pct
                + self.amide_modulator_pct
                + self.extracellular_sugar_pct
                + extra_total
                + self.water_pct
            )
            if total > 1e-6 and abs(total - MASS_BALANCE_TARGET_WT_PCT) > MASS_BALANCE_TOLERANCE_WT_PCT:
                raise ValueError(
                    f"Empty well '{self.record_id}' must have 0.0 wt% or 100.0 wt% blank total, got {total:.2f}%."
                )
            if self.viability_pct is not None and not (0.0 <= self.viability_pct <= 100.0):
                raise ValueError(f"Viability percentage must lie in 0..100, got {self.viability_pct}.")
            return self

        balance_components: dict[str, float] = {
            "penetrating_cpa_pct": self.penetrating_cpa_pct,
            "amide_modulator_pct": self.amide_modulator_pct,
            "extracellular_sugar_pct": self.extracellular_sugar_pct,
        }
        for idx_ex, ex in enumerate(self.extra_solutes, start=1):
            balance_components[f"extra_solute_{idx_ex}_pct"] = ex.pct
        balance_components["water_pct"] = self.water_pct
        validate_mass_balance_wt_pct(balance_components)
        # Viability is optional: most published vitrification data report no cell assay
        if self.viability_pct is None:
            return self
        if not math.isfinite(self.viability_pct) or not (0.0 <= self.viability_pct <= 100.0):
            raise ValueError(
                f"Formulation '{self.record_id}' viability_pct ({self.viability_pct}) must lie in 0..100."
            )
        return self


class Stage4ActiveLearningRequest(BaseModel):
    """Parameters for Stage 4 recipe synthesis, plate preview, and assay-guided ranking."""

    model_config = ConfigDict(extra="ignore")

    candidates: list[dict[str, Any]] | None = Field(default=None, max_length=500)
    solvation_records: list[dict[str, Any]] | None = None
    uploaded_orcacosmo: dict[str, str] | None = None
    uploaded_plate_csv: str | None = Field(default=None, max_length=2_000_000)
    exploration_beta: float = Field(default=1.2, ge=0.0, le=5.0)
    viability_floor_pct: float = Field(default=70.0, ge=0.0, le=100.0)

    @field_validator("candidates")
    @classmethod
    def _check_candidates(cls, value: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
        return _validate_candidate_smiles_lengths(value)


class Stage4CustomMixRequest(BaseModel):
    """Parameters for scoring a single interactive 100.0 wt% custom cryovial formulation."""

    model_config = ConfigDict(extra="ignore")

    penetrating_cpa_name: str = Field(default="None", max_length=120)
    penetrating_cpa_smiles: str = Field(default="", max_length=500)
    penetrating_cpa_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    amide_modulator_name: str = Field(default="None", max_length=120)
    amide_modulator_smiles: str = Field(default="", max_length=500)
    amide_modulator_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    extracellular_sugar_name: str = Field(default="None", max_length=120)
    extracellular_sugar_smiles: str = Field(default="", max_length=500)
    extracellular_sugar_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    extra_solutes: list[ExtraSoluteSlot] = Field(default_factory=list, max_length=12)
    water_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    candidates: list[dict[str, Any]] | None = Field(default=None, max_length=500)
    solvation_records: list[dict[str, Any]] | None = None
    uploaded_orcacosmo: dict[str, str] | None = None
    uploaded_plate_csv: str | None = Field(default=None, max_length=2_000_000)
    exploration_beta: float = Field(default=1.2, ge=0.0, le=5.0)
    viability_floor_pct: float = Field(default=70.0, ge=0.0, le=100.0)

    @field_validator("candidates")
    @classmethod
    def _check_candidates(cls, value: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
        return _validate_candidate_smiles_lengths(value)


class PlateWellRecommendation(BaseModel):
    """Single recommended well in the 8x12 (A1..H12) robotic formulation plate."""

    model_config = ConfigDict(extra="allow")

    well_id: str
    row: str
    col: int = Field(ge=1, le=12)
    recipe_id: str
    well_role: Literal["primary_candidate", "boundary_titration", "positive_control", "ice_control"] = "primary_candidate"
    predicted_state: Literal["glass", "haze", "ice"] = "glass"
    penetrating_cpa_name: str
    penetrating_cpa_smiles: str
    penetrating_cpa_pct: float = Field(ge=0.0, le=100.0)
    amide_modulator_name: str
    amide_modulator_smiles: str
    amide_modulator_pct: float = Field(ge=0.0, le=100.0)
    extracellular_sugar_name: str
    extracellular_sugar_smiles: str
    extracellular_sugar_pct: float = Field(ge=0.0, le=100.0)
    extra_solutes: list[ExtraSoluteSlot] = Field(default_factory=list, max_length=12)
    water_pct: float = Field(ge=0.0, le=100.0)
    total_cpa_pct: float = Field(ge=0.0, le=100.0)
    total_solute_pct: float = Field(ge=0.0, le=100.0)
    amide_to_penetrating_ratio: float = Field(ge=0.0)
    pred_glass_prob: float = Field(ge=0.0, le=1.0)
    model_uncertainty: float = Field(ge=0.0)
    # Null when the training data carry no viability measurements
    pred_viability_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    pred_cell_viability_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    meets_viability_floor: bool | None = None
    solute_ln_gamma_253k: float | None = None
    solute_ln_gamma_source: str | None = None
    ternary_ge_rt_253k: float | None = None
    osmolality_osm_kg: float | None = Field(default=None, ge=0.0)
    penetrating_molality_mol_kg: float | None = Field(default=None, ge=0.0)
    loading_protocol: Literal["1-step", "2-step", "3-step ramp"] = "1-step"
    est_cwr_c_min: float | None = Field(default=None, gt=0.0)
    devitrification_risk: Literal["low", "moderate", "high", "unknown"] = "unknown"
    cwr_method_note: str | None = None
    est_tg_c: float | None = None
    est_viscosity_298k_mpas: float | None = Field(default=None, gt=0.0)
    est_viscosity_253k_mpas: float | None = Field(default=None, gt=0.0)
    viscosity_tier: Literal["low", "moderate", "high", "very_high"] = "low"
    cell_vmin_1step_ratio: float | None = Field(default=None, gt=0.0, le=1.5)
    cell_vmin_protocol_ratio: float | None = Field(default=None, gt=0.0, le=1.5)
    cell_vmax_washout_ratio: float | None = Field(default=None, gt=0.0, le=100.0)
    osmotic_safety_verdict: Literal["safe", "ramp_protects", "osmotic_stress_risk"] = "safe"
    acquisition_score: float
    active_learning_score: float

    @model_validator(mode="after")
    def _check_well_balance(self) -> PlateWellRecommendation:
        balance_components: dict[str, float] = {
            "penetrating_cpa_pct": self.penetrating_cpa_pct,
            "amide_modulator_pct": self.amide_modulator_pct,
            "extracellular_sugar_pct": self.extracellular_sugar_pct,
        }
        for idx_ex, ex in enumerate(self.extra_solutes, start=1):
            balance_components[f"extra_solute_{idx_ex}_pct"] = ex.pct
        balance_components["water_pct"] = self.water_pct
        validate_mass_balance_wt_pct(balance_components)
        return self
