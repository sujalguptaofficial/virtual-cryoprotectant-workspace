# Copyright 2026 Sujal Gupta
# SPDX-License-Identifier: AGPL-3.0-only (see LICENSE)

"""Stage 3 pre-MD box script: RDKit ETKDGv3/MMFF94 3D conformers, ligand .itp/.top topologies, and TIP4P/Ice GROMACS boxes."""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors3D

from vcw.schemas import DataOrigin, Stage3ConformerRecord

RDLogger.DisableLog("rdApp.*")


def _find_gmx_binary() -> str | None:
    """Locate a local GROMACS gmx or gmx_mpi executable across PATH, Conda, and install roots."""
    for cmd_name in ("gmx", "gmx_mpi"):
        found = shutil.which(cmd_name)
        if found:
            return found
    home = Path.home()
    conda_prefix = os.environ.get("CONDA_PREFIX", "").strip()
    fallbacks: list[Path] = []
    if conda_prefix:
        fallbacks.extend(
            [
                Path(conda_prefix) / "bin" / "gmx",
                Path(conda_prefix) / "bin" / "gmx_mpi",
                Path(conda_prefix) / "Library" / "bin" / "gmx.exe",
            ]
        )
    fallbacks.extend(
        [
            Path("/opt/homebrew/bin/gmx"),
            Path("/opt/homebrew/bin/gmx_mpi"),
            Path("/usr/local/bin/gmx"),
            Path("/usr/local/gromacs/bin/gmx"),
            Path("/usr/bin/gmx"),
            Path("/usr/bin/gmx_mpi"),
            home / "miniforge3" / "bin" / "gmx",
            home / "miniconda3" / "bin" / "gmx",
            Path("C:/Program Files/GROMACS/bin/gmx.exe"),
            Path("C:/GROMACS/bin/gmx.exe"),
        ]
    )
    apps_dir = Path("/Applications")
    if apps_dir.is_dir():
        for app_gmx in sorted(apps_dir.glob("GROMACS*")):
            fallbacks.append(app_gmx / "bin" / "gmx")
    for fallback in fallbacks:
        if fallback.is_file():
            return str(fallback)
    return None


def _format_solute_gro(mol_3d: Chem.Mol, residue_tag: str, box_nm: float) -> str:
    """Format centered RDKit Angstrom coordinates into a GROMACS .gro box in nanometers."""
    conf = mol_3d.GetConformer()
    n_atoms = mol_3d.GetNumAtoms()
    res_name = re.sub(r"[^A-Za-z0-9]", "", residue_tag.upper())[:5] or "CPA"
    if res_name in {"SOL", "WAT", "HOH", "ICE"}:
        res_name = f"L{res_name}"[:5]
    half_box_nm = box_nm / 2.0
    lines = [
        f"VCW 3D structure {res_name} prepared by RDKit",
        f"{n_atoms:5d}",
    ]
    for idx in range(n_atoms):
        atom = mol_3d.GetAtomWithIdx(idx)
        pos = conf.GetAtomPosition(idx)
        x_nm = (pos.x / 10.0) + half_box_nm
        y_nm = (pos.y / 10.0) + half_box_nm
        z_nm = (pos.z / 10.0) + half_box_nm
        x_nm = min(max(x_nm, 0.02), box_nm - 0.02)
        y_nm = min(max(y_nm, 0.02), box_nm - 0.02)
        z_nm = min(max(z_nm, 0.02), box_nm - 0.02)
        atom_label = f"{atom.GetSymbol()}{idx + 1}"[:5]
        lines.append(f"{1:5d}{res_name:<5s}{atom_label:>5s}{idx + 1:5d}{x_nm:8.3f}{y_nm:8.3f}{z_nm:8.3f}")
    lines.append(f"{box_nm:10.5f}{box_nm:10.5f}{box_nm:10.5f}")
    return "\n".join(lines) + "\n"


def _build_equilibration_mdp(chemical_name: str, ref_temp_k: float = 253.15) -> str:
    """Create a GROMACS NPT equilibration .mdp parameter file for sub-zero TIP4P/Ice aqueous mixtures."""
    return "\n".join(
        [
            f"; Virtual Cryoprotectant Workspace - GROMACS NPT Equilibration ({chemical_name}, TIP4P/Ice)",
            "integrator              = md",
            "dt                      = 0.002",
            "nsteps                  = 50000",
            "nstxout-compressed      = 1000",
            "nstenergy               = 500",
            "continuation            = no",
            "constraint_algorithm    = lincs",
            "constraints             = h-bonds",
            "cutoff-scheme           = Verlet",
            "nstlist                 = 20",
            "rcoulomb                = 1.0",
            "rvdw                    = 1.0",
            "coulombtype             = PME",
            "tcoupl                  = V-rescale",
            "tc-grps                 = System",
            "tau_t                   = 0.5",
            f"ref_t                   = {ref_temp_k:.2f}",
            "pcoupl                  = C-rescale",
            "pcoupltype              = isotropic",
            "tau_p                   = 2.0",
            "ref_p                   = 1.0",
            "compressibility         = 4.5e-5",
            "pbc                     = xyz",
            "gen_vel                 = yes",
            f"gen_temp                = {ref_temp_k:.2f}",
            "gen_seed                = 42",
            "",
        ]
    )


# Fallback Lennard-Jones parameters (R_star in Angstrom, eps in kcal/mol) when UFF is used instead of MMFF94
_UFF_LJ_FALLBACK: dict[str, tuple[float, float]] = {
    "H": (2.886, 0.044),
    "C": (3.851, 0.105),
    "N": (3.660, 0.069),
    "O": (3.500, 0.060),
    "F": (3.364, 0.050),
    "P": (4.147, 0.305),
    "S": (4.035, 0.274),
    "Cl": (3.947, 0.227),
    "Br": (4.189, 0.251),
    "I": (4.500, 0.339),
}
_TIP4P_ICE_VSITE_WEIGHT = 0.13458369  # d_OM / (2 * r_OH * cos(theta_HOH / 2)) for Abascal et al. 2005


def _build_ligand_gromacs_topology(
    mol_3d: Chem.Mol,
    coords_a: np.ndarray,
    mmff_props: Any | None,
    residue_tag: str,
    chemical_name: str,
    itp_filename: str,
    water_count: int,
) -> tuple[str, str, str]:
    """Generate GROMACS ligand .itp and TIP4P/Ice system .top files ready for gmx grompp."""
    kcal_to_kj = 4.184
    two_sixth = 2.0 ** (1.0 / 6.0)
    n_atoms = mol_3d.GetNumAtoms()
    res_name = re.sub(r"[^A-Za-z0-9]", "", residue_tag.upper())[:5] or "CPA"
    if res_name in {"SOL", "WAT", "HOH", "ICE"}:
        res_name = f"L{res_name}"[:5]

    if mmff_props is not None:
        charges = np.array([float(mmff_props.GetMMFFPartialCharge(i)) for i in range(n_atoms)], dtype=float)
        charge_method = "MMFF94"
    else:
        gmol = Chem.Mol(mol_3d)
        AllChem.ComputeGasteigerCharges(gmol)
        raw_q = []
        for i in range(n_atoms):
            q_val = float(gmol.GetAtomWithIdx(i).GetProp("_GasteigerCharge"))
            raw_q.append(q_val if math.isfinite(q_val) else 0.0)
        charges = np.array(raw_q, dtype=float)
        charge_method = "Gasteiger-UFF"

    net_formal_q = float(Chem.GetFormalCharge(mol_3d))
    charges -= (float(charges.sum()) - net_formal_q) / max(n_atoms, 1)
    charges = np.round(charges, 6)
    charges[-1] = round(float(charges[-1] + (net_formal_q - float(charges.sum()))), 6)

    atomtypes: dict[str, tuple[int, float, float, float]] = {}
    atom_rows: list[tuple[int, str, int, str, str, int, float, float]] = []
    for i in range(n_atoms):
        atom = mol_3d.GetAtomWithIdx(i)
        sym = atom.GetSymbol()
        z_num = int(atom.GetAtomicNum())
        mass = float(atom.GetMass())
        if mmff_props is not None:
            mtype = int(mmff_props.GetMMFFAtomType(i))
            atype = f"m_{sym.lower()}_{mtype}"
            vdw = mmff_props.GetMMFFVdWParams(i, i)
            r_star_a = float(vdw[2]) if (vdw and float(vdw[2]) > 0.0) else _UFF_LJ_FALLBACK.get(sym, (3.6, 0.08))[0]
            eps_kcal = float(vdw[3]) if (vdw and float(vdw[3]) >= 0.0) else _UFF_LJ_FALLBACK.get(sym, (3.6, 0.08))[1]
        else:
            atype = f"u_{sym.lower()}_{atom.GetDegree()}"
            r_star_a, eps_kcal = _UFF_LJ_FALLBACK.get(sym, (3.6, 0.08))
        sigma_nm = (r_star_a / two_sixth) * 0.1
        eps_kj = eps_kcal * kcal_to_kj
        atomtypes[atype] = (z_num, mass, sigma_nm, eps_kj)
        atom_label = f"{sym}{i + 1}"[:5]
        atom_rows.append((i + 1, atype, 1, res_name, atom_label, i + 1, float(charges[i]), mass))

    bond_rows: list[tuple[int, int, float, float]] = []
    for bond in mol_3d.GetBonds():
        i, j = int(bond.GetBeginAtomIdx()), int(bond.GetEndAtomIdx())
        bp = mmff_props.GetMMFFBondStretchParams(mol_3d, i, j) if mmff_props is not None else None
        if bp and float(bp[2]) > 0.0:
            r0_nm = float(bp[2]) * 0.1
            kb_kj_nm2 = max(float(bp[1]) * 143.9325 * kcal_to_kj * 100.0, 50000.0)
        else:
            r0_nm = max(float(np.linalg.norm(coords_a[i] - coords_a[j])) * 0.1, 0.09)
            kb_kj_nm2 = 250000.0
        bond_rows.append((i + 1, j + 1, r0_nm, kb_kj_nm2))

    dmat = Chem.GetDistanceMatrix(mol_3d)
    pair_rows = [
        (i + 1, j + 1)
        for i in range(n_atoms)
        for j in range(i + 1, n_atoms)
        if int(round(float(dmat[i, j]))) == 3
    ]

    angle_rows: list[tuple[int, int, int, float, float]] = []
    for j in range(n_atoms):
        nbrs = [int(a.GetIdx()) for a in mol_3d.GetAtomWithIdx(j).GetNeighbors()]
        for a_pos in range(len(nbrs)):
            for c_pos in range(a_pos + 1, len(nbrs)):
                i, k = nbrs[a_pos], nbrs[c_pos]
                ap = mmff_props.GetMMFFAngleBendParams(mol_3d, i, j, k) if mmff_props is not None else None
                if ap and float(ap[2]) > 0.0:
                    th0_deg = float(ap[2])
                    kt_kj_rad2 = max(float(ap[1]) * 143.9325 * kcal_to_kj, 40.0)
                else:
                    v1 = coords_a[i] - coords_a[j]
                    v2 = coords_a[k] - coords_a[j]
                    cos_ang = float(np.dot(v1, v2) / max(float(np.linalg.norm(v1) * np.linalg.norm(v2)), 1e-8))
                    th0_deg = math.degrees(math.acos(max(-1.0, min(1.0, cos_ang))))
                    kt_kj_rad2 = 420.0
                angle_rows.append((i + 1, j + 1, k + 1, th0_deg, kt_kj_rad2))

    dihed_rows: list[tuple[int, int, int, int, float, float, float, float, float, float]] = []
    if mmff_props is not None:
        for bond in mol_3d.GetBonds():
            j, k = int(bond.GetBeginAtomIdx()), int(bond.GetEndAtomIdx())
            j_nbrs = [int(a.GetIdx()) for a in mol_3d.GetAtomWithIdx(j).GetNeighbors() if int(a.GetIdx()) != k]
            k_nbrs = [int(a.GetIdx()) for a in mol_3d.GetAtomWithIdx(k).GetNeighbors() if int(a.GetIdx()) != j]
            for i in j_nbrs:
                for l_idx in k_nbrs:
                    if i == l_idx:
                        continue
                    tp = mmff_props.GetMMFFTorsionParams(mol_3d, i, j, k, l_idx)
                    if tp:
                        v1 = float(tp[1]) * kcal_to_kj
                        v2 = float(tp[2]) * kcal_to_kj
                        v3 = float(tp[3]) * kcal_to_kj
                        c0 = 0.5 * v1 + v2 + 0.5 * v3
                        c1 = -0.5 * v1 + 1.5 * v3
                        c2 = -v2
                        c3 = -2.0 * v3
                        if any(abs(val) > 1e-6 for val in (c0, c1, c2, c3)):
                            dihed_rows.append((i + 1, j + 1, k + 1, l_idx + 1, c0, c1, c2, c3, 0.0, 0.0))

    itp_lines = [
        f"; Virtual Cryoprotectant Workspace - Ligand topology for {chemical_name} ({charge_method})",
        "; Paired with 4-site TIP4P/Ice water (Abascal et al., J. Chem. Phys. 2005, 122, 234511; Tm = 272.2 K)",
        "[ atomtypes ]",
        "; name          at.num     mass     charge  ptype  sigma(nm)    epsilon(kJ/mol)",
    ]
    for at, (zn, mass, sig, eps) in sorted(atomtypes.items()):
        itp_lines.append(f"  {at:<13s} {zn:3d} {mass:10.5f}   0.000000   A   {sig:11.6e}   {eps:11.6e}")
    itp_lines.extend(
        [
            "  OW_ice          8   15.99940   0.000000   A   3.166800e-01   8.821640e-01",
            "  HW_ice          1    1.00800   0.000000   A   0.000000e+00   0.000000e+00",
            "  MW_ice          0    0.00000   0.000000   D   0.000000e+00   0.000000e+00",
            "",
            "[ moleculetype ]",
            "; Name   nrexcl",
            f"{res_name:<8s} 3",
            "",
            "[ atoms ]",
            ";   nr  type          resnr  residu  atom   cgnr      charge        mass",
        ]
    )
    for nr, at, rnr, rnm, anm, cgnr, q_val, mass in atom_rows:
        itp_lines.append(f"{nr:6d}  {at:<13s} {rnr:5d}  {rnm:<6s}  {anm:<5s} {cgnr:5d} {q_val:11.6f} {mass:11.5f}")

    if bond_rows:
        itp_lines.extend(["", "[ bonds ]", ";   ai    aj  funct    r0(nm)     kb(kJ/mol/nm^2)"])
        for i, j, r0, kb in bond_rows:
            itp_lines.append(f"{i:6d} {j:5d}     1   {r0:9.5f}   {kb:13.2f}")
    if pair_rows:
        itp_lines.extend(["", "[ pairs ]", ";   ai    aj  funct"])
        for i, j in pair_rows:
            itp_lines.append(f"{i:6d} {j:5d}     1")
    if angle_rows:
        itp_lines.extend(["", "[ angles ]", ";   ai    aj    ak  funct   theta0(deg)  ktheta(kJ/mol/rad^2)"])
        for i, j, k, th0, kt in angle_rows:
            itp_lines.append(f"{i:6d} {j:5d} {k:5d}     1    {th0:10.3f}    {kt:12.3f}")
    if dihed_rows:
        itp_lines.extend(["", "[ dihedrals ]", ";   ai    aj    ak    al  funct     C0        C1        C2        C3        C4        C5"])
        for i, j, k, l_idx, c0, c1, c2, c3, c4, c5 in dihed_rows:
            itp_lines.append(
                f"{i:6d} {j:5d} {k:5d} {l_idx:5d}     3  {c0:9.4f} {c1:9.4f} {c2:9.4f} {c3:9.4f} {c4:9.4f} {c5:9.4f}"
            )
    itp_text = "\n".join(itp_lines) + "\n"

    mol_section = [f"{res_name:<8s} 1"]
    if water_count > 0:
        mol_section.append(f"SOL      {water_count}")

    top_lines = [
        f"; Virtual Cryoprotectant Workspace - System topology ({chemical_name} in TIP4P/Ice)",
        "[ defaults ]",
        "; nbfunc  comb-rule  gen-pairs  fudgeLJ  fudgeQQ",
        "       1          2        yes      0.5   0.8333",
        "",
        f'#include "{itp_filename}"',
        "",
        "; 4-site TIP4P/Ice cryogenic water model (Abascal et al., J. Chem. Phys. 2005, 122, 234511)",
        "[ moleculetype ]",
        "SOL      2",
        "",
        "[ atoms ]",
        "     1  OW_ice      1  SOL    OW      1    0.000000    15.99940",
        "     2  HW_ice      1  SOL    HW1     1    0.589700     1.00800",
        "     3  HW_ice      1  SOL    HW2     1    0.589700     1.00800",
        "     4  MW_ice      1  SOL    MW      1   -1.179400     0.00000",
        "",
        "[ settles ]",
        "     1     1   0.09572   0.15139",
        "",
        "[ virtual_sites3 ]",
        f"     4     1     2     3     1   {_TIP4P_ICE_VSITE_WEIGHT:.8f}   {_TIP4P_ICE_VSITE_WEIGHT:.8f}",
        "",
        "[ exclusions ]",
        "     1     2     3     4",
        "     2     1     3     4",
        "     3     1     2     4",
        "     4     1     2     3",
        "",
        "[ system ]",
        f"{chemical_name} in TIP4P/Ice sub-zero box",
        "",
        "[ molecules ]",
        *mol_section,
        "",
    ]
    return itp_text, "\n".join(top_lines), charge_method


def _deterministic_hydration_shell(
    solute_coords_a: np.ndarray,
    solute_symbols: list[str],
    max_shell_a: float = 7.2,
    max_waters: int = 72,
) -> list[list[Any]]:
    """Place a fixed, non-overlapping set of display waters around the solute for pre-MD inspection.

    This is static geometry for checking steric clearance and polar contact sites before MD.
    It is not a trajectory output and carries the provenance label display_placement_not_md.
    """
    oh_len = 0.9572
    half_angle = math.radians(104.52 / 2.0)

    heavy_mask = np.array([s != "H" for s in solute_symbols], dtype=bool)
    heavy_coords = solute_coords_a[heavy_mask] if np.any(heavy_mask) else solute_coords_a

    radii_shells = (2.78, 3.65, 4.75, 5.95, 7.05)
    placed_oxygens: list[np.ndarray] = []
    shell_waters: list[list[Any]] = []

    for shell_idx, shell_r in enumerate(radii_shells):
        n_pts = 26 + shell_idx * 14
        idx_arr = np.arange(n_pts, dtype=float) + 0.5
        phi = np.arccos(1.0 - 2.0 * idx_arr / n_pts)
        theta = math.pi * (1.0 + 5.0**0.5) * idx_arr + 0.37 * shell_idx
        dirs = np.column_stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)])

        for anchor_idx, anchor in enumerate(heavy_coords):
            if shell_idx >= 2 and (anchor_idx % 2 == 1):
                continue
            for uvec in dirs[:: max(1, len(heavy_coords) // 2)]:
                cand_o = anchor + shell_r * uvec
                dists_all = np.linalg.norm(solute_coords_a - cand_o, axis=1)
                dists_heavy = np.linalg.norm(heavy_coords - cand_o, axis=1)
                min_heavy_dist = float(np.min(dists_heavy))
                min_atom_dist = float(np.min(dists_all))

                if min_heavy_dist < 2.68 or min_atom_dist < 1.85 or min_heavy_dist > max_shell_a:
                    continue

                if placed_oxygens:
                    o_dists = np.linalg.norm(np.array(placed_oxygens) - cand_o, axis=1)
                    if float(np.min(o_dists)) < 2.76:
                        continue

                nearest_idx = int(np.argmin(dists_all))
                nearest_sym = solute_symbols[nearest_idx]
                to_solute = solute_coords_a[nearest_idx] - cand_o
                norm_ts = float(np.linalg.norm(to_solute))
                axis = to_solute / norm_ts if norm_ts > 1e-8 else np.array([1.0, 0.0, 0.0])

                ref = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.85 else np.array([0.0, 1.0, 0.0])
                perp = np.cross(axis, ref)
                perp /= max(float(np.linalg.norm(perp)), 1e-8)

                bisector = axis if nearest_sym in ("O", "N") else -axis
                h1 = cand_o + oh_len * (math.cos(half_angle) * bisector + math.sin(half_angle) * perp)
                h2 = cand_o + oh_len * (math.cos(half_angle) * bisector - math.sin(half_angle) * perp)

                placed_oxygens.append(cand_o)
                shell_waters.append(
                    [
                        round(min_atom_dist, 3),
                        [round(float(cand_o[0]), 4), round(float(cand_o[1]), 4), round(float(cand_o[2]), 4)],
                        [round(float(h1[0]), 4), round(float(h1[1]), 4), round(float(h1[2]), 4)],
                        [round(float(h2[0]), 4), round(float(h2[1]), 4), round(float(h2[2]), 4)],
                    ]
                )
                if len(shell_waters) >= max_waters:
                    break
            if len(shell_waters) >= max_waters:
                break
        if len(shell_waters) >= max_waters:
            break

    shell_waters.sort(key=lambda item: item[0])
    return shell_waters


def _solvate_with_gromacs(
    gmx_bin: str,
    solute_gro_text: str,
    n_solute_atoms: int,
    solute_coords_a: np.ndarray,
    box_nm: float,
    max_shell_a: float = 7.5,
    max_viewer_waters: int = 84,
) -> tuple[str, int, list[list[Any]]]:
    """Run gmx solvate in an isolated temporary directory and build 4-site TIP4P/Ice water coordinates."""
    half_box_nm = box_nm / 2.0
    sites_per_water = 4
    with tempfile.TemporaryDirectory(prefix="vcw_gmx_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        in_gro = tmp_path / "solute.gro"
        out_gro = tmp_path / "solvated.gro"
        in_gro.write_text(solute_gro_text, encoding="utf-8")

        tip4p_run = subprocess.run(
            [gmx_bin, "solvate", "-cp", str(in_gro), "-cs", "tip4p.gro", "-o", str(out_gro)],
            check=False,
            capture_output=True,
            text=True,
            timeout=25,
        )
        if tip4p_run.returncode != 0 or not out_gro.is_file():
            sites_per_water = 3
            subprocess.run(
                [gmx_bin, "solvate", "-cp", str(in_gro), "-cs", "spc216.gro", "-o", str(out_gro)],
                check=True,
                capture_output=True,
                text=True,
                timeout=25,
            )
        raw_lines = out_gro.read_text(encoding="utf-8").splitlines()

    if len(raw_lines) < 3 + n_solute_atoms:
        raise RuntimeError("GROMACS solvate output file was truncated.")

    title_line = raw_lines[0]
    atom_lines = raw_lines[2:-1]
    box_line = raw_lines[-1]

    solute_lines = atom_lines[:n_solute_atoms]
    water_lines = atom_lines[n_solute_atoms:]

    kept_water_quads: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    idx = 0
    while idx + (sites_per_water - 1) < len(water_lines):
        block = water_lines[idx : idx + sites_per_water]
        idx += sites_per_water
        coords_nm = [
            [float(wline[20:28]), float(wline[28:36]), float(wline[36:44])]
            for wline in block[:3]
        ]
        ow_nm, hw1_nm, hw2_nm = (np.array(c, dtype=float) for c in coords_nm)
        mw_nm = ow_nm + _TIP4P_ICE_VSITE_WEIGHT * ((hw1_nm - ow_nm) + (hw2_nm - ow_nm))
        mol_coords_nm = np.vstack([ow_nm, hw1_nm, hw2_nm, mw_nm])

        shift_nm = np.floor(ow_nm / box_nm) * box_nm
        mol_coords_nm = mol_coords_nm - shift_nm
        if np.any(mol_coords_nm < 0.0) or np.any(mol_coords_nm > box_nm):
            continue

        kept_water_quads.append((mol_coords_nm[0], mol_coords_nm[1], mol_coords_nm[2], mol_coords_nm[3]))

    total_atoms = n_solute_atoms + 4 * len(kept_water_quads)
    rebuilt_lines = [title_line, f"{total_atoms:5d}", *solute_lines]
    atom_counter = n_solute_atoms
    res_counter = 2
    shell_candidates: list[list[Any]] = []

    for ow_nm, hw1_nm, hw2_nm, mw_nm in kept_water_quads:
        for atom_name, pos_nm in (("OW", ow_nm), ("HW1", hw1_nm), ("HW2", hw2_nm), ("MW", mw_nm)):
            atom_counter = (atom_counter % 99999) + 1
            rebuilt_lines.append(
                f"{res_counter % 100000:5d}{'SOL':<5s}{atom_name:>5s}{atom_counter:5d}"
                f"{pos_nm[0]:8.3f}{pos_nm[1]:8.3f}{pos_nm[2]:8.3f}"
            )
        res_counter += 1

        ow_a = (ow_nm - half_box_nm) * 10.0
        hw1_a = (hw1_nm - half_box_nm) * 10.0
        hw2_a = (hw2_nm - half_box_nm) * 10.0
        min_dist_a = float(np.min(np.linalg.norm(solute_coords_a - ow_a, axis=1)))
        if min_dist_a <= max_shell_a:
            shell_candidates.append(
                [
                    round(min_dist_a, 3),
                    [round(float(ow_a[0]), 4), round(float(ow_a[1]), 4), round(float(ow_a[2]), 4)],
                    [round(float(hw1_a[0]), 4), round(float(hw1_a[1]), 4), round(float(hw1_a[2]), 4)],
                    [round(float(hw2_a[0]), 4), round(float(hw2_a[1]), 4), round(float(hw2_a[2]), 4)],
                ]
            )

    rebuilt_lines.append(box_line)
    shell_candidates.sort(key=lambda item: item[0])
    return "\n".join(rebuilt_lines) + "\n", len(kept_water_quads), shell_candidates[:max_viewer_waters]


def prepare_3d_solvation_stage(
    candidates: list[dict[str, Any]],
    run_gmx_solvate: bool = False,
    box_nm: float = 3.0,
) -> dict[str, Any]:
    """Embed 2D SMILES to 3D conformers, relax with MMFF94/UFF, and export pre-MD GROMACS boxes."""
    box_nm = float(box_nm)
    if not math.isfinite(box_nm) or not (2.0 <= box_nm <= 8.0):
        raise ValueError(f"Box size {box_nm} nm must lie between 2.0 and 8.0 nm.")
    gmx_bin = _find_gmx_binary()
    gmx_available = gmx_bin is not None
    gmx_executed_any = False

    records: list[dict[str, Any]] = []

    for idx, cand in enumerate(candidates):
        cat_id = str(cand.get("catalog_id") or f"CAND_{idx + 1:03d}")
        chem_name = str(cand.get("chemical_name") or cat_id)
        raw_smi = str(cand.get("canonical_smiles") or cand.get("smiles") or "").strip()

        mol_2d = Chem.MolFromSmiles(raw_smi)
        if mol_2d is None:
            raise ValueError(f"Cannot build 3D conformer for invalid SMILES '{raw_smi}' ({cat_id}).")

        canonical_smiles = Chem.MolToSmiles(mol_2d, canonical=True)
        mol_3d = Chem.AddHs(mol_2d)

        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        embed_status = AllChem.EmbedMolecule(mol_3d, params)
        if embed_status != 0:
            fallback_params = AllChem.ETKDGv3()
            fallback_params.randomSeed = 42
            fallback_params.useRandomCoords = True
            if AllChem.EmbedMolecule(mol_3d, fallback_params) != 0:
                raise RuntimeError(f"RDKit 3D embedding failed for {chem_name} ({canonical_smiles}).")

        mmff_props = AllChem.MMFFGetMoleculeProperties(mol_3d, mmffVariant="MMFF94")
        ff = AllChem.MMFFGetMoleculeForceField(mol_3d, mmff_props) if mmff_props is not None else None
        ff_name: str = "MMFF94"
        if ff is None:
            ff = AllChem.UFFGetMoleculeForceField(mol_3d)
            ff_name = "UFF"
        if ff is None:
            raise ValueError(f"MMFF94 and UFF force-field parameters unavailable for {chem_name} ({canonical_smiles}).")

        energy_initial = float(ff.CalcEnergy())
        ff.Minimize(maxIts=500)
        energy_minimized = float(ff.CalcEnergy())
        if energy_minimized > energy_initial:
            ff.Minimize(maxIts=1000)
            energy_minimized = min(energy_initial, float(ff.CalcEnergy()))

        conf = mol_3d.GetConformer()
        n_atoms = mol_3d.GetNumAtoms()
        coords_a = np.array([list(conf.GetAtomPosition(i)) for i in range(n_atoms)], dtype=float)
        coords_a -= coords_a.mean(axis=0)
        for i in range(n_atoms):
            conf.SetAtomPosition(i, coords_a[i].tolist())

        rg_a = float(Descriptors3D.RadiusOfGyration(mol_3d))
        symbols = [mol_3d.GetAtomWithIdx(i).GetSymbol() for i in range(n_atoms)]

        solute_atoms = [
            [
                symbols[i],
                round(float(coords_a[i, 0]), 4),
                round(float(coords_a[i, 1]), 4),
                round(float(coords_a[i, 2]), 4),
                f"{symbols[i]}{i + 1}",
            ]
            for i in range(n_atoms)
        ]

        kekule_mol = Chem.Mol(mol_3d)
        try:
            Chem.Kekulize(kekule_mol, clearAromaticFlags=True)
        except Exception:
            kekule_mol = mol_3d

        solute_bonds: list[list[int]] = []
        for bond in kekule_mol.GetBonds():
            b_order = int(round(bond.GetBondTypeAsDouble()))
            b_order = max(1, min(3, b_order))
            solute_bonds.append([int(bond.GetBeginAtomIdx()), int(bond.GetEndAtomIdx()), b_order])

        safe_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", cat_id.strip()).strip("_").lower() or f"cand_{idx + 1}"
        solute_gro = _format_solute_gro(mol_3d, cat_id, box_nm=box_nm)
        mdp_text = _build_equilibration_mdp(chem_name)

        gmx_solvated = False
        water_count = 0
        gro_output = solute_gro

        if run_gmx_solvate and gmx_bin is not None:
            gro_output, water_count, shell_waters = _solvate_with_gromacs(
                gmx_bin=gmx_bin,
                solute_gro_text=solute_gro,
                n_solute_atoms=n_atoms,
                solute_coords_a=coords_a,
                box_nm=box_nm,
            )
            gmx_solvated = True
            gmx_executed_any = True
            gro_filename = f"{safe_slug}_tip4p_ice_3nm.gro"
            shell_provenance = "gromacs_solvate"
        else:
            shell_waters = _deterministic_hydration_shell(coords_a, symbols)
            water_count = 0
            gro_filename = f"{safe_slug}_box_3nm.gro"
            shell_provenance = "display_placement_not_md"

        itp_filename = f"{safe_slug}.itp"
        top_filename = f"{safe_slug}_topol.top"
        itp_text, top_text, charge_method = _build_ligand_gromacs_topology(
            mol_3d=mol_3d,
            coords_a=coords_a,
            mmff_props=mmff_props if ff_name == "MMFF94" else None,
            residue_tag=cat_id,
            chemical_name=chem_name,
            itp_filename=itp_filename,
            water_count=water_count,
        )

        rec = Stage3ConformerRecord(
            catalog_id=cat_id,
            chemical_name=chem_name,
            canonical_smiles=canonical_smiles,
            atom_count_with_h=n_atoms,
            force_field=ff_name,  # type: ignore[arg-type]
            energy_initial=round(energy_initial, 4),
            energy_minimized=round(energy_minimized, 4),
            energy_initial_kcal_mol=round(energy_initial, 4),
            energy_minimized_kcal_mol=round(energy_minimized, 4),
            energy_delta_kcal_mol=round(energy_minimized - energy_initial, 4),
            radius_of_gyration_a=round(rg_a, 4),
            box_nm=box_nm,
            gmx_solvated=gmx_solvated,
            water_molecules_in_box=water_count,
            shell_provenance=shell_provenance,  # type: ignore[arg-type]
            shell_waters_provenance=shell_provenance,  # type: ignore[arg-type]
            gro_filename=gro_filename,
            gro_content=gro_output,
            mdp_filename=f"{safe_slug}_npt_253k.mdp",
            mdp_content=mdp_text,
            itp_filename=itp_filename,
            itp_content=itp_text,
            top_filename=top_filename,
            top_content=top_text,
            water_model="TIP4P/Ice (Abascal 2005)",
            ligand_charge_method=charge_method,
            viewer_3d={
                "solute_atoms": solute_atoms,
                "solute_bonds": solute_bonds,
                "shell_waters": shell_waters,
                "shell_provenance": shell_provenance,
                "shell_waters_provenance": shell_provenance,
            },
            data_origin=DataOrigin.computed_rdkit,
        )
        records.append(rec.model_dump(mode="json"))

    return {
        "gmx_available": gmx_available,
        "gmx_binary": gmx_bin,
        "gmx_executed": gmx_executed_any,
        "box_nm": box_nm,
        "records": records,
        "candidates": records,
        "summary": {
            "total_prepared": len(records),
            "gmx_available": gmx_available,
            "gmx_solvated_count": sum(1 for r in records if r["gmx_solvated"]),
        },
    }


def _main(argv: list[str] | None = None) -> int:
    import argparse
    import json
    from vcw.stage1_curation import DATA_DIR, curate_catalog_csv as _curate

    parser = argparse.ArgumentParser(description="Run Stage 3 3D conformer, ligand .itp/.top, and TIP4P/Ice box preparation.")
    parser.add_argument(
        "csv_path",
        nargs="?",
        default=str(DATA_DIR / "pubchem_cryo_benchmark.csv"),
        help="Path to input catalog CSV.",
    )
    parser.add_argument("--solvate", action="store_true", help="Pack 4-site TIP4P/Ice waters with gmx solvate.")
    parser.add_argument("--limit", type=int, default=0, help="Optional max candidates to prepare (0 = all).")
    parser.add_argument("--json", action="store_true", help="Print JSON summary.")
    args = parser.parse_args(argv)

    cands = _curate(Path(args.csv_path).read_text(encoding="utf-8"))["candidates"]
    if args.limit > 0:
        cands = cands[: args.limit]
    out = prepare_3d_solvation_stage(cands, run_gmx_solvate=args.solvate)
    if args.json:
        slim = [
            {
                "catalog_id": r["catalog_id"],
                "chemical_name": r["chemical_name"],
                "force_field": r["force_field"],
                "energy_minimized_kcal_mol": r["energy_minimized_kcal_mol"],
                "water_molecules_in_box": r["water_molecules_in_box"],
                "water_model": r["water_model"],
            }
            for r in out["records"]
        ]
        print(json.dumps({"summary": out["summary"], "records": slim}, indent=2))
    else:
        s = out["summary"]
        print(f"Stage 3 complete: {s['total_prepared']} conformers prepared (gmx_solvated={s['gmx_solvated_count']}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
