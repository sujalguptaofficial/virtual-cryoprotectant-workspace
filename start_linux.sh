#!/usr/bin/env bash
# Launch Virtual Cryoprotectant Workspace on Linux / WSL2 (127.0.0.1:8765)
# Copyright 2026 Sujal Gupta. SPDX-License-Identifier: AGPL-3.0-only (see LICENSE).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"

if [ "${VCW_WELCOME_SHOWN:-0}" != "1" ]; then
  cat <<'EOF'

==============================================================================
  ##### #   #   ###   #   # #   #   #   #  ###  #   #
    #   #   #  #   #  ##  # #  #     # #  #   # #   #
    #   #####  #####  # # # ###       #   #   # #   #
    #   #   #  #   #  #  ## #  #      #   #   # #   #
    #   #   #  #   #  #   # #   #     #    ###   ###

  Welcome to Virtual Cryoprotectant Workspace by Sujal Gupta
  https://github.com/sujalguptaofficial-create/virtual-cryoprotectant-workspace
==============================================================================

EOF
  export VCW_WELCOME_SHOWN=1
fi

AUTO_DOWNLOADED=""
record_download() {
  if [ -z "$AUTO_DOWNLOADED" ]; then
    AUTO_DOWNLOADED="$1"
  else
    AUTO_DOWNLOADED="${AUTO_DOWNLOADED};$1"
  fi
}

has_usable_git() {
  command -v git >/dev/null 2>&1 && git --version >/dev/null 2>&1
}

download_github_subdirs() {
  local tar_url="$1"
  local dest_root="$2"
  shift 2
  local tmp_dir
  tmp_dir="$(mktemp -d 2>/dev/null || mktemp -d -t vcw_prof)"
  local archive_file="$tmp_dir/profiles.tar.gz"
  if command -v curl >/dev/null 2>&1; then
    if ! curl -fsSL "$tar_url" -o "$archive_file" 2>/dev/null; then
      rm -rf "$tmp_dir"
      return 1
    fi
  elif command -v wget >/dev/null 2>&1; then
    if ! wget -qO "$archive_file" "$tar_url" 2>/dev/null; then
      rm -rf "$tmp_dir"
      return 1
    fi
  else
    rm -rf "$tmp_dir"
    return 1
  fi
  mkdir -p "$tmp_dir/extracted"
  if ! tar -xzf "$archive_file" -C "$tmp_dir/extracted" 2>/dev/null; then
    rm -rf "$tmp_dir"
    return 1
  fi
  local inner_dir
  inner_dir="$(find "$tmp_dir/extracted" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
  if [ -z "$inner_dir" ]; then
    rm -rf "$tmp_dir"
    return 1
  fi
  rm -rf "$dest_root"
  mkdir -p "$dest_root"
  local rel_sub
  for rel_sub in "$@"; do
    if [ -d "$inner_dir/$rel_sub" ]; then
      mkdir -p "$(dirname "$dest_root/$rel_sub")"
      mv "$inner_dir/$rel_sub" "$dest_root/$rel_sub"
    fi
  done
  rm -rf "$tmp_dir"
  return 0
}

if [ "${VCW_REPO_CLONED:-0}" = "1" ]; then
  record_download "Virtual Cryoprotectant Workspace repository and reference datasets"
fi

echo "[1/6] Checking Python 3.11+ virtual environment and uv package manager..."
if [ ! -x ".venv/bin/python" ]; then
  if ! command -v uv >/dev/null 2>&1; then
    echo "      uv not found; downloading uv automatically..."
    if command -v curl >/dev/null 2>&1; then
      curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1 || true
      export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    fi
    if command -v uv >/dev/null 2>&1; then
      record_download "uv Python package manager"
    fi
  fi

  if command -v uv >/dev/null 2>&1; then
    echo "      Creating local Python 3.11+ virtual environment (.venv) with uv..."
    uv sync --inexact
    record_download "Python 3.11+ virtual environment (.venv) and core scientific packages"
  else
    PY_CAND=""
    for cand in python3.12 python3.11 python3; do
      if command -v "$cand" >/dev/null 2>&1 && "$cand" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" 2>/dev/null; then
        PY_CAND="$cand"
        break
      fi
    done
    if [ -n "$PY_CAND" ]; then
      echo "      Creating local Python 3.11+ virtual environment (.venv) with $PY_CAND..."
      "$PY_CAND" -m venv .venv
      .venv/bin/pip install --upgrade pip >/dev/null 2>&1 || true
      .venv/bin/pip install .
      record_download "Python 3.11+ virtual environment (.venv) and core scientific packages"
    else
      echo "Error: Could not find or install uv or Python 3.11+."
      echo "Check your internet connection or install uv from https://docs.astral.sh/uv/."
      exit 1
    fi
  fi
else
  echo "      [OK] Local virtual environment (.venv) found."
fi

echo "[2/6] Checking core scientific engines (RDKit, LightGBM, scikit-learn, SciPy, NumPy, pandas)..."
if ! .venv/bin/python -c "import lightgbm" >/dev/null 2>&1; then
  if [ "${VCW_SKIP_SYSTEM_BINARY_INSTALL:-0}" != "1" ] && command -v apt-get >/dev/null 2>&1; then
    if [ "$(id -u)" -eq 0 ]; then
      echo "      Installing OpenMP runtime (libgomp1) required by LightGBM on Linux..."
      if apt-get update && apt-get install -y --no-install-recommends libgomp1; then
        record_download "OpenMP runtime library (libgomp1 for LightGBM)"
      fi
    elif command -v sudo >/dev/null 2>&1 && { sudo -n true 2>/dev/null || [ -t 0 ]; }; then
      echo "      Installing OpenMP runtime (libgomp1) required by LightGBM on Linux..."
      if sudo apt-get update && sudo apt-get install -y --no-install-recommends libgomp1; then
        record_download "OpenMP runtime library (libgomp1 for LightGBM)"
      fi
    fi
  fi
fi

if ! .venv/bin/python -c "import fastapi, uvicorn, pydantic, numpy, scipy, pandas, sklearn, rdkit, lightgbm" >/dev/null 2>&1; then
  echo "      Missing scientific Python package(s) detected; installing automatically..."
  if command -v uv >/dev/null 2>&1; then
    uv sync --inexact
  else
    .venv/bin/pip install .
  fi
  record_download "Core scientific Python packages (RDKit, LightGBM, scikit-learn, SciPy, NumPy, pandas)"
else
  echo "      [OK] RDKit, LightGBM, scikit-learn, SciPy, NumPy, and pandas verified."
fi

echo "[3/6] Checking openCOSMO-RS continuum solvation solver (opencosmorspy)..."
if ! .venv/bin/python -c "import opencosmorspy" >/dev/null 2>&1; then
  echo "      openCOSMO-RS solver is missing; downloading opencosmorspy automatically..."
  if command -v uv >/dev/null 2>&1; then
    uv sync --extra cosmors --inexact || true
  else
    .venv/bin/pip install "opencosmorspy>=1.0.0" || true
  fi
  if .venv/bin/python -c "import opencosmorspy" >/dev/null 2>&1; then
    record_download "openCOSMO-RS continuum solvation solver (opencosmorspy)"
    echo "      [OK] openCOSMO-RS solver installed."
  else
    echo "      [NOTE] openCOSMO-RS package could not be downloaded right now (Stage 2 COSMO-SAC and ORCA .inp export remain ready)."
  fi
else
  echo "      [OK] openCOSMO-RS solver (opencosmorspy) verified."
fi

echo "[4/6] Checking COSMO-SAC quantum sigma profiles (NIST VT-2005 and UD-2017)..."
USER_VT2005_DIR="$HOME/.vcw_local/COSMOSAC/profiles/VT2005"
SIBLING_VT2005_DIR="$SCRIPT_DIR/../COSMOSAC/profiles/VT2005"
VT_PRESENT=0
if [ -n "${VCW_VT2005_DIR:-}" ] && [ -f "${VCW_VT2005_DIR}/Sigma_Profile_Database_Index_v2.txt" ]; then
  VT_PRESENT=1
elif [ -z "${VCW_VT2005_DIR:-}" ] && { [ -f "$USER_VT2005_DIR/Sigma_Profile_Database_Index_v2.txt" ] || [ -f "$SIBLING_VT2005_DIR/Sigma_Profile_Database_Index_v2.txt" ]; }; then
  VT_PRESENT=1
fi

if [ "$VT_PRESENT" = "1" ]; then
  echo "      [OK] COSMO-SAC sigma profiles verified."
elif [ "${VCW_DISABLE_VT2005_AUTODETECT:-0}" != "1" ] && [ -z "${VCW_VT2005_DIR:-}" ]; then
  echo "      COSMO-SAC profiles missing; downloading NIST VT-2005 and UD-2017 into ~/.vcw_local/COSMOSAC..."
  mkdir -p "$HOME/.vcw_local"
  chmod 700 "$HOME/.vcw_local" 2>/dev/null || true
  rm -rf "$HOME/.vcw_local/COSMOSAC"
  if has_usable_git && git clone --depth 1 --filter=blob:none --sparse https://github.com/usnistgov/COSMOSAC.git "$HOME/.vcw_local/COSMOSAC" >/dev/null 2>&1; then
    git -C "$HOME/.vcw_local/COSMOSAC" sparse-checkout set profiles/VT2005 profiles/UD >/dev/null 2>&1 || true
  fi
  if [ ! -f "$USER_VT2005_DIR/Sigma_Profile_Database_Index_v2.txt" ]; then
    download_github_subdirs "${VCW_COSMOSAC_TAR_URL:-https://github.com/usnistgov/COSMOSAC/archive/refs/heads/master.tar.gz}" "$HOME/.vcw_local/COSMOSAC" "profiles/VT2005" "profiles/UD" || true
  fi
  if [ -f "$USER_VT2005_DIR/Sigma_Profile_Database_Index_v2.txt" ]; then
    record_download "NIST VT-2005 and UD-2017 COSMO-SAC sigma profiles"
    echo "      [OK] COSMO-SAC sigma profiles downloaded."
  else
    echo "      [NOTE] COSMO-SAC sigma profiles not yet downloaded (install anytime via System check)."
  fi
else
  echo "      [NOTE] COSMO-SAC sigma profile auto-download skipped (install anytime via System check)."
fi

echo "[5/6] Checking ORCA .orcacosmo solvation reference profiles..."
USER_ORCA_DIR="$HOME/.vcw_local/openCOSMO-RS_py/tests/COSMO_ORCA"
SIBLING_ORCA_DIR="$SCRIPT_DIR/../openCOSMO-RS_py/tests/COSMO_ORCA"
ORCA_PRESENT=0
if [ -n "${VCW_ORCACOSMO_DIR:-}" ] && [ -f "${VCW_ORCACOSMO_DIR}/water.orcacosmo" ]; then
  ORCA_PRESENT=1
elif [ -z "${VCW_ORCACOSMO_DIR:-}" ] && { [ -f "$USER_ORCA_DIR/water.orcacosmo" ] || [ -f "$SIBLING_ORCA_DIR/water.orcacosmo" ]; }; then
  ORCA_PRESENT=1
fi

if [ "$ORCA_PRESENT" = "1" ]; then
  echo "      [OK] ORCA .orcacosmo solvation profiles verified."
elif [ "${VCW_DISABLE_ORCA_AUTODETECT:-0}" != "1" ] && [ -z "${VCW_ORCACOSMO_DIR:-}" ]; then
  echo "      ORCA .orcacosmo profiles missing; downloading TU Hamburg reference profiles into ~/.vcw_local/openCOSMO-RS_py..."
  mkdir -p "$HOME/.vcw_local"
  chmod 700 "$HOME/.vcw_local" 2>/dev/null || true
  rm -rf "$HOME/.vcw_local/openCOSMO-RS_py"
  if has_usable_git && git clone --depth 1 --filter=blob:none --sparse https://github.com/TUHH-TVT/openCOSMO-RS_py.git "$HOME/.vcw_local/openCOSMO-RS_py" >/dev/null 2>&1; then
    git -C "$HOME/.vcw_local/openCOSMO-RS_py" sparse-checkout set tests/COSMO_ORCA >/dev/null 2>&1 || true
  fi
  if [ ! -f "$USER_ORCA_DIR/water.orcacosmo" ]; then
    download_github_subdirs "${VCW_OPENCOSMORS_TAR_URL:-https://github.com/TUHH-TVT/openCOSMO-RS_py/archive/refs/heads/master.tar.gz}" "$HOME/.vcw_local/openCOSMO-RS_py" "tests/COSMO_ORCA" || true
  fi
  if [ -f "$USER_ORCA_DIR/water.orcacosmo" ]; then
    record_download "TU Hamburg ORCA .orcacosmo solvation reference profiles"
    echo "      [OK] ORCA .orcacosmo solvation profiles downloaded."
  else
    echo "      [NOTE] ORCA .orcacosmo profiles not yet downloaded (install anytime via System check)."
  fi
else
  echo "      [NOTE] ORCA .orcacosmo profile auto-download skipped (install anytime via System check)."
fi

echo "[6/6] Checking GROMACS (gmx) molecular dynamics engine..."
if ! .venv/bin/python -c "from vcw.app import _find_gmx_executable; raise SystemExit(0 if _find_gmx_executable() else 1)" >/dev/null 2>&1; then
  if [ "${VCW_SKIP_SYSTEM_BINARY_INSTALL:-0}" != "1" ]; then
    if [ "$(uname -s)" = "Darwin" ] && command -v brew >/dev/null 2>&1; then
      echo "      GROMACS (gmx) is missing; downloading and installing via Homebrew..."
      brew install gromacs || true
    elif command -v apt-get >/dev/null 2>&1; then
      if [ "$(id -u)" -eq 0 ]; then
        echo "      GROMACS (gmx) is missing; installing via apt-get..."
        apt-get update && apt-get install -y --no-install-recommends libgomp1 gromacs || true
      elif command -v sudo >/dev/null 2>&1 && { sudo -n true 2>/dev/null || [ -t 0 ]; }; then
        echo "      GROMACS (gmx) is missing; installing via sudo apt-get..."
        sudo apt-get update && sudo apt-get install -y --no-install-recommends libgomp1 gromacs || true
      fi
    fi
  fi
  if .venv/bin/python -c "from vcw.app import _find_gmx_executable; raise SystemExit(0 if _find_gmx_executable() else 1)" >/dev/null 2>&1; then
    record_download "GROMACS molecular dynamics binary (gmx)"
    echo "      [OK] GROMACS (gmx) installed."
  else
    echo "      [NOTE] GROMACS binary not on PATH; Stage 3 3D conformers and rheology remain ready (install GROMACS anytime via System check)."
  fi
else
  echo "      [OK] GROMACS (gmx) molecular dynamics engine verified."
fi

export VCW_AUTO_DOWNLOADED="$AUTO_DOWNLOADED"
export VCW_SKIP_AUTO_SETUP=1
exec ".venv/bin/python" run_workspace.py --host 127.0.0.1 --port 8765 "$@"
