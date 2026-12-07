#!/usr/bin/env bash
# Launch Virtual Cryoprotectant Workspace on Linux / WSL2 (127.0.0.1:8765)
# Copyright 2026 Sujal Gupta. SPDX-License-Identifier: AGPL-3.0-only (see LICENSE).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -x ".venv/bin/python" ]; then
  if command -v uv >/dev/null 2>&1; then
    echo "Setting up local Python virtual environment (.venv) with uv..."
    uv sync --inexact
  else
    echo "Error: .venv/bin/python was not found and uv is not installed."
    echo "Install uv (https://docs.astral.sh/uv/) or create .venv with Python 3.11+."
    exit 1
  fi
fi

USER_VT2005_DIR="$HOME/.vcw_local/COSMOSAC/profiles/VT2005"
SIBLING_VT2005_DIR="$SCRIPT_DIR/../COSMOSAC/profiles/VT2005"
if [ -z "${VCW_VT2005_DIR:-}" ] \
  && [ ! -f "$USER_VT2005_DIR/Sigma_Profile_Database_Index_v2.txt" ] \
  && [ ! -f "$SIBLING_VT2005_DIR/Sigma_Profile_Database_Index_v2.txt" ] \
  && command -v git >/dev/null 2>&1; then
  echo "Fetching NIST VT-2005 sigma profiles into ~/.vcw_local/COSMOSAC..."
  mkdir -p "$HOME/.vcw_local"
  chmod 700 "$HOME/.vcw_local" 2>/dev/null || true
  rm -rf "$HOME/.vcw_local/COSMOSAC"
  if git clone --depth 1 --filter=blob:none --sparse https://github.com/usnistgov/COSMOSAC.git "$HOME/.vcw_local/COSMOSAC" >/dev/null 2>&1; then
    git -C "$HOME/.vcw_local/COSMOSAC" sparse-checkout set profiles/VT2005 profiles/UD >/dev/null 2>&1 || true
  fi
fi

exec ".venv/bin/python" run_workspace.py --host 127.0.0.1 --port 8765 "$@"
