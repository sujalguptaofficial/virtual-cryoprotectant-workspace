#!/bin/bash
# Turn off Virtual Cryoprotectant Workspace on macOS (127.0.0.1:8765)
# Copyright 2026 Sujal Gupta. SPDX-License-Identifier: AGPL-3.0-only (see LICENSE).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"

if [ -x ".venv/bin/python" ]; then
  .venv/bin/python run_workspace.py --stop "$@"
elif command -v uv >/dev/null 2>&1; then
  uv run vcw --stop "$@"
elif command -v python3 >/dev/null 2>&1; then
  python3 run_workspace.py --stop "$@"
else
  echo "Virtual Cryoprotectant Workspace Python environment (.venv) was not found."
  exit 1
fi
