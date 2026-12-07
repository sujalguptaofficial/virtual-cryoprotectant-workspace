#!/usr/bin/env bash
# One-line bootstrap installer for Virtual Cryoprotectant Workspace (macOS, Linux, and WSL2)
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/sujalguptaofficial-create/virtual-cryoprotectant-workspace/main/install.sh | bash
# Copyright 2026 Sujal Gupta. SPDX-License-Identifier: AGPL-3.0-only (see LICENSE).

set -euo pipefail

has_usable_git() {
  if ! command -v git >/dev/null 2>&1; then
    return 1
  fi
  if [ "$(uname -s)" = "Darwin" ] && [ "$(command -v git 2>/dev/null || true)" = "/usr/bin/git" ]; then
    if ! xcode-select -p >/dev/null 2>&1; then
      return 1
    fi
  fi
  git --version >/dev/null 2>&1
}

download_repo_archive() {
  local tar_url="$1"
  local dest_dir="$2"
  local tmp_dir
  tmp_dir="$(mktemp -d 2>/dev/null || mktemp -d -t vcw_install)"
  local archive_file="$tmp_dir/vcw.tar.gz"

  if command -v curl >/dev/null 2>&1; then
    curl -fsSL "$tar_url" -o "$archive_file"
  elif command -v wget >/dev/null 2>&1; then
    wget -qO "$archive_file" "$tar_url"
  else
    rm -rf "$tmp_dir"
    echo "Error: Neither git, curl, nor wget is available to download Virtual Cryoprotectant Workspace."
    exit 1
  fi

  mkdir -p "$tmp_dir/extracted"
  tar -xzf "$archive_file" -C "$tmp_dir/extracted"
  local inner_dir
  inner_dir="$(find "$tmp_dir/extracted" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
  if [ -z "$inner_dir" ] || [ ! -f "$inner_dir/run_workspace.py" ]; then
    rm -rf "$tmp_dir"
    echo "Error: Downloaded archive did not contain run_workspace.py."
    exit 1
  fi

  mkdir -p "$(dirname "$dest_dir")"
  rm -rf "$dest_dir"
  mv "$inner_dir" "$dest_dir"
  rm -rf "$tmp_dir"
}

main() {
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"

  local want_help=0
  for arg in "$@"; do
    if [ "$arg" = "--help" ] || [ "$arg" = "-h" ]; then
      want_help=1
      break
    fi
  done

  if [ "$want_help" = "0" ] && [ ! -t 0 ] && [ "${VCW_NO_TTY:-0}" != "1" ] && ( : </dev/tty ) 2>/dev/null; then
    exec </dev/tty
  fi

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

Starting automatic download and system requirement check...

EOF
    export VCW_WELCOME_SHOWN=1
  fi

  local repo_git_url="${VCW_REPO_GIT_URL:-https://github.com/sujalguptaofficial-create/virtual-cryoprotectant-workspace.git}"
  local repo_tar_url="${VCW_REPO_TAR_URL:-https://github.com/sujalguptaofficial-create/virtual-cryoprotectant-workspace/archive/refs/heads/main.tar.gz}"
  local target_dir=""
  local vcw_cloned=0

  if [ -n "${VCW_INSTALL_DIR:-}" ]; then
    target_dir="$VCW_INSTALL_DIR"
  elif [ -f "./run_workspace.py" ] && [ -f "./vcw/app.py" ]; then
    target_dir="$(pwd)"
  else
    target_dir="$(pwd)/virtual-cryoprotectant-workspace"
  fi

  if [ ! -f "$target_dir/run_workspace.py" ]; then
    echo "Downloading Virtual Cryoprotectant Workspace into $target_dir..."
    if [ -e "$target_dir" ] && [ "$target_dir" != "$(pwd)" ] && [ "$target_dir" != "$HOME" ] && [ "$target_dir" != "/" ]; then
      rm -rf "$target_dir"
    fi
    if has_usable_git && git clone "$repo_git_url" "$target_dir"; then
      :
    else
      if [ -e "$target_dir" ] && [ ! -f "$target_dir/run_workspace.py" ] && [ "$target_dir" != "$(pwd)" ] && [ "$target_dir" != "$HOME" ] && [ "$target_dir" != "/" ]; then
        rm -rf "$target_dir"
      fi
      download_repo_archive "$repo_tar_url" "$target_dir"
    fi
    vcw_cloned=1
  else
    echo "[OK] Workspace directory found at $target_dir"
  fi

  cd "$target_dir"
  chmod +x start_mac.command start_linux.sh 2>/dev/null || true

  export VCW_REPO_CLONED="$vcw_cloned"
  if [ "$(uname -s)" = "Darwin" ]; then
    exec ./start_mac.command "$@"
  else
    exec ./start_linux.sh "$@"
  fi
}

main "$@"
