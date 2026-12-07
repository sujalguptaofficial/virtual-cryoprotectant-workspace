# Copyright 2026 Sujal Gupta
# SPDX-License-Identifier: AGPL-3.0-only (see LICENSE)

"""Shared pytest fixtures and isolated runtime helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest
from fastapi import FastAPI

from vcw.app import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]
_USER_VCW_LOCAL = Path.home() / ".vcw_local"
_SANDBOX_COSMORS_REPO = REPO_ROOT.parent / "openCOSMO-RS_py"
COSMORS_SIBLING_REPO = (
    _SANDBOX_COSMORS_REPO
    if (_SANDBOX_COSMORS_REPO / "tests" / "COSMO_ORCA").is_dir()
    else (_USER_VCW_LOCAL / "openCOSMO-RS_py")
)
ORCA_TEST_PROFILES_DIR = COSMORS_SIBLING_REPO / "tests" / "COSMO_ORCA"
_SANDBOX_COSMOSAC_REPO = REPO_ROOT.parent / "COSMOSAC"
COSMOSAC_SIBLING_REPO = (
    _SANDBOX_COSMOSAC_REPO
    if (_SANDBOX_COSMOSAC_REPO / "profiles" / "VT2005").is_dir()
    else (_USER_VCW_LOCAL / "COSMOSAC")
)
VT2005_SIBLING_DIR = COSMOSAC_SIBLING_REPO / "profiles" / "VT2005"

# Hex-encoded workstation path prefixes ("/users/", "c:\users\") kept indirect so this file itself never matches
EXTERNAL_LOCAL_PATH_HEX: tuple[str, ...] = (
    "2f75736572732f",
    "633a5c75736572735c",
)

# Hex-encoded synthetic log energy banner checked for absence across repository text files
FAKE_ORCA_ENERGY_HEADER_HEX: str = "46494e414c2053494e474c4520504f494e5420454e45524759"


def decode_hex_tokens(hex_items: tuple[str, ...]) -> list[str]:
    return [bytes.fromhex(item).decode("utf-8") for item in hex_items]


def decode_hex_str(hex_item: str) -> str:
    return bytes.fromhex(hex_item).decode("utf-8")


@dataclass(frozen=True)
class IsolatedVCWContext:
    app: FastAPI
    runtime_dir: Path


def make_isolated_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    share_mode: bool = False,
    subdir: str = "vcw_rt",
) -> IsolatedVCWContext:
    """Create a FastAPI instance whose preflight state lives inside tmp_path."""
    rt_dir = tmp_path / subdir
    monkeypatch.setenv("VCW_RUNTIME_DIR", str(rt_dir))
    if share_mode:
        monkeypatch.setenv("VCW_SHARE_MODE", "1")
    else:
        monkeypatch.delenv("VCW_SHARE_MODE", raising=False)

    app = create_app(runtime_dir=rt_dir)
    return IsolatedVCWContext(
        app=app,
        runtime_dir=rt_dir,
    )
