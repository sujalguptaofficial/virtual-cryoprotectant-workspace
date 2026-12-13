# Copyright 2026 Sujal Gupta
# SPDX-License-Identifier: AGPL-3.0-only (see LICENSE)

"""Allow `python -m vcw` to launch or manage Virtual Cryoprotectant Workspace."""

from __future__ import annotations

from vcw.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
