"""Shared pytest fixtures and path setup for the legacy nag_mapelites_qd modules."""

from __future__ import annotations

import sys
from pathlib import Path

# Legacy scripts now live under legacy/ — put that on sys.path so
# `import nag_mapelites_qd` (etc.) still resolves for smoke tests.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_LEGACY = _REPO_ROOT / "legacy"
if str(_LEGACY) not in sys.path:
    sys.path.insert(0, str(_LEGACY))
# Keep repo root on path too (for nagme.*)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
