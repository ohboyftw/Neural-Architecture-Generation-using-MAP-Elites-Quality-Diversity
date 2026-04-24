"""Shared pytest fixtures and path setup for the legacy nag_mapelites_qd modules."""

from __future__ import annotations

import sys
from pathlib import Path

# Repo root has nag_mapelites_qd*.py at top level — make it importable.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
