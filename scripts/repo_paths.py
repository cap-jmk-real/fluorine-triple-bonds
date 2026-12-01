"""Repository-root-relative paths for computation scripts.

Override the repository root with the ``FLUORINE_TRIPLE_BONDS_ROOT`` environment variable.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
_DEFAULT_ROOT = _SCRIPTS_DIR.parent
REPO_ROOT = Path(
    os.environ.get("FLUORINE_TRIPLE_BONDS_ROOT", _DEFAULT_ROOT)
).expanduser().resolve()

SCRIPTS_DIR = REPO_ROOT / "scripts"
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"


def ensure_scripts_on_path() -> None:
    """Allow ``import`` of sibling modules in ``scripts/`` when run as a file."""
    scripts = str(SCRIPTS_DIR)
    if scripts not in sys.path:
        sys.path.insert(0, scripts)