"""Run a frozen, independently audited computational backend.

The July 2026 STORM calculations are expensive and their numerical kernels have
already passed independent checks.  These launchers provide stable semantic entry
points while retaining the exact audited backend files for reproducibility.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

from config import PROJECT_ROOT


def run_backend(relative_path: str, *, run_name: str = "__main__") -> dict[str, object]:
    """Run an audited backend as if Python had launched that file directly.

    ``runpy.run_path`` does not add the target script's directory to
    ``sys.path``.  Several frozen backends import sibling modules, so the
    stable launcher must reproduce normal script-startup import semantics.
    The original import path is restored even if the backend raises.
    """
    backend = PROJECT_ROOT / relative_path
    if not backend.is_file():
        raise FileNotFoundError(backend)
    original_path = sys.path.copy()
    try:
        sys.path.insert(0, str(backend.parent))
        return runpy.run_path(str(backend), run_name=run_name)
    finally:
        sys.path[:] = original_path
