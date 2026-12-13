#!/usr/bin/env python3
"""Build the 2020 hospital-resource and fixed-asset analysis grid."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.launch_backend import run_backend


if __name__ == "__main__":
    run_backend("workflows/future_scenario/build_health_resource_grid.py")
