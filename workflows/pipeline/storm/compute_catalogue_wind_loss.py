#!/usr/bin/env python3
"""Compute one STORM catalogue block on the fixed city-intersecting grid."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.launch_backend import run_backend


if __name__ == "__main__":
    run_backend("workflows/future_scenario/compute_storm_catalogue_block.py")
