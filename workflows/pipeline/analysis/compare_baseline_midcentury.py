#!/usr/bin/env python3
"""Compare the 2020 baseline with the mid-century combined scenario."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.launch_backend import run_backend


if __name__ == "__main__":
    run_backend("workflows/future_scenario/compare_baseline_midcentury.py")
