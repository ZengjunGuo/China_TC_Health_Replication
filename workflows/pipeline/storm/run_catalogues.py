#!/usr/bin/env python3
"""Run or resume the five 10,000-year STORM catalogues safely."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.launch_backend import run_backend


if __name__ == "__main__":
    run_backend("workflows/future_scenario/run_storm_catalogues.py")
