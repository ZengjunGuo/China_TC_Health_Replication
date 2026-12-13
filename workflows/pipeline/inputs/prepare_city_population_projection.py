#!/usr/bin/env python3
"""Extract the city-level 2020 and mid-century population projection."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.launch_backend import run_backend


if __name__ == "__main__":
    run_backend("workflows/future_scenario/prepare_city_population_projection.py")
