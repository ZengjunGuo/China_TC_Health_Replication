#!/usr/bin/env python3
"""Separate wind-hazard, population scale, spatial pattern and ageing effects."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.launch_backend import run_backend


if __name__ == "__main__":
    run_backend("workflows/future_scenario/decompose_exposure_drivers.py")
