"""Shared paths and semantic identifiers for the paper pipeline.

Only this internal configuration exposes historical implementation paths.  Paper-facing
tables use scientific roles such as ``baseline_2020`` and ``midcentury_main`` instead
of author names or numbered script names.
"""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_DATA_ROOT = PROJECT_ROOT / "external_data"


def environment_path(name: str, default: Path) -> Path:
    """Return a path override without requiring the path to exist at import time."""
    value = os.environ.get(name)
    return Path(value).expanduser() if value else default


T9_DATA_ROOT = environment_path(
    "CHINA_TC_HEALTH_T9_DATA",
    EXTERNAL_DATA_ROOT / "China_TC_Health_data",
)
PAPER_DATA_DIR = PROJECT_ROOT / "release/paper_data"
SCENARIO_QA_ROOT = environment_path(
    "CHINA_TC_HEALTH_SCENARIO_QA", PROJECT_ROOT / "06_results/qa/current"
)

FUTURE_SCENARIO_ROOT = PROJECT_ROOT / "04_model/future_scenario"
SCENARIO_IMPACT_DIR = FUTURE_SCENARIO_ROOT / "scenario_impacts_midcentury"
SCENARIO_CHANGE_DIR = (
    FUTURE_SCENARIO_ROOT / "scenario_change_2020_midcentury"
)
DRIVER_DECOMPOSITION_DIR = (
    FUTURE_SCENARIO_ROOT / "exposure_driver_decomposition"
)

POPULATION_ASSUMPTION_LABELS = {
    "zhang_f2m3_city_age_chen_within_city_weights": "midcentury_main",
    "chen_province_age_rate_on_zhang_population": "midcentury_age_rate_sensitivity",
    "chen_ssp5_full_population_source": "midcentury_population_source_sensitivity",
}

POPULATION_SCENARIO_LABELS = {
    "worldpop_actual_2020_age_grid": "baseline_2020_observed_age_grid",
    "worldpop2020_total_city_uniform_worldpop_age": "baseline_2020_city_uniform_age",
    "zhang2020_total_worldpop_weights_zhang2020_age": "harmonized_baseline_2020",
    "zhang2050_total_chen_weights_zhang2020_age": "midcentury_population_pattern_only",
    "zhang2020_total_worldpop_weights_zhang2050_age": "midcentury_age_structure_only",
    "zhang2050_total_chen_weights_zhang2050_age": "midcentury_combined",
}

PRESENT_CATALOGUE = "IBTRACS"
FUTURE_CLIMATE_MODELS = (
    "EC-Earth3P-HR",
    "CMCC-CM2-VHR4",
    "HadGEM3-GC31-HM",
    "CNRM-CM6-1-HR",
)

WIND_THRESHOLDS_MPS = (17.2, 24.5, 32.7)
LOCATION_QUOTIENT_REFERENCE_BAND = (0.95, 1.05)
