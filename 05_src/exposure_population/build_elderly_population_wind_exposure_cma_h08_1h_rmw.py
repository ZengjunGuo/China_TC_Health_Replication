#!/usr/bin/env python3
"""Run elderly-population wind exposure with CMA Best Track 1h H08 hazard."""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CLIMADA_ROOT = Path(
    os.environ.get(
        "CHINA_TC_HEALTH_CLIMADA_ROOT",
        ROOT / "external_code/China_TC_Risk",
    )
)
sys.path.insert(0, str(CLIMADA_ROOT / "climada_python"))
sys.path.insert(0, str(CLIMADA_ROOT / "climada_petals"))
sys.path.insert(0, str(ROOT / "05_src/hazard"))
import climada_hdf5_compat  # noqa  读旧 .h5 兼容补丁(geometry.x/y 重建 centroids)
BASE_SCRIPT = ROOT / "05_src/exposure_population/build_elderly_population_wind_exposure.py"

HAZARD_H5 = (
    ROOT
    / "04_model/hazard/cma_best_track_h08_1h_maxwind_rmw/climada_hazard/"
    "tc_cma_best_track_h08_1h_rmw_2015_2024_wp_0p01.h5"
)
EVENTS_CSV = ROOT / "03_clean/hazard/tc_events_cma_best_track_1h_2015_2024_wp.csv"

OUT_DIR = ROOT / "04_model/exposure_population_cma_h08_1h_rmw"
EVENT_OUT = OUT_DIR / "elderly_population_exposure_event_2015_2024.parquet"
CITY_EVENT_OUT = OUT_DIR / "elderly_population_exposure_city_event_2015_2024.parquet"
CITY_YEAR_OUT = OUT_DIR / "elderly_population_exposure_city_year_2015_2024.csv"
CITY_PERIOD_OUT = OUT_DIR / "elderly_population_exposure_city_period_2015_2024.csv"

QA_DIR = ROOT / "06_results/qa/exposure_population_cma_h08_1h_rmw/tables"
QA_OUT = QA_DIR / "elderly_population_exposure_wind_qa_2015_2024.csv"
DIAG_OUT = QA_DIR / "elderly_population_exposure_wind_diagnostics_2015_2024.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_base_module():
    spec = importlib.util.spec_from_file_location("elderly_population_wind_exposure_base", BASE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {BASE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def check_outputs(overwrite: bool) -> None:
    outputs = [EVENT_OUT, CITY_EVENT_OUT, CITY_YEAR_OUT, CITY_PERIOD_OUT, QA_OUT, DIAG_OUT]
    existing = [str(path) for path in outputs if path.exists()]
    if existing and not overwrite:
        raise FileExistsError("Refusing to overwrite existing CMA 1h exposure outputs:\n" + "\n".join(existing))


def main() -> None:
    args = parse_args()
    for path in [HAZARD_H5, EVENTS_CSV]:
        if not path.exists():
            raise FileNotFoundError(path)
    check_outputs(args.overwrite)

    module = load_base_module()
    module.HAZARD_H5 = HAZARD_H5
    module.EVENTS_CSV = EVENTS_CSV
    module.OUT_DIR = OUT_DIR
    module.EVENT_OUT = EVENT_OUT
    module.CITY_EVENT_OUT = CITY_EVENT_OUT
    module.CITY_YEAR_OUT = CITY_YEAR_OUT
    module.CITY_PERIOD_OUT = CITY_PERIOD_OUT
    module.QA_DIR = QA_DIR
    module.QA_OUT = QA_OUT
    module.DIAG_OUT = DIAG_OUT
    module.main()


if __name__ == "__main__":
    main()
