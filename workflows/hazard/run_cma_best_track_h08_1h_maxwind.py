#!/usr/bin/env python3
"""Run official CMA Best Track 1h H08 max-wind footprints."""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE_SCRIPT = ROOT / "workflows/hazard/run_cma_best_track_h08_maxwind.py"
OUT_DIR = ROOT / "04_model/hazard/cma_best_track_h08_1h_maxwind"
YEARS = list(range(2015, 2025))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--year", type=int, action="append", default=None)
    return parser.parse_args()


def command_for_year(year: int, overwrite: bool) -> list[str]:
    cmd = [
        sys.executable,
        str(BASE_SCRIPT),
        "--output-dir",
        str(OUT_DIR),
        "--event-dir",
        str(OUT_DIR / "events"),
        "--event-qa",
        str(OUT_DIR / f"qa/cma_h08_1h_event_qa_{year}_wp.csv"),
        "--manifest",
        str(OUT_DIR / f"qa/cma_h08_1h_run_manifest_{year}.csv"),
        "--track-summary",
        str(OUT_DIR / f"qa/cma_best_track_1h_parse_summary_{year}.csv"),
        "--year",
        str(year),
        "--resample-hours",
        "1.0",
        "--resample-method",
        "climada",
        "--model",
        "H08",
        "--max-dist-eye-km",
        "2000",
        "--intensity-thres",
        "0.0",
        "--k-2min-to-1min",
        "1.0",
        "--original-wind-avg",
        "2min",
        "--hazard-wind-avg",
        "1min",
        "--wind-conversion-basis",
        "WMO/Typhoon Committee Appendix 1-A Table 1, at-sea, 120s to 60s factor = 1.00",
    ]
    if overwrite:
        cmd.append("--overwrite")
    return cmd


def run_year(year: int, overwrite: bool) -> dict[str, object]:
    start = time.time()
    result = subprocess.run(
        command_for_year(year, overwrite),
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return {
        "year": year,
        "status": "completed",
        "duration_seconds": round(time.time() - start, 3),
        "output_lines": len(result.stdout.splitlines()),
    }


def combine_year_outputs(years: list[int]) -> None:
    qa_dir = OUT_DIR / "qa"
    outputs = [
        (
            [qa_dir / f"cma_h08_1h_event_qa_{year}_wp.csv" for year in years],
            qa_dir / "cma_h08_1h_event_qa_2015_2024_wp.csv",
        ),
        (
            [qa_dir / f"cma_h08_1h_run_manifest_{year}.csv" for year in years],
            qa_dir / "cma_h08_1h_run_manifest.csv",
        ),
        (
            [qa_dir / f"cma_best_track_1h_parse_summary_{year}.csv" for year in years],
            qa_dir / "cma_best_track_1h_parse_summary_2015_2024.csv",
        ),
    ]
    for inputs, output in outputs:
        frames = []
        for path in inputs:
            if not path.exists():
                raise FileNotFoundError(path)
            frames.append(pd.read_csv(path))
        output.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(frames, ignore_index=True).to_csv(output, index=False, encoding="utf-8-sig")
        print(f"wrote combined: {output}")


def main() -> None:
    args = parse_args()
    years = args.year or YEARS
    workers = max(1, min(args.workers, len(years)))
    with cf.ThreadPoolExecutor(max_workers=workers) as executor:
        future_map = {executor.submit(run_year, year, args.overwrite): year for year in years}
        for future in cf.as_completed(future_map):
            print(json.dumps(future.result(), ensure_ascii=False), flush=True)
    combine_year_outputs(years)


if __name__ == "__main__":
    main()
