#!/usr/bin/env python3
"""Build downstream event metadata for CMA Best Track 1h H08 runs."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRACK_SUMMARY = (
    ROOT
        / "04_model/hazard/cma_best_track_h08_1h_maxwind/qa/cma_best_track_1h_parse_summary_2015_2024.csv"
)
DEFAULT_MANIFEST = ROOT / "04_model/hazard/cma_best_track_h08_1h_maxwind/qa/cma_h08_1h_run_manifest.csv"
DEFAULT_OUTPUT = ROOT / "03_clean/hazard/tc_events_cma_best_track_1h_2015_2024_wp.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track-summary", type=Path, default=DEFAULT_TRACK_SUMMARY)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"{args.output} exists; pass --overwrite to replace it")
    if not args.track_summary.exists():
        raise FileNotFoundError(args.track_summary)
    if not args.manifest.exists():
        raise FileNotFoundError(args.manifest)

    track = pd.read_csv(args.track_summary, dtype={"sid": str, "cma_sequence": str, "cma_code": str})
    manifest = pd.read_csv(args.manifest, dtype={"sid": str})
    if track["sid"].duplicated().any():
        raise ValueError("Track summary contains duplicate sid values")
    if manifest["sid"].duplicated().any():
        raise ValueError("Manifest contains duplicate sid values")
    if not manifest["status"].eq("completed").all():
        bad = manifest.loc[~manifest["status"].eq("completed"), ["sid", "status"]].head(20)
        raise ValueError(f"Only completed events can enter downstream metadata: {bad.to_dict('records')}")

    required = {
        "sid",
        "name",
        "season",
        "native_time_start",
        "native_time_end",
        "resampled_time_start",
        "resampled_time_end",
        "resample_hours",
        "cma_code",
        "cma_sequence",
        "cma_header_interval_h",
        "n_points_native",
        "n_points_resampled",
        "max_wind_mps",
        "min_pressure_hpa",
        "resampled_max_wind_mps",
        "resampled_min_pressure_hpa",
        "resample_method",
        "original_wind_avg",
        "hazard_wind_avg",
        "k_2min_to_1min",
        "wind_conversion_basis",
        "n_original_observations_preserved",
        "original_observations_all_preserved",
        "revision_date",
    }
    missing = sorted(required.difference(track.columns))
    if missing:
        raise ValueError(f"Track summary missing columns: {missing}")

    events = track.sort_values(["season", "cma_sequence", "sid"], kind="mergesort").copy()
    events = events[
        [
            "sid",
            "name",
            "season",
            "native_time_start",
            "native_time_end",
            "resampled_time_start",
            "resampled_time_end",
            "resample_hours",
            "cma_code",
            "cma_sequence",
            "cma_header_interval_h",
            "n_points_native",
            "n_points_resampled",
            "max_wind_mps",
            "min_pressure_hpa",
            "resampled_max_wind_mps",
            "resampled_min_pressure_hpa",
            "resample_method",
            "original_wind_avg",
            "hazard_wind_avg",
            "k_2min_to_1min",
            "wind_conversion_basis",
            "n_original_observations_preserved",
            "original_observations_all_preserved",
            "revision_date",
        ]
    ].copy()
    events = events.rename(
        columns={
            "native_time_start": "start_time",
            "native_time_end": "end_time",
            "max_wind_mps": "native_max_wind_mps",
            "min_pressure_hpa": "native_min_pressure_hpa",
        }
    )
    events.insert(1, "storm_id", events["sid"])
    events.insert(4, "basin", "WP")
    events["track_provider"] = "CMA Best Track direct"
    events["hazard_track_time_step_rule"] = "climada_TCTracks_equal_timestep_1h_before_H08"
    events["wind_unit"] = "m/s"
    events["pressure_unit"] = "hPa"
    events["qa_flag"] = "pass"

    if len(events) != 284:
        raise ValueError(f"Expected 284 CMA events for 2015-2024, got {len(events)}")
    if sorted(events["season"].astype(int).unique().tolist()) != list(range(2015, 2025)):
        raise ValueError("Event seasons do not cover 2015-2024")
    if events["sid"].duplicated().any():
        raise ValueError("Output event metadata contains duplicate sid values")
    if not events["resample_hours"].astype(float).eq(1.0).all():
        raise ValueError("Output event metadata is not consistently 1h")
    if not events["resample_method"].astype(str).eq("climada").all():
        raise ValueError("Output event metadata is not consistently CLIMADA equal_timestep-resampled")
    if not events["original_observations_all_preserved"].astype(bool).all():
        raise ValueError("Not all original CMA observation timestamps are preserved in 1h tracks")
    if not events["native_max_wind_mps"].round(6).eq(events["resampled_max_wind_mps"].round(6)).all():
        raise ValueError("1h resampling changed at least one event maximum WND")
    if not events["native_min_pressure_hpa"].round(6).eq(events["resampled_min_pressure_hpa"].round(6)).all():
        raise ValueError("1h resampling changed at least one event minimum PRES")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    events.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"wrote {args.output}")
    print(f"rows={len(events)}")


if __name__ == "__main__":
    main()
