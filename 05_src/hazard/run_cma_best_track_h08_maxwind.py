#!/usr/bin/env python3
"""Run H08 max-wind footprints from CMA Best Track text files.

This is a CMA-direct hazard branch. It does not read IBTrACS and does not
overwrite the existing H08/IBTrACS-CMA outputs.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio
import xarray as xr

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LEGACY_PROJECT = Path(
    os.environ.get(
        "CHINA_TC_HEALTH_CLIMADA_ROOT",
        PROJECT_ROOT / "external_code/China_TC_Risk",
    )
)
sys.path.insert(0, str(LEGACY_PROJECT / "climada_python"))
sys.path.insert(0, str(LEGACY_PROJECT / "climada_petals"))

from climada.hazard import Centroids, TCTracks, TropCyclone
from climada.hazard.tc_tracks import set_category


DEFAULT_CMA_DIR = PROJECT_ROOT / "01_raw/02_hazard/cma_bst"
DEFAULT_CENTROIDS = PROJECT_ROOT / "03_clean/grids/centroids_52cities_0p01.gpkg"
DEFAULT_OVERLAY = PROJECT_ROOT / "03_clean/grids/city_grid_cell_overlay_52cities_0p01.csv"
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "04_model/archive/partial_runs/hazard/cma_best_track_h08_maxwind"
)
DEFAULT_EVENT_DIR = DEFAULT_OUTPUT_DIR / "events"
DEFAULT_QA = DEFAULT_OUTPUT_DIR / "qa/cma_h08_event_qa_2015_2024_wp.csv"
DEFAULT_MANIFEST = DEFAULT_OUTPUT_DIR / "qa/cma_h08_run_manifest.csv"
DEFAULT_TRACK_SUMMARY = DEFAULT_OUTPUT_DIR / "qa/cma_best_track_parse_summary_2015_2024.csv"

YEARS = list(range(2015, 2025))
THRESHOLDS = (17.2, 24.5, 32.7, 41.5, 51.0)
N_CENTROIDS = 1_544_282
ENV_PRESSURE_HPA = 1010.0
MIN_PRESSURE_DELTA_HPA = 5.0


@dataclass
class CmaTrackRecord:
    sid: str
    cma_code: str
    sequence: str
    year: int
    name: str
    header_interval_h: float
    revision_date: str
    data: pd.DataFrame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cma-dir", type=Path, default=DEFAULT_CMA_DIR)
    parser.add_argument("--centroids", type=Path, default=DEFAULT_CENTROIDS)
    parser.add_argument("--overlay", type=Path, default=DEFAULT_OVERLAY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--event-dir", type=Path, default=DEFAULT_EVENT_DIR)
    parser.add_argument("--event-qa", type=Path, default=DEFAULT_QA)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--track-summary", type=Path, default=DEFAULT_TRACK_SUMMARY)
    parser.add_argument("--season-start", type=int, default=2015)
    parser.add_argument("--season-end", type=int, default=2024)
    parser.add_argument("--sid", action="append", default=None)
    parser.add_argument("--year", type=int, action="append", default=None)
    parser.add_argument("--pilot", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resample-hours", type=float, default=3.0)
    parser.add_argument("--resample-method", choices=("climada",), default="climada")
    parser.add_argument("--model", default="H08")
    parser.add_argument("--max-dist-eye-km", type=float, default=2000.0)
    parser.add_argument("--intensity-thres", type=float, default=0.0)
    parser.add_argument("--max-memory-gb", type=float, default=8.0)
    parser.add_argument("--k-2min-to-1min", type=float, default=1.0)
    parser.add_argument("--original-wind-avg", default="2min")
    parser.add_argument("--hazard-wind-avg", default="1min")
    parser.add_argument(
        "--wind-conversion-basis",
        default="WMO/Typhoon Committee Appendix 1-A Table 1, at-sea, 120s to 60s factor = 1.00",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--store-track-netcdf", action="store_true")
    return parser.parse_args()


def normalize_name(value: str) -> str:
    value = re.sub(r"\s+", " ", value.strip())
    return value if value else "UNNAMED"


def parse_cma_files(cma_dir: Path, years: list[int]) -> list[CmaTrackRecord]:
    records: list[CmaTrackRecord] = []
    for year in years:
        path = cma_dir / f"CH{year}BST.txt"
        if not path.exists():
            raise FileNotFoundError(path)
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        i = 0
        while i < len(lines):
            line = lines[i].rstrip()
            if not line.strip():
                i += 1
                continue
            parts = line.split()
            if parts[0] != "66666":
                raise ValueError(f"Expected CMA header at {path}:{i + 1}, got: {line}")
            if len(parts) < 8:
                raise ValueError(f"Malformed CMA header at {path}:{i + 1}: {line}")
            cma_code = parts[1]
            n_points = int(parts[2])
            sequence = parts[3]
            header_interval_h = float(parts[6])
            revision_date = parts[-1]
            name = normalize_name(" ".join(parts[7:-1]))
            rows = []
            for j in range(n_points):
                row_line = lines[i + 1 + j].strip()
                row_parts = row_line.split()
                if len(row_parts) < 6:
                    raise ValueError(f"Malformed CMA data row at {path}:{i + 2 + j}: {row_line}")
                wind_raw = float(row_parts[5])
                rows.append(
                    {
                        "time": pd.to_datetime(row_parts[0], format="%Y%m%d%H"),
                        "grade": int(row_parts[1]),
                        "lat": int(row_parts[2]) / 10.0,
                        "lon": int(row_parts[3]) / 10.0,
                        "central_pressure_hpa": float(row_parts[4]),
                        "max_sustained_wind_mps": np.nan if wind_raw == 0 else wind_raw,
                        "wnd_missing_flag": int(wind_raw == 0),
                        "wnd_lt10_flag": int(wind_raw == 9),
                        "is_original_observation": True,
                    }
                )
            data = pd.DataFrame(rows).sort_values("time").reset_index(drop=True)
            if data["time"].duplicated().any():
                raise ValueError(f"Duplicate timestamps in CMA track {year}-{sequence}-{name}")
            sid = f"CMA{year}{sequence}"
            records.append(
                CmaTrackRecord(
                    sid=sid,
                    cma_code=cma_code,
                    sequence=sequence,
                    year=year,
                    name=name,
                    header_interval_h=header_interval_h,
                    revision_date=revision_date,
                    data=data,
                )
            )
            i += n_points + 1
    return records


def time_step_hours(times: pd.Series) -> np.ndarray:
    if len(times) < 2:
        return np.ones(len(times), dtype=float) * np.nan
    diff = times.diff().dt.total_seconds().div(3600).to_numpy(dtype=float)
    diff[0] = diff[1]
    return diff


def track_to_dataset(record: CmaTrackRecord, args: argparse.Namespace, data: pd.DataFrame | None = None) -> xr.Dataset:
    df = record.data.copy() if data is None else data.copy()
    env = np.maximum(ENV_PRESSURE_HPA, df["central_pressure_hpa"].to_numpy(dtype=float) + MIN_PRESSURE_DELTA_HPA)
    wind = df["max_sustained_wind_mps"].to_numpy(dtype=float) * float(args.k_2min_to_1min)
    basin = np.full(len(df), "WP", dtype="<U2")
    ds = xr.Dataset(
        data_vars={
            "time_step": ("time", time_step_hours(df["time"])),
            "radius_max_wind": ("time", np.full(len(df), np.nan, dtype=float)),
            "max_sustained_wind": ("time", wind),
            "central_pressure": ("time", df["central_pressure_hpa"].to_numpy(dtype=float)),
            "environmental_pressure": ("time", env),
            "basin": ("time", basin),
            "cma_grade": ("time", df["grade"].to_numpy(dtype=np.int16)),
            "is_original_observation": ("time", df["is_original_observation"].to_numpy(dtype=bool)),
        },
        coords={
            "time": df["time"].to_numpy(dtype="datetime64[ns]"),
            "lat": ("time", df["lat"].to_numpy(dtype=float)),
            "lon": ("time", df["lon"].to_numpy(dtype=float)),
        },
        attrs={
            "max_sustained_wind_unit": "m/s",
            "central_pressure_unit": "hPa",
            "name": record.name,
            "sid": record.sid,
            "orig_event_flag": True,
            "data_provider": (
                "CMA Best Track direct; CLIMADA TCTracks.equal_timestep"
                f"(time_step_h={args.resample_hours:g}) before H08"
            ),
            "id_no": int(f"{record.year}{int(record.sequence):04d}"),
            "category": int(set_category(wind, wind_unit="m/s")),
            "season": record.year,
            "cma_code": record.cma_code,
            "cma_sequence": record.sequence,
            "cma_header_interval_h": record.header_interval_h,
            "cma_revision_date": record.revision_date,
            "environmental_pressure_rule": f"max({ENV_PRESSURE_HPA}, central_pressure_hpa + {MIN_PRESSURE_DELTA_HPA})",
            "original_wind_avg": args.original_wind_avg,
            "hazard_wind_avg": args.hazard_wind_avg,
            "k_2min_to_1min": float(args.k_2min_to_1min),
            "wind_conversion_basis": args.wind_conversion_basis,
            "resample_method": args.resample_method,
        },
    )
    return ds


def load_tracks(args: argparse.Namespace) -> tuple[TCTracks, pd.DataFrame]:
    years = list(range(args.season_start, args.season_end + 1))
    if args.year:
        years = sorted(set(args.year))
    records = parse_cma_files(args.cma_dir, years)
    if args.sid:
        sid_set = set(args.sid)
        records = [rec for rec in records if rec.sid in sid_set]
    records = sorted(records, key=lambda rec: (rec.year, int(rec.sequence), rec.sid))
    limit = args.pilot or args.limit
    if limit:
        records = records[:limit]
    if not records:
        raise ValueError("No CMA Best Track records selected")
    before = []
    for rec in records:
        raw = rec.data
        raw_steps = raw["time"].diff().dt.total_seconds().div(3600).iloc[1:]
        before.append(
            {
                "sid": rec.sid,
                "name": rec.name,
                "season": rec.year,
                "cma_code": rec.cma_code,
                "cma_sequence": rec.sequence,
                "cma_header_interval_h": rec.header_interval_h,
                "n_points_native": int(len(raw)),
                "native_time_step_min_h": float(raw_steps.min()) if not raw_steps.empty else np.nan,
                "native_time_step_max_h": float(raw_steps.max()) if not raw_steps.empty else np.nan,
                "native_dt_3h": int((raw_steps == 3).sum()),
                "native_dt_6h": int((raw_steps == 6).sum()),
                "native_dt_other": int((~raw_steps.isin([3.0, 6.0])).sum()),
                "native_time_start": str(pd.Timestamp(raw["time"].iloc[0])),
                "native_time_end": str(pd.Timestamp(raw["time"].iloc[-1])),
                "max_wind_mps": float(np.nanmax(raw["max_sustained_wind_mps"].values)),
                "min_pressure_hpa": float(np.nanmin(raw["central_pressure_hpa"].values)),
                "native_wnd0_count": int(raw["wnd_missing_flag"].sum()),
                "native_wnd9_count": int(raw["wnd_lt10_flag"].sum()),
                "native_duplicate_time_count": int(raw["time"].duplicated().sum()),
                "revision_date": rec.revision_date,
            }
        )
    tracks = TCTracks([track_to_dataset(rec, args) for rec in records])
    tracks.equal_timestep(time_step_h=args.resample_hours, land_params=False)
    after_rows = []
    for row, rec, tr in zip(before, records, tracks.data):
        steps = pd.Series(tr["time_step"].values).dropna()
        row = dict(row)
        raw_times = set(pd.to_datetime(rec.data["time"]).to_numpy(dtype="datetime64[ns]"))
        resampled_times = set(pd.to_datetime(tr["time"].values).to_numpy(dtype="datetime64[ns]"))
        original_count = len(raw_times.intersection(resampled_times))
        row.update(
            {
                "resample_hours": args.resample_hours,
                "resample_method": args.resample_method,
                "original_wind_avg": args.original_wind_avg,
                "hazard_wind_avg": args.hazard_wind_avg,
                "k_2min_to_1min": float(args.k_2min_to_1min),
                "wind_conversion_basis": args.wind_conversion_basis,
                "n_points_resampled": int(tr.sizes["time"]),
                "resampled_time_step_min_h": float(steps.min()) if not steps.empty else np.nan,
                "resampled_time_step_max_h": float(steps.max()) if not steps.empty else np.nan,
                "resampled_dt_all_target_h": bool(np.allclose(steps.dropna().to_numpy(dtype=float), args.resample_hours)),
                "resampled_time_start": str(pd.Timestamp(tr["time"].values[0])),
                "resampled_time_end": str(pd.Timestamp(tr["time"].values[-1])),
                "resampled_max_wind_mps": float(np.nanmax(tr["max_sustained_wind"].values)),
                "resampled_min_pressure_hpa": float(np.nanmin(tr["central_pressure"].values)),
                "n_original_observations_preserved": original_count,
                "original_observations_all_preserved": original_count == row["n_points_native"],
            }
        )
        after_rows.append(row)
    summary = pd.DataFrame(after_rows)
    return tracks, summary


def load_centroids(path: Path) -> tuple[pd.DataFrame, Centroids]:
    attrs = pyogrio.read_dataframe(path, columns=["centroid_id", "lon", "lat"], read_geometry=False)
    attrs = attrs.sort_values("centroid_id").reset_index(drop=True)
    if len(attrs) != N_CENTROIDS:
        raise ValueError(f"Expected {N_CENTROIDS} centroids, got {len(attrs)}")
    expected = np.arange(1, len(attrs) + 1, dtype=np.int64)
    if not np.array_equal(attrs["centroid_id"].to_numpy(dtype=np.int64), expected):
        raise ValueError("centroid_id must be sequential and match output row order")
    centroids = Centroids.from_lat_lon(attrs["lat"].to_numpy(float), attrs["lon"].to_numpy(float), crs="EPSG:4326")
    centroids.gdf["dist_coast"] = 0.0
    return attrs, centroids


def load_city_overlay_ids(path: Path) -> np.ndarray:
    overlay = pd.read_csv(path, usecols=["centroid_id"], encoding="utf-8-sig")
    if overlay.empty:
        raise ValueError("City grid overlay is empty")
    return overlay["centroid_id"].to_numpy(dtype=np.int64)


def event_output_path(event_dir: Path, sid: str) -> Path:
    return event_dir / f"{sid}_maxwind_0p01.parquet"


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def run_event(
    args: argparse.Namespace,
    track: xr.Dataset,
    centroid_attrs: pd.DataFrame,
    centroids: Centroids,
    overlay_centroid_ids: np.ndarray,
) -> tuple[dict[str, object], dict[str, object]]:
    sid = str(track.attrs["sid"])
    name = str(track.attrs["name"])
    season = int(track.attrs.get("season", pd.Timestamp(track["time"].values[0]).year))
    output_path = event_output_path(args.event_dir, sid)
    start = time.time()
    n_steps = int(track.sizes["time"])
    qa_row: dict[str, object] = {
        "sid": sid,
        "name": name,
        "season": season,
        "wind_model": args.model,
        "time_step_h": args.resample_hours,
        "n_time_steps": n_steps,
        "data_provider": track.attrs.get("data_provider", ""),
        "environmental_pressure_rule": track.attrs.get("environmental_pressure_rule", ""),
        "max_wind_mps_min": np.nan,
        "max_wind_mps_mean": np.nan,
        "max_wind_mps_max": np.nan,
        "count_ge_17p2": 0,
        "count_ge_24p5": 0,
        "count_ge_32p7": 0,
        "count_city_overlap_ge_17p2": 0,
        "count_city_overlap_ge_24p5": 0,
        "count_city_overlap_ge_32p7": 0,
        "has_abnormal_value": 0,
        "skipped_reason": "",
    }
    manifest_row = {
        "sid": sid,
        "name": name,
        "season": season,
        "status": "pending",
        "output_path": str(output_path),
        "duration_seconds": np.nan,
        "message": "",
    }
    if output_path.exists() and not args.overwrite:
        manifest_row.update(
            {
                "status": "exists",
                "duration_seconds": round(time.time() - start, 3),
                "message": "output_exists_use_overwrite_to_rerun",
            }
        )
        return qa_row, manifest_row
    if n_steps < 2:
        qa_row["skipped_reason"] = "insufficient_cma_track_time_steps_after_resampling"
        manifest_row.update(
            {
                "status": "skipped",
                "duration_seconds": round(time.time() - start, 3),
                "message": qa_row["skipped_reason"],
            }
        )
        return qa_row, manifest_row
    single = TCTracks([track])
    hazard = TropCyclone.from_tracks(
        single,
        centroids=centroids,
        model=args.model,
        model_kwargs=None,
        store_windfields=False,
        intensity_thres=args.intensity_thres,
        max_dist_eye_km=args.max_dist_eye_km,
        max_memory_gb=args.max_memory_gb,
    )
    if hazard.size != 1:
        qa_row["skipped_reason"] = "climada_hazard_empty"
        manifest_row.update(
            {
                "status": "failed",
                "duration_seconds": round(time.time() - start, 3),
                "message": qa_row["skipped_reason"],
            }
        )
        return qa_row, manifest_row
    max_wind = hazard.intensity[0].toarray().ravel().astype(np.float32)
    city_overlap_wind = max_wind[overlay_centroid_ids - 1]
    finite = np.isfinite(max_wind)
    abnormal = (
        (not finite.all())
        or bool((max_wind[finite] < 0).any())
        or bool((max_wind[finite] > 120).any())
    )
    qa_row.update(
        {
            "max_wind_mps_min": float(np.nanmin(max_wind)),
            "max_wind_mps_mean": float(np.nanmean(max_wind)),
            "max_wind_mps_max": float(np.nanmax(max_wind)),
            "count_ge_17p2": int((max_wind >= THRESHOLDS[0]).sum()),
            "count_ge_24p5": int((max_wind >= THRESHOLDS[1]).sum()),
            "count_ge_32p7": int((max_wind >= THRESHOLDS[2]).sum()),
            "count_city_overlap_ge_17p2": int((city_overlap_wind >= THRESHOLDS[0]).sum()),
            "count_city_overlap_ge_24p5": int((city_overlap_wind >= THRESHOLDS[1]).sum()),
            "count_city_overlap_ge_32p7": int((city_overlap_wind >= THRESHOLDS[2]).sum()),
            "has_abnormal_value": int(abnormal),
            "skipped_reason": "abnormal_maxwind_requires_review" if abnormal else "",
        }
    )
    step_label = f"{args.resample_hours:g}h".replace(".", "p")
    track_source = f"CMA_BEST_TRACK_{args.resample_method.upper()}_{step_label.upper()}"
    out = pd.DataFrame(
        {
            "centroid_id": centroid_attrs["centroid_id"].to_numpy(dtype=np.int32),
            "lon": centroid_attrs["lon"].to_numpy(dtype=np.float32),
            "lat": centroid_attrs["lat"].to_numpy(dtype=np.float32),
            "max_wind_mps": max_wind,
            "sid": sid,
            "name": name,
            "season": np.int16(season),
            "track_source": track_source,
        }
    )
    args.event_dir.mkdir(parents=True, exist_ok=True)
    out.to_parquet(output_path, index=False, compression="zstd")
    if args.store_track_netcdf:
        track_dir = args.output_dir / f"tracks_{step_label}_netcdf"
        track_dir.mkdir(parents=True, exist_ok=True)
        track.to_netcdf(track_dir / f"{sid}_track_{step_label}.nc")
    manifest_row.update(
        {
            "status": "abnormal" if abnormal else "completed",
            "duration_seconds": round(time.time() - start, 3),
            "message": qa_row["skipped_reason"],
        }
    )
    return qa_row, manifest_row


def main() -> None:
    args = parse_args()
    tracks, summary = load_tracks(args)
    write_csv(summary, args.track_summary)
    centroid_attrs, centroids = load_centroids(args.centroids)
    overlay_ids = load_city_overlay_ids(args.overlay)
    qa_rows = []
    manifest_rows = []
    for track in tracks.data:
        qa_row, manifest_row = run_event(args, track, centroid_attrs, centroids, overlay_ids)
        qa_rows.append(qa_row)
        manifest_rows.append(manifest_row)
        print(json.dumps(manifest_row, ensure_ascii=False))
    write_csv(pd.DataFrame(qa_rows), args.event_qa)
    write_csv(pd.DataFrame(manifest_rows), args.manifest)
    print(f"wrote track summary: {args.track_summary}")
    print(f"wrote event QA: {args.event_qa}")
    print(f"wrote run manifest: {args.manifest}")


if __name__ == "__main__":
    main()
