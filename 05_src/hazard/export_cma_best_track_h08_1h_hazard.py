#!/usr/bin/env python3
"""Export CMA Best Track 1h H08 event footprints to CLIMADA hazard HDF5."""

from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pyogrio
from scipy import sparse

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLIMADA_ROOT = Path(
    os.environ.get(
        "CHINA_TC_HEALTH_CLIMADA_ROOT",
        PROJECT_ROOT / "external_code/China_TC_Risk",
    )
)
sys.path.insert(0, str(CLIMADA_ROOT / "climada_python"))
sys.path.insert(0, str(CLIMADA_ROOT / "climada_petals"))

from climada.hazard import Centroids, TropCyclone
from climada.hazard.tc_tracks import set_category


DEFAULT_CENTROIDS = PROJECT_ROOT / "03_clean/grids/centroids_52cities_0p01.gpkg"
DEFAULT_PARQUET_DIR = PROJECT_ROOT / "04_model/hazard/cma_best_track_h08_1h_maxwind/events"
DEFAULT_EVENT_QA = (
    PROJECT_ROOT
    / "04_model/hazard/cma_best_track_h08_1h_maxwind/qa/cma_h08_1h_event_qa_2015_2024_wp.csv"
)
DEFAULT_MANIFEST = (
    PROJECT_ROOT / "04_model/hazard/cma_best_track_h08_1h_maxwind/qa/cma_h08_1h_run_manifest.csv"
)
DEFAULT_TRACK_SUMMARY = (
    PROJECT_ROOT
    / "04_model/hazard/cma_best_track_h08_1h_maxwind/qa/cma_best_track_1h_parse_summary_2015_2024.csv"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "04_model/hazard/cma_best_track_h08_1h_maxwind/climada_hazard"
DEFAULT_HAZARD = DEFAULT_OUTPUT_DIR / "tc_cma_best_track_h08_1h_2015_2024_wp_0p01.h5"
DEFAULT_EXPORT_QA = DEFAULT_OUTPUT_DIR / "tc_cma_best_track_h08_1h_2015_2024_wp_0p01_export_qa.csv"

N_CENTROIDS = 1_544_282
THRESHOLDS = (17.2, 24.5, 32.7, 41.5, 51.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--centroids", type=Path, default=DEFAULT_CENTROIDS)
    parser.add_argument("--parquet-dir", type=Path, default=DEFAULT_PARQUET_DIR)
    parser.add_argument("--event-qa", type=Path, default=DEFAULT_EVENT_QA)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--track-summary", type=Path, default=DEFAULT_TRACK_SUMMARY)
    parser.add_argument("--output", type=Path, default=DEFAULT_HAZARD)
    parser.add_argument("--qa-output", type=Path, default=DEFAULT_EXPORT_QA)
    parser.add_argument("--season-start", type=int, default=2015)
    parser.add_argument("--season-end", type=int, default=2024)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def validate_inputs(args: argparse.Namespace) -> None:
    for path in [args.centroids, args.event_qa, args.manifest, args.track_summary]:
        if not path.exists():
            raise FileNotFoundError(path)
    if not args.parquet_dir.exists():
        raise FileNotFoundError(args.parquet_dir)
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"{args.output} exists; pass --overwrite to replace it")


def load_centroids(path: Path) -> Centroids:
    attrs = pyogrio.read_dataframe(
        path,
        columns=["centroid_id", "lon", "lat"],
        read_geometry=False,
    ).sort_values("centroid_id", kind="mergesort")
    if len(attrs) != N_CENTROIDS:
        raise ValueError(f"Expected {N_CENTROIDS:,} centroids, got {len(attrs):,}")
    centroid_id = attrs["centroid_id"].to_numpy(dtype=np.int64)
    expected = np.arange(1, len(attrs) + 1, dtype=np.int64)
    if not np.array_equal(centroid_id, expected):
        raise ValueError("centroid_id must be sequential from 1 and match row order")
    return Centroids.from_lat_lon(
        attrs["lat"].to_numpy(dtype=float),
        attrs["lon"].to_numpy(dtype=float),
        crs="EPSG:4326",
    )


def load_included_events(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    manifest = pd.read_csv(args.manifest, encoding="utf-8-sig", dtype={"sid": str})
    event_qa = pd.read_csv(args.event_qa, encoding="utf-8-sig", dtype={"sid": str})
    track = pd.read_csv(args.track_summary, encoding="utf-8-sig", dtype={"sid": str})
    if manifest["sid"].duplicated().any():
        raise ValueError("Manifest contains duplicate sid values")
    if event_qa["sid"].duplicated().any():
        raise ValueError("Event QA contains duplicate sid values")
    if track["sid"].duplicated().any():
        raise ValueError("Track summary contains duplicate sid values")
    table = (
        manifest.merge(
            event_qa[["sid", "has_abnormal_value", "skipped_reason", "max_wind_mps_max"]],
            on="sid",
            how="left",
            validate="one_to_one",
        )
        .merge(
            track[
                [
                    "sid",
                    "cma_sequence",
                    "cma_code",
                    "cma_header_interval_h",
                    "native_time_start",
                    "native_time_end",
                    "resampled_time_start",
                    "resampled_time_end",
                    "resampled_max_wind_mps",
                    "resampled_min_pressure_hpa",
                ]
            ],
            on="sid",
            how="left",
            validate="one_to_one",
        )
        .copy()
    )
    table = table[table["season"].between(args.season_start, args.season_end)].copy()
    completed_valid = table["status"].eq("completed") & table["has_abnormal_value"].fillna(0).eq(0)
    included = table.loc[completed_valid].sort_values(["season", "cma_sequence", "sid"], kind="mergesort")
    included = included.reset_index(drop=True)
    if len(included) != len(table):
        excluded = table.loc[~completed_valid, ["sid", "status", "has_abnormal_value", "skipped_reason"]]
        raise ValueError(f"Some CMA-H08 events are not exportable: {excluded.head(20).to_dict('records')}")
    for path in included["output_path"].map(Path):
        if not path.exists():
            raise FileNotFoundError(path)
        if path.parent != args.parquet_dir:
            raise ValueError(f"Unexpected parquet parent for {path}")
    return included, manifest, event_qa


def read_event_row(path: Path, expected_sid: str) -> tuple[np.ndarray, dict[str, object]]:
    table = pq.read_table(path, columns=["centroid_id", "max_wind_mps", "sid"])
    row_count = table.num_rows
    if row_count != N_CENTROIDS:
        raise ValueError(f"{path.name} has {row_count:,} rows, expected {N_CENTROIDS:,}")
    unique_sid = pc.unique(table.column("sid")).to_pylist()
    if unique_sid != [expected_sid]:
        raise ValueError(f"{path.name} has unexpected sid values: {unique_sid}")
    centroid_id = table.column("centroid_id").to_numpy(zero_copy_only=False).astype(np.int64)
    wind = table.column("max_wind_mps").to_numpy(zero_copy_only=False).astype(np.float32)
    expected = np.arange(1, N_CENTROIDS + 1, dtype=np.int64)
    if not np.array_equal(centroid_id, expected):
        order = np.argsort(centroid_id, kind="mergesort")
        if not np.array_equal(centroid_id[order], expected):
            raise ValueError(f"{path.name} centroid_id values are not a full 1..N sequence")
        wind = wind[order]
    if not np.isfinite(wind).all():
        raise ValueError(f"{path.name} contains non-finite max_wind_mps")
    if (wind < 0).any():
        raise ValueError(f"{path.name} contains negative max_wind_mps")
    stats = {
        "row_count": row_count,
        "nonzero_count": int((wind > 0).sum()),
        "min": float(wind.min()),
        "sum": float(wind.sum(dtype=np.float64)),
        "max": float(wind.max()),
        "count_ge_17p2": int((wind >= THRESHOLDS[0]).sum()),
        "count_ge_24p5": int((wind >= THRESHOLDS[1]).sum()),
        "count_ge_32p7": int((wind >= THRESHOLDS[2]).sum()),
        "count_ge_41p5": int((wind >= THRESHOLDS[3]).sum()),
        "count_ge_51p0": int((wind >= THRESHOLDS[4]).sum()),
    }
    return wind, stats


def build_intensity_matrix(included: pd.DataFrame) -> tuple[sparse.csr_matrix, dict[str, object]]:
    data_parts: list[np.ndarray] = []
    index_parts: list[np.ndarray] = []
    indptr = np.zeros(len(included) + 1, dtype=np.int64)
    total_sum = 0.0
    global_min = np.inf
    global_max = -np.inf
    count_ge = {thr: 0 for thr in THRESHOLDS}
    for row_pos, row in enumerate(included.itertuples(index=False), start=1):
        wind, stats = read_event_row(Path(row.output_path), str(row.sid))
        mask = wind > 0
        data_parts.append(wind[mask].astype(np.float32, copy=False))
        index_parts.append(np.nonzero(mask)[0].astype(np.int32, copy=False))
        indptr[row_pos] = indptr[row_pos - 1] + stats["nonzero_count"]
        total_sum += stats["sum"]
        global_min = min(global_min, stats["min"])
        global_max = max(global_max, stats["max"])
        for thr, field in zip(
            THRESHOLDS,
            ["count_ge_17p2", "count_ge_24p5", "count_ge_32p7", "count_ge_41p5", "count_ge_51p0"],
        ):
            count_ge[thr] += stats[field]
        print(
            f"loaded {row_pos:03d}/{len(included):03d} {row.sid} "
            f"nnz={stats['nonzero_count']} max={stats['max']:.3f}",
            flush=True,
        )
    data = np.concatenate(data_parts) if data_parts else np.array([], dtype=np.float32)
    indices = np.concatenate(index_parts) if index_parts else np.array([], dtype=np.int32)
    intensity = sparse.csr_matrix(
        (data, indices, indptr),
        shape=(len(included), N_CENTROIDS),
        dtype=np.float32,
    )
    metrics = {
        "nnz": int(intensity.nnz),
        "density": float(intensity.nnz / (len(included) * N_CENTROIDS)),
        "intensity_min": float(global_min),
        "intensity_mean": float(total_sum / (len(included) * N_CENTROIDS)),
        "intensity_max": float(global_max),
        "count_ge_17p2": int(count_ge[17.2]),
        "count_ge_24p5": int(count_ge[24.5]),
        "count_ge_32p7": int(count_ge[32.7]),
        "count_ge_41p5": int(count_ge[41.5]),
        "count_ge_51p0": int(count_ge[51.0]),
    }
    return intensity, metrics


def event_dates(included: pd.DataFrame) -> np.ndarray:
    dates = []
    for value in included["native_time_start"]:
        stamp = pd.to_datetime(value)
        dates.append(dt.date(int(stamp.year), int(stamp.month), int(stamp.day)).toordinal())
    return np.asarray(dates, dtype=int)


def build_hazard(
    included: pd.DataFrame,
    centroids: Centroids,
    intensity: sparse.csr_matrix,
    yearrange: tuple[int, int],
) -> TropCyclone:
    category = np.asarray(
        [set_category(np.array([wind]), "m/s") for wind in included["resampled_max_wind_mps"].to_numpy(float)],
        dtype=int,
    )
    hazard = TropCyclone(
        haz_type="TC",
        units="m/s",
        centroids=centroids,
        event_id=np.arange(1, len(included) + 1, dtype=int),
        frequency=np.ones(len(included), dtype=float),
        frequency_unit="1/year",
        event_name=included["sid"].astype(str).tolist(),
        date=event_dates(included),
        orig=np.ones(len(included), dtype=bool),
        intensity=intensity,
        fraction=sparse.csr_matrix(intensity.shape, dtype=np.float32),
        category=category,
        basin=["WP"] * len(included),
    )
    hazard.set_frequency(yearrange=yearrange)
    hazard.check()
    return hazard


def write_export_qa(
    path: Path,
    args: argparse.Namespace,
    hazard: TropCyclone,
    readback: TropCyclone,
    manifest: pd.DataFrame,
    event_qa: pd.DataFrame,
    matrix_metrics: dict[str, object],
) -> None:
    status_counts = manifest["status"].value_counts(dropna=False).to_dict()
    reason_counts = event_qa["skipped_reason"].fillna("").value_counts(dropna=False).to_dict()
    rows = [
        ("hazard_file", str(args.output)),
        ("hazard_file_size_bytes", args.output.stat().st_size),
        ("track_source", "CMA Best Track direct text files CH2015BST.txt-CH2024BST.txt"),
        ("time_step_rule", "all CMA tracks resampled to 1h with CLIMADA TCTracks.equal_timestep before H08 wind-field calculation"),
        ("original_wind_avg", "2min"),
        ("hazard_wind_avg", "1min"),
        ("k_2min_to_1min", "1.00"),
        ("wind_conversion_basis", "WMO/Typhoon Committee Appendix 1-A Table 1, at-sea, 120s to 60s factor = 1.00"),
        ("wind_model", "H08"),
        ("climada_readback_ok", True),
        ("climada_check_ok", True),
        ("haz_type", readback.haz_type),
        ("units", readback.units),
        ("centroid_count", readback.centroids.size),
        ("included_event_count", readback.size),
        ("manifest_total_events", len(manifest)),
        ("manifest_completed", status_counts.get("completed", 0)),
        ("manifest_skipped", status_counts.get("skipped", 0)),
        ("manifest_failed", status_counts.get("failed", 0)),
        ("manifest_abnormal", status_counts.get("abnormal", 0)),
        ("skipped_reasons", ";".join(f"{k}={v}" for k, v in reason_counts.items())),
        ("intensity_shape", f"{readback.intensity.shape[0]} x {readback.intensity.shape[1]}"),
        ("intensity_nnz", matrix_metrics["nnz"]),
        ("intensity_density", matrix_metrics["density"]),
        ("intensity_min_mps", matrix_metrics["intensity_min"]),
        ("intensity_mean_mps", matrix_metrics["intensity_mean"]),
        ("intensity_max_mps", matrix_metrics["intensity_max"]),
        ("event_grid_count_ge_17p2", matrix_metrics["count_ge_17p2"]),
        ("event_grid_count_ge_24p5", matrix_metrics["count_ge_24p5"]),
        ("event_grid_count_ge_32p7", matrix_metrics["count_ge_32p7"]),
        ("event_grid_count_ge_41p5", matrix_metrics["count_ge_41p5"]),
        ("event_grid_count_ge_51p0", matrix_metrics["count_ge_51p0"]),
        ("event_frequency_unit", readback.frequency_unit),
        ("event_frequency_rule", "historical 2015-2024 observation period; frequency=1/10 per event"),
        ("event_frequency_min", float(np.min(readback.frequency))),
        ("event_frequency_max", float(np.max(readback.frequency))),
        ("event_frequency_sum", float(np.sum(readback.frequency))),
        ("event_name_rule", "event_name uses CMA-derived unique sid"),
        ("date_rule", "date uses native CMA track start time converted to Python datetime ordinal date"),
        ("intensity_threshold_rule", "preserve parquet max_wind_mps; no additional threshold on export"),
        ("parquet_role", "intermediate CMA-H08 max-wind footprints for QA/statistics/mapping"),
        ("hazard_role", "CLIMADA-compatible TC hazard for downstream exposure and impact calculation"),
    ]
    pd.DataFrame(rows, columns=["metric", "value"]).to_csv(path, index=False, encoding="utf-8-sig")


def main() -> None:
    args = parse_args()
    validate_inputs(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.qa_output.parent.mkdir(parents=True, exist_ok=True)
    centroids = load_centroids(args.centroids)
    included, manifest, event_qa = load_included_events(args)
    print(f"included events: {len(included)}")
    intensity, matrix_metrics = build_intensity_matrix(included)
    hazard = build_hazard(
        included,
        centroids,
        intensity,
        yearrange=(args.season_start, args.season_end),
    )
    hazard.write_hdf5(args.output)
    readback = TropCyclone.from_hdf5(args.output)
    readback.check()
    if readback.haz_type != "TC" or readback.units != "m/s":
        raise ValueError(f"Unexpected hazard metadata: {readback.haz_type}, {readback.units}")
    if readback.centroids.size != N_CENTROIDS:
        raise ValueError(f"Unexpected centroid count: {readback.centroids.size}")
    if readback.intensity.shape != (len(included), N_CENTROIDS):
        raise ValueError(f"Unexpected intensity shape: {readback.intensity.shape}")
    write_export_qa(args.qa_output, args, hazard, readback, manifest, event_qa, matrix_metrics)
    print(f"wrote hazard: {args.output}")
    print(f"wrote export QA: {args.qa_output}")


if __name__ == "__main__":
    main()
