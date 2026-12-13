#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""STORM 10000-year low-memory H08 pipeline.

This script replaces the earlier one-block 1000-year workflow for the
formal STORM present/future recalculation.  It deliberately does *not* create a
single all-event CLIMADA hazard.  Each source 1000-year file is processed as an
independent, resumable block and only the quantities needed downstream are
written:

* annual maximum wind speed at every unique 0.1-degree cell intersecting one
  of the fixed 52-city administrative boundaries;
* event-by-city hospital-asset loss (2020 constant RMB), plus event metadata;
* complete parameters, input signatures, progress and resource measurements.

Formal method fixed by the 2026-07-11 audit and user decisions:

* all western North Pacific (WP) tracks; no 3-degree bounding-box prefilter;
* STORM 3-hour tracks resampled to 1 hour;
* Holland 2008 (H08) parametric wind field;
* ``max_dist_eye_km=1000``;
* 5228 unique 0.1-degree cells selected from the authoritative 5904-row
  city-cell overlay (shared boundary cells are calculated only once).

All WP tracks remain in the calculation, including tracks whose centres remain
over the ocean or outside the study cities.  Only the *output centroids* are
restricted: wind over the discarded city-exterior buffer cells is not needed
for population exposure or hospital-asset loss.

The annual wind field contains no population values.  A later population
surface can therefore be replaced without rerunning H08.  The hazard table is
keyed by the globally unique ``centroid_id`` and stores an explicit contiguous
``hazard_col`` (0..5227).  No code may infer the hazard column as
``centroid_id - 1``.  When a population cell is shared between cities,
downstream code must preserve ``(city_code, centroid_id)`` in the population
table and perform a many-to-one join to this hazard grid.

Safety:

* default mode is a two-track dry run;
* a formal run requires ``--mode formal --confirm-formal-run YES``;
* output is written to the configured external data root by default;
* a partial HDF5 file and JSON checkpoint are flushed after every track batch;
* rerunning the same command resumes from the next unfinished track batch.

Examples
--------
Two-track dry run (safe default)::

    python workflows/future_scenario/compute_storm_catalogue_block.py

One formal 1000-year block::

    python workflows/future_scenario/compute_storm_catalogue_block.py \
      --mode formal --confirm-formal-run YES --datasets IBTRACS --blocks 0

Import the already completed legacy full-grid IBTRACS block 0 without rerunning
H08 (the source file is never modified)::

    python workflows/future_scenario/compute_storm_catalogue_block.py \
      --mode formal --confirm-formal-run YES --datasets IBTRACS --blocks 0 \
      --crop-from-full-h5 \
      "$CHINA_TC_HEALTH_T9_DATA/04_model_future/storm_10000_h08_1h_1000km/IBTRACS/blocks/storm_IBTRACS_block_00_formal.h5"

All five 10000-year catalogues, run sequentially and resumably::

    python workflows/future_scenario/compute_storm_catalogue_block.py \
      --mode formal --confirm-formal-run YES --datasets all --blocks all

Do not launch the last command until the dry-run report and resource estimate
have been reviewed.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import sys
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np
import pandas as pd
import psutil
import pyogrio
from climada.engine import ImpactCalc
from climada.entity import Exposures
from climada.entity.impact_funcs.trop_cyclone import ImpfSetTropCyclone
from climada.hazard import Centroids, TCTracks, TropCyclone


ROOT = Path(__file__).resolve().parents[2]
PIPELINE_ROOT = ROOT / "workflows/pipeline"
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))
from common.impact_curve import (  # noqa: E402
    WP3_IMPACT_FUNCTION_ID,
    validate_wp3_impact_function,
)

T9_DATA = Path(
    os.environ.get(
        "CHINA_TC_HEALTH_T9_DATA",
        ROOT / "external_data/China_TC_Health_data",
    )
).expanduser()
PRESENT_DIR = T9_DATA / "storm_present/VERSIE4"
FUTURE_DIR = T9_DATA / "storm_climate"
FUT = T9_DATA / "04_model_future"
GRID_GPKG = FUT / "grid/centroids_52cities_0p1.gpkg"
CITY_GRID_OVERLAY_CSV = FUT / "grid/city_grid_cell_overlay_52cities_0p1.csv"
ASSET_DIR = Path(os.environ.get("CHINA_TC_HEALTH_ASSET_DIR", ROOT / "04_model/future_scenario/resources_2020")).expanduser()
ASSET_PARQUET = ASSET_DIR / "future_asset_grid_2020_0p1.parquet"
CITY_ASSET_CSV = Path(os.environ.get("CHINA_TC_HEALTH_CITY_RESOURCE_FILE", ASSET_DIR / "city_asset_physicians_2020.csv")).expanduser()
DEFAULT_OUT_ROOT = FUT / "storm_10000_h08_1h_1000km_citygrid"

DATASETS = [
    "IBTRACS",
    "EC-Earth3P-HR",
    "CMCC-CM2-VHR4",
    "HadGEM3-GC31-HM",
    "CNRM-CM6-1-HR",
]
N_BLOCKS = 10
YEARS_PER_BLOCK = 1000
FULL_CATALOG_YEARS = N_BLOCKS * YEARS_PER_BLOCK
RESAMPLE_HOURS = 1.0
WIND_MODEL = "H08"
MAX_DIST_EYE_KM = 1000.0
INTENSITY_THRESHOLD_MPS = 0.0
GRID_RESOLUTION_DEG = 0.1
SCHEMA_VERSION = "storm-10k-stream-citygrid-v2"
GRID_SCOPE = "unique 0.1-degree cells intersecting the fixed 52-city boundaries"
EXPECTED_CITY_GRID_RELATIONS = 5904
EXPECTED_UNIQUE_CITY_CENTROIDS = 5228
MIN_FREE_GIB_FORMAL = 20.0


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def safe_token(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in text)


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def stable_hash(payload: dict) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")


class RSSMonitor:
    """Sample process RSS in a background thread, including C-extension work."""

    def __init__(self, interval_s: float = 0.2):
        self.interval_s = interval_s
        self.process = psutil.Process(os.getpid())
        self.peak_bytes = self.process.memory_info().rss
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                self.peak_bytes = max(self.peak_bytes, self.process.memory_info().rss)
            except psutil.Error:
                return

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> int:
        self.peak_bytes = max(self.peak_bytes, self.process.memory_info().rss)
        self._stop.set()
        self._thread.join(timeout=2)
        return self.peak_bytes


@dataclass(frozen=True)
class BlockPaths:
    final_h5: Path
    partial_h5: Path
    checkpoint_json: Path
    progress_jsonl: Path
    summary_json: Path


def raw_file(dataset: str, block: int) -> Path:
    if dataset == "IBTRACS":
        return PRESENT_DIR / f"STORM_DATA_IBTRACS_WP_1000_YEARS_{block}.txt"
    return FUTURE_DIR / f"STORM_DATA_{dataset}_WP_1000_YEARS_{block}_IBTRACSDELTA.txt"


def block_paths(
    output_root: Path,
    dataset: str,
    block: int,
    mode: str,
    track_limit: int,
    dry_run_selection: str,
) -> BlockPaths:
    base = output_root / safe_token(dataset)
    base.mkdir(parents=True, exist_ok=True)
    suffix = (
        "formal"
        if mode == "formal"
        else f"dryrun_{safe_token(dry_run_selection)}_n{track_limit}"
    )
    stem = f"storm_{safe_token(dataset)}_block_{block:02d}_{suffix}"
    final_h5 = base / "blocks" / f"{stem}.h5"
    return BlockPaths(
        final_h5=final_h5,
        partial_h5=final_h5.with_suffix(".partial.h5"),
        checkpoint_json=base / "checkpoints" / f"{stem}.json",
        progress_jsonl=base / "progress" / f"{stem}.jsonl",
        summary_json=base / "summaries" / f"{stem}.json",
    )


def parse_dataset_list(text: str) -> list[str]:
    if text.strip().lower() == "all":
        return DATASETS.copy()
    result = [item.strip() for item in text.split(",") if item.strip()]
    unknown = sorted(set(result) - set(DATASETS))
    if unknown:
        raise ValueError(f"Unknown dataset(s): {unknown}; choices={DATASETS}")
    return result


def parse_block_list(text: str) -> list[int]:
    if text.strip().lower() == "all":
        return list(range(N_BLOCKS))
    blocks = sorted({int(item.strip()) for item in text.split(",") if item.strip()})
    if not blocks or min(blocks) < 0 or max(blocks) >= N_BLOCKS:
        raise ValueError(f"Blocks must be in 0..{N_BLOCKS - 1}")
    return blocks


def load_grid() -> tuple[pd.DataFrame, Centroids, pd.DataFrame]:
    """Select the unique 0.1-degree cells intersecting the fixed 52 cities.

    ``centroid_id`` remains the sparse, stable identifier inherited from the
    full 15434-cell reference grid. ``hazard_col`` is the only valid positional
    index into CLIMADA and HDF5 wind matrices.
    """

    full_grid = pyogrio.read_dataframe(GRID_GPKG, read_geometry=False)
    required = {"centroid_id", "lon", "lat"}
    if not required.issubset(full_grid.columns):
        raise ValueError(f"Grid missing fields: {sorted(required - set(full_grid.columns))}")
    full_grid = full_grid[["centroid_id", "lon", "lat"]].copy()
    if full_grid["centroid_id"].duplicated().any():
        raise ValueError("Full reference grid contains duplicate centroid_id values")
    if full_grid[["lon", "lat"]].duplicated().any():
        raise ValueError("Full reference grid contains duplicate longitude/latitude centroids")

    overlay = pd.read_csv(CITY_GRID_OVERLAY_CSV, dtype={"city_code": str})
    overlay_required = {
        "centroid_id", "lon", "lat", "city_code", "overlap_area_km2", "overlap_fraction"
    }
    if not overlay_required.issubset(overlay.columns):
        raise ValueError(
            f"City-grid overlay missing fields: {sorted(overlay_required - set(overlay.columns))}"
        )
    overlay["city_code"] = overlay["city_code"].str.zfill(6)
    if len(overlay) != EXPECTED_CITY_GRID_RELATIONS:
        raise ValueError(
            f"Expected {EXPECTED_CITY_GRID_RELATIONS} city-grid relations, found {len(overlay)}"
        )
    if overlay["city_code"].nunique() != 52:
        raise ValueError(f"Expected 52 cities in overlay, found {overlay['city_code'].nunique()}")
    if overlay[["city_code", "centroid_id"]].duplicated().any():
        raise ValueError("City-grid overlay contains duplicate (city_code, centroid_id) rows")
    if (overlay["overlap_area_km2"] <= 0).any() or (overlay["overlap_fraction"] <= 0).any():
        raise ValueError("Every selected city-grid relation must have positive overlap")

    selected_ids = np.sort(overlay["centroid_id"].unique().astype(np.int64))
    if len(selected_ids) != EXPECTED_UNIQUE_CITY_CENTROIDS:
        raise ValueError(
            f"Expected {EXPECTED_UNIQUE_CITY_CENTROIDS} unique city centroids, "
            f"found {len(selected_ids)}"
        )
    missing = np.setdiff1d(selected_ids, full_grid["centroid_id"].to_numpy(np.int64))
    if missing.size:
        raise ValueError(f"Overlay centroid_id values missing from full reference grid: {missing[:10]}")

    grid = (
        full_grid.loc[full_grid["centroid_id"].isin(selected_ids)]
        .sort_values("centroid_id")
        .reset_index(drop=True)
    )
    grid["centroid_id"] = grid["centroid_id"].astype(np.int64)
    grid["hazard_col"] = np.arange(len(grid), dtype=np.int64)
    grid["global_grid_key"] = [f"g{value:05d}" for value in grid["centroid_id"]]
    if not np.array_equal(grid["centroid_id"].to_numpy(), selected_ids):
        raise RuntimeError("Reduced grid order does not match selected centroid_id order")

    overlay_xy = overlay[["centroid_id", "lon", "lat"]].drop_duplicates()
    if overlay_xy["centroid_id"].duplicated().any():
        raise ValueError("Shared city cells have inconsistent coordinates in the overlay")
    coordinate_check = grid.merge(
        overlay_xy,
        on="centroid_id",
        how="left",
        validate="one_to_one",
        suffixes=("_grid", "_overlay"),
    )
    if coordinate_check[["lon_overlay", "lat_overlay"]].isna().any().any():
        raise ValueError("Reduced grid is missing overlay coordinates")
    if not (
        np.allclose(coordinate_check["lon_grid"], coordinate_check["lon_overlay"], atol=1e-10)
        and np.allclose(coordinate_check["lat_grid"], coordinate_check["lat_overlay"], atol=1e-10)
    ):
        raise ValueError("Full-grid and overlay coordinates disagree")

    centroids = Centroids(
        lat=grid["lat"].to_numpy(float),
        lon=grid["lon"].to_numpy(float),
        crs="EPSG:4326",
    )
    return grid, centroids, overlay


def load_asset_exposure(
    grid: pd.DataFrame,
) -> tuple[Exposures, pd.DataFrame, dict[str, np.ndarray], int]:
    asset = pd.read_parquet(ASSET_PARQUET)
    city_meta = pd.read_csv(CITY_ASSET_CSV, dtype={"city_code": str})[
        ["city_code", "city_name", "province"]
    ].drop_duplicates()
    city_meta["city_code"] = city_meta["city_code"].str.zfill(6)
    city_meta = city_meta.sort_values("city_code").reset_index(drop=True)
    if len(city_meta) != 52 or city_meta["city_code"].duplicated().any():
        raise ValueError(f"Expected 52 unique cities, found {len(city_meta)}")

    asset["city_code"] = asset["city_code"].astype(str).str.zfill(6)
    if not set(asset["city_code"]).issubset(set(city_meta["city_code"])):
        raise ValueError("Asset table contains a city outside the fixed 52-city sample")
    if asset[["city_code", "centroid_id"]].duplicated().any():
        raise ValueError("Asset table must have one row per (city_code, centroid_id)")
    centroid_to_hazard_col = grid.set_index("centroid_id")["hazard_col"]
    unknown_centroids = np.setdiff1d(
        asset["centroid_id"].unique().astype(np.int64),
        grid["centroid_id"].to_numpy(np.int64),
    )
    if unknown_centroids.size:
        raise ValueError(
            f"Asset rows use centroids outside the formal city grid: {unknown_centroids[:10]}"
        )
    grid_coordinates = grid.set_index("centroid_id")[["lon", "lat"]]
    asset_coordinates = asset[["centroid_id", "lon", "lat"]].drop_duplicates()
    if asset_coordinates["centroid_id"].duplicated().any():
        raise ValueError("Asset rows disagree on coordinates for a shared centroid_id")
    asset_coordinate_check = asset_coordinates.join(
        grid_coordinates,
        on="centroid_id",
        how="left",
        rsuffix="_grid",
        validate="many_to_one",
    )
    if not (
        np.allclose(asset_coordinate_check["lon"], asset_coordinate_check["lon_grid"], atol=1e-10)
        and np.allclose(asset_coordinate_check["lat"], asset_coordinate_check["lat_grid"], atol=1e-10)
    ):
        raise ValueError("Asset and formal city-grid coordinates disagree")

    impf_set = ImpfSetTropCyclone.from_calibrated_regional_ImpfSet(calibration_approach="TDR")
    impf_set.check()
    ids, regions, _ = impf_set.get_impf_id_regions_per_countries(["CHN"])
    impf_id = int(ids[regions.index("WP3")])
    if impf_id != WP3_IMPACT_FUNCTION_ID:
        raise RuntimeError(
            f"CLIMADA selected WP3 id {impf_id}; expected {WP3_IMPACT_FUNCTION_ID}"
        )
    validate_wp3_impact_function(
        impf_set.get_func()["TC"][impf_id], impf_id
    )

    ed = asset.copy().reset_index(drop=True)
    ed["value"] = ed["asset_rmb_2020_grid"].astype(float)
    ed["impf_TC"] = impf_id
    ed["centr_TC"] = ed["centroid_id"].map(centroid_to_hazard_col)
    if ed["centr_TC"].isna().any():
        raise RuntimeError("Failed to map every asset centroid_id to an explicit hazard_col")
    ed["centr_TC"] = ed["centr_TC"].astype(np.int64)
    ed["latitude"] = ed["lat"].astype(float)
    ed["longitude"] = ed["lon"].astype(float)
    exposure = Exposures(
        ed[["latitude", "longitude", "value", "impf_TC", "centr_TC", "city_code"]].copy()
    )
    exposure.value_unit = "2020 constant RMB"
    exposure.ref_year = 2020
    exposure.check()

    checked = exposure.gdf.reset_index(drop=True)
    city_columns = {
        code: checked.index[checked["city_code"].eq(code)].to_numpy(np.int64)
        for code in city_meta["city_code"]
    }
    return exposure, city_meta, city_columns, impf_id


def parse_track_metadata(dataset: str, block: int, tracks: TCTracks) -> pd.DataFrame:
    rows = []
    for track in tracks.data:
        name = str(track.attrs["name"])
        try:
            local_year = int(name.rsplit("-", 2)[1])
            tc_num = int(name.rsplit("-", 1)[1])
        except (IndexError, ValueError) as exc:
            raise ValueError(f"Cannot parse STORM year/tc_num from track name: {name}") from exc
        global_year = block * YEARS_PER_BLOCK + local_year
        rows.append(
            {
                "source_event_name": name,
                "event_id": f"{dataset}|b{block:02d}|y{global_year:05d}|tc{tc_num:03d}",
                "local_year": local_year,
                "global_year": global_year,
                "tc_num": tc_num,
                "block_index": block,
            }
        )
    meta = pd.DataFrame(rows)
    if meta["event_id"].duplicated().any() or meta["source_event_name"].duplicated().any():
        raise ValueError("STORM event identifiers are not unique after CLIMADA import")
    if not meta["local_year"].between(0, YEARS_PER_BLOCK - 1).all():
        raise ValueError("Source file contains a local synthetic year outside 0..999")
    return meta


def build_base_config(
    dataset: str,
    block: int,
    args: argparse.Namespace,
    source_meta: dict,
    raw_track_count: int,
    n_events: int,
    grid: pd.DataFrame,
    city_meta: pd.DataFrame,
    impf_id: int,
) -> dict:
    dry_run = args.mode == "dry-run"
    base_config = {
        "schema_version": SCHEMA_VERSION,
        "dataset": dataset,
        "climate_state": "present" if dataset == "IBTRACS" else "future_2015_2050_mean_state",
        "block_index": block,
        "mode": args.mode,
        "formal_output": not dry_run,
        "dry_run_selection": args.dry_run_selection if dry_run else "not_applicable",
        "source_file": str(source_meta["source_file"]),
        "source_file_size_bytes": int(source_meta["source_file_size_bytes"]),
        "source_file_mtime_ns": int(source_meta["source_file_mtime_ns"]),
        "source_file_sha256": str(source_meta["source_file_sha256"]),
        "n_tracks_source": int(raw_track_count),
        "n_events_output": int(n_events),
        "n_years_source": YEARS_PER_BLOCK,
        "full_catalog_years": FULL_CATALOG_YEARS,
        "event_frequency_per_year_within_block": 1.0 / YEARS_PER_BLOCK,
        "event_frequency_per_year_full_catalog": 1.0 / FULL_CATALOG_YEARS,
        "basin": "WP",
        "track_selection": "all WP tracks; no geographic prefilter",
        "resample_hours": RESAMPLE_HOURS,
        "wind_model": WIND_MODEL,
        "max_dist_eye_km": MAX_DIST_EYE_KM,
        "intensity_threshold_mps_internal": INTENSITY_THRESHOLD_MPS,
        "grid_resolution_deg": GRID_RESOLUTION_DEG,
        "grid_scope": GRID_SCOPE,
        "grid_selection_rule": "distinct centroid_id in authoritative 52-city cell overlay",
        "n_city_grid_relations": EXPECTED_CITY_GRID_RELATIONS,
        "n_centroids": len(grid),
        "n_cities": len(city_meta),
        "city_grid_overlay_file": str(CITY_GRID_OVERLAY_CSV),
        "city_grid_overlay_sha256": args.city_grid_overlay_sha256,
        "full_reference_grid_file": str(GRID_GPKG),
        "full_reference_grid_sha256": args.full_reference_grid_sha256,
        "centroid_id_order_sha256": args.centroid_id_order_sha256,
        "hazard_column_mapping": "explicit /grid/hazard_col -> /grid/centroid_id",
        "asset_grid_file": str(ASSET_PARQUET),
        "asset_grid_sha256": args.asset_grid_sha256,
        "city_asset_metadata_file": str(CITY_ASSET_CSV),
        "city_asset_metadata_sha256": args.city_asset_metadata_sha256,
        "asset_price_basis": "2020 constant RMB",
        "impact_function": f"CLIMADA calibrated regional TDR WP3 id{impf_id}",
        "batch_size": args.batch_size,
        "climada_version": importlib.metadata.version("climada"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "climada_import": "active Python environment",
    }
    config_hash_payload = {
        key: value
        for key, value in base_config.items()
        if key not in {"python", "platform", "climada_import", "batch_size"}
    }
    base_config["config_hash"] = stable_hash(config_hash_payload)
    return base_config


def h5_strings(values: Iterable[str]) -> np.ndarray:
    return np.asarray(list(values), dtype=h5py.string_dtype(encoding="utf-8"))


def create_partial_h5(
    path: Path,
    config: dict,
    grid: pd.DataFrame,
    city_meta: pd.DataFrame,
    event_meta: pd.DataFrame,
    year_values: np.ndarray,
    batch_size: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        for key, value in config.items():
            if isinstance(value, (dict, list, tuple)):
                handle.attrs[key] = json.dumps(value, ensure_ascii=False, sort_keys=True)
            elif value is None:
                handle.attrs[key] = "null"
            else:
                handle.attrs[key] = value
        handle.attrs["created_utc"] = utc_now()
        handle.attrs["updated_utc"] = utc_now()
        handle.attrs["status"] = "partial"
        handle.attrs["next_track_index"] = 0

        group = handle.create_group("grid")
        group.create_dataset("hazard_col", data=grid["hazard_col"].to_numpy(np.int64))
        group.create_dataset("centroid_id", data=grid["centroid_id"].to_numpy(np.int64))
        group.create_dataset("longitude", data=grid["lon"].to_numpy(np.float64))
        group.create_dataset("latitude", data=grid["lat"].to_numpy(np.float64))
        group.create_dataset("global_grid_key", data=h5_strings(grid["global_grid_key"]), compression="gzip")
        group.attrs["grid_scope"] = GRID_SCOPE
        group.attrs["column_mapping_rule"] = (
            "hazard_col is the zero-based position in wind matrices; centroid_id is a sparse "
            "stable join key. Never infer hazard_col as centroid_id - 1."
        )
        group.attrs["join_rule"] = (
            "Hazard rows are unique by centroid_id. Preserve (city_code, centroid_id) in "
            "city population overlays and join hazard many-to-one on centroid_id."
        )

        cities = handle.create_group("cities")
        for field in ["city_code", "city_name", "province"]:
            cities.create_dataset(field, data=h5_strings(city_meta[field].astype(str)), compression="gzip")

        years = handle.create_group("years")
        years.create_dataset("local_year", data=year_values.astype(np.int16))
        years.create_dataset(
            "global_year",
            data=(year_values + int(config["block_index"]) * YEARS_PER_BLOCK).astype(np.int32),
        )
        annual = years.create_dataset(
            "annual_max_wind_mps",
            shape=(len(year_values), len(grid)),
            dtype=np.float32,
            chunks=(1, min(4096, len(grid))),
            compression="gzip",
            compression_opts=4,
            shuffle=True,
            fletcher32=True,
            fillvalue=np.nan,
        )
        annual.attrs["population_independent"] = True
        annual.attrs["wind_statistic"] = "maximum of all events in each synthetic year"
        annual.attrs["unit"] = "m s-1, 1-minute sustained 10-m wind"

        events = handle.create_group("events")
        n_events = len(event_meta)
        for field in ["event_id", "source_event_name"]:
            events.create_dataset(field, data=h5_strings(event_meta[field].astype(str)), compression="gzip")
        for field, dtype in [
            ("local_year", np.int16),
            ("global_year", np.int32),
            ("tc_num", np.int16),
            ("block_index", np.int8),
        ]:
            events.create_dataset(field, data=event_meta[field].to_numpy(dtype))
        events.create_dataset(
            "city_loss_rmb_2020",
            shape=(n_events, len(city_meta)),
            dtype=np.float64,
            chunks=(max(1, min(batch_size, n_events)), len(city_meta)),
            compression="gzip",
            compression_opts=4,
            shuffle=True,
            fletcher32=True,
            fillvalue=np.nan,
        )
        events.create_dataset(
            "total_loss_rmb_2020",
            shape=(n_events,),
            dtype=np.float64,
            chunks=(max(1, min(batch_size, n_events)),),
            compression="gzip",
            compression_opts=4,
            shuffle=True,
            fletcher32=True,
            fillvalue=np.nan,
        )
        events.attrs["loss_definition"] = (
            "2020 constant-RMB general-hospital fixed assets; CLIMADA WP3 id8 TDR impact function"
        )
        events.attrs["city_axis_key"] = "/cities/city_code"
        handle.flush()


def loss_by_city(
    hazard: TropCyclone,
    exposure: Exposures,
    impf_set: ImpfSetTropCyclone,
    city_meta: pd.DataFrame,
    city_columns: dict[str, np.ndarray],
) -> np.ndarray:
    impact = ImpactCalc(exposure, impf_set, hazard).impact(save_mat=True, assign_centroids=False)
    matrix = impact.imp_mat.tocsr()
    result = np.zeros((hazard.size, len(city_meta)), dtype=np.float64)
    for city_pos, code in enumerate(city_meta["city_code"]):
        columns = city_columns[str(code)]
        if columns.size:
            result[:, city_pos] = np.asarray(matrix[:, columns].sum(axis=1)).ravel()
    if not np.allclose(result.sum(axis=1), np.asarray(impact.at_event), rtol=1e-10, atol=1e-2):
        raise RuntimeError("Event-by-city losses do not close to CLIMADA total event loss")
    return result


def update_annual_max(
    annual_dataset: h5py.Dataset,
    hazard: TropCyclone,
    event_years: np.ndarray,
    year_to_row: dict[int, int],
) -> None:
    intensity = hazard.intensity.tocsr()
    for local_year in np.unique(event_years):
        if int(local_year) not in year_to_row:
            raise ValueError(f"No annual output row for local synthetic year {local_year}")
        event_rows = np.flatnonzero(event_years == local_year)
        candidate = np.asarray(intensity[event_rows].max(axis=0).todense()).ravel().astype(np.float32)
        row = year_to_row[int(local_year)]
        previous = annual_dataset[row, :]
        if np.isnan(previous).all():
            previous = np.zeros_like(candidate)
        elif np.isnan(previous).any():
            raise RuntimeError(f"Partially missing annual wind row for local year {local_year}")
        annual_dataset[row, :] = np.maximum(previous, candidate)


def checkpoint_payload(
    status: str,
    config: dict,
    paths: BlockPaths,
    next_track_index: int,
    n_events: int,
    elapsed_s: float,
    peak_rss_bytes: int,
    message: str = "",
) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "dataset": config["dataset"],
        "block_index": config["block_index"],
        "mode": config["mode"],
        "config_hash": config["config_hash"],
        "next_track_index": int(next_track_index),
        "n_events": int(n_events),
        "progress_fraction": float(next_track_index / n_events) if n_events else 1.0,
        "elapsed_seconds_current_invocation": float(elapsed_s),
        "peak_rss_bytes_current_invocation": int(peak_rss_bytes),
        "partial_h5": str(paths.partial_h5),
        "final_h5": str(paths.final_h5),
        "updated_utc": utc_now(),
        "message": message,
    }


def validate_file_identity(
    path: Path,
    config: dict,
    event_meta: pd.DataFrame,
    grid: pd.DataFrame,
    city_meta: pd.DataFrame,
    expected_status: str,
) -> int:
    """Validate provenance, axes and already-written rows before reuse."""

    with h5py.File(path, "r") as handle:
        if str(handle.attrs.get("schema_version", "")) != SCHEMA_VERSION:
            raise RuntimeError(f"Schema mismatch in existing file: {path}")
        if str(handle.attrs.get("config_hash", "")) != config["config_hash"]:
            raise RuntimeError(
                "Existing output parameters/input signatures differ from this invocation; "
                "use --overwrite only after reviewing the old partial output"
            )
        if str(handle.attrs.get("status", "")) != expected_status:
            raise RuntimeError(
                f"Existing output status={handle.attrs.get('status')!r}, expected {expected_status!r}"
            )
        stored_ids = handle["grid/centroid_id"][:]
        stored_cols = handle["grid/hazard_col"][:]
        if not np.array_equal(stored_ids, grid["centroid_id"].to_numpy(np.int64)):
            raise RuntimeError("Existing output centroid_id axis differs from the formal city grid")
        if not np.array_equal(stored_cols, grid["hazard_col"].to_numpy(np.int64)):
            raise RuntimeError("Existing output hazard_col mapping differs from the formal city grid")
        if not (
            np.allclose(handle["grid/longitude"][:], grid["lon"].to_numpy(float), atol=1e-10)
            and np.allclose(handle["grid/latitude"][:], grid["lat"].to_numpy(float), atol=1e-10)
        ):
            raise RuntimeError("Existing output grid coordinates differ from the formal city grid")
        if decode_h5_strings(handle["cities/city_code"]) != city_meta["city_code"].astype(str).tolist():
            raise RuntimeError("Existing output city axis differs from the fixed 52-city axis")
        for field in ["event_id", "source_event_name"]:
            if decode_h5_strings(handle[f"events/{field}"]) != event_meta[field].astype(str).tolist():
                raise RuntimeError(f"Existing output {field} ordering differs from the current source")
        for field in ["local_year", "global_year", "tc_num", "block_index"]:
            if not np.array_equal(
                handle[f"events/{field}"][:],
                event_meta[field].to_numpy(handle[f"events/{field}"].dtype),
            ):
                raise RuntimeError(f"Existing output event field {field} differs from the current source")
        n_events = len(event_meta)
        expected_wind_shape = (YEARS_PER_BLOCK, len(grid))
        if handle["years/annual_max_wind_mps"].shape != expected_wind_shape:
            raise RuntimeError(
                f"Existing annual wind shape={handle['years/annual_max_wind_mps'].shape}, "
                f"expected {expected_wind_shape}"
            )
        stored_local_years = handle["years/local_year"][:]
        expected_local_years = np.arange(YEARS_PER_BLOCK, dtype=stored_local_years.dtype)
        if not np.array_equal(stored_local_years, expected_local_years):
            raise RuntimeError("Existing annual axis is not local_year 0..999")
        stored_global_years = handle["years/global_year"][:]
        if not np.array_equal(
            stored_global_years,
            expected_local_years.astype(stored_global_years.dtype) + int(config["block_index"]) * YEARS_PER_BLOCK,
        ):
            raise RuntimeError("Existing annual global_year axis is inconsistent with block_index")
        annual = handle["years/annual_max_wind_mps"]
        for year_begin in range(0, YEARS_PER_BLOCK, 50):
            year_end = min(year_begin + 50, YEARS_PER_BLOCK)
            missing = np.isnan(annual[year_begin:year_end, :])
            partial_rows = missing.any(axis=1) & ~missing.all(axis=1)
            if partial_rows.any():
                bad_years = (np.flatnonzero(partial_rows) + year_begin).tolist()
                raise RuntimeError(
                    f"Existing annual wind matrix has partially missing rows: {bad_years[:10]}"
                )
        if handle["events/city_loss_rmb_2020"].shape != (n_events, len(city_meta)):
            raise RuntimeError("Existing city-loss matrix has the wrong shape")
        if handle["events/total_loss_rmb_2020"].shape != (n_events,):
            raise RuntimeError("Existing total-loss vector has the wrong shape")
        next_index = int(handle.attrs["next_track_index"])
        if next_index < 0 or next_index > n_events:
            raise RuntimeError(f"Invalid next_track_index={next_index}")
        if next_index:
            stored_loss = handle["events/city_loss_rmb_2020"][:next_index, :]
            stored_total = handle["events/total_loss_rmb_2020"][:next_index]
            if np.isnan(stored_loss).any() or np.isnan(stored_total).any():
                raise RuntimeError("Already-processed loss rows contain missing values")
            if not np.allclose(stored_loss.sum(axis=1), stored_total, rtol=1e-10, atol=1e-2):
                raise RuntimeError("Already-processed city losses do not close to stored totals")
    return next_index


def validate_partial_for_resume(
    path: Path,
    config: dict,
    event_meta: pd.DataFrame,
    grid: pd.DataFrame,
    city_meta: pd.DataFrame,
) -> int:
    return validate_file_identity(
        path, config, event_meta, grid, city_meta, expected_status="partial"
    )


def complete_validation(path: Path, dry_run: bool) -> dict:
    with h5py.File(path, "r") as handle:
        next_index = int(handle.attrs["next_track_index"])
        n_events = int(handle.attrs["n_events_output"])
        centroid_id = handle["grid/centroid_id"][:]
        hazard_col = handle["grid/hazard_col"][:]
        loss = handle["events/city_loss_rmb_2020"][:]
        total = handle["events/total_loss_rmb_2020"][:]
        annual = handle["years/annual_max_wind_mps"]
        local_years = handle["years/local_year"][:]
        missing_year_rows = int(sum(np.isnan(annual[row, :]).all() for row in range(annual.shape[0])))
        partial_year_rows = int(sum(
            np.isnan(annual[row, :]).any() and not np.isnan(annual[row, :]).all()
            for row in range(annual.shape[0])
        ))
        if next_index != n_events:
            raise RuntimeError(f"Output has only {next_index}/{n_events} processed events")
        if len(centroid_id) != EXPECTED_UNIQUE_CITY_CENTROIDS:
            raise RuntimeError(
                f"Output has {len(centroid_id)} centroids, expected {EXPECTED_UNIQUE_CITY_CENTROIDS}"
            )
        if len(np.unique(centroid_id)) != len(centroid_id):
            raise RuntimeError("Output contains duplicate centroid_id values")
        if not np.array_equal(hazard_col, np.arange(len(centroid_id), dtype=np.int64)):
            raise RuntimeError("Explicit hazard_col mapping is not contiguous and ordered")
        if annual.shape[1] != len(centroid_id):
            raise RuntimeError("Annual wind column count does not match /grid mapping")
        if np.isnan(loss).any() or np.isnan(total).any():
            raise RuntimeError("Completed event-loss output contains missing values")
        if not np.allclose(loss.sum(axis=1), total, rtol=1e-10, atol=1e-2):
            raise RuntimeError("Stored city losses do not close to stored total event losses")
        if partial_year_rows:
            raise RuntimeError("Annual maximum wind output contains partially missing rows")
        if not dry_run and missing_year_rows:
            raise RuntimeError(f"Formal block has {missing_year_rows} wholly missing annual rows")
        return {
            "n_events": n_events,
            "n_year_rows": len(local_years),
            "n_centroids": len(centroid_id),
            "centroid_id_min": int(centroid_id.min()),
            "centroid_id_max": int(centroid_id.max()),
            "hazard_col_mapping_valid": True,
            "missing_annual_year_rows": missing_year_rows,
            "event_loss_sum_rmb": float(total.sum()),
            "event_loss_nonzero_count": int(np.count_nonzero(total)),
        }


def decode_h5_strings(dataset: h5py.Dataset) -> list[str]:
    return [value.decode("utf-8") if isinstance(value, bytes) else str(value) for value in dataset[:]]


def validate_crop_equivalence(source_h5: Path, target_h5: Path, grid: pd.DataFrame) -> dict:
    """Prove that a reduced HDF is an exact column subset of the legacy HDF."""

    max_wind_abs_diff = 0.0
    max_loss_abs_diff = 0.0
    with h5py.File(source_h5, "r") as source, h5py.File(target_h5, "r") as target:
        source_ids = source["grid/centroid_id"][:].astype(np.int64)
        id_to_source_col = {int(value): pos for pos, value in enumerate(source_ids)}
        source_columns = np.asarray(
            [id_to_source_col[int(value)] for value in grid["centroid_id"]], dtype=np.int64
        )
        for year_begin in range(0, YEARS_PER_BLOCK, 50):
            year_end = min(year_begin + 50, YEARS_PER_BLOCK)
            expected = source["years/annual_max_wind_mps"][
                year_begin:year_end, source_columns
            ]
            actual = target["years/annual_max_wind_mps"][year_begin:year_end, :]
            if not np.array_equal(expected, actual, equal_nan=True):
                raise RuntimeError(
                    f"Cropped annual wind differs from the legacy subset in years "
                    f"{year_begin}:{year_end}"
                )
            finite = np.isfinite(expected) & np.isfinite(actual)
            if finite.any():
                max_wind_abs_diff = max(
                    max_wind_abs_diff, float(np.max(np.abs(expected[finite] - actual[finite])))
                )
        n_events = source["events/total_loss_rmb_2020"].shape[0]
        for event_begin in range(0, n_events, 2000):
            event_end = min(event_begin + 2000, n_events)
            expected_city = source["events/city_loss_rmb_2020"][event_begin:event_end, :]
            actual_city = target["events/city_loss_rmb_2020"][event_begin:event_end, :]
            expected_total = source["events/total_loss_rmb_2020"][event_begin:event_end]
            actual_total = target["events/total_loss_rmb_2020"][event_begin:event_end]
            if not np.array_equal(expected_city, actual_city) or not np.array_equal(
                expected_total, actual_total
            ):
                raise RuntimeError(
                    f"Cropped loss output differs from legacy output in events "
                    f"{event_begin}:{event_end}"
                )
            max_loss_abs_diff = max(
                max_loss_abs_diff,
                float(np.max(np.abs(expected_city - actual_city), initial=0.0)),
                float(np.max(np.abs(expected_total - actual_total), initial=0.0)),
            )
        for group, fields in {
            "cities": ["city_code", "city_name", "province"],
            "events": [
                "event_id", "source_event_name", "local_year", "global_year", "tc_num", "block_index"
            ],
            "years": ["local_year", "global_year"],
        }.items():
            for field in fields:
                if not np.array_equal(source[f"{group}/{field}"][:], target[f"{group}/{field}"][:]):
                    raise RuntimeError(f"Cropped metadata differs at /{group}/{field}")
    return {
        "crop_wind_exact": True,
        "crop_loss_exact": True,
        "crop_metadata_exact": True,
        "crop_max_wind_abs_diff_mps": max_wind_abs_diff,
        "crop_max_loss_abs_diff_rmb": max_loss_abs_diff,
    }


def crop_existing_full_h5(
    source_h5: Path,
    dataset: str,
    block: int,
    args: argparse.Namespace,
    grid: pd.DataFrame,
    city_meta: pd.DataFrame,
    impf_id: int,
) -> dict:
    """Convert a completed legacy full-grid block to the v2 city-grid schema.

    No wind or loss model is rerun. Annual wind columns are selected by the
    stored global ``centroid_id`` and event/city losses are copied unchanged.
    The legacy HDF5 file is opened read-only and never modified.
    """

    start = time.perf_counter()
    monitor = RSSMonitor()
    monitor.start()
    source_h5 = source_h5.expanduser().resolve()
    if not source_h5.exists():
        monitor.stop()
        raise FileNotFoundError(source_h5)
    paths = block_paths(
        args.output_root,
        dataset,
        block,
        args.mode,
        args.track_limit,
        args.dry_run_selection,
    )
    for path in [
        paths.final_h5,
        paths.partial_h5,
        paths.checkpoint_json,
        paths.progress_jsonl,
        paths.summary_json,
    ]:
        path.parent.mkdir(parents=True, exist_ok=True)
    if paths.partial_h5.exists() and not args.overwrite:
        monitor.stop()
        raise FileExistsError(
            "Partial crop destination exists; inspect it and pass --overwrite only if replacement is intended"
        )
    if args.overwrite:
        for path in [
            paths.final_h5,
            paths.partial_h5,
            paths.checkpoint_json,
            paths.progress_jsonl,
            paths.summary_json,
        ]:
            if path.exists():
                path.unlink()

    source_h5_sha256 = sha256_file(source_h5)
    with h5py.File(source_h5, "r") as source:
        source_dataset = str(source.attrs.get("dataset", ""))
        source_block = int(source.attrs.get("block_index", -1))
        if source_dataset != dataset or source_block != block:
            raise ValueError(
                f"Legacy HDF identifies {source_dataset} block {source_block}, "
                f"not requested {dataset} block {block}"
            )
        if str(source.attrs.get("status", "")) != "complete":
            raise ValueError("Legacy HDF is not marked complete")
        if str(source.attrs.get("mode", "")) != "formal":
            raise ValueError("Only a formal full-grid HDF may be imported as a formal block")
        expected_parameters = {
            "basin": "WP",
            "wind_model": WIND_MODEL,
            "resample_hours": RESAMPLE_HOURS,
            "max_dist_eye_km": MAX_DIST_EYE_KM,
            "intensity_threshold_mps_internal": INTENSITY_THRESHOLD_MPS,
        }
        for key, expected in expected_parameters.items():
            actual = source.attrs.get(key)
            if isinstance(expected, float):
                matches = np.isclose(float(actual), expected, rtol=0, atol=1e-12)
            else:
                matches = str(actual) == str(expected)
            if not matches:
                raise ValueError(f"Legacy HDF parameter mismatch: {key}={actual!r}, expected {expected!r}")
        if str(source.attrs.get("track_selection", "")) != "all WP tracks; no geographic prefilter":
            raise ValueError("Legacy HDF did not use the approved all-WP track selection")
        if str(source.attrs.get("asset_price_basis", "")) != "2020 constant RMB":
            raise ValueError("Legacy HDF loss is not labelled in 2020 constant RMB")
        if str(source.attrs.get("impact_function", "")) != (
            f"CLIMADA calibrated regional TDR WP3 id{impf_id}"
        ):
            raise ValueError("Legacy HDF did not use the approved WP3 TDR impact function")

        source_ids = source["grid/centroid_id"][:].astype(np.int64)
        if len(source_ids) != 15434:
            raise ValueError(f"Expected 15434 centroids in legacy full-grid HDF, found {len(source_ids)}")
        if len(np.unique(source_ids)) != len(source_ids):
            raise ValueError("Legacy HDF has duplicate centroid_id values")
        id_to_source_col = {int(value): pos for pos, value in enumerate(source_ids)}
        missing_ids = [
            int(value)
            for value in grid["centroid_id"]
            if int(value) not in id_to_source_col
        ]
        if missing_ids:
            raise ValueError(f"Legacy HDF lacks selected city centroid_id values: {missing_ids[:10]}")
        source_columns = np.asarray(
            [id_to_source_col[int(value)] for value in grid["centroid_id"]], dtype=np.int64
        )
        if not np.all(np.diff(source_columns) > 0):
            raise ValueError("Selected centroid columns are not strictly ordered in legacy HDF")

        source_lon = source["grid/longitude"][:][source_columns]
        source_lat = source["grid/latitude"][:][source_columns]
        if not (
            np.allclose(source_lon, grid["lon"].to_numpy(float), atol=1e-10)
            and np.allclose(source_lat, grid["lat"].to_numpy(float), atol=1e-10)
        ):
            raise ValueError("Legacy HDF and v2 city grid coordinates disagree")

        stored_city_codes = decode_h5_strings(source["cities/city_code"])
        if stored_city_codes != city_meta["city_code"].astype(str).tolist():
            raise ValueError("Legacy HDF city axis differs from the current fixed 52-city axis")

        event_meta = pd.DataFrame(
            {
                "event_id": decode_h5_strings(source["events/event_id"]),
                "source_event_name": decode_h5_strings(source["events/source_event_name"]),
                "local_year": source["events/local_year"][:],
                "global_year": source["events/global_year"][:],
                "tc_num": source["events/tc_num"][:],
                "block_index": source["events/block_index"][:],
            }
        )
        n_events = len(event_meta)
        if event_meta["event_id"].duplicated().any() or event_meta["source_event_name"].duplicated().any():
            raise ValueError("Legacy HDF event identifiers are not unique")
        if not np.array_equal(
            event_meta["global_year"].to_numpy(np.int32),
            event_meta["local_year"].to_numpy(np.int32) + block * YEARS_PER_BLOCK,
        ):
            raise ValueError("Legacy HDF global_year does not match block and local_year")
        if not np.all(event_meta["block_index"].to_numpy(np.int64) == block):
            raise ValueError("Legacy HDF event block_index is inconsistent")
        if int(source.attrs.get("next_track_index", -1)) != n_events:
            raise ValueError("Legacy HDF next_track_index does not equal its event count")
        if source["events/city_loss_rmb_2020"].shape != (n_events, len(city_meta)):
            raise ValueError("Legacy HDF city-loss matrix has the wrong shape")
        legacy_loss = source["events/city_loss_rmb_2020"][:]
        legacy_total = source["events/total_loss_rmb_2020"][:]
        if np.isnan(legacy_loss).any() or np.isnan(legacy_total).any():
            raise ValueError("Legacy HDF completed loss output contains missing values")
        if not np.allclose(legacy_loss.sum(axis=1), legacy_total, rtol=1e-10, atol=1e-2):
            raise ValueError("Legacy HDF city losses do not close to total event losses")
        del legacy_loss, legacy_total
        source_years = source["years/local_year"][:].astype(np.int16)
        if not np.array_equal(source_years, np.arange(YEARS_PER_BLOCK, dtype=np.int16)):
            raise ValueError("Legacy formal block does not contain local years 0..999")
        if source["years/annual_max_wind_mps"].shape != (YEARS_PER_BLOCK, len(source_ids)):
            raise ValueError("Legacy annual wind matrix shape does not match years and centroids")
        for year_begin in range(0, YEARS_PER_BLOCK, 50):
            year_end = min(year_begin + 50, YEARS_PER_BLOCK)
            if np.isnan(source["years/annual_max_wind_mps"][year_begin:year_end, :]).any():
                raise ValueError("Legacy formal annual wind output contains missing values")

        source_meta = {
            "source_file": str(source.attrs["source_file"]),
            "source_file_size_bytes": int(source.attrs["source_file_size_bytes"]),
            "source_file_mtime_ns": int(source.attrs["source_file_mtime_ns"]),
            "source_file_sha256": str(source.attrs["source_file_sha256"]),
        }
        base_config = build_base_config(
            dataset=dataset,
            block=block,
            args=args,
            source_meta=source_meta,
            raw_track_count=int(source.attrs["n_tracks_source"]),
            n_events=n_events,
            grid=grid,
            city_meta=city_meta,
            impf_id=impf_id,
        )
        if paths.final_h5.exists():
            final_next_index = validate_file_identity(
                paths.final_h5,
                base_config,
                event_meta,
                grid,
                city_meta,
                expected_status="complete",
            )
            if final_next_index != n_events:
                raise RuntimeError("Existing cropped final has an incomplete next_track_index")
            validation = complete_validation(paths.final_h5, dry_run=False)
            peak = monitor.stop()
            print(
                f"[{dataset} block {block}] existing cropped final passed full validation: "
                f"{paths.final_h5}",
                flush=True,
            )
            return {
                "status": "already_complete_validated",
                "final_h5": str(paths.final_h5),
                "peak_rss_bytes": peak,
                **validation,
            }
        create_partial_h5(
            paths.partial_h5,
            base_config,
            grid,
            city_meta,
            event_meta,
            source_years,
            args.batch_size,
        )

        with h5py.File(paths.partial_h5, "r+") as target:
            target_annual = target["years/annual_max_wind_mps"]
            source_annual = source["years/annual_max_wind_mps"]
            if source_annual.shape != (YEARS_PER_BLOCK, len(source_ids)):
                raise ValueError("Legacy annual wind matrix shape does not match its grid")
            for year_begin in range(0, YEARS_PER_BLOCK, 50):
                year_end = min(year_begin + 50, YEARS_PER_BLOCK)
                target_annual[year_begin:year_end, :] = source_annual[
                    year_begin:year_end, source_columns
                ]
            for event_begin in range(0, n_events, 2000):
                event_end = min(event_begin + 2000, n_events)
                target["events/city_loss_rmb_2020"][event_begin:event_end, :] = source[
                    "events/city_loss_rmb_2020"
                ][event_begin:event_end, :]
                target["events/total_loss_rmb_2020"][event_begin:event_end] = source[
                    "events/total_loss_rmb_2020"
                ][event_begin:event_end]
            target.attrs["next_track_index"] = n_events
            target.attrs["status"] = "complete"
            target.attrs["updated_utc"] = utc_now()
            target.attrs["completed_utc"] = utc_now()
            target.attrs["build_method"] = "cropped_existing_completed_full_grid_hdf"
            target.attrs["imported_from_full_grid_h5"] = str(source_h5)
            target.attrs["imported_from_full_grid_h5_sha256"] = source_h5_sha256
            target.attrs["imported_source_schema_version"] = str(
                source.attrs.get("schema_version", "unknown")
            )
            target.attrs["imported_source_n_centroids"] = len(source_ids)
            target.attrs["source_h08_elapsed_seconds"] = float(
                source.attrs.get("elapsed_seconds_completion_invocation", np.nan)
            )
            target.attrs["source_h08_peak_rss_bytes"] = int(
                source.attrs.get("peak_rss_bytes_completion_invocation", -1)
            )
            target.flush()

    validation = complete_validation(paths.partial_h5, dry_run=False)
    crop_equivalence = validate_crop_equivalence(source_h5, paths.partial_h5, grid)
    elapsed = time.perf_counter() - start
    peak = monitor.stop()
    with h5py.File(paths.partial_h5, "r+") as target:
        target.attrs["crop_elapsed_seconds"] = elapsed
        target.attrs["crop_peak_rss_bytes"] = peak
        target.flush()
    paths.partial_h5.replace(paths.final_h5)
    summary = {
        **base_config,
        **validation,
        **crop_equivalence,
        "status": "complete",
        "build_method": "cropped_existing_completed_full_grid_hdf",
        "imported_from_full_grid_h5": str(source_h5),
        "imported_from_full_grid_h5_sha256": source_h5_sha256,
        "imported_source_n_centroids": len(source_ids),
        "crop_elapsed_seconds": elapsed,
        "crop_peak_rss_bytes": peak,
        "final_h5": str(paths.final_h5),
        "final_h5_size_bytes": paths.final_h5.stat().st_size,
        "completed_utc": utc_now(),
    }
    atomic_json(paths.summary_json, summary)
    atomic_json(
        paths.checkpoint_json,
        checkpoint_payload("complete", base_config, paths, n_events, n_events, elapsed, peak),
    )
    print(
        f"[{dataset} block {block}] imported {len(source_ids)} -> {len(grid)} centroids; "
        f"peak RSS={peak/2**30:.2f} GiB; output={paths.final_h5}",
        flush=True,
    )
    return summary


def process_block(
    dataset: str,
    block: int,
    args: argparse.Namespace,
    grid: pd.DataFrame,
    centroids: Centroids,
    exposure: Exposures,
    city_meta: pd.DataFrame,
    city_columns: dict[str, np.ndarray],
    impf_set: ImpfSetTropCyclone,
    impf_id: int,
) -> dict:
    start_wall = time.perf_counter()
    monitor = RSSMonitor()
    monitor.start()
    source = raw_file(dataset, block)
    if not source.exists():
        monitor.stop()
        raise FileNotFoundError(source)
    paths = block_paths(
        args.output_root,
        dataset,
        block,
        args.mode,
        args.track_limit,
        args.dry_run_selection,
    )
    for path in [paths.final_h5, paths.partial_h5, paths.checkpoint_json,
                 paths.progress_jsonl, paths.summary_json]:
        path.parent.mkdir(parents=True, exist_ok=True)
    if args.overwrite:
        for path in [paths.final_h5, paths.partial_h5, paths.checkpoint_json,
                     paths.progress_jsonl, paths.summary_json]:
            if path.exists():
                path.unlink()
    source_stat = source.stat()
    hash_start = time.perf_counter()
    source_sha256 = sha256_file(source)
    hash_seconds = time.perf_counter() - hash_start
    print(
        f"[{dataset} block {block}] loading all WP tracks from {source.name} "
        f"({source_stat.st_size / 2**20:.1f} MiB; sha256 {hash_seconds:.1f}s)",
        flush=True,
    )
    load_start = time.perf_counter()
    tracks = TCTracks.from_simulations_storm(str(source))
    raw_track_count = len(tracks.data)
    load_seconds = time.perf_counter() - load_start
    all_event_meta = parse_track_metadata(dataset, block, tracks)
    source_years = np.sort(all_event_meta["local_year"].unique())
    if len(source_years) != YEARS_PER_BLOCK or not np.array_equal(
        source_years, np.arange(YEARS_PER_BLOCK)
    ):
        raise ValueError(
            f"Expected 1000 local years 0..999, found {len(source_years)} "
            f"({source_years.min()}..{source_years.max()})"
        )

    if args.mode == "dry-run":
        if args.dry_run_selection == "head":
            selected = np.arange(args.track_limit, dtype=np.int64)
        else:
            selected = np.linspace(
                0, raw_track_count - 1, num=args.track_limit, dtype=np.int64
            )
            if len(np.unique(selected)) != args.track_limit:
                raise ValueError("Dry-run spread sample contains duplicate track indices")
        event_meta = all_event_meta.iloc[selected].copy().reset_index(drop=True)
        tracks.data = [tracks.data[int(index)] for index in selected]
    else:
        event_meta = all_event_meta
    n_events = len(event_meta)
    dry_run = args.mode == "dry-run"

    base_config = build_base_config(
        dataset=dataset,
        block=block,
        args=args,
        source_meta={
            "source_file": source,
            "source_file_size_bytes": source_stat.st_size,
            "source_file_mtime_ns": source_stat.st_mtime_ns,
            "source_file_sha256": source_sha256,
        },
        raw_track_count=raw_track_count,
        n_events=n_events,
        grid=grid,
        city_meta=city_meta,
        impf_id=impf_id,
    )

    if paths.final_h5.exists():
        final_next_index = validate_file_identity(
            paths.final_h5,
            base_config,
            event_meta,
            grid,
            city_meta,
            expected_status="complete",
        )
        if final_next_index != n_events:
            raise RuntimeError(
                f"Existing complete output has next_track_index={final_next_index}, expected {n_events}"
            )
        validation = complete_validation(paths.final_h5, dry_run=dry_run)
        peak = monitor.stop()
        print(
            f"[{dataset} block {block}] existing final passed full identity/readback validation: "
            f"{paths.final_h5}",
            flush=True,
        )
        return {
            "status": "already_complete_validated",
            "final_h5": str(paths.final_h5),
            "peak_rss_bytes": peak,
            **validation,
        }

    if paths.partial_h5.exists():
        next_index = validate_partial_for_resume(
            paths.partial_h5, base_config, event_meta, grid, city_meta
        )
        print(f"[{dataset} block {block}] resume at track {next_index}/{n_events}", flush=True)
    else:
        create_partial_h5(
            paths.partial_h5,
            base_config,
            grid,
            city_meta,
            event_meta,
            source_years,
            args.batch_size,
        )
        next_index = 0

    name_to_year = dict(zip(event_meta["source_event_name"], event_meta["local_year"]))
    expected_names = event_meta["source_event_name"].tolist()
    year_to_row = {int(year): pos for pos, year in enumerate(source_years)}
    batch_timings = []
    batches_this_invocation = 0
    stopped_early = False

    with h5py.File(paths.partial_h5, "r+") as handle:
        annual_dataset = handle["years/annual_max_wind_mps"]
        loss_dataset = handle["events/city_loss_rmb_2020"]
        total_loss_dataset = handle["events/total_loss_rmb_2020"]
        for begin in range(next_index, n_events, args.batch_size):
            if args.stop_after_batches and batches_this_invocation >= args.stop_after_batches:
                stopped_early = True
                break
            end = min(begin + args.batch_size, n_events)
            batch_start = time.perf_counter()

            # equal_timestep replaces sub_tracks.data with interpolated datasets;
            # the full raw TCTracks list stays at 3 h and does not accumulate 1 h copies.
            sub_tracks = TCTracks(tracks.data[begin:end])
            interp_start = time.perf_counter()
            sub_tracks.equal_timestep(time_step_h=RESAMPLE_HOURS, land_params=False)
            interp_seconds = time.perf_counter() - interp_start

            wind_start = time.perf_counter()
            hazard = TropCyclone.from_tracks(
                sub_tracks,
                centroids=centroids,
                model=WIND_MODEL,
                store_windfields=False,
                intensity_thres=INTENSITY_THRESHOLD_MPS,
                max_dist_eye_km=MAX_DIST_EYE_KM,
                max_memory_gb=args.max_memory_gb,
            )
            wind_seconds = time.perf_counter() - wind_start
            if hazard.size != end - begin:
                raise RuntimeError(
                    f"H08 returned {hazard.size} events for {end - begin} input tracks"
                )
            if hazard.intensity.shape[1] != len(grid):
                raise RuntimeError(
                    f"H08 returned {hazard.intensity.shape[1]} centroid columns, expected {len(grid)}"
                )
            hazard_names = [str(value) for value in hazard.event_name]
            expected_batch_names = expected_names[begin:end]
            if set(hazard_names) != set(expected_batch_names):
                missing = sorted(set(expected_batch_names) - set(hazard_names))[:5]
                extra = sorted(set(hazard_names) - set(expected_batch_names))[:5]
                raise RuntimeError(f"H08 event-name mismatch; missing={missing}, extra={extra}")

            hazard_years = np.asarray([name_to_year[name] for name in hazard_names], dtype=np.int16)
            update_annual_max(annual_dataset, hazard, hazard_years, year_to_row)

            loss_start = time.perf_counter()
            city_loss_hazard_order = loss_by_city(
                hazard, exposure, impf_set, city_meta, city_columns
            )
            loss_seconds = time.perf_counter() - loss_start
            hazard_position = {name: pos for pos, name in enumerate(hazard_names)}
            reorder = np.asarray([hazard_position[name] for name in expected_batch_names], dtype=np.int64)
            city_loss = city_loss_hazard_order[reorder, :]
            loss_dataset[begin:end, :] = city_loss
            total_loss_dataset[begin:end] = city_loss.sum(axis=1)

            handle.attrs["next_track_index"] = end
            handle.attrs["updated_utc"] = utc_now()
            handle.flush()
            next_index = end
            batches_this_invocation += 1
            batch_seconds = time.perf_counter() - batch_start
            batch_record = {
                "dataset": dataset,
                "block_index": block,
                "batch_number_current_invocation": batches_this_invocation,
                "track_begin": begin,
                "track_end_exclusive": end,
                "n_tracks": end - begin,
                "interpolation_seconds": interp_seconds,
                "h08_seconds": wind_seconds,
                "loss_seconds": loss_seconds,
                "batch_seconds": batch_seconds,
                "seconds_per_track": batch_seconds / (end - begin),
                "rss_bytes_after_batch": psutil.Process(os.getpid()).memory_info().rss,
                "utc": utc_now(),
            }
            batch_timings.append(batch_record)
            append_jsonl(paths.progress_jsonl, batch_record)
            elapsed = time.perf_counter() - start_wall
            provisional_peak = max(monitor.peak_bytes, psutil.Process(os.getpid()).memory_info().rss)
            atomic_json(
                paths.checkpoint_json,
                checkpoint_payload(
                    "partial", base_config, paths, next_index, n_events, elapsed, provisional_peak
                ),
            )
            remaining = n_events - end
            eta_s = batch_seconds / (end - begin) * remaining
            print(
                f"[{dataset} block {block}] {end}/{n_events} tracks; "
                f"batch={batch_seconds:.1f}s ({batch_seconds/(end-begin):.2f}s/track), "
                f"ETA~{eta_s/3600:.2f}h",
                flush=True,
            )
            del sub_tracks, hazard, city_loss_hazard_order, city_loss
            gc.collect()

        handle.attrs["next_track_index"] = next_index
        handle.attrs["updated_utc"] = utc_now()
        handle.flush()

    elapsed_seconds = time.perf_counter() - start_wall
    peak_rss_bytes = monitor.stop()
    if stopped_early:
        checkpoint = checkpoint_payload(
            "partial", base_config, paths, next_index, n_events, elapsed_seconds, peak_rss_bytes,
            message="Stopped by --stop-after-batches; rerun the same command to resume.",
        )
        atomic_json(paths.checkpoint_json, checkpoint)
        return checkpoint

    validation = complete_validation(paths.partial_h5, dry_run=dry_run)
    partial_size = paths.partial_h5.stat().st_size
    with h5py.File(paths.partial_h5, "r+") as handle:
        handle.attrs["status"] = "complete"
        handle.attrs["completed_utc"] = utc_now()
        handle.attrs["peak_rss_bytes_completion_invocation"] = peak_rss_bytes
        handle.attrs["elapsed_seconds_completion_invocation"] = elapsed_seconds
        handle.flush()
    paths.partial_h5.replace(paths.final_h5)
    final_size = paths.final_h5.stat().st_size

    measured_seconds_per_track = (
        sum(item["batch_seconds"] for item in batch_timings)
        / sum(item["n_tracks"] for item in batch_timings)
        if batch_timings else float("nan")
    )
    estimate_block_hours = measured_seconds_per_track * raw_track_count / 3600
    estimate_all_50_blocks_hours = estimate_block_hours * len(DATASETS) * N_BLOCKS
    summary = {
        **base_config,
        **validation,
        "status": "complete",
        "final_h5": str(paths.final_h5),
        "final_h5_size_bytes": final_size,
        "uncompressed_annual_float32_bytes": YEARS_PER_BLOCK * len(grid) * 4,
        "elapsed_seconds_completion_invocation": elapsed_seconds,
        "source_import_seconds": load_seconds,
        "source_sha256_seconds": hash_seconds,
        "peak_rss_bytes_completion_invocation": peak_rss_bytes,
        "measured_batch_timings": batch_timings,
        "measured_seconds_per_track": measured_seconds_per_track,
        "rough_estimated_hours_this_1000y_block_from_dry_run": estimate_block_hours,
        "rough_estimated_serial_hours_all_50_blocks_from_dry_run": estimate_all_50_blocks_hours,
        "estimate_warning": (
            "Two-track dry-run extrapolation is high-uncertainty. Use a completed formal block or "
            "the previous 1000-year production timing for scheduling."
            if dry_run else "Estimate uses this invocation only; resumed runs may exclude earlier batches."
        ),
        "completed_utc": utc_now(),
    }
    atomic_json(paths.summary_json, summary)
    atomic_json(
        paths.checkpoint_json,
        checkpoint_payload(
            "complete", base_config, paths, n_events, n_events, elapsed_seconds, peak_rss_bytes
        ),
    )
    print(
        f"[{dataset} block {block}] complete: {n_events} events; "
        f"peak RSS={peak_rss_bytes/2**30:.2f} GiB; HDF5={final_size/2**20:.1f} MiB; "
        f"output={paths.final_h5}",
        flush=True,
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["dry-run", "formal"], default="dry-run")
    parser.add_argument("--confirm-formal-run", default="")
    parser.add_argument("--datasets", default="IBTRACS", help="comma-separated dataset names or 'all'")
    parser.add_argument("--blocks", default="0", help="comma-separated indices 0..9 or 'all'")
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--track-limit", type=int, default=2, help="dry-run only")
    parser.add_argument(
        "--dry-run-selection",
        choices=["head", "spread"],
        default="head",
        help="take the first tracks or evenly spaced tracks across the 1000-year file",
    )
    parser.add_argument("--max-memory-gb", type=float, default=4.0, help="CLIMADA internal cap per H08 batch")
    parser.add_argument("--stop-after-batches", type=int, default=0, help="test checkpoint/resume")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument(
        "--crop-from-full-h5",
        type=Path,
        help=(
            "import one completed legacy formal full-grid HDF into the city-grid v2 schema; "
            "does not rerun tracks or H08"
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.max_memory_gb <= 0:
        parser.error("--max-memory-gb must be positive")
    if args.mode == "formal":
        if args.confirm_formal_run != "YES":
            parser.error("formal mode requires --confirm-formal-run YES")
        if args.track_limit != 2:
            parser.error("--track-limit is only meaningful in dry-run mode; omit it for formal runs")
    elif args.track_limit <= 0:
        parser.error("dry-run --track-limit must be positive")
    args.datasets_parsed = parse_dataset_list(args.datasets)
    args.blocks_parsed = parse_block_list(args.blocks)
    if args.mode == "dry-run" and (len(args.datasets_parsed) != 1 or len(args.blocks_parsed) != 1):
        parser.error("dry-run must target exactly one dataset and one block")
    if args.crop_from_full_h5 is not None:
        if args.mode != "formal":
            parser.error("--crop-from-full-h5 requires --mode formal")
        if len(args.datasets_parsed) != 1 or len(args.blocks_parsed) != 1:
            parser.error("--crop-from-full-h5 must target exactly one dataset and one block")
        if args.stop_after_batches:
            parser.error("--stop-after-batches is not applicable to --crop-from-full-h5")
        args.crop_from_full_h5 = args.crop_from_full_h5.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()
    return args


def main() -> None:
    args = parse_args()
    if not T9_DATA.exists():
        raise FileNotFoundError(
            "External data root does not exist: "
            f"{T9_DATA}. Set CHINA_TC_HEALTH_T9_DATA to the structured "
            "China_TC_Health_data directory."
        )
    free_gib = shutil.disk_usage(args.output_root.parent if args.output_root.parent.exists() else T9_DATA).free / 2**30
    if args.mode == "formal" and free_gib < MIN_FREE_GIB_FORMAL:
        raise RuntimeError(
            f"Only {free_gib:.1f} GiB free on the external data volume; "
            f"formal run requires at least {MIN_FREE_GIB_FORMAL:.1f} GiB"
        )
    print(
        f"mode={args.mode}; datasets={args.datasets_parsed}; blocks={args.blocks_parsed}; "
        f"external-data free={free_gib:.1f} GiB; output={args.output_root}",
        flush=True,
    )
    grid, centroids, overlay = load_grid()
    args.city_grid_overlay_sha256 = sha256_file(CITY_GRID_OVERLAY_CSV)
    args.full_reference_grid_sha256 = sha256_file(GRID_GPKG)
    args.centroid_id_order_sha256 = hashlib.sha256(
        grid["centroid_id"].to_numpy(dtype="<i8").tobytes()
    ).hexdigest()
    args.asset_grid_sha256 = sha256_file(ASSET_PARQUET)
    args.city_asset_metadata_sha256 = sha256_file(CITY_ASSET_CSV)
    exposure, city_meta, city_columns, impf_id = load_asset_exposure(grid)
    if set(overlay["city_code"]) != set(city_meta["city_code"]):
        raise ValueError("City-grid overlay and fixed city metadata contain different city codes")
    # Reuse the same authoritative WP3 impact-function set for every event batch.
    impf_set = ImpfSetTropCyclone.from_calibrated_regional_ImpfSet(calibration_approach="TDR")
    impf_set.check()
    validate_wp3_impact_function(
        impf_set.get_func()["TC"][impf_id], impf_id
    )

    if args.crop_from_full_h5 is not None:
        results = [
            crop_existing_full_h5(
                args.crop_from_full_h5,
                args.datasets_parsed[0],
                args.blocks_parsed[0],
                args,
                grid,
                city_meta,
                impf_id,
            )
        ]
    else:
        results = []
        for dataset in args.datasets_parsed:
            for block in args.blocks_parsed:
                results.append(
                    process_block(
                        dataset,
                        block,
                        args,
                        grid,
                        centroids,
                        exposure,
                        city_meta,
                        city_columns,
                        impf_set,
                        impf_id,
                    )
                )
                gc.collect()
    run_summary = {
        "schema_version": SCHEMA_VERSION,
        "mode": args.mode,
        "datasets": args.datasets_parsed,
        "blocks": args.blocks_parsed,
        "results": results,
        "completed_utc": utc_now(),
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    dataset_token = safe_token("-".join(args.datasets_parsed))
    block_token = "-".join(f"{value:02d}" for value in args.blocks_parsed)
    atomic_json(
        args.output_root
        / "run_summaries"
        / f"last_run_{args.mode.replace('-', '_')}_{dataset_token}_blocks_{block_token}.json",
        run_summary,
    )


if __name__ == "__main__":
    main()
