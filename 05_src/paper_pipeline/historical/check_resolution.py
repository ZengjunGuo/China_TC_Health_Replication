"""Rebuild the historical 0.01° / 0.1° sensitivity test from active model inputs."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import pyogrio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.impact_curve import validate_wp3_impact_function  # noqa: E402
from common.lq import add_two_stage_diagnostic  # noqa: E402
from config import PROJECT_ROOT as ROOT, T9_DATA_ROOT, environment_path  # noqa: E402

GRID = environment_path("CHINA_TC_HEALTH_GRID_DIR", T9_DATA_ROOT / "04_model_future/grid")
MODEL = ROOT / "04_model"
NAME = "cma_resolution_lq_classification_0p01_vs_0p1.csv"
YEARS = range(2015, 2025)


def grid_mapping(path):
    coarse = pyogrio.read_dataframe(path, columns=["lon", "lat"], read_geometry=False)
    fine = pyogrio.read_dataframe(ROOT / "03_clean/grids/centroids_52cities_0p01.gpkg",
                                  columns=["centroid_id", "lon", "lat"], read_geometry=False)
    keys = ["lon", "lat"]
    grid = coarse.round(2).merge(fine.round(2), on=keys, how="left", validate="1:1")
    if grid.centroid_id.isna().any() or grid.centroid_id.duplicated().any():
        raise ValueError("Missing or duplicate wind cell in the coarse grid")
    for key in keys:
        if not np.allclose(np.diff(np.sort(grid[key].unique())), 0.1):
            raise ValueError("Use the full buffered 0.1° grid, not a city-clipped subset")
    return grid


def annual_coefficients(grid):
    # CLIMADA's WP3 curve tabulates damage at 5 m/s intervals.
    x = np.arange(0, 121, 5)
    scaled = (np.maximum(x - 25.7, 0) / (112.8 - 25.7)) ** 3
    damage = scaled / (1 + scaled)
    validate_wp3_impact_function(SimpleNamespace(
        id=8, name="China Mainland", intensity_unit="m/s", intensity=x,
        mdd=damage, paa=np.ones(len(x))), 8)
    tracks = pd.read_csv(ROOT / "03_clean/hazard/tc_events_cma_best_track_1h_2015_2024_wp.csv")
    seasons = tracks.set_index("sid", verify_integrity=True).season
    folder = MODEL / "hazard/cma_best_track_h08_1h_maxwind_rmw/climada_hazard"
    hazard, = folder.glob("*.h5")
    indices = grid.centroid_id.to_numpy(dtype=int) - 1
    with h5py.File(hazard) as h:
        ids = pd.Index(h["event_name"].asstr()[:])
        if not ids.is_unique or set(ids) != set(seasons.index) or set(seasons) != set(YEARS):
            raise ValueError("Incomplete event catalogue")
        mat = h["intensity"]
        n, width = mat.attrs["shape"]
        if (h["units"].asstr()[0] != "m/s" or n != len(ids)
                or indices.min() < 0 or indices.max() >= width):
            raise ValueError("Hazard axes or units are inconsistent")
        ptr = mat["indptr"][:]
        wind = np.empty((n, len(grid)))
        for i, (lo, hi) in enumerate(zip(ptr[:-1], ptr[1:], strict=True)):
            raw = np.zeros(width)
            raw[mat["indices"][lo:hi]] = mat["data"][lo:hi]
            wind[i] = raw[indices]
    if not np.isfinite(wind).all() or wind.min() < 0 or wind.max() > x[-1]:
        raise ValueError("Invalid wind speed")
    parts = []
    for year in YEARS:
        z = wind[seasons.loc[ids].to_numpy() == year]
        parts.append(pd.DataFrame(dict(centroid_id=indices + 1, year=year,
                     exposed=z.max(axis=0) >= 17.2, damage=np.interp(z, x, damage).sum(axis=0))))
    return pd.concat(parts, ignore_index=True)


def aggregate(path, field, effect, grid, coeff):
    data = pd.read_parquet(path, columns=["city_code", "year", "lon", "lat", field])
    data["city_code"] = data.city_code.astype(str)
    if data.isna().any().any() or not np.isfinite(data[field]).all() or (data[field] < 0).any():
        raise ValueError(f"Missing or invalid {field}")
    # Keep the original nearest-centroid rounding convention including half-cell ties.
    for key in ("lon", "lat"):
        axis = np.sort(grid[key].unique())
        idx = np.floor((data[key].to_numpy(float) - axis[0]) / 0.1 + 0.5).astype(int)
        if idx.min() < 0 or idx.max() >= len(axis):
            raise ValueError("Fine cells outside the buffered grid")
        data[key] = axis[idx]
    matched = data.merge(grid, on=["lon", "lat"], how="left", validate="m:1")
    if matched.centroid_id.isna().any():
        raise ValueError("Unmapped fine cells")
    grouped = matched.groupby(["year", "city_code", "centroid_id"], as_index=False)[field].sum()
    joined = grouped.merge(coeff, how="left", on=["centroid_id", "year"], validate="m:1")
    if joined[effect].isna().any():
        raise ValueError("Missing annual coefficient")
    totals = joined.groupby(["city_code", "year"])[field].sum()
    if len(totals) != 520:
        raise ValueError("Incomplete resource panel")
    np.testing.assert_allclose(totals, data.groupby(["city_code", "year"])[field].sum(), rtol=1e-10)
    return (joined[field] * joined[effect]).groupby(joined.city_code).sum()


def build(grid_path, history):
    grid = grid_mapping(grid_path)
    coeff = annual_coefficients(grid)
    exposed = aggregate(MODEL / "exposure_population/elderly_population_exposure_grid_52cities_2015_2024.parquet",
                        "pop_65plus_grid", "exposed", grid, coeff)
    loss = aggregate(MODEL / "exposure_health_assets/general_hospital_fixed_asset_exposure_grid_52cities_2015_2024_constant2020.parquet",
                     "general_hospital_fixed_asset_rmb_2020_grid", "damage", grid, coeff)
    city = pd.read_csv(history / "city_period_master.csv", dtype={"city_code": str}).set_index(
        "city_code", verify_integrity=True).sort_index()
    if len(city) != 52 or not city.index.equals(exposed.index) or not city.index.equals(loss.index):
        raise ValueError("Incompatible city samples")
    out = city[["city_name"]].copy()
    for label, e, l in [("p01", city.exposed65_period, city.loss_rmb_2020_period), ("p1", exposed, loss)]:
        share = e / e.sum()
        ratios = pd.DataFrame({"D_ratio": share / city.pop65_share, "R_ratio": (l / l.sum()) / city.asset_share,
                               "S_ratio": city.physician_share / share.replace(0, np.nan)})
        diag = add_two_stage_diagnostic(ratios, 0.05)
        for key, source in [("D", "D_ratio"), ("R", "R_ratio"), ("S", "S_ratio"),
                            ("pressure", "pressure_profile"), ("support", "S_state"),
                            ("core", "core_compound_mismatch")]:
            out[f"{label}_{key}"] = diag[source]
    for key in ("pressure", "support", "core"):
        out["same_" + key] = out["p01_" + key].eq(out["p1_" + key])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=Path, default=GRID / "centroids_52cities_0p1.gpkg")
    parser.add_argument("--history", type=Path, default=MODEL / "mismatch/historical_analysis")
    parser.add_argument("--reference", type=Path, default=MODEL / "mismatch/resolution" / NAME)
    parser.add_argument("--output", type=Path, default=ROOT / "build/resolution" / NAME)
    args = parser.parse_args()
    table = build(args.grid, args.history)
    if args.reference.is_file():
        ref = pd.read_csv(args.reference, dtype={"city_code": str}).set_index("city_code").sort_index()
        pd.testing.assert_frame_equal(table, ref, check_exact=False, rtol=1e-12, atol=1e-10)
        print("All city metrics and flags reproduce the registered comparison.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, mode="x", encoding="utf-8-sig")
    print(table.filter(regex="^same_").sum().to_string())


if __name__ == "__main__":
    main()
