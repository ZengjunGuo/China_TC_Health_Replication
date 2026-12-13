#!/usr/bin/env python3
"""Allocate 2020 hospital assets to 0.1° cells. Physician counts remain at city level."""
from __future__ import annotations
import os
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio

ROOT = Path(__file__).resolve().parents[2]
BOUNDARY_FILE = ROOT / "03_clean/boundaries/city_52_boundary.gpkg"
T9_DATA_ROOT = Path(
    os.environ.get(
        "CHINA_TC_HEALTH_T9_DATA",
        ROOT / "external_data/China_TC_Health_data",
    )
).expanduser()
GRID = Path(
    os.environ.get(
        "CHINA_TC_HEALTH_GRID_DIR",
        T9_DATA_ROOT / "04_model_future/grid",
    )
).expanduser()
OVERLAY_CSV = GRID / "city_grid_cell_overlay_52cities_0p1.csv"
POI_FILE = ROOT / "03_clean/health/hospital_poi_general_2020.gpkg"
CITY_RESOURCE_FILE = (
    ROOT / "03_clean/city_panel/general_hospital_supply_asset_2015_2024_constant2020.csv"
)
OUTDIR = Path(
    os.environ.get(
        "CHINA_TC_HEALTH_ASSET_DIR",
        ROOT / "04_model/future_scenario/resources_2020",
    )
).expanduser()

YEAR = 2020
RESOLUTION_DEG = 0.1
MONEY_TOL = 1e-2


def _grid_key(lon, lat):
    lon_i = np.rint(np.asarray(lon, float) / RESOLUTION_DEG).astype(np.int64)
    lat_i = np.rint(np.asarray(lat, float) / RESOLUTION_DEG).astype(np.int64)
    return (lon_i + 36000) * 100000 + (lat_i + 9000)


def build_poi_anchor():
    poi = pyogrio.read_dataframe(POI_FILE).to_crs("EPSG:4326")
    poi["poi_lon"] = pd.to_numeric(poi["lon"], errors="coerce")
    poi["poi_lat"] = pd.to_numeric(poi["lat"], errors="coerce")
    poi = poi[poi.poi_lon.notna() & poi.poi_lat.notna() & poi.geometry.notna() & ~poi.geometry.is_empty].copy()
    boundary = pyogrio.read_dataframe(BOUNDARY_FILE).to_crs("EPSG:4326")
    boundary["city_code"] = boundary["city_code"].astype(str).str.zfill(6)
    joined = gpd.sjoin(poi[["poi_lon", "poi_lat", "geometry"]],
                       boundary[["city_code", "city_name", "province", "geometry"]],
                       how="inner", predicate="intersects").reset_index(drop=True)
    overlay = pd.read_csv(OVERLAY_CSV, dtype={"city_code": str})
    overlay["city_code"] = overlay["city_code"].str.zfill(6)
    overlay["grid_key"] = _grid_key(overlay.lon.to_numpy(), overlay.lat.to_numpy())
    joined["grid_key"] = _grid_key(joined.poi_lon.to_numpy(), joined.poi_lat.to_numpy())
    ov = overlay.drop_duplicates(["grid_key", "city_code"])[["grid_key", "city_code", "centroid_id", "lon", "lat"]]
    anchor = joined.merge(ov, on=["grid_key", "city_code"], how="left")
    miss = anchor.centroid_id.isna().sum()
    if miss:
        # Map displaced sites to the nearest overlapping cell in the same city.
        bad = anchor[anchor.centroid_id.isna()]
        for i, r in bad.iterrows():
            cand = overlay[overlay.city_code == r.city_code]
            j = ((cand.lon - r.poi_lon)**2 + (cand.lat - r.poi_lat)**2).idxmin()
            anchor.loc[i, ["centroid_id", "lon", "lat"]] = cand.loc[j, ["centroid_id", "lon", "lat"]].values
        print(f"  注：{miss} 个POI按最近本城格点归位")
    anchor["centroid_id"] = anchor.centroid_id.astype("int64")
    print(f"f4 POI锚点：{len(anchor):,} 个POI → {anchor.centroid_id.nunique():,} 个0.1°格点")
    return anchor[["city_code", "city_name", "province", "centroid_id", "lon", "lat"]]


def verify_physician_estimates(city):
    panel = pd.read_csv(ROOT / "03_clean/city_panel/health_supply_2015_2024.csv",
                        dtype={"city_code": str})
    national = pd.read_csv(
        ROOT / "03_clean/health_yearbook/national/national_personnel_by_institution_2015_2024.csv")
    counts = national.loc[national.data_year.eq(YEAR)].set_index(
        "institution_type", verify_integrity=True)["licensed_assistant_physicians"]
    if not 0 < counts["general_hospital"] <= counts["hospital"] <= counts["total"]:
        raise ValueError("Inconsistent national physician counts")
    reported = panel.loc[panel.data_year.eq(YEAR)].set_index("city_code", verify_integrity=True)
    expected = reported.physicians * (counts["general_hospital"] / counts["total"])
    actual = city.set_index("city_code", verify_integrity=True).general_hospital_physicians_est
    if (len(expected) != 52 or not np.allclose(actual, expected.reindex(actual.index),
                                               atol=1e-7, rtol=1e-12)):
        raise ValueError("Rebuild 2020 resources from citywide physician totals before spatial allocation")


def build_city_asset():
    city = pd.read_csv(CITY_RESOURCE_FILE, dtype={"city_code": str})
    city["city_code"] = city["city_code"].str.zfill(6)
    city = city.loc[city["year"].eq(YEAR)].copy()
    if len(city) != 52:
        raise ValueError(f"2020 城市资产应 52 行，实际 {len(city)}")
    required = [
        "general_hospital_physicians_est",
        "general_hospital_fixed_asset_rmb_nominal",
        "general_hospital_fixed_asset_rmb_2020",
    ]
    if city[required].isna().any().any():
        raise ValueError("正式清洗表存在缺失的2020年医院资源或固定资产")
    if not city["price_basis"].eq("2020 constant RMB").all():
        raise ValueError("医院固定资产价格口径不是2020年不变价")
    verify_physician_estimates(city)
    return city[["year", "city_code", "province", "city_name", "general_hospital_physicians_est",
                 "general_hospital_fixed_asset_rmb_nominal", "general_hospital_fixed_asset_rmb_2020"]]


def to_constant_2020(city):
    """Compatibility hook: the canonical input is already in 2020 constant RMB."""
    return city.copy()


def spatialize(anchor, city):
    n_city = anchor.groupby("city_code", as_index=False).size().rename(columns={"size": "n_poi_city"})
    grid_anchor = (anchor.groupby(["city_code", "province", "city_name", "centroid_id", "lon", "lat"],
                                  as_index=False).size().rename(columns={"size": "n_poi_grid"}))
    g = (grid_anchor.merge(n_city, on="city_code")
         .merge(city[["city_code", "general_hospital_fixed_asset_rmb_2020"]], on="city_code"))
    n = g.n_poi_city.to_numpy(float); k = g.n_poi_grid.to_numpy(float)
    g["asset_rmb_2020_grid"] = g.general_hospital_fixed_asset_rmb_2020.to_numpy(float) / n * k
    csum = city.set_index("city_code")["general_hospital_fixed_asset_rmb_2020"]
    gsum = g.groupby("city_code")["asset_rmb_2020_grid"].sum()
    if float((csum - gsum).abs().max()) > MONEY_TOL:
        raise ValueError("空间化未守恒")
    return g.sort_values(["city_code", "centroid_id"]).reset_index(drop=True)


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    anchor = build_poi_anchor()
    city = to_constant_2020(build_city_asset())
    grid = spatialize(anchor, city)
    grid.to_parquet(OUTDIR / "future_asset_grid_2020_0p1.parquet", index=False)
    city.sort_values("city_code").to_csv(OUTDIR / "city_asset_physicians_2020.csv", index=False, encoding="utf-8-sig")
    print(f"f4 完成：52 城 2020 综合医院固定资产 {city.general_hospital_fixed_asset_rmb_2020.sum()/1e8:,.2f} 亿元；"
          f"医师 {city.general_hospital_physicians_est.sum():,.0f} 人")
    print(f"→ future_asset_grid_2020_0p1.parquet ({len(grid):,} 含POI格点)")


if __name__ == "__main__":
    main()
