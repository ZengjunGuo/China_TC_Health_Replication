#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
未来情景 f1：建 0.1° 计算格网 + 城市重叠表

从本项目正式清洗边界建网，只把分辨率 0.01°→0.1°（未来情景为大规模合成台风的
概率气候态评估，0.1°≈10km 既可解析台风眼壁径向廓线、又把 1 万年量级目录压到可算；现状仍用 0.01°）。
  · 研究区 = 52 城行政边界外扩 100km；像元中心落入缓冲区者为计算格点，centroid_id=1..N（行优先、北→南）。
  · overlay：每像元落在所属城内的面积占比 overlap_fraction（供 f3 落 2050 人口、f4 落资产）。

输出（外置数据根）：
  centroids_52cities_0p1.gpkg
  city_grid_cell_overlay_52cities_0p1.csv
运行：python 05_src/future_scenario/build_study_grid.py
"""
from __future__ import annotations
import math
import os
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely
from rasterio.features import rasterize
from rasterio.transform import from_origin

ROOT = Path(__file__).resolve().parents[2]
BOUNDARY_FILE = ROOT / "03_clean/boundaries/city_52_boundary.gpkg"
T9_DATA_ROOT = Path(
    os.environ.get(
        "CHINA_TC_HEALTH_T9_DATA",
        ROOT / "external_data/China_TC_Health_data",
    )
).expanduser()
OUTDIR = Path(
    os.environ.get(
        "CHINA_TC_HEALTH_GRID_DIR",
        T9_DATA_ROOT / "04_model_future/grid",
    )
).expanduser()

RESOLUTION_DEG = 0.1          # 未来情景分辨率（度）≈10km
BUFFER_KM = 100.0
CHINA_ALBERS = ("+proj=aea +lat_1=25 +lat_2=47 +lat_0=0 +lon_0=105 "
                "+x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs")


def _grid_axis(min_value, max_value, resolution):
    start = math.floor(min_value / resolution) * resolution
    stop = math.ceil(max_value / resolution) * resolution
    count = int(round((stop - start) / resolution)) + 1
    return np.round(start + np.arange(count) * resolution, 8)


def _grid_key(lon, lat, resolution):
    lon_i = np.rint(np.asarray(lon, float) / resolution).astype(np.int64)
    lat_i = np.rint(np.asarray(lat, float) / resolution).astype(np.int64)
    return (lon_i + 36000) * 100000 + (lat_i + 9000)


def build_grid():
    boundary = pyogrio.read_dataframe(BOUNDARY_FILE)
    if len(boundary) != 52:
        raise ValueError(f"城市边界应为 52，实际 {len(boundary)}")
    boundary = boundary.to_crs("EPSG:4326")
    union_city = boundary.geometry.union_all()
    buffered = boundary.to_crs(CHINA_ALBERS).geometry.union_all().buffer(BUFFER_KM * 1000.0)
    buffered_wgs84 = gpd.GeoSeries([buffered], crs=CHINA_ALBERS).to_crs("EPSG:4326").iloc[0]

    min_lon, min_lat, max_lon, max_lat = buffered_wgs84.bounds
    lons = _grid_axis(min_lon, max_lon, RESOLUTION_DEG)
    lats = _grid_axis(min_lat, max_lat, RESOLUTION_DEG)
    transform = from_origin(lons[0] - RESOLUTION_DEG / 2, lats[-1] + RESOLUTION_DEG / 2,
                            RESOLUTION_DEG, RESOLUTION_DEG)
    shape = (len(lats), len(lons))
    in_buffer = rasterize([(buffered_wgs84, 1)], out_shape=shape, transform=transform,
                          fill=0, dtype="uint8", all_touched=False).astype(bool)
    in_city = rasterize([(union_city, 1)], out_shape=shape, transform=transform,
                        fill=0, dtype="uint8", all_touched=False).astype(bool)
    city_index = rasterize([(g, i) for i, g in enumerate(boundary.geometry, start=1)],
                           out_shape=shape, transform=transform, fill=0, dtype="uint16",
                           all_touched=False)
    row_idx, col_idx = np.nonzero(in_buffer)
    lat_desc = lats[::-1]
    idx = city_index[row_idx, col_idx].astype(int)
    codes = boundary["city_code"].astype(str).str.zfill(6).to_numpy()
    names = boundary["city_name"].astype(str).to_numpy()
    city_code = np.where(idx > 0, np.take(codes, np.clip(idx - 1, 0, len(codes) - 1)), "")
    city_name = np.where(idx > 0, np.take(names, np.clip(idx - 1, 0, len(names) - 1)), "")
    grid = pd.DataFrame({
        "centroid_id": np.arange(1, len(row_idx) + 1, dtype=np.int64),
        "lon": lons[col_idx], "lat": lat_desc[row_idx],
        "city_code": np.where(idx > 0, city_code, ""),
        "city_name": np.where(idx > 0, city_name, ""),
        "inside_city52_boundary": in_city[row_idx, col_idx].astype(int),
    })
    OUTDIR.mkdir(parents=True, exist_ok=True)
    pts = gpd.GeoDataFrame(grid, geometry=gpd.points_from_xy(grid["lon"], grid["lat"]), crs="EPSG:4326")
    pyogrio.write_dataframe(pts, OUTDIR / "centroids_52cities_0p1.gpkg", layer="centroids", driver="GPKG")
    print(f"f1 建格网完成：{len(grid):,} 个 0.1° 格点 → centroids_52cities_0p1.gpkg")
    return grid


def build_city_grid_overlay(grid):
    boundary = pyogrio.read_dataframe(BOUNDARY_FILE).to_crs("EPSG:4326")
    boundary["city_code"] = boundary["city_code"].astype(str).str.zfill(6)
    lons = np.sort(grid["lon"].unique()); lats = np.sort(grid["lat"].unique())
    lat_desc = lats[::-1]
    transform = from_origin(lons[0] - RESOLUTION_DEG / 2, lats[-1] + RESOLUTION_DEG / 2,
                            RESOLUTION_DEG, RESOLUTION_DEG)
    shape = (len(lats), len(lons))
    lookup = grid[["centroid_id", "lon", "lat", "city_code"]].copy()
    lookup["city_code"] = lookup["city_code"].fillna("").astype(str)
    lookup["grid_key"] = _grid_key(lookup["lon"].to_numpy(), lookup["lat"].to_numpy(), RESOLUTION_DEG)
    lookup = lookup.set_index("grid_key", drop=False)
    if not lookup.index.is_unique:
        raise ValueError("格点经纬度键不唯一")
    frames, coverage = [], []
    for _, city in boundary.iterrows():
        city_code = str(city["city_code"]).zfill(6)
        city_name = str(city["city_name"]); province = str(city["province"])
        geom = city.geometry
        mask = rasterize([(geom, 1)], out_shape=shape, transform=transform,
                         fill=0, dtype="uint8", all_touched=True).astype(bool)
        row_idx, col_idx = np.nonzero(mask)
        cand_lon = lons[col_idx]; cand_lat = lat_desc[row_idx]
        cand = pd.DataFrame({"grid_key": _grid_key(cand_lon, cand_lat, RESOLUTION_DEG),
                             "lon": cand_lon, "lat": cand_lat})
        cand = cand.join(lookup[["centroid_id", "city_code"]], on="grid_key", how="inner")
        if cand.empty:
            raise RuntimeError(f"{city_name} 无候选像元落在格网内")
        cells = shapely.box(cand["lon"].to_numpy() - RESOLUTION_DEG / 2,
                            cand["lat"].to_numpy() - RESOLUTION_DEG / 2,
                            cand["lon"].to_numpy() + RESOLUTION_DEG / 2,
                            cand["lat"].to_numpy() + RESOLUTION_DEG / 2)
        clipped = shapely.intersection(cells, geom)
        valid = (~shapely.is_empty(clipped)) & (shapely.area(clipped) > 0)
        cand, cells, clipped = cand.loc[valid].copy(), cells[valid], clipped[valid]
        cell_area = gpd.GeoSeries(cells, crs="EPSG:4326").to_crs(CHINA_ALBERS).area.to_numpy() / 1e6
        overlap_area = gpd.GeoSeries(clipped, crs="EPSG:4326").to_crs(CHINA_ALBERS).area.to_numpy() / 1e6
        positive = overlap_area > 0
        cand, cell_area, overlap_area = cand.loc[positive].copy(), cell_area[positive], overlap_area[positive]
        centroid_in_city = (cand["city_code"].astype(str).str.zfill(6) == city_code).astype(int)
        frames.append(pd.DataFrame({
            "centroid_id": cand["centroid_id"].astype(np.int64).to_numpy(),
            "lon": cand["lon"].to_numpy(float), "lat": cand["lat"].to_numpy(float),
            "city_code": city_code, "city_name": city_name, "province": province,
            "cell_area_km2": cell_area, "overlap_area_km2": overlap_area,
            "overlap_fraction": np.clip(overlap_area / cell_area, 0, 1),
            "centroid_in_city": centroid_in_city.to_numpy(),
        }))
        city_area = gpd.GeoSeries([geom], crs="EPSG:4326").to_crs(CHINA_ALBERS).area.iloc[0] / 1e6
        coverage.append(float(overlap_area.sum() / city_area) if city_area else np.nan)
    overlay = pd.concat(frames, ignore_index=True).sort_values(["city_code", "centroid_id"]).reset_index(drop=True)
    if min(coverage) < 0.999:
        raise RuntimeError(f"城市面积覆盖率低于 0.999，最低 {min(coverage):.6f}")
    out = OUTDIR / "city_grid_cell_overlay_52cities_0p1.csv"
    overlay.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"f1 重叠表完成：{len(overlay):,} 条（覆盖率最低 {min(coverage):.4f}）→ {out.name}")
    return overlay


def main():
    grid = build_grid()
    build_city_grid_overlay(grid)
    print(f"f1 完成：格网范围 lon[{grid.lon.min():.2f},{grid.lon.max():.2f}] "
          f"lat[{grid.lat.min():.2f},{grid.lat.max():.2f}]")


if __name__ == "__main__":
    main()
