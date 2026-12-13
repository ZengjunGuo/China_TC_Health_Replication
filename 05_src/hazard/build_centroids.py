#!/usr/bin/env python3
"""Build calculation centroids from the 52-city boundary plus a buffer.

The formal grid is generated from the boundary footprint, not from the
105-145E / 15-45N visualization rectangle.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
from rasterio.features import rasterize
from rasterio.transform import from_origin
import shapely


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BOUNDARY = PROJECT_ROOT / "03_clean/boundaries/city_52_boundary.gpkg"
DEFAULT_CENTROIDS = PROJECT_ROOT / "03_clean/grids/centroids_52cities_0p01.gpkg"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "03_clean/grids"
DEFAULT_CITY_GRID_CELLS = DEFAULT_OUTPUT_DIR / "city_grid_cells_52cities_0p01.gpkg"
DEFAULT_CITY_GRID_OVERLAY = DEFAULT_OUTPUT_DIR / "city_grid_cell_overlay_52cities_0p01.csv"
DEFAULT_OVERLAY_QA = PROJECT_ROOT / "02_extract/audits/city_grid_overlay_qa_52cities_0p01.csv"
CHINA_ALBERS = (
    "+proj=aea +lat_1=25 +lat_2=47 +lat_0=0 +lon_0=105 "
    "+x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
)


def _resolution_tag(resolution: float) -> str:
    return f"{resolution:g}".replace(".", "p")


def _grid_axis(min_value: float, max_value: float, resolution: float) -> np.ndarray:
    start = math.floor(min_value / resolution) * resolution
    stop = math.ceil(max_value / resolution) * resolution
    count = int(round((stop - start) / resolution)) + 1
    return np.round(start + np.arange(count) * resolution, 8)


def _union_all(series):
    if hasattr(series, "union_all"):
        return series.union_all()
    return series.unary_union


def build_centroids(
    boundary_path: Path,
    output_dir: Path,
    resolution: float,
    buffer_km: float = 100.0,
    chunk_rows: int = 50,
) -> gpd.GeoDataFrame:
    if abs(resolution - 0.025) < 1e-12:
        raise ValueError(
            "0.025 degree centroids are deprecated for this project; "
            "use the formal 0.01 degree grid."
        )
    boundary = gpd.read_file(boundary_path)
    if len(boundary) != 52:
        raise ValueError(f"Expected 52 boundary features, got {len(boundary)}")
    if boundary.crs is None:
        raise ValueError("Boundary CRS is missing")
    if boundary.geometry.is_empty.any():
        raise ValueError("Boundary contains empty geometry")
    if (~boundary.geometry.is_valid).any():
        raise ValueError("Boundary contains invalid geometry")

    boundary_wgs84 = boundary.to_crs("EPSG:4326")
    union_unbuffered = _union_all(boundary_wgs84.geometry)
    buffered = (
        boundary_wgs84.to_crs(CHINA_ALBERS)
        .geometry.pipe(_union_all)
        .buffer(buffer_km * 1000.0)
    )
    buffered_wgs84 = gpd.GeoSeries([buffered], crs=CHINA_ALBERS).to_crs("EPSG:4326").iloc[0]

    min_lon, min_lat, max_lon, max_lat = buffered_wgs84.bounds
    lons = _grid_axis(min_lon, max_lon, resolution)
    lats = _grid_axis(min_lat, max_lat, resolution)

    # Rasterization is used only as an efficient point-in-polygon mask. Pixel
    # centers are the output centroid coordinates.
    transform = from_origin(
        float(lons[0] - resolution / 2.0),
        float(lats[-1] + resolution / 2.0),
        resolution,
        resolution,
    )
    shape = (len(lats), len(lons))
    in_buffer = rasterize(
        [(buffered_wgs84, 1)],
        out_shape=shape,
        transform=transform,
        fill=0,
        dtype="uint8",
        all_touched=False,
    ).astype(bool)
    if not np.any(in_buffer):
        raise RuntimeError("No centroids were generated")

    in_city = rasterize(
        [(union_unbuffered, 1)],
        out_shape=shape,
        transform=transform,
        fill=0,
        dtype="uint8",
        all_touched=False,
    ).astype(bool)
    city_shapes = [
        (geom, idx)
        for idx, geom in enumerate(boundary_wgs84.geometry, start=1)
        if geom is not None and not geom.is_empty
    ]
    city_index_grid = rasterize(
        city_shapes,
        out_shape=shape,
        transform=transform,
        fill=0,
        dtype="uint16",
        all_touched=False,
    )

    row_idx, col_idx = np.nonzero(in_buffer)
    lat_desc = lats[::-1]
    centroid_city_index = city_index_grid[row_idx, col_idx].astype(np.uint16)
    lookup = (
        boundary_wgs84[
            ["province", "city_name", "city_code"]
            if "province" in boundary_wgs84.columns
            else ["province_name_cn", "city_name", "city_code"]
        ]
        .rename(columns={"province_name_cn": "province"})
        .reset_index(drop=True)
    )
    lookup.index = np.arange(1, len(lookup) + 1)
    city_codes = np.full(len(centroid_city_index), "", dtype=object)
    city_names = np.full(len(centroid_city_index), "", dtype=object)
    provinces = np.full(len(centroid_city_index), "", dtype=object)
    inside_idx = centroid_city_index > 0
    if np.any(inside_idx):
        matched = lookup.loc[centroid_city_index[inside_idx]]
        city_codes[inside_idx] = matched["city_code"].astype(str).str.zfill(6).to_numpy()
        city_names[inside_idx] = matched["city_name"].astype(str).to_numpy()
        provinces[inside_idx] = matched["province"].astype(str).to_numpy()
    df = pd.DataFrame(
        {
            "lon": lons[col_idx],
            "lat": lat_desc[row_idx],
            "province": provinces,
            "city_name": city_names,
            "city_code": city_codes,
            "city_index": centroid_city_index.astype(int),
            "resolution_deg": resolution,
            "buffer_km": buffer_km,
            "source_city_count": len(boundary_wgs84),
            "source_boundary": boundary_path.name,
            "inside_city52_boundary": in_city[row_idx, col_idx].astype(int),
        }
    )
    df.insert(0, "centroid_id", np.arange(1, len(df) + 1, dtype=np.int64))
    gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["lon"], df["lat"]),
        crs="EPSG:4326",
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    tag = _resolution_tag(resolution)
    out_path = output_dir / f"centroids_52cities_{tag}.gpkg"
    layer = f"centroids_52cities_{tag}"
    if out_path.exists():
        out_path.unlink()
    pyogrio.write_dataframe(gdf, out_path, layer=layer, driver="GPKG")
    print(
        f"wrote {out_path} rows={len(gdf)} "
        f"resolution={resolution} buffer_km={buffer_km}"
    )
    return gdf


def _centroid_key(lon: np.ndarray, lat: np.ndarray, resolution: float) -> np.ndarray:
    lon_i = np.rint(lon / resolution).astype(np.int64)
    lat_i = np.rint(lat / resolution).astype(np.int64)
    return (lon_i + 36000) * 100000 + (lat_i + 9000)


def _grid_transform(lons: np.ndarray, lats: np.ndarray, resolution: float):
    return from_origin(
        float(lons[0] - resolution / 2.0),
        float(lats[-1] + resolution / 2.0),
        resolution,
        resolution,
    )


def build_city_grid_overlay(
    boundary_path: Path,
    centroids_path: Path,
    grid_cells_output: Path,
    overlay_csv_output: Path,
    qa_output: Path,
    resolution: float = 0.01,
) -> gpd.GeoDataFrame:
    if abs(resolution - 0.025) < 1e-12:
        raise ValueError("0.025 degree grid overlay is deprecated; use 0.01 degree.")

    boundary = gpd.read_file(boundary_path).to_crs("EPSG:4326")
    if len(boundary) != 52:
        raise ValueError(f"Expected 52 boundary features, got {len(boundary)}")
    for col in ["province", "city_name", "city_code"]:
        if col not in boundary.columns:
            fallback = {
                "province": "province_name_cn",
                "city_name": "standard_city_name_cn",
                "city_code": "prefecture_code",
            }[col]
            if fallback not in boundary.columns:
                raise ValueError(f"Boundary missing {col} and {fallback}")
            boundary[col] = boundary[fallback]
    boundary["city_code"] = boundary["city_code"].astype(str).str.zfill(6)

    centroid_info = pyogrio.read_info(centroids_path)
    if int(centroid_info["features"]) != 1_544_282:
        raise ValueError(
            f"Expected 1,544,282 centroids, got {centroid_info['features']}"
        )
    centroids = pyogrio.read_dataframe(
        centroids_path,
        columns=[
            "centroid_id",
            "lon",
            "lat",
            "city_code",
            "inside_city52_boundary",
            "resolution_deg",
            "buffer_km",
        ],
        read_geometry=False,
    )
    if set(centroids["resolution_deg"].dropna().round(8).unique()) != {resolution}:
        raise ValueError(f"Centroids are not all {resolution} degree")
    if set(centroids["buffer_km"].dropna().round(8).unique()) != {100.0}:
        raise ValueError("Centroid buffer metadata is not 100 km")

    lons = np.sort(centroids["lon"].unique())
    lats = np.sort(centroids["lat"].unique())
    transform = _grid_transform(lons, lats, resolution)
    shape = (len(lats), len(lons))
    lat_desc = lats[::-1]

    centroids = centroids[["centroid_id", "lon", "lat", "city_code"]].copy()
    centroids["city_code"] = centroids["city_code"].fillna("").astype(str).str.zfill(6)
    centroids.loc[centroids["city_code"].eq("000000"), "city_code"] = ""
    centroids["grid_key"] = _centroid_key(
        centroids["lon"].to_numpy(), centroids["lat"].to_numpy(), resolution
    )
    centroid_lookup = centroids.set_index("grid_key", drop=False)
    if not centroid_lookup.index.is_unique:
        raise ValueError("Centroid lon/lat keys are not unique")

    output_frames: list[gpd.GeoDataFrame] = []
    qa_rows: list[dict[str, object]] = []

    for _, city in boundary.iterrows():
        city_code = str(city["city_code"]).zfill(6)
        city_name = str(city["city_name"])
        province = str(city["province"])
        city_geom = city.geometry
        if city_geom is None or city_geom.is_empty:
            raise ValueError(f"{city_name} has empty geometry")

        mask = rasterize(
            [(city_geom, 1)],
            out_shape=shape,
            transform=transform,
            fill=0,
            dtype="uint8",
            all_touched=True,
        ).astype(bool)
        row_idx, col_idx = np.nonzero(mask)
        if row_idx.size == 0:
            raise RuntimeError(f"No candidate grid cells for {city_name}")

        cand_lon = lons[col_idx]
        cand_lat = lat_desc[row_idx]
        cand_key = _centroid_key(cand_lon, cand_lat, resolution)
        cand = pd.DataFrame({"grid_key": cand_key, "lon": cand_lon, "lat": cand_lat})
        cand = cand.join(
            centroid_lookup[["centroid_id", "city_code"]],
            on="grid_key",
            how="inner",
            rsuffix="_centroid",
        )
        if cand.empty:
            raise RuntimeError(f"No candidate cells found in centroid buffer for {city_name}")

        cells = shapely.box(
            cand["lon"].to_numpy() - resolution / 2.0,
            cand["lat"].to_numpy() - resolution / 2.0,
            cand["lon"].to_numpy() + resolution / 2.0,
            cand["lat"].to_numpy() + resolution / 2.0,
        )
        clipped = shapely.intersection(cells, city_geom)
        valid = (~shapely.is_empty(clipped)) & (shapely.area(clipped) > 0)
        if not np.any(valid):
            raise RuntimeError(f"No positive-area clipped cells for {city_name}")

        cand = cand.loc[valid].copy()
        cells = cells[valid]
        clipped = clipped[valid]

        cell_area_km2 = (
            gpd.GeoSeries(cells, crs="EPSG:4326").to_crs(CHINA_ALBERS).area.to_numpy()
            / 1_000_000.0
        )
        overlap_area_km2 = (
            gpd.GeoSeries(clipped, crs="EPSG:4326").to_crs(CHINA_ALBERS).area.to_numpy()
            / 1_000_000.0
        )
        positive = overlap_area_km2 > 0
        cand = cand.loc[positive].copy()
        clipped = clipped[positive]
        cell_area_km2 = cell_area_km2[positive]
        overlap_area_km2 = overlap_area_km2[positive]

        centroid_in_city = (cand["city_code"].astype(str).str.zfill(6) == city_code).astype(int)
        out = gpd.GeoDataFrame(
            {
                "centroid_id": cand["centroid_id"].astype(np.int64).to_numpy(),
                "lon": cand["lon"].astype(float).to_numpy(),
                "lat": cand["lat"].astype(float).to_numpy(),
                "city_code": city_code,
                "city_name": city_name,
                "province": province,
                "cell_area_km2": cell_area_km2,
                "overlap_area_km2": overlap_area_km2,
                "overlap_fraction": np.clip(overlap_area_km2 / cell_area_km2, 0, 1),
                "centroid_in_city": centroid_in_city.to_numpy(),
            },
            geometry=clipped,
            crs="EPSG:4326",
        )
        output_frames.append(out)

        city_area_km2 = (
            gpd.GeoSeries([city_geom], crs="EPSG:4326").to_crs(CHINA_ALBERS).area.iloc[0]
            / 1_000_000.0
        )
        overlap_area_sum = float(out["overlap_area_km2"].sum())
        qa_rows.append(
            {
                "city_code": city_code,
                "city_name": city_name,
                "province": province,
                "overlay_records": len(out),
                "centroid_in_city_records": int(out["centroid_in_city"].sum()),
                "centroid_outside_but_cell_intersects": int((out["centroid_in_city"] == 0).sum()),
                "boundary_area_km2": city_area_km2,
                "overlap_area_sum_km2": overlap_area_sum,
                "area_coverage_ratio": overlap_area_sum / city_area_km2
                if city_area_km2
                else np.nan,
            }
        )
        print(
            f"{city_name}: records={len(out)} outside_centroid="
            f"{int((out['centroid_in_city'] == 0).sum())}"
        )

    overlay = pd.concat(output_frames, ignore_index=True)
    overlay = gpd.GeoDataFrame(overlay, geometry="geometry", crs="EPSG:4326")
    overlay = overlay.sort_values(["city_code", "centroid_id"]).reset_index(drop=True)

    grid_cells_output.parent.mkdir(parents=True, exist_ok=True)
    if grid_cells_output.exists():
        grid_cells_output.unlink()
    pyogrio.write_dataframe(
        overlay,
        grid_cells_output,
        layer="city_grid_cells_52cities_0p01",
        driver="GPKG",
    )

    overlay_csv_output.parent.mkdir(parents=True, exist_ok=True)
    overlay.drop(columns="geometry").to_csv(overlay_csv_output, index=False, encoding="utf-8-sig")

    qa = pd.DataFrame(qa_rows)
    qa_output.parent.mkdir(parents=True, exist_ok=True)
    qa.to_csv(qa_output, index=False, encoding="utf-8-sig")

    min_ratio = qa["area_coverage_ratio"].min()
    if min_ratio < 0.999:
        raise RuntimeError(f"Grid overlay coverage ratio below tolerance: {min_ratio}")

    print(f"wrote {grid_cells_output} rows={len(overlay)}")
    print(f"wrote {overlay_csv_output} rows={len(overlay)}")
    print(f"wrote {qa_output} rows={len(qa)}")
    return overlay


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boundary", type=Path, default=DEFAULT_BOUNDARY)
    parser.add_argument("--centroids", type=Path, default=DEFAULT_CENTROIDS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--resolution",
        type=float,
        action="append",
        default=None,
        help="Grid resolution in degrees. Repeat for multiple grids.",
    )
    parser.add_argument("--buffer-km", type=float, default=100.0)
    parser.add_argument("--chunk-rows", type=int, default=50)
    parser.add_argument("--build-city-overlay", action="store_true")
    parser.add_argument("--grid-cells-output", type=Path, default=DEFAULT_CITY_GRID_CELLS)
    parser.add_argument("--overlay-csv-output", type=Path, default=DEFAULT_CITY_GRID_OVERLAY)
    parser.add_argument("--overlay-qa-output", type=Path, default=DEFAULT_OVERLAY_QA)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.build_city_overlay:
        build_city_grid_overlay(
            boundary_path=args.boundary,
            centroids_path=args.centroids,
            grid_cells_output=args.grid_cells_output,
            overlay_csv_output=args.overlay_csv_output,
            qa_output=args.overlay_qa_output,
            resolution=0.01,
        )
        return
    resolutions = args.resolution or [0.01]
    for resolution in resolutions:
        build_centroids(
            boundary_path=args.boundary,
            output_dir=args.output_dir,
            resolution=resolution,
            buffer_km=args.buffer_km,
            chunk_rows=args.chunk_rows,
        )


if __name__ == "__main__":
    main()
