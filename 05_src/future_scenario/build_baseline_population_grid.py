#!/usr/bin/env python3
"""Build the canonical 0.1-degree WorldPop 2020 population baseline.

The existing 2020 table used a nearest-centroid assignment and has 5,899
city-grid relations.  The completed STORM catalogue uses the authoritative
5,904-relation / 5,228-cell axis.  This script starts from the original
WorldPop R2025A 1-km count rasters, aggregates them to the clipped 0.01-degree
city grid, and then applies the audited geometric 0.01-to-0.1 crosswalk.

Fine cells with tiny crosswalk coverage deficits are renormalised over their
available canonical parts.  This preserves every city's source total while
changing only the allocation of that sub-cell residual.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject


ROOT = Path(__file__).resolve().parents[2]
T9_DATA_ROOT = Path(
    os.environ.get(
        "CHINA_TC_HEALTH_T9_DATA",
        ROOT / "external_data/China_TC_Health_data",
    )
).expanduser()
WORLDPOP_DIR = ROOT / "01_raw/05_population/worldpop/r2025a_1km_chn_2015_2024"
FINE_GRID = ROOT / "03_clean/grids/city_grid_cells_52cities_0p01.gpkg"
CROSSWALK = (
    ROOT
    / "04_model/future_population/city_grid_intersection_weights_0p01_to_0p1.parquet"
)
CANONICAL_OVERLAY = (
    T9_DATA_ROOT
    / "04_model_future/grid/city_grid_cell_overlay_52cities_0p1.csv"
)
OLD_REFERENCE = (
    ROOT
    / "06_results/qa/reconstruction_20260710/"
    "worldpop_2020_population_0p1_mass_conserving.parquet"
)
OUT = (
    ROOT
    / "04_model/future_population/"
    "population_baseline_2020_city_grid_0p1.parquet"
)
CITY_OUT = (
    ROOT
    / "04_model/future_population/"
    "population_baseline_2020_city_totals.csv"
)
QA_DIR = ROOT / "06_results/qa/current/population_baseline_grid"
RUN_STAMP = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
LOG = ROOT / "08_logs/runs" / f"run_{RUN_STAMP}_worldpop2020_canonical.md"

YEAR = 2020
KINDS = ["pop", "t_65", "t_70", "t_75", "t_80", "t_85", "t_90"]
AGE65 = ["t_65", "t_70", "t_75", "t_80", "t_85", "t_90"]
AGE80 = ["t_80", "t_85", "t_90"]
EXPECTED_FINE = 423_445
EXPECTED_CROSSWALK = 509_804
EXPECTED_RELATIONS = 5_904
EXPECTED_CELLS = 5_228
EXPECTED_CITIES = 52


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_code(values: pd.Series) -> pd.Series:
    return (
        values.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(6)
    )


def raster_path(kind: str) -> Path:
    return WORLDPOP_DIR / f"chn_{kind}_{YEAR}_CN_1km_R2025A_UA_v1.tif"


def load_fine_grid() -> tuple[pd.DataFrame, dict[str, object]]:
    fine = pyogrio.read_dataframe(FINE_GRID, read_geometry=False)
    fine["city_code"] = normalize_code(fine["city_code"])
    if len(fine) != EXPECTED_FINE or fine["city_code"].nunique() != EXPECTED_CITIES:
        raise ValueError("Unexpected formal 0.01-degree city grid")
    if fine.duplicated(["city_code", "centroid_id"]).any():
        raise ValueError("Duplicate city-fine-grid key")
    lon_min = round(float(fine["lon"].min()), 2)
    lon_max = round(float(fine["lon"].max()), 2)
    lat_min = round(float(fine["lat"].min()), 2)
    lat_max = round(float(fine["lat"].max()), 2)
    target = {
        "width": int(round((lon_max - lon_min) / 0.01)) + 1,
        "height": int(round((lat_max - lat_min) / 0.01)) + 1,
        "transform": from_origin(lon_min - 0.005, lat_max + 0.005, 0.01, 0.01),
    }
    fine["_col"] = np.rint((fine["lon"].to_numpy(float) - lon_min) / 0.01).astype(
        "int64"
    )
    fine["_row"] = np.rint((lat_max - fine["lat"].to_numpy(float)) / 0.01).astype(
        "int64"
    )
    return fine, target


def aggregate_raster(path: Path, target: dict[str, object]) -> np.ndarray:
    destination = np.zeros(
        (int(target["height"]), int(target["width"])), dtype="float64"
    )
    with rasterio.open(path) as source_dataset:
        source = source_dataset.read(1, masked=False).astype("float64", copy=False)
        invalid = ~np.isfinite(source)
        if source_dataset.nodata is not None:
            invalid |= source == source_dataset.nodata
        source = np.where(invalid, 0.0, source)
        reproject(
            source=source,
            destination=destination,
            src_transform=source_dataset.transform,
            src_crs=source_dataset.crs,
            src_nodata=None,
            dst_transform=target["transform"],
            dst_crs="EPSG:4326",
            dst_nodata=0.0,
            resampling=Resampling.sum,
        )
    destination[~np.isfinite(destination)] = 0.0
    destination[destination < 0] = 0.0
    return destination


def add_check(rows: list[dict], check: str, observed, expected, passed: bool) -> None:
    rows.append(
        {
            "check": check,
            "observed": observed,
            "expected_or_tolerance": expected,
            "passed": bool(passed),
        }
    )


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)

    fine, target = load_fine_grid()
    grids = {}
    source_hashes = {}
    for kind in KINDS:
        path = raster_path(kind)
        if not path.exists():
            raise FileNotFoundError(path)
        print(f"reading {path.name}", flush=True)
        grids[kind] = aggregate_raster(path, target)
        source_hashes[kind] = sha256(path)

    rows = fine["_row"].to_numpy("int64")
    cols = fine["_col"].to_numpy("int64")
    overlap = fine["overlap_fraction"].to_numpy(float)
    fine_values = fine[["city_code", "centroid_id"]].rename(
        columns={"centroid_id": "fine_centroid_id"}
    )
    fine_values["pop_total_2020"] = grids["pop"][rows, cols] * overlap
    fine_values["pop_65plus_2020"] = (
        sum(grids[kind][rows, cols] for kind in AGE65) * overlap
    )
    fine_values["pop_80plus_2020"] = (
        sum(grids[kind][rows, cols] for kind in AGE80) * overlap
    )
    population_columns = ["pop_total_2020", "pop_65plus_2020", "pop_80plus_2020"]
    if not np.isfinite(fine_values[population_columns]).all().all():
        raise ValueError("Non-finite fine-grid population")
    if (fine_values[population_columns] < 0).any().any():
        raise ValueError("Negative fine-grid population")
    if (fine_values["pop_65plus_2020"] > fine_values["pop_total_2020"] + 1e-6).any():
        raise ValueError("Fine-grid 65+ population exceeds total population")

    crosswalk = pd.read_parquet(CROSSWALK)
    crosswalk["city_code"] = normalize_code(crosswalk["city_code"])
    if len(crosswalk) != EXPECTED_CROSSWALK:
        raise ValueError("Unexpected crosswalk row count")
    crosswalk = crosswalk.merge(
        fine_values,
        on=["city_code", "fine_centroid_id"],
        how="left",
        validate="many_to_one",
    )
    if crosswalk[population_columns].isna().any().any():
        raise ValueError("Crosswalk contains an unmatched fine-grid key")
    key = ["city_code", "fine_centroid_id"]
    crosswalk["cross_weight_sum"] = crosswalk.groupby(key)["cross_weight"].transform("sum")
    if (crosswalk["cross_weight_sum"] <= 0).any():
        raise ValueError("Fine-grid key has no positive canonical crosswalk weight")
    crosswalk["normalised_cross_weight"] = (
        crosswalk["cross_weight"] / crosswalk["cross_weight_sum"]
    )
    fine_coverage = crosswalk.drop_duplicates(key)[
        [*key, "cross_weight_sum", *population_columns]
    ].copy()
    fine_coverage["uncovered_fraction_before_normalisation"] = np.clip(
        1.0 - fine_coverage["cross_weight_sum"], 0.0, 1.0
    )
    redistributed_population = {
        column: float(
            (
                fine_coverage[column]
                * fine_coverage["uncovered_fraction_before_normalisation"]
            ).sum()
        )
        for column in population_columns
    }
    for column in population_columns:
        crosswalk[f"_{column}"] = (
            crosswalk[column] * crosswalk["normalised_cross_weight"]
        )

    coarse = (
        crosswalk.groupby(["city_code", "canonical_centroid_id"], as_index=False)[
            [f"_{column}" for column in population_columns]
        ]
        .sum()
        .rename(
            columns={
                "canonical_centroid_id": "centroid_id",
                **{f"_{column}": column for column in population_columns},
            }
        )
    )
    overlay = pd.read_csv(CANONICAL_OVERLAY, dtype={"city_code": "string"})
    overlay["city_code"] = normalize_code(overlay["city_code"])
    if (
        len(overlay) != EXPECTED_RELATIONS
        or overlay["centroid_id"].nunique() != EXPECTED_CELLS
        or overlay["city_code"].nunique() != EXPECTED_CITIES
        or overlay.duplicated(["city_code", "centroid_id"]).any()
    ):
        raise ValueError("Unexpected canonical 0.1-degree overlay")
    output = overlay.merge(
        coarse,
        on=["city_code", "centroid_id"],
        how="left",
        validate="one_to_one",
    )
    output[population_columns] = output[population_columns].fillna(0.0)
    output["age_share_65_2020"] = np.divide(
        output["pop_65plus_2020"],
        output["pop_total_2020"],
        out=np.zeros(len(output), dtype=float),
        where=output["pop_total_2020"].to_numpy(float) > 0,
    )
    output["age_share_80_2020"] = np.divide(
        output["pop_80plus_2020"],
        output["pop_total_2020"],
        out=np.zeros(len(output), dtype=float),
        where=output["pop_total_2020"].to_numpy(float) > 0,
    )

    city = output.groupby(["city_code", "city_name", "province"], as_index=False)[
        population_columns
    ].sum()
    city["age_share_65_2020"] = city["pop_65plus_2020"] / city["pop_total_2020"]
    city["age_share_80_2020"] = city["pop_80plus_2020"] / city["pop_total_2020"]

    comparison = None
    if os.environ.get("CHINA_TC_HEALTH_LEGACY_QA") == "1":
        old = pd.read_parquet(OLD_REFERENCE)
        old["city_code"] = normalize_code(old["city_code"])
        old_city = old.groupby("city_code", as_index=False)[population_columns].sum()
        comparison = city.merge(
            old_city, on="city_code", suffixes=("_canonical", "_legacy")
        )
        for column in population_columns:
            comparison[f"difference_{column}"] = (
                comparison[f"{column}_canonical"] - comparison[f"{column}_legacy"]
            )
            comparison[f"relative_difference_{column}"] = (
                comparison[f"difference_{column}"] / comparison[f"{column}_legacy"]
            )

    fine_total = fine_values[population_columns].sum()
    coarse_total = output[population_columns].sum()
    relative_mass_error = ((coarse_total - fine_total).abs() / fine_total).max()
    fine_city_total = fine_values.groupby("city_code")[population_columns].sum()
    coarse_city_total = output.groupby("city_code")[population_columns].sum()
    city_mass_error = float(
        np.max(
            np.abs(coarse_city_total.to_numpy() - fine_city_total.loc[coarse_city_total.index].to_numpy())
            / np.maximum(np.abs(fine_city_total.loc[coarse_city_total.index].to_numpy()), 1.0)
        )
    )
    checks: list[dict] = []
    add_check(checks, "fine_rows", len(fine), EXPECTED_FINE, len(fine) == EXPECTED_FINE)
    add_check(
        checks,
        "crosswalk_rows",
        len(crosswalk),
        EXPECTED_CROSSWALK,
        len(crosswalk) == EXPECTED_CROSSWALK,
    )
    add_check(
        checks,
        "crosswalk_unique_fine_keys",
        len(fine_coverage),
        EXPECTED_FINE,
        len(fine_coverage) == EXPECTED_FINE,
    )
    add_check(
        checks,
        "canonical_rows",
        len(output),
        EXPECTED_RELATIONS,
        len(output) == EXPECTED_RELATIONS,
    )
    add_check(
        checks,
        "canonical_unique_cells",
        output["centroid_id"].nunique(),
        EXPECTED_CELLS,
        output["centroid_id"].nunique() == EXPECTED_CELLS,
    )
    add_check(
        checks,
        "city_count",
        output["city_code"].nunique(),
        EXPECTED_CITIES,
        output["city_code"].nunique() == EXPECTED_CITIES,
    )
    add_check(
        checks,
        "duplicate_city_centroid_keys",
        int(output.duplicated(["city_code", "centroid_id"]).sum()),
        0,
        not output.duplicated(["city_code", "centroid_id"]).any(),
    )
    add_check(
        checks,
        "maximum_relative_mass_error",
        float(relative_mass_error),
        "<1e-12",
        relative_mass_error < 1e-12,
    )
    add_check(
        checks,
        "maximum_city_relative_mass_error",
        city_mass_error,
        "<1e-12",
        city_mass_error < 1e-12,
    )
    redistributed_fraction = max(
        redistributed_population[column] / max(float(fine_total[column]), 1.0)
        for column in population_columns
    )
    add_check(
        checks,
        "maximum_redistributed_population_fraction",
        redistributed_fraction,
        "<1e-6",
        redistributed_fraction < 1e-6,
    )
    add_check(
        checks,
        "negative_population_count",
        int((output[population_columns] < 0).sum().sum()),
        0,
        not (output[population_columns] < 0).any().any(),
    )
    add_check(
        checks,
        "age65_exceeds_total_count",
        int((output["pop_65plus_2020"] > output["pop_total_2020"] + 1e-6).sum()),
        0,
        not (output["pop_65plus_2020"] > output["pop_total_2020"] + 1e-6).any(),
    )
    add_check(
        checks,
        "age80_exceeds_age65_count",
        int((output["pop_80plus_2020"] > output["pop_65plus_2020"] + 1e-6).sum()),
        0,
        not (output["pop_80plus_2020"] > output["pop_65plus_2020"] + 1e-6).any(),
    )
    qa = pd.DataFrame(checks)
    if not qa["passed"].all():
        raise RuntimeError(f"QA failed:\n{qa.loc[~qa.passed].to_string(index=False)}")

    output.to_parquet(OUT, index=False)
    city.sort_values("city_code").to_csv(CITY_OUT, index=False, encoding="utf-8-sig")
    qa.to_csv(QA_DIR / "qa_checks.csv", index=False, encoding="utf-8-sig")
    if comparison is not None:
        comparison.to_csv(
            QA_DIR / "canonical_vs_legacy_city_totals.csv",
            index=False,
            encoding="utf-8-sig",
        )
    summary = {
        "qa_pass": True,
        "checks_passed": int(qa["passed"].sum()),
        "checks_total": int(len(qa)),
        "output": str(OUT),
        "output_sha256": sha256(OUT),
        "crosswalk_sha256": sha256(CROSSWALK),
        "worldpop_source_sha256": source_hashes,
        "rows": len(output),
        "unique_cells": int(output["centroid_id"].nunique()),
        "cities": int(output["city_code"].nunique()),
        "population_total_2020": float(output["pop_total_2020"].sum()),
        "population_65plus_2020": float(output["pop_65plus_2020"].sum()),
        "population_80plus_2020": float(output["pop_80plus_2020"].sum()),
        "maximum_crosswalk_weight_renormalisation": float(
            np.max(np.abs(1.0 - crosswalk["cross_weight_sum"]))
        ),
        "maximum_relative_mass_error": float(relative_mass_error),
        "maximum_city_relative_mass_error": city_mass_error,
        "redistributed_population_before_normalisation": redistributed_population,
        "maximum_redistributed_population_fraction": redistributed_fraction,
    }
    with (QA_DIR / "qa_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    LOG.write_text(
        "# WorldPop 2020正式STORM格网重建（2026-07-12）\n\n"
        f"- 输出：`{OUT}`\n"
        f"- 结构：{len(output):,}个城市—格点关系、"
        f"{output['centroid_id'].nunique():,}个唯一格点、"
        f"{output['city_code'].nunique()}个城市。\n"
        f"- 52城总人口：{output['pop_total_2020'].sum()/1e4:,.2f}万人。\n"
        f"- 52城65岁及以上人口：{output['pop_65plus_2020'].sum()/1e4:,.2f}万人。\n"
        f"- 52城80岁及以上人口：{output['pop_80plus_2020'].sum()/1e4:,.2f}万人。\n"
        f"- 质量检查：{int(qa['passed'].sum())}/{len(qa)}通过。\n"
        "- 说明：源人口先按求和方式聚合到0.01度城市格元，再经真实几何交叉权重拆分到正式0.1度STORM格网；"
        "对极小的交叉覆盖尾差在同一细格元的既有正式格点之间归一化，逐城市人口守恒。\n",
        encoding="utf-8",
    )
    print(f"QA {int(qa['passed'].sum())}/{len(qa)} passed", flush=True)
    print(f"output: {OUT}", flush=True)


if __name__ == "__main__":
    main()
