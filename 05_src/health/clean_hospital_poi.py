#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = PROJECT_ROOT / "01_raw" / "04_health" / "hospital_poi" / "general_hospitals_2020.csv"
OUT_CSV = PROJECT_ROOT / "03_clean" / "health" / "hospital_poi_general_2020.csv"
OUT_GPKG = PROJECT_ROOT / "03_clean" / "health" / "hospital_poi_general_2020.gpkg"

NON_TARGET_PATTERNS = [
    "社区",
    "卫生院",
    "卫生室",
    "卫生所",
    "卫生服务站",
    "社区卫生",
    "门诊",
    "诊所",
    "医务室",
    "服务中心",
    "中医",
    "中西医",
    "妇幼",
    "妇产",
    "儿童",
    "口腔",
    "肿瘤",
    "精神",
    "眼科",
    "耳鼻喉",
    "皮肤",
    "整形",
    "美容",
    "康复",
    "老年",
    "胸科",
    "骨科",
    "保健院",
    "保健所",
    "疗养院",
    "护理院",
    "疾控",
    "急救",
    "血站",
    "专科",
    "庄稼",
]


def normalize_text(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip()


def main() -> None:
    df = pd.read_csv(RAW_CSV)
    df["name"] = normalize_text(df["name"])
    df["typename"] = normalize_text(df["typename"])
    df["cityname"] = normalize_text(df["cityname"])
    df["pname"] = normalize_text(df["pname"])
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["name_norm"] = df["name"].str.replace(r"\s+", "", regex=True)

    df["duplicate_id_flag"] = df.duplicated(subset=["id"], keep=False)
    df["duplicate_xy_flag"] = df.duplicated(subset=["lon", "lat"], keep=False)
    df["duplicate_name_xy_flag"] = df.duplicated(subset=["name_norm", "lon", "lat"], keep=False)
    df["missing_coord_flag"] = df["lon"].isna() | df["lat"].isna()

    non_target_regex = "|".join(NON_TARGET_PATTERNS)
    df["suspected_non_target_flag"] = (
        df["name_norm"].str.contains(non_target_regex, regex=True)
        | df["typename"].str.contains(non_target_regex, regex=True)
    )
    df["contains_hospital_keyword"] = df["name_norm"].str.contains("医院", regex=False)
    df["contains_general_hospital_tag"] = (
        df["typename"].str.contains("综合医院", regex=False)
        | df["小类"].fillna("").astype(str).str.contains("综合医院", regex=False)
    )

    df["general_hospital_candidate_flag"] = (
        df["contains_hospital_keyword"]
        & df["contains_general_hospital_tag"]
        & ~df["suspected_non_target_flag"]
        & ~df["missing_coord_flag"]
    )

    candidate = df[df["general_hospital_candidate_flag"]].copy()
    candidate = candidate.sort_values(
        by=[
            "duplicate_name_xy_flag",
            "duplicate_xy_flag",
            "duplicate_id_flag",
            "cityname",
            "name_norm",
        ]
    )
    candidate = candidate.drop_duplicates(subset=["id"], keep="first")
    candidate = candidate.drop_duplicates(subset=["name_norm", "lon", "lat"], keep="first")
    candidate["geometry"] = [Point(xy) for xy in zip(candidate["lon"], candidate["lat"])]

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_cols = [
        "id",
        "name",
        "name_norm",
        "cityname",
        "pname",
        "adcode",
        "address",
        "tel",
        "typename",
        "typecode",
        "大类",
        "中类",
        "小类",
        "lon",
        "lat",
        "duplicate_id_flag",
        "duplicate_xy_flag",
        "duplicate_name_xy_flag",
        "missing_coord_flag",
        "suspected_non_target_flag",
        "contains_hospital_keyword",
        "contains_general_hospital_tag",
        "general_hospital_candidate_flag",
    ]
    candidate[out_cols].to_csv(OUT_CSV, index=False)

    gdf = gpd.GeoDataFrame(candidate[out_cols + ["geometry"]], geometry="geometry", crs="EPSG:4326")
    gdf.to_file(OUT_GPKG, driver="GPKG")
    print(f"wrote {OUT_CSV}")
    print(f"wrote {OUT_GPKG}")
    print(f"candidate_rows={len(candidate)}")


if __name__ == "__main__":
    main()
