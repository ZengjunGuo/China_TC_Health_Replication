"""Stable mapping from the 52 study cities to three marine economic circles."""

from __future__ import annotations

import pandas as pd


REGION_ORDER = ("北部海洋经济圈", "东部海洋经济圈", "南部海洋经济圈")

PROVINCE_TO_MARINE_CIRCLE = {
    "辽宁省": "北部海洋经济圈",
    "河北省": "北部海洋经济圈",
    "天津市": "北部海洋经济圈",
    "山东省": "北部海洋经济圈",
    "江苏省": "东部海洋经济圈",
    "上海市": "东部海洋经济圈",
    "浙江省": "东部海洋经济圈",
    "福建省": "南部海洋经济圈",
    "广东省": "南部海洋经济圈",
    "广西壮族自治区": "南部海洋经济圈",
    "海南省": "南部海洋经济圈",
}


def marine_circle_from_province(province: str) -> str:
    try:
        return PROVINCE_TO_MARINE_CIRCLE[str(province)]
    except KeyError as error:
        raise ValueError(f"No marine-circle mapping for province: {province}") from error


def city_region_table(city_sample: pd.DataFrame) -> pd.DataFrame:
    """Return one independently defined region row for each included city."""
    out = city_sample.loc[
        city_sample["sample_included"].eq(1), ["city_code", "city_name", "province"]
    ].copy()
    out["city_code"] = out["city_code"].astype("string").str.zfill(6)
    out["macro_region"] = out["province"].map(PROVINCE_TO_MARINE_CIRCLE)
    if len(out) != 52 or out["city_code"].nunique() != 52:
        raise ValueError("Study-city region table must contain 52 unique cities")
    if out["macro_region"].isna().any():
        missing = out.loc[out["macro_region"].isna(), "province"].unique().tolist()
        raise ValueError(f"Missing marine-circle mapping: {missing}")
    return out
