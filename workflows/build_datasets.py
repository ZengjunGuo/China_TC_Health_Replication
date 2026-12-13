"""Build the English API tables and check all profiles against their source rows."""
from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tc_health import risk_profile

DATA = ROOT / "data"
FIG = DATA / "figures"
LABELS = {"低影响型": "low_pressure", "供给支撑型": "supported", "复合承压型": "compound",
          "人群暴露主导型": "exposure", "医院资产损失承压型": "asset_loss"}
PROVINCES = {"天津市": "Tianjin", "河北省": "Hebei", "辽宁省": "Liaoning", "上海市": "Shanghai",
             "江苏省": "Jiangsu", "浙江省": "Zhejiang", "福建省": "Fujian", "山东省": "Shandong",
             "广东省": "Guangdong", "广西壮族自治区": "Guangxi", "海南省": "Hainan"}
HISTORY = [
    "older_population_65plus_person_years_2015_2024",
    "exposed_65plus_person_years_ge17p2_2015_2024",
    "general_hospital_fixed_asset_rmb_2020_period_sum",
    "general_hospital_fixed_asset_potential_direct_loss_rmb_2020",
    "general_hospital_physician_person_years_2015_2024",
]
SCENARIO = [
    "older_population_65plus_persons", "expected_annual_exposed_65plus_ge17p2_persons",
    "general_hospital_fixed_asset_rmb_2020", "expected_annual_hospital_asset_loss_rmb_2020",
    "general_hospital_physicians_2020",
]
COLUMNS = ["population_65plus", "exposed_65plus", "hospital_assets_cny",
           "hospital_loss_cny", "physicians"]


def read(path):
    return pd.read_csv(path, dtype={"city_code": str}, float_precision="round_trip")


def profile(raw, period, prefix="", model=None):
    src = raw.sort_values("city_code").reset_index(drop=True)
    names = read(ROOT / "workflows/city_names.csv").set_index("city_code")
    result = src[["city_code"]].copy()
    result["city"] = src.city_code.map(names.city)
    result["province"] = src.province.map(PROVINCES)
    result["period"] = period
    if model:
        result["climate_model"] = model
    if len(result) != 52 or result.isna().any().any():
        raise ValueError("Incomplete city coverage")
    historical = period == "historical"
    for key, column in zip(COLUMNS, HISTORY if historical else SCENARIO):
        result[key] = src[prefix + column] / (10 if historical else 1)
    result = risk_profile(result)
    for key, field in (("exposure", "exposure"), ("loss", "loss"), ("support", "physician_support")):
        np.testing.assert_allclose(result[key + "_lq"], src[prefix + field + "_location_quotient"],
                                   rtol=1e-10, atol=1e-12, equal_nan=True)
    np.testing.assert_array_equal(result.profile, src[prefix + "matching_type"].map(LABELS))
    return result


def build():
    hist = read(FIG / "city_profiles/city_pressure_and_supply.csv")
    maps = read(FIG / "scenarios/city_typology.csv")
    models = read(FIG / "scenarios/city_typology_by_climate_model.csv")
    yield "cities", pd.concat([profile(hist, "historical"), profile(maps, "baseline", "baseline_"),
                               profile(maps, "midcentury", "midcentury_")], ignore_index=True)
    yield "models", pd.concat([profile(g, "midcentury", model=m)
                               for m, g in models.groupby("climate_model")], ignore_index=True)
    annual = read(DATA / "analysis/historical/study_area_annual_impacts.csv")
    wind = read(FIG / "annual/annual_tc_medical_risk_2015_2024.csv")
    fields = {"year": "year", "tc_event_count": "catalogue_events",
              SCENARIO[0]: COLUMNS[0], "exposed_65plus_ge17p2_persons": COLUMNS[1],
              "older_population_80plus_persons": "population_80plus",
              "exposed_80plus_ge17p2_persons": "exposed_80plus",
              SCENARIO[2]: COLUMNS[2], HISTORY[3]: COLUMNS[3]}
    yield "annual", annual[list(fields)].rename(columns=fields).merge(
        wind[["year", "tc_event_count", "affected_city_count"]].rename(
            columns={"tc_event_count": "wind_events", "affected_city_count": "affected_cities"}),
        on="year", validate="one_to_one")
    levels = []
    for path, metric in (("exposure", "exposed_65plus"), ("loss", "hospital_loss_cny")):
        curve = read(FIG / f"scenarios/return_period_{path}.csv")
        curve.insert(0, "metric", metric)
        levels.append(curve)
    yield "return_periods", pd.concat(levels, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare without writing any files")
    args = parser.parse_args()
    for table, frame in build():
        path = DATA / f"{table}.csv"
        if args.check:
            pd.testing.assert_frame_equal(read(path), frame, rtol=1e-11, atol=1e-12)
        else:
            frame.to_csv(path, index=False)
        print(table, len(frame))
