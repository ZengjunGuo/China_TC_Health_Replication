"""Analyse local copies of the annual and scenario city tables."""

from pathlib import Path

import pandas as pd

from .metrics import risk_profile

_MEASURES = ("population_65plus", "exposed_65plus", "hospital_assets_cny",
             "hospital_loss_cny", "physicians")
_HISTORICAL = (
    "older_population_65plus_person_years_2015_2024",
    "exposed_65plus_person_years_ge17p2_2015_2024",
    "general_hospital_fixed_asset_rmb_2020_period_sum",
    "general_hospital_fixed_asset_potential_direct_loss_rmb_2020",
    "general_hospital_physician_person_years_2015_2024",
)
_SCENARIO = (
    "older_population_65plus_persons",
    "expected_annual_exposed_65plus_ge17p2_persons",
    "general_hospital_fixed_asset_rmb_2020",
    "expected_annual_hospital_asset_loss_rmb_2020",
    "general_hospital_physicians_2020",
)


def read_cities(path, *, tolerance=0.05):
    """Read a historical, paired scenario or individual climate model CSV.

    Aggregate ten-year quantities are converted to annual averages. Each
    scenario and each climate model has its own comparison group.
    """
    frame = pd.read_csv(Path(path), dtype={"city_code": str}, float_precision="round_trip")
    if frame.empty or not {"city_code", "city_name"}.issubset(frame):
        raise ValueError("Expected a TC Health city table with city_code and city_name.")
    groups = []
    if set(_HISTORICAL).issubset(frame):
        groups.append((frame, "historical", _HISTORICAL, 10))
    elif all(prefix + col in frame for col in _SCENARIO for prefix in ("baseline_", "midcentury_")):
        for period in ("baseline", "midcentury"):
            groups.append((frame, period, [period + "_" + col for col in _SCENARIO], 1))
    elif "climate_model" in frame and set(_SCENARIO).issubset(frame):
        for _, rows in frame.groupby("climate_model", dropna=False, sort=False):
            groups.append((rows, "midcentury", _SCENARIO, 1))
    else:
        raise ValueError("Select the city, scenario or climate model table.")
    results = []
    for rows, period, columns, divisor in groups:
        out = rows[["city_code", "city_name"]].copy()
        out["period"] = period
        if "climate_model" in rows:
            out["climate_model"] = rows["climate_model"]
        for key, source in zip(_MEASURES, columns):
            out[key] = pd.to_numeric(rows[source], errors="raise") / divisor
        results.append(risk_profile(out, tolerance=tolerance))
    return pd.concat(results, ignore_index=True)
