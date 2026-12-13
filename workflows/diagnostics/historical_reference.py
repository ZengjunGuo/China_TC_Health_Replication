#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the historical diagnostic reference using the original 1% sensitivity band.

The five-category city profiles use a 5% band in pipeline/common/lq.py.
This comparison file is only an intermediate check on continuous measures."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "04_model/exposure_population_cma_h08_1h_rmw/elderly_population_exposure_city_year_2015_2024.csv"
IMP = ROOT / "04_model/impact/health_assets_cma_h08_1h_rmw_constant2020/general_hospital_fixed_asset_impact_city_year_2015_2024_rmb_2020.csv"
ML = ROOT / "04_model/mismatch/city_period_mismatch_diagnostic_cma_h08_1h_constant2020.csv"
OUT = ROOT / "04_model/mismatch/city_period_mismatch_diagnostic_cma_h08_1h_rmw_constant2020.csv"
LO, HI = 0.99, 1.01   # Reference diagnostic only.


def classify(D, S, R):
    """Classify the optional historical reference with its original 1% band."""
    if not (D > HI):                       # Demand stays within or below the reference range.
        return "non_prominent"
    if pd.isna(S) or S >= LO:              # Supply is sufficient or undefined.
        return "pressure_supported"
    return "compound_mismatch" if R > HI else "single_pressure_supply_constraint"


def main():
    base = pd.read_csv(ML, dtype={"city_code": str})[
        ["city_code", "city_name", "province", "pop65_period",
         "asset_rmb_2020_period", "physicians_period"]]
    e = pd.read_csv(EXP, dtype={"city_code": str})
    exp = (e.groupby("city_code", as_index=False)["pop_65plus_any_event_exposed_ge_17p2"].sum()
           .rename(columns={"pop_65plus_any_event_exposed_ge_17p2": "exposed65_period"}))
    im = pd.read_csv(IMP, dtype={"city_code": str})
    loss = (im.groupby("city_code", as_index=False)["general_hospital_fixed_asset_modeled_annual_event_loss_rmb_2020"].sum()
            .rename(columns={"general_hospital_fixed_asset_modeled_annual_event_loss_rmb_2020": "loss_rmb_2020_period"}))
    d = base.merge(exp, on="city_code", how="left").merge(loss, on="city_code", how="left")
    d[["exposed65_period", "loss_rmb_2020_period"]] = d[["exposed65_period", "loss_rmb_2020_period"]].fillna(0.0)

    for col, sh in [("pop65_period", "pop65_share"), ("exposed65_period", "exposed65_share"),
                    ("asset_rmb_2020_period", "asset_share"), ("loss_rmb_2020_period", "loss_share"),
                    ("physicians_period", "physician_share")]:
        d[sh] = d[col] / d[col].sum()
    d["D_ratio"] = np.where(d.pop65_share > 0, d.exposed65_share / d.pop65_share, 0.0)
    d["R_ratio"] = np.where(d.asset_share > 0, d.loss_share / d.asset_share, 0.0)
    d["S_ratio"] = np.where(d.exposed65_share > 0, d.physician_share / d.exposed65_share, np.nan)
    d["loss_rate_period"] = np.where(d.asset_rmb_2020_period > 0, d.loss_rmb_2020_period / d.asset_rmb_2020_period, 0.0)
    d["demand_pressure_flag"] = d.D_ratio > HI
    d["loss_pressure_flag"] = d.R_ratio > HI
    d["supply_constraint_flag"] = d.S_ratio < LO
    d["period_mismatch_class"] = [classify(r.D_ratio, r.S_ratio, r.R_ratio) for r in d.itertuples()]

    d.to_csv(OUT, index=False, encoding="utf-8-sig")
    print("分型分布:\n", d.period_mismatch_class.value_counts().to_string())
    print("→", OUT)


if __name__ == "__main__":
    main()
