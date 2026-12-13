"""Reconstruct Table 3 and check the supply, loss and exposure data across figures.

The optional --model-root check starts from city totals and national table 2-1-2.
The portable checks use derived city results and never need yearbook scans.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PIPELINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE))
from common.lq import add_two_stage_diagnostic  # noqa: E402

ROOT = PIPELINE.parents[1]
YEARS = list(range(2015, 2025))
KEY = ["city_code", "year"]
P = "general_hospital_physician_person_years_2015_2024"
A = "general_hospital_fixed_asset_rmb_2020_period_sum"
L = "general_hospital_fixed_asset_potential_direct_loss_rmb_2020"
E = "exposed_65plus_person_years_ge17p2_2015_2024"
N = "older_population_65plus_person_years_2015_2024"
TYPES = ["低影响型", "人群暴露主导型", "供给支撑型", "复合承压型"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def same(left, right, field):
    if isinstance(left, pd.Series) and isinstance(right, pd.Series):
        require(left.index.equals(right.index), f"{field}: mismatched keys")
    np.testing.assert_allclose(left, right, rtol=1e-10, atol=1e-12,
                               equal_nan=True, err_msg=field)


def read(path, key="city_code"):
    df = pd.read_csv(path, dtype={"city_code": str}, float_precision="round_trip")
    if key == KEY and "data_year" in df:
        df = df.rename(columns={"data_year": "year"})
    return df.set_index(key, verify_integrity=True).sort_index()


def share(x):
    require(np.isfinite(x).all() and (x >= 0).all() and x.sum() > 0, f"Bad values in {x.name}")
    return x / x.sum()


def table3(city):
    require(len(city) == 52 and city.index.is_unique and city.index.notna().all(),
            "Expected 52 unique cities")
    ratios = {}
    for col, field in ((N, "pop65"), (E, "exposed65"), (A, "asset"),
                       (L, "loss"), (P, "physician")):
        ratios[field] = share(city[col])
        same(city[field + "_share"], ratios[field], field)
    require((city[[N, A, P]] > 0).all().all(), "Invalid population, asset or physician base")
    lq = pd.DataFrame({
        "D_ratio": ratios["exposed65"] / ratios["pop65"],
        "R_ratio": ratios["loss"] / ratios["asset"],
        "S_ratio": ratios["physician"] / ratios["exposed65"].replace(0, np.nan),
    })
    for key, field in zip(lq, ("exposure", "loss", "physician_support")):
        same(city[field + "_location_quotient"], lq[key], field)
    same(city.support_colour, lq.S_ratio.clip(upper=2), "Figure 6b colour")
    same(city.loss_100m_rmb_2020, city[L] / 1e8, "Figure 6b bubble size")
    diag = add_two_stage_diagnostic(lq, 0.05)
    for col, expected in (("pressure_profile", diag.pressure_profile),
                          ("physician_support_location_quotient_state", diag.S_state),
                          ("core_compound_mismatch", diag.core_compound_mismatch)):
        require(city[col].equals(expected), col)
    demand, loss = diag.D_state.eq("偏高"), diag.R_state.eq("偏高")
    require(not (diag.S_state.eq("不适用") & (demand | loss)).any(),
            "An affected city has undefined physician support")
    labels = np.select([~(demand | loss), ~diag.S_state.eq("受限"), demand & loss, demand],
                       [TYPES[0], TYPES[2], TYPES[3], TYPES[1]], "医院资产损失承压型")
    require(city.matching_type.eq(labels).all(), "Figure 6a types differ from recomputed types")
    groups = city.groupby("matching_type")
    summary = groups[["exposed65_share", "loss_share", "physician_share"]].sum()
    summary.insert(0, "cities", groups.size())
    require(set(summary.index) == set(TYPES), "Unexpected types in this release")
    return summary.loc[TYPES]


def check_figures(release):
    for figure, name in [(5, "fig05b_city_period_loss_rate_2015_2024.csv"),
                         (6, "city_pressure_and_supply.csv")]:
        folder = release / "figures" / {5: "loss_rates", 6: "city_profiles"}[figure]
        source = folder / name
        sums = folder / "SHA256SUMS.txt"
        require(not any(p.is_symlink() for p in (source, folder, sums)), "Linked figure input")
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        require(sums.read_text().strip() == f"{digest}  {name}", f"Figure {figure} digest")
    city = read(release / "figures/city_profiles/city_pressure_and_supply.csv")
    summary = table3(city)
    require(summary.cities.tolist() == [22, 13, 7, 10], "Historical counts changed")
    same((100 * summary.physician_share).round(1), [42.4, 25.1, 19.8, 12.8], "Table 3")
    annual = read(release / "figures/annual/annual_tc_medical_risk_2015_2024.csv", "year")
    require(annual.index.tolist() == YEARS, "Missing year")
    for key, col in (("pop65_total", N), ("pop65_exposed", E), ("loss_rmb_2020", L)):
        same(annual[key].sum(), city[col].sum(), key)
    loss = read(release / "figures/loss_rates/fig05b_city_period_loss_rate_2015_2024.csv")
    same(loss.asset_stock_sum_rmb_2020, city[A], "Figure 5 asset base")
    same(loss.potential_loss_sum_rmb_2020, city[L], "Figure 5 loss")
    same(loss.potential_loss_sum_100m_rmb_2020, city[L] / 1e8, "Figure 5 units")
    rate = city[L] / city[A]
    same(loss.period_loss_rate, rate, "period loss rate")
    same(loss.period_loss_rate_percent, rate * 100, "period loss percent")
    same(loss.period_loss_rate_rank, rate.rank(method="min", ascending=False), "rank")
    require(loss.n_years.eq(len(YEARS)).all(), "Wrong period")
    maps = read(release / "figures/scenarios/city_typology.csv")
    require(maps.index.equals(city.index), "Figure 7 cities")
    supply = maps.baseline_general_hospital_physicians_2020
    same(supply, maps.midcentury_general_hospital_physicians_2020, "fixed supply")
    same(supply.sum(), 342026.2975133447, "2020 total")
    same(city[P].sum(), 3321052.5841978076, "2015-2024 physician-years")
    models = read(release / "figures/scenarios/city_typology_by_climate_model.csv",
                  ["climate_model", "city_code"])
    require(len(models) == 208, "Expected 4 x 52 climate-model records")
    for model, group in models.groupby(level=0):
        same(group.general_hospital_physicians_2020.droplevel(0), supply, model)
    return city, annual, supply, summary


def check_package(release, city, annual, supply):
    data = release / "analysis"
    source = data / "historical/city_period_impacts_and_diagnostics.csv"
    raw = read(source)
    pd.testing.assert_frame_equal(raw, city[raw.columns], rtol=1e-10, atol=1e-12)
    qa = read(release / "figures/loss_rates/qa_fig05b_city_period_loss_rate_2015_2024.csv", "check")
    require(qa.at["source_sha256", "value"] == hashlib.sha256(source.read_bytes()).hexdigest(),
            "Figure 5 input digest")
    year = read(data / "historical/study_area_annual_impacts.csv", "year")
    same(annual.loss_rmb_2020, year[L], "annual loss")
    same(annual.loss_rate_percent, year[L] / year.general_hospital_fixed_asset_rmb_2020 * 100,
         "annual loss rate")
    same(annual.pop65_exposed, year.exposed_65plus_ge17p2_persons, "annual exposure")
    same(annual.pop65_total, year.older_population_65plus_persons, "annual population")
    resources = read(data / "inputs/hospital_resources_2020_city.csv")
    same(supply, resources.general_hospital_physicians_2020, "Figure 7 resources")
    grid = read(data / "robustness/historical_grid_resolution_sensitivity.csv")
    same(grid.grid_0p01_physician_support_location_quotient,
         city.physician_support_location_quotient, "fine-grid support")
    for scale, field in (("0p01", "p01_support"), ("0p1", "p1_support")):
        lq = grid["grid_" + scale + "_physician_support_location_quotient"]
        require(lq.index[lq.isna()].tolist() == ["211100"] and not np.isinf(lq).any()
                and grid.at["211100", field] == "不适用", "Zero-exposure convention")


def check_inputs(root, city, supply):
    """Independent arithmetic from the reviewed panel, with no intermediate imputation."""
    directory = root / "03_clean"
    panel = read(directory / "city_panel/health_supply_2015_2024.csv", KEY)
    expected = pd.MultiIndex.from_product([city.index, YEARS], names=KEY)
    require(panel.index.equals(expected), "Wrong city-year panel")
    for key, values in [(("330400", 2018), (23050, 12340)), (("460200", 2024), (4410, 3911))]:
        require(tuple(panel.loc[key, ["beds", "physicians"]]) == values, f"Source check {key}")
    national = directory / "health_yearbook/national/national_personnel_by_institution_2015_2024.csv"
    rows = pd.read_csv(national)
    require(rows.source_table_id.eq("2-1-2").all() and
            rows.yearbook_year.eq(rows.data_year + 1).all(), "Source or year mismatch")
    counts = rows.pivot(index="data_year", columns="institution_type",
                        values="licensed_assistant_physicians")
    require(counts.index.tolist() == YEARS and
            ((counts.total >= counts.hospital) & (counts.hospital >= counts.general_hospital)
             & (counts.general_hospital > 0)).all(), "Institution totals")
    ratio = counts.general_hospital / counts.total
    weight = panel.index.get_level_values("year").map(ratio)
    predicted = panel.physicians * weight.to_numpy()
    h13 = read(directory / "city_panel/general_hospital_supply_asset_2015_2024.csv", KEY)
    same(h13.physician_conversion_share, weight, "H13 denominator")
    same(h13.general_hospital_physicians_est, predicted, "H13 physicians")
    master = read(root / "04_model/mismatch/historical_analysis/city_year_master.csv", KEY)
    same(master.physicians, predicted, "H15 physicians")
    same(city[P], predicted.groupby(level=0).sum(), "ten-year physician-years")
    same(supply, predicted.xs(2020, level="year"), "2020 supply")
    return ratio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=ROOT / "data")
    parser.add_argument("--model-root", type=Path, help="Also verify all 520 local city-years")
    parser.add_argument("--package", action="store_true", help="Cross-check the full paper_data package")
    parser.add_argument("--table", type=Path, help="Save unrounded shares to a new CSV")
    args = parser.parse_args()
    city, annual, supply, summary = check_figures(args.release)
    if args.package:
        check_package(args.release, city, annual, supply)
        print("paper_data and figure inputs agree")
    if args.model_root:
        ratio = check_inputs(args.model_root, city, supply)
        print("520 city-years checked. National general hospital / all institutions:")
        print(ratio.to_string())
    print(summary.to_string())
    if args.table:
        args.table.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(args.table, mode="x", encoding="utf-8-sig")


if __name__ == "__main__":
    main()
