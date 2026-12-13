#!/usr/bin/env python3
"""Separate climate, population scale, population distribution, and ageing.

This is a harmonised 2 x 2 x 2 x 2 counterfactual design.  The four factors
are:

H: STORM present versus one future GCM climate state;
N: aggregate total population of the 52 cities in Zhang F2-M3 2020/2050;
W: the normalised total-population distribution across the formal 5,904
   city-grid relations (WorldPop-weighted Zhang 2020 versus Chen-weighted
   Zhang 2050);
A: Zhang city-level 65+ share in 2020/2050.

For a population combination (N, W, A), elderly population at grid g is
``N * W[g] * A[city(g)]``.  This definition makes N and W exactly separable.
All 16 climate-population combinations are retained.  Baseline-anchored finite
differences and order-independent Shapley allocations are both written, but
the paper-facing interpretation should prioritise absolute marginal effects
and the H x A interaction rather than a single percentage contribution.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from compute_scenario_impacts import (
    DATASETS,
    FUTURE_GCMS,
    MAIN_POPULATION_SCHEME,
    REGION_ORDER,
    THRESHOLDS,
)
from compare_baseline_midcentury import (
    FUTURE_POP,
    GRID_PROBABILITY,
    ROOT,
    T0A0,
    T1A1,
    WORLDPOP_2020,
    ZHANG_CITY,
    build_population_scenarios,
    normalize_code,
)

PAPER_PIPELINE = Path(__file__).resolve().parents[1] / "paper_pipeline"
if str(PAPER_PIPELINE) not in sys.path:
    sys.path.insert(0, str(PAPER_PIPELINE))
from common.regions import city_region_table


OUT = ROOT / "04_model/future_scenario/exposure_driver_decomposition"
QA_DIR = ROOT / "06_results/qa/current/driver_decomposition"
RUN_STAMP = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
LOG = ROOT / "08_logs/runs" / f"run_{RUN_STAMP}_population_4factor.md"
CITY_SAMPLE = ROOT / "03_clean/scope/city_sample_52.csv"
THREE_FACTOR_QA_REFERENCE = (
    ROOT
    / "04_model/future_scenario/scenario_change_2020_midcentury/"
    "city_metrics_six_population_scenarios.csv"
)

FACTOR_NAMES = ["H", "N", "W", "A"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scenario_name(n: int, w: int, a: int) -> str:
    return f"N{n}_W{w}_A{a}"


def state_column(state: tuple[int, int, int, int]) -> str:
    return "y" + "".join(str(bit) for bit in state)


def build_eight_population_scenarios() -> tuple[pd.DataFrame, dict[str, float]]:
    _, base = build_population_scenarios()
    meta = base[
        [
            "study_city_id",
            "city_code",
            "city_name",
            "province",
            "centroid_id",
            "lon",
            "lat",
        ]
    ].copy()
    n0 = float(base.drop_duplicates("city_code")["population_2020"].sum())
    n1 = float(base.drop_duplicates("city_code")["population_2050"].sum())
    w0 = base["zhang_total_2020_grid"].to_numpy(float) / n0
    w1 = base["pop_total_2050"].to_numpy(float) / n1
    if not np.isclose(w0.sum(), 1.0, rtol=0, atol=1e-12):
        raise ValueError("W0 does not sum to one")
    if not np.isclose(w1.sum(), 1.0, rtol=0, atol=1e-12):
        raise ValueError("W1 does not sum to one")
    age = {
        0: base["share_65plus_2020"].to_numpy(float),
        1: base["share_65plus_2050"].to_numpy(float),
    }
    total = {0: n0, 1: n1}
    distribution = {0: w0, 1: w1}
    parts = []
    for n, w, a in itertools.product([0, 1], repeat=3):
        part = meta.copy()
        part["population_scenario"] = scenario_name(n, w, a)
        part["N_level"] = n
        part["W_level"] = w
        part["A_level"] = a
        part["population_total"] = total[n] * distribution[w]
        part["population_65plus"] = part["population_total"].to_numpy(float) * age[a]
        parts.append(part)
    return pd.concat(parts, ignore_index=True), {"N0": n0, "N1": n1}


def calculate_exposure(
    population: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    probability = pd.read_parquet(GRID_PROBABILITY)
    probability["city_code"] = normalize_code(probability["city_code"])
    probability = probability.loc[
        probability["population_scheme"].eq(MAIN_POPULATION_SCHEME),
        [
            "dataset",
            "climate_period",
            "city_code",
            "centroid_id",
            *[f"annual_probability_{name}" for name in THRESHOLDS],
        ],
    ].copy()
    if probability.duplicated(["dataset", "city_code", "centroid_id"]).any():
        raise ValueError("Duplicate probability key")
    if population.duplicated(["population_scenario", "city_code", "centroid_id"]).any():
        raise ValueError("Duplicate population-scenario key")
    grid = probability.merge(
        population,
        on=["city_code", "centroid_id"],
        how="left",
        validate="many_to_many",
    )
    if len(grid) != len(DATASETS) * 8 * 5_904:
        raise ValueError("Four-factor grid expansion failed")
    for threshold_name in THRESHOLDS:
        grid[f"exposed_65plus_{threshold_name}"] = (
            grid["population_65plus"] * grid[f"annual_probability_{threshold_name}"]
        )
    exposure_columns = [f"exposed_65plus_{name}" for name in THRESHOLDS]
    city = grid.groupby(
        [
            "dataset",
            "climate_period",
            "population_scenario",
            "N_level",
            "W_level",
            "A_level",
            "city_code",
            "city_name",
            "province",
        ],
        as_index=False,
    )[["population_total", "population_65plus", *exposure_columns]].sum()

    city_sample = pd.read_csv(CITY_SAMPLE, dtype={"city_code": "string"})
    city_region = city_region_table(city_sample)[["city_code", "macro_region"]]
    city = city.merge(city_region, on="city_code", validate="many_to_one")
    grouping = [
        "dataset",
        "climate_period",
        "population_scenario",
        "N_level",
        "W_level",
        "A_level",
    ]
    region = city.groupby([*grouping, "macro_region"], as_index=False)[
        ["population_total", "population_65plus", *exposure_columns]
    ].sum()
    region["macro_region"] = pd.Categorical(
        region["macro_region"], categories=REGION_ORDER, ordered=True
    )
    region = region.sort_values([*grouping, "macro_region"]).reset_index(drop=True)
    region["macro_region"] = region["macro_region"].astype("object")
    national = city.groupby(grouping, as_index=False)[
        ["population_total", "population_65plus", *exposure_columns]
    ].sum()
    return grid, city, region, national


def merge_states(
    frame: pd.DataFrame,
    id_columns: list[str],
    gcm: str,
    metric: str,
) -> pd.DataFrame:
    work = frame.copy()
    local_ids = list(id_columns)
    if not local_ids:
        work["scope_id"] = "52_cities_total"
        local_ids = ["scope_id"]
    merged = None
    for state in itertools.product([0, 1], repeat=4):
        h, n, w, a = state
        dataset = "IBTRACS" if h == 0 else gcm
        scenario = scenario_name(n, w, a)
        column = state_column(state)
        piece = work.loc[
            work["dataset"].eq(dataset)
            & work["population_scenario"].eq(scenario),
            [*local_ids, metric],
        ].rename(columns={metric: column})
        merged = (
            piece
            if merged is None
            else merged.merge(piece, on=local_ids, how="inner", validate="one_to_one")
        )
    if merged is None:
        raise ValueError("No four-factor states")
    return merged


def subset_effect(out: pd.DataFrame, factor_indices: tuple[int, ...]) -> pd.Series:
    effect = pd.Series(0.0, index=out.index)
    for size in range(len(factor_indices) + 1):
        for active in itertools.combinations(factor_indices, size):
            state = [0, 0, 0, 0]
            for index in active:
                state[index] = 1
            sign = (-1) ** (len(factor_indices) - len(active))
            effect = effect + sign * out[state_column(tuple(state))]
    return effect


def shapley_value(out: pd.DataFrame, factor_index: int) -> pd.Series:
    value = pd.Series(0.0, index=out.index)
    other = [index for index in range(4) if index != factor_index]
    for size in range(len(other) + 1):
        weight = math.factorial(size) * math.factorial(3 - size) / math.factorial(4)
        for active in itertools.combinations(other, size):
            state0 = [0, 0, 0, 0]
            for index in active:
                state0[index] = 1
            state1 = state0.copy()
            state1[factor_index] = 1
            value = value + weight * (
                out[state_column(tuple(state1))] - out[state_column(tuple(state0))]
            )
    return value


def decompose(frame: pd.DataFrame, id_columns: list[str]) -> pd.DataFrame:
    parts = []
    for gcm in FUTURE_GCMS:
        for threshold_name in THRESHOLDS:
            out = merge_states(frame, id_columns, gcm, f"exposed_65plus_{threshold_name}")
            out["gcm"] = gcm
            out["threshold"] = threshold_name
            effect_columns = []
            for size in range(1, 5):
                for indices in itertools.combinations(range(4), size):
                    label = "finite_difference_" + "x".join(FACTOR_NAMES[i] for i in indices)
                    out[label] = subset_effect(out, indices)
                    effect_columns.append(label)
            for index, factor in enumerate(FACTOR_NAMES):
                out[f"shapley_{factor}"] = shapley_value(out, index)
            out["combined_change"] = out["y1111"] - out["y0000"]
            out["finite_difference_closure_error"] = (
                out[effect_columns].sum(axis=1) - out["combined_change"]
            )
            out["shapley_closure_error"] = (
                out[[f"shapley_{name}" for name in FACTOR_NAMES]].sum(axis=1)
                - out["combined_change"]
            )
            out["climate_effect_at_N1W1A1"] = out["y1111"] - out["y0111"]
            out["population_scale_effect_at_H1W1A1"] = out["y1111"] - out["y1011"]
            out["population_distribution_effect_at_H1N1A1"] = (
                out["y1111"] - out["y1101"]
            )
            out["age_rate_effect_at_H1N1W1"] = out["y1111"] - out["y1110"]
            out["climate_age_interaction_at_N1W1"] = (
                (out["y1111"] - out["y1110"])
                - (out["y0111"] - out["y0110"])
            )
            parts.append(out)
    return pd.concat(parts, ignore_index=True)


def numeric_summary(national: pd.DataFrame) -> pd.DataFrame:
    value_columns = [
        "combined_change",
        *[f"finite_difference_{name}" for name in ["H", "N", "W", "A", "HxA"]],
        *[f"shapley_{name}" for name in FACTOR_NAMES],
        "climate_effect_at_N1W1A1",
        "population_scale_effect_at_H1W1A1",
        "population_distribution_effect_at_H1N1A1",
        "age_rate_effect_at_H1N1W1",
        "climate_age_interaction_at_N1W1",
    ]
    summary = national.groupby("threshold", as_index=False)[value_columns].agg(
        ["median", "min", "max", "mean"]
    )
    summary.columns = [
        "_".join(str(part) for part in column if part).rstrip("_")
        if isinstance(column, tuple)
        else str(column)
        for column in summary.columns
    ]
    return summary


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    population, totals = build_eight_population_scenarios()
    grid, city, region, national = calculate_exposure(population)
    factorial_city = decompose(city, ["city_code", "city_name", "province", "macro_region"])
    factorial_region = decompose(region, ["macro_region"])
    factorial_national = decompose(national, [])
    national_summary = numeric_summary(factorial_national)

    checks = []
    def add(name: str, observed, expected, passed: bool) -> None:
        checks.append(
            {
                "check": name,
                "observed": observed,
                "expected_or_tolerance": expected,
                "passed": bool(passed),
            }
        )

    add("population_rows", len(population), 8 * 5_904, len(population) == 8 * 5_904)
    add(
        "population_scenario_key_duplicates",
        int(population.duplicated(["population_scenario", "city_code", "centroid_id"]).sum()),
        0,
        not population.duplicated(["population_scenario", "city_code", "centroid_id"]).any(),
    )
    population_valid = bool(
        np.isfinite(population[["population_total", "population_65plus"]]).all().all()
        and (population[["population_total", "population_65plus"]] >= 0).all().all()
        and (
            population["population_65plus"]
            <= population["population_total"] + 1e-8
        ).all()
    )
    add("population_values_finite_nonnegative_age_bounded", population_valid, True, population_valid)
    total_errors = []
    for scenario, group in population.groupby("population_scenario"):
        expected = totals["N0"] if group["N_level"].iloc[0] == 0 else totals["N1"]
        total_errors.append(abs(group["population_total"].sum() - expected) / expected)
    add("population_scale_control_max_relative_error", max(total_errors), 1e-12, max(total_errors) < 1e-12)
    population_check = population.copy()
    population_check["normalised_population_weight"] = population_check[
        "population_total"
    ] / population_check.groupby("population_scenario")["population_total"].transform("sum")
    weight_invariance = float(
        population_check.groupby(["W_level", "city_code", "centroid_id"])[
            "normalised_population_weight"
        ].agg(lambda values: values.max() - values.min()).max()
    )
    add("W_invariant_across_N_and_A_max_abs", weight_invariance, 1e-15, weight_invariance < 1e-15)
    population_check["implied_age_share"] = np.divide(
        population_check["population_65plus"],
        population_check["population_total"],
        out=np.zeros(len(population_check), dtype=float),
        where=population_check["population_total"].to_numpy(float) > 0,
    )
    age_invariance = float(
        population_check.loc[population_check["population_total"] > 0]
        .groupby(["A_level", "city_code"])["implied_age_share"]
        .agg(lambda values: values.max() - values.min())
        .max()
    )
    add("A_invariant_across_N_and_W_max_abs", age_invariance, 1e-15, age_invariance < 1e-15)
    add("grid_rows", len(grid), 5 * 8 * 5_904, len(grid) == 5 * 8 * 5_904)
    probability_columns = [f"annual_probability_{name}" for name in THRESHOLDS]
    probability_valid = bool(
        ((grid[probability_columns] >= 0) & (grid[probability_columns] <= 1)).all().all()
    )
    add("annual_probabilities_in_0_1", probability_valid, True, probability_valid)
    exposure_columns = [f"exposed_65plus_{name}" for name in THRESHOLDS]
    exposure_valid = bool(
        np.isfinite(grid[exposure_columns]).all().all()
        and (grid[exposure_columns] >= 0).all().all()
    )
    add("exposure_values_finite_nonnegative", exposure_valid, True, exposure_valid)
    add("city_rows", len(city), 5 * 8 * 52, len(city) == 5 * 8 * 52)
    add("region_rows", len(region), 5 * 8 * 3, len(region) == 5 * 8 * 3)
    add("national_rows", len(national), 5 * 8, len(national) == 5 * 8)

    # This table is used only as an endpoint regression test.  Region assignment
    # above comes from the independent study-city configuration.
    reference = pd.read_csv(
        THREE_FACTOR_QA_REFERENCE, dtype={"city_code": "string"}
    )
    reference["city_code"] = normalize_code(reference["city_code"])
    endpoint_map = {"N0_W0_A0": T0A0, "N1_W1_A1": T1A1}
    endpoint_errors = []
    for factor_scenario, reference_scenario in endpoint_map.items():
        left = city.loc[city["population_scenario"].eq(factor_scenario)]
        right = reference.loc[reference["population_scenario"].eq(reference_scenario)]
        merged = left.merge(
            right[
                [
                    "dataset",
                    "city_code",
                    "population_65plus",
                    *[f"exposed_65plus_{name}" for name in THRESHOLDS],
                ]
            ],
            on=["dataset", "city_code"],
            suffixes=("_four", "_three"),
            validate="one_to_one",
        )
        for column in ["population_65plus", *[f"exposed_65plus_{name}" for name in THRESHOLDS]]:
            endpoint_errors.extend(
                (
                    (merged[f"{column}_four"] - merged[f"{column}_three"]).abs()
                    / np.maximum(merged[f"{column}_three"].abs(), 1.0)
                ).tolist()
            )
    max_endpoint_error = float(max(endpoint_errors))
    add("endpoint_match_three_factor_max_relative_error", max_endpoint_error, 1e-12, max_endpoint_error < 1e-12)

    all_factorials = [factorial_city, factorial_region, factorial_national]
    fd_error = max(float(frame["finite_difference_closure_error"].abs().max()) for frame in all_factorials)
    shapley_error = max(float(frame["shapley_closure_error"].abs().max()) for frame in all_factorials)
    scale = max(float(frame["combined_change"].abs().max()) for frame in all_factorials)
    add("finite_difference_closure_relative", fd_error / max(scale, 1.0), 1e-12, fd_error / max(scale, 1.0) < 1e-12)
    add("shapley_closure_relative", shapley_error / max(scale, 1.0), 1e-12, shapley_error / max(scale, 1.0) < 1e-12)
    add("factorial_city_rows", len(factorial_city), 4 * 3 * 52, len(factorial_city) == 4 * 3 * 52)
    add("factorial_region_rows", len(factorial_region), 4 * 3 * 3, len(factorial_region) == 4 * 3 * 3)
    add("factorial_national_rows", len(factorial_national), 4 * 3, len(factorial_national) == 4 * 3)
    state_errors = []
    for row in factorial_national.itertuples(index=False):
        for state in itertools.product([0, 1], repeat=4):
            h, n, w, a = state
            dataset = "IBTRACS" if h == 0 else row.gcm
            source = national.loc[
                national["dataset"].eq(dataset)
                & national["population_scenario"].eq(scenario_name(n, w, a)),
                f"exposed_65plus_{row.threshold}",
            ]
            if len(source) != 1:
                raise ValueError("Four-factor national source state is not unique")
            expected = float(source.iloc[0])
            observed = float(getattr(row, state_column(state)))
            state_errors.append(abs(observed - expected) / max(abs(expected), 1.0))
    max_state_error = float(max(state_errors))
    add("all_16_states_match_source_max_relative_error", max_state_error, 1e-12, max_state_error < 1e-12)
    qa = pd.DataFrame(checks)
    if not qa["passed"].all():
        raise RuntimeError(f"QA failed:\n{qa.loc[~qa.passed].to_string(index=False)}")

    population.to_parquet(OUT / "population_8factorial_scenarios_grid.parquet", index=False)
    city.to_parquet(OUT / "city_exposure_8_population_scenarios.parquet", index=False)
    region.to_csv(OUT / "three_marine_circle_exposure_8_population_scenarios.csv", index=False, encoding="utf-8-sig")
    national.to_csv(OUT / "national_exposure_8_population_scenarios.csv", index=False, encoding="utf-8-sig")
    factorial_city.to_parquet(OUT / "factorial_4way_city.parquet", index=False)
    factorial_region.to_csv(OUT / "factorial_4way_three_marine_circle.csv", index=False, encoding="utf-8-sig")
    factorial_national.to_csv(OUT / "factorial_4way_national.csv", index=False, encoding="utf-8-sig")
    national_summary.to_csv(OUT / "factorial_4way_national_four_gcm_summary.csv", index=False, encoding="utf-8-sig")
    qa.to_csv(QA_DIR / "qa_checks.csv", index=False, encoding="utf-8-sig")
    output_files = [
        OUT / "population_8factorial_scenarios_grid.parquet",
        OUT / "city_exposure_8_population_scenarios.parquet",
        OUT / "three_marine_circle_exposure_8_population_scenarios.csv",
        OUT / "national_exposure_8_population_scenarios.csv",
        OUT / "factorial_4way_city.parquet",
        OUT / "factorial_4way_three_marine_circle.csv",
        OUT / "factorial_4way_national.csv",
        OUT / "factorial_4way_national_four_gcm_summary.csv",
    ]
    output_hashes = {path.name: sha256(path) for path in output_files}
    summary = {
        "qa_pass": True,
        "checks_passed": int(qa["passed"].sum()),
        "checks_total": int(len(qa)),
        "N0_total_population_2020": totals["N0"],
        "N1_total_population_2050": totals["N1"],
        "input_hashes": {
            "worldpop_2020": sha256(WORLDPOP_2020),
            "future_population": sha256(FUTURE_POP),
            "zhang_city": sha256(ZHANG_CITY),
            "grid_probability": sha256(GRID_PROBABILITY),
            "study_city_regions": sha256(CITY_SAMPLE),
        },
        "output_hashes": output_hashes,
    }
    with (QA_DIR / "qa_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    ge17 = factorial_national.loc[factorial_national["threshold"].eq("ge17p2")]
    LOG.write_text(
        "# STORM风灾气候—人口规模—空间分布—老龄率四因素分解（2026-07-12）\n\n"
        f"- 52城总人口：Zhang F2-M3 2020为{totals['N0']/1e4:,.2f}万人，"
        f"2050为{totals['N1']/1e4:,.2f}万人。\n"
        "- W将城市之间及城市内部的总人口归一化空间分布作为一个独立因素；"
        "A只表示城市65岁及以上人口比例。\n"
        f"- ≥17.2 m/s下，四模式的H×A基准交互范围为"
        f"{ge17['finite_difference_HxA'].min()/1e4:,.2f}—"
        f"{ge17['finite_difference_HxA'].max()/1e4:,.2f}万人；"
        f"在未来人口规模和分布下的气候—老龄率交互范围为"
        f"{ge17['climate_age_interaction_at_N1W1'].min()/1e4:,.2f}—"
        f"{ge17['climate_age_interaction_at_N1W1'].max()/1e4:,.2f}万人。\n"
        f"- 质量检查：{int(qa['passed'].sum())}/{len(qa)}通过。\n",
        encoding="utf-8",
    )
    print(f"QA {int(qa['passed'].sum())}/{len(qa)} passed", flush=True)
    print(f"outputs: {OUT}", flush=True)


if __name__ == "__main__":
    main()
