#!/usr/bin/env python3
"""Build the data release used by the current-manuscript Figure 7.

The map typology follows D113: average the four climate-model component
quantities first, then recompute the 52-city shares, location quotients and
types.  Return-period curves use the four-model arithmetic mean and model
minimum--maximum range.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from config import (  # noqa: E402
    FUTURE_CLIMATE_MODELS,
    FUTURE_SCENARIO_ROOT,
    PROJECT_ROOT,
    SCENARIO_CHANGE_DIR,
    SCENARIO_QA_ROOT,
    SCENARIO_IMPACT_DIR,
    T9_DATA_ROOT,
)
from figures.validate_figure7_data import validate  # noqa: E402


DEFAULT_OUTPUT = PROJECT_ROOT / "release/figure7_data"
CITY_METRICS = SCENARIO_CHANGE_DIR / "city_metrics_six_population_scenarios.csv"
BASELINE_POPULATION = (
    PROJECT_ROOT
    / "04_model/future_population/population_baseline_2020_city_grid_0p1.parquet"
)
ANNUAL_CITY_DIR = SCENARIO_IMPACT_DIR / "annual_city"
STORM_ROOT = (
    T9_DATA_ROOT / "04_model_future/storm_10000_h08_1h_1000km_citygrid"
)
STORM_INTEGRITY = (
    SCENARIO_QA_ROOT
    / "storm_catalogue/"
    "storm_50block_manifest_and_integrity.csv"
)
REFERENCE_WORKBOOK = (
    PROJECT_ROOT / "07_paper/图7合作绘图资料/图7四联图绘图数据.xlsx"
)
REFERENCE_WORKBOOK_SHA256 = (
    "0e703bcf68d4a0a6222d94bbbfae6d201fb4d7cf00faa4fd5778f9f52ff9848a"
)
PRESENT = "IBTRACS"
MAIN_POPULATION_SCENARIO = "zhang2050_total_chen_weights_zhang2050_age"
BASELINE_POPULATION_SCENARIO = "worldpop_actual_2020_age_grid"
RETURN_PERIODS = np.arange(2, 501, dtype=int)
THRESHOLD_MPS = 17.2
EXPECTED_BASELINE_EXPOSURE_MEAN = 10_773_418.109742915

TYPE_LOW = "低影响型"
TYPE_SUPPORT = "供给支撑型"
TYPE_EXPOSURE = "人群暴露主导型"
TYPE_LOSS = "医院资产损失承压型"
TYPE_COMPOUND = "复合承压型"

COMPONENTS = (
    "population_65plus",
    "exposed_65plus_ge17p2",
    "ead_loss_rmb_2020",
    "asset_rmb_2020",
    "physicians_2020",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--replace",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Replace an existing output only after the staged build validates.",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def portable_source(path: Path) -> str:
    resolved = path.resolve()
    if resolved.is_relative_to(SCENARIO_QA_ROOT.resolve()):
        return (Path("06_results/qa/current") / resolved.relative_to(SCENARIO_QA_ROOT.resolve())).as_posix()
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return (
            Path("CHINA_TC_HEALTH_T9_DATA")
            / resolved.relative_to(T9_DATA_ROOT.resolve())
        ).as_posix()


def classify(exposure_lq: float, loss_lq: float, support_lq: float) -> str:
    exposure_high = exposure_lq > 1.05
    loss_high = loss_lq > 1.05
    supply_constrained = support_lq < 0.95
    if not exposure_high and not loss_high:
        return TYPE_LOW
    if not supply_constrained:
        return TYPE_SUPPORT
    if exposure_high and loss_high:
        return TYPE_COMPOUND
    if exposure_high:
        return TYPE_EXPOSURE
    return TYPE_LOSS


def add_location_quotients(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["population_share"] = (
        out["population_65plus"] / out["population_65plus"].sum()
    )
    out["exposure_share"] = (
        out["exposed_65plus_ge17p2"]
        / out["exposed_65plus_ge17p2"].sum()
    )
    out["loss_share"] = out["ead_loss_rmb_2020"] / out["ead_loss_rmb_2020"].sum()
    out["asset_share"] = out["asset_rmb_2020"] / out["asset_rmb_2020"].sum()
    out["physicians_share"] = (
        out["physicians_2020"] / out["physicians_2020"].sum()
    )
    out["exposure_location_quotient"] = (
        out["exposure_share"] / out["population_share"]
    )
    out["loss_location_quotient"] = out["loss_share"] / out["asset_share"]
    out["physician_support_location_quotient"] = (
        out["physicians_share"] / out["exposure_share"]
    )
    out["matching_type"] = out.apply(
        lambda row: classify(
            row["exposure_location_quotient"],
            row["loss_location_quotient"],
            row["physician_support_location_quotient"],
        ),
        axis=1,
    )
    return out


def prepare_city_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(CITY_METRICS, dtype={"city_code": "string"})
    baseline = raw.loc[
        raw["dataset"].eq(PRESENT)
        & raw["population_scenario"].eq(BASELINE_POPULATION_SCENARIO)
    ].copy()
    future = raw.loc[
        raw["dataset"].isin(FUTURE_CLIMATE_MODELS)
        & raw["population_scenario"].eq(MAIN_POPULATION_SCENARIO)
    ].copy()
    if len(baseline) != 52 or len(future) != 208:
        raise ValueError(
            f"unexpected city input rows: baseline={len(baseline)}, future={len(future)}"
        )

    identifiers = ["city_code", "city_name", "province", "macro_region"]
    baseline = add_location_quotients(baseline[identifiers + list(COMPONENTS)])
    future_mean = (
        future.groupby(identifiers, as_index=False, sort=False)[list(COMPONENTS)]
        .mean()
        .pipe(add_location_quotients)
    )

    by_model_parts: list[pd.DataFrame] = []
    for model in FUTURE_CLIMATE_MODELS:
        model_frame = future.loc[
            future["dataset"].eq(model), identifiers + list(COMPONENTS)
        ].copy()
        model_frame = add_location_quotients(model_frame)
        model_frame.insert(4, "climate_model", model)
        by_model_parts.append(model_frame)
    by_model = pd.concat(by_model_parts, ignore_index=True)

    baseline = baseline.rename(
        columns={
            column: f"baseline_{column}"
            for column in [
                *COMPONENTS,
                "exposure_location_quotient",
                "loss_location_quotient",
                "physician_support_location_quotient",
                "matching_type",
            ]
        }
    )
    future_mean = future_mean.rename(
        columns={
            column: f"midcentury_{column}"
            for column in [
                *COMPONENTS,
                "exposure_location_quotient",
                "loss_location_quotient",
                "physician_support_location_quotient",
                "matching_type",
            ]
        }
    )
    keep_baseline = identifiers + [
        f"baseline_{column}"
        for column in [
            *COMPONENTS,
            "exposure_location_quotient",
            "loss_location_quotient",
            "physician_support_location_quotient",
            "matching_type",
        ]
    ]
    keep_future = identifiers + [
        f"midcentury_{column}"
        for column in [
            *COMPONENTS,
            "exposure_location_quotient",
            "loss_location_quotient",
            "physician_support_location_quotient",
            "matching_type",
        ]
    ]
    city = baseline[keep_baseline].merge(
        future_mean[keep_future],
        on=identifiers,
        validate="one_to_one",
    )
    city["matching_type_changed"] = (
        city["baseline_matching_type"] != city["midcentury_matching_type"]
    )
    city["matching_type_transition"] = np.where(
        city["matching_type_changed"],
        city["baseline_matching_type"]
        + "→"
        + city["midcentury_matching_type"],
        "未变化",
    )

    by_model = by_model.rename(
        columns={
            "population_65plus": "older_population_65plus_persons",
            "exposed_65plus_ge17p2": (
                "expected_annual_exposed_65plus_ge17p2_persons"
            ),
            "ead_loss_rmb_2020": (
                "expected_annual_hospital_asset_loss_rmb_2020"
            ),
            "asset_rmb_2020": "general_hospital_fixed_asset_rmb_2020",
            "physicians_2020": "general_hospital_physicians_2020",
        }
    )
    by_model = by_model[
        identifiers
        + [
            "climate_model",
            "older_population_65plus_persons",
            "expected_annual_exposed_65plus_ge17p2_persons",
            "expected_annual_hospital_asset_loss_rmb_2020",
            "general_hospital_fixed_asset_rmb_2020",
            "general_hospital_physicians_2020",
            "exposure_location_quotient",
            "loss_location_quotient",
            "physician_support_location_quotient",
            "matching_type",
        ]
    ]
    city = city.rename(
        columns={
            "baseline_population_65plus": (
                "baseline_older_population_65plus_persons"
            ),
            "baseline_exposed_65plus_ge17p2": (
                "baseline_expected_annual_exposed_65plus_ge17p2_persons"
            ),
            "baseline_ead_loss_rmb_2020": (
                "baseline_expected_annual_hospital_asset_loss_rmb_2020"
            ),
            "baseline_asset_rmb_2020": (
                "baseline_general_hospital_fixed_asset_rmb_2020"
            ),
            "baseline_physicians_2020": (
                "baseline_general_hospital_physicians_2020"
            ),
            "midcentury_population_65plus": (
                "midcentury_older_population_65plus_persons"
            ),
            "midcentury_exposed_65plus_ge17p2": (
                "midcentury_expected_annual_exposed_65plus_ge17p2_persons"
            ),
            "midcentury_ead_loss_rmb_2020": (
                "midcentury_expected_annual_hospital_asset_loss_rmb_2020"
            ),
            "midcentury_asset_rmb_2020": (
                "midcentury_general_hospital_fixed_asset_rmb_2020"
            ),
            "midcentury_physicians_2020": (
                "midcentury_general_hospital_physicians_2020"
            ),
        }
    )
    return city.sort_values("city_code").reset_index(drop=True), by_model.sort_values(
        ["city_code", "climate_model"]
    ).reset_index(drop=True)


def return_level(values: np.ndarray, return_period: int) -> float:
    values = np.asarray(values, dtype=float)
    if values.size != 10_000:
        raise ValueError(f"expected 10,000 synthetic years, found {values.size}")
    rank = values.size // int(return_period)
    return float(np.partition(values, values.size - rank)[values.size - rank])


def load_present_exposure() -> np.ndarray:
    population = pd.read_parquet(
        BASELINE_POPULATION,
        columns=["city_code", "centroid_id", "pop_65plus_2020"],
    )
    if population[["city_code", "centroid_id"]].duplicated().any():
        raise ValueError("baseline population keys are not unique")
    population_by_centroid = population.groupby("centroid_id")[
        "pop_65plus_2020"
    ].sum()

    blocks: list[np.ndarray] = []
    reference_ids: np.ndarray | None = None
    for block_number in range(10):
        path = (
            STORM_ROOT
            / PRESENT
            / "blocks"
            / f"storm_{PRESENT}_block_{block_number:02d}_formal.h5"
        )
        with h5py.File(path, "r") as handle:
            centroid_ids = handle["grid/centroid_id"][:]
            wind = handle["years/annual_max_wind_mps"][:]
        if wind.shape != (1000, 5228):
            raise ValueError(f"{path}: unexpected annual wind shape {wind.shape}")
        if reference_ids is None:
            reference_ids = centroid_ids
        elif not np.array_equal(centroid_ids, reference_ids):
            raise ValueError(f"{path}: centroid order changed")
        aligned = population_by_centroid.reindex(centroid_ids)
        if aligned.isna().any():
            raise ValueError(f"{path}: population is missing for a hazard centroid")
        blocks.append((wind >= THRESHOLD_MPS).astype(np.float64) @ aligned.to_numpy())
    sequence = np.concatenate(blocks)
    if not np.isclose(
        sequence.mean(),
        EXPECTED_BASELINE_EXPOSURE_MEAN,
        rtol=0,
        atol=1e-6,
    ):
        raise ValueError("present-climate 2020 exposure baseline failed closure")
    return sequence


def load_annual_city_sequence(catalogue: str, variable: str) -> np.ndarray:
    path = ANNUAL_CITY_DIR / f"annual_city_{catalogue}_main_population.parquet"
    data = pd.read_parquet(path, columns=["synthetic_year", variable])
    sequence = (
        data.groupby("synthetic_year", sort=True)[variable]
        .sum()
        .reindex(range(10_000), fill_value=0.0)
        .to_numpy(float)
    )
    if not np.isfinite(sequence).all() or (sequence < 0).any():
        raise ValueError(f"{path}: invalid annual sequence")
    return sequence


def prepare_return_period_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    exposure_sequences = {PRESENT: load_present_exposure()}
    exposure_sequences.update(
        {
            model: load_annual_city_sequence(model, "exposed_65plus_ge17p2")
            for model in FUTURE_CLIMATE_MODELS
        }
    )
    loss_sequences = {
        catalogue: load_annual_city_sequence(catalogue, "annual_loss_rmb_2020")
        for catalogue in (PRESENT, *FUTURE_CLIMATE_MODELS)
    }

    def build_table(sequences: dict[str, np.ndarray]) -> pd.DataFrame:
        values = {
            catalogue: np.array(
                [
                    return_level(sequence, int(return_period))
                    for return_period in RETURN_PERIODS
                ]
            )
            for catalogue, sequence in sequences.items()
        }
        future = np.vstack([values[model] for model in FUTURE_CLIMATE_MODELS])
        return pd.DataFrame(
            {
                "return_period_years": RETURN_PERIODS,
                "empirical_rank": 10_000 // RETURN_PERIODS,
                "present_climate_baseline": values[PRESENT],
                **{model: values[model] for model in FUTURE_CLIMATE_MODELS},
                "midcentury_four_model_mean": future.mean(axis=0),
                "midcentury_model_min": future.min(axis=0),
                "midcentury_model_max": future.max(axis=0),
            }
        )

    return build_table(exposure_sequences), build_table(loss_sequences)


def source_provenance() -> pd.DataFrame:
    annual_files = [
        ANNUAL_CITY_DIR / f"annual_city_{catalogue}_main_population.parquet"
        for catalogue in (PRESENT, *FUTURE_CLIMATE_MODELS)
    ]
    rows = [
        {
            "source_role": "city_typology_components",
            "source_path": portable_source(CITY_METRICS),
            "sha256": sha256(CITY_METRICS),
            "note": "baseline 2020 and four-model midcentury city components",
        },
        {
            "source_role": "baseline_2020_population_grid",
            "source_path": portable_source(BASELINE_POPULATION),
            "sha256": sha256(BASELINE_POPULATION),
            "note": "2020 older-population field for present-climate exposure",
        },
        *[
            {
                "source_role": "annual_city_sequence",
                "source_path": portable_source(path),
                "sha256": sha256(path),
                "note": "10,000 synthetic-year exposure and loss sequence",
            }
            for path in annual_files
        ],
        {
            "source_role": "storm_block_integrity_manifest",
            "source_path": portable_source(STORM_INTEGRITY),
            "sha256": sha256(STORM_INTEGRITY),
            "note": "records the 50 formal STORM HDF block signatures",
        },
    ]
    return pd.DataFrame(rows)


def write_release(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    city, by_model = prepare_city_tables()
    exposure, loss = prepare_return_period_tables()
    provenance = source_provenance()

    city.to_csv(output / "city_typology.csv", index=False, encoding="utf-8-sig")
    by_model.to_csv(
        output / "city_typology_by_climate_model.csv",
        index=False,
        encoding="utf-8-sig",
    )
    exposure.to_csv(
        output / "return_period_exposure.csv", index=False, encoding="utf-8-sig"
    )
    loss.to_csv(
        output / "return_period_loss.csv", index=False, encoding="utf-8-sig"
    )
    provenance.to_csv(
        output / "source_provenance.csv", index=False, encoding="utf-8-sig"
    )

    workbook_verified = (
        REFERENCE_WORKBOOK.is_file()
        and sha256(REFERENCE_WORKBOOK) == REFERENCE_WORKBOOK_SHA256
    )
    metadata = {
        "release_id": "china_tc_health_figure7_data",
        "version": "2026.12.12-1",
        "built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "decision_id": "D113",
        "ensemble_statistic": "component_arithmetic_mean",
        "location_quotient_reference_band": [0.95, 1.05],
        "return_period_years": [2, 500],
        "return_period_curve": {
            "exposure": "annual union of grid cells with wind >= 17.2 m/s",
            "loss": "annual aggregate hospital fixed-asset loss (AEP)",
            "future_line": "four-model arithmetic mean",
            "range": "model minimum to maximum",
        },
        "reference_workbook_path": (
            "07_paper/图7合作绘图资料/图7四联图绘图数据.xlsx"
        ),
        "reference_workbook_sha256": REFERENCE_WORKBOOK_SHA256,
        "reference_workbook_verified_at_build": workbook_verified,
    }
    (output / "figure7_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    readme = """# 图7绘图数据

图 7 采用 2020 年综合医院医师估算量。估算依据为当年全国综合医院医师占全部医疗卫生机构同类医师的比例。
地图按以下方式计算。
先对4个未来气候模式的老年人口暴露、综合医院固定资产潜在直接损失和医师供给等
组成量取算术平均，再以52城总体为参照重新计算区位熵和类型。中叶复合承压型共 20 城。

## 文件

- `city_typology.csv`：当前风险基线和本世纪中叶集合均值下的52城类型。
- `city_typology_by_climate_model.csv`：4个模式各自的城市组成量、区位熵和类型。
- `return_period_exposure.csv`：2—500年老年人口暴露重现水平，单位为人。
- `return_period_loss.csv`：2—500年医院固定资产年度累计潜在直接损失AEP，单位为2020年不变价人民币元。
- `source_provenance.csv`：直接中间结果及其SHA-256。
- `figure7_metadata.json`：口径、版本及投稿时工作簿的来源校验值。该校验仅用于追溯原图，不要求修订后的医师绝对量与原工作簿相同。

曲线主线是4模式算术平均，范围是模式最小值—最大值，不是中位数或置信区间。
当前暴露曲线使用单独校正的2020人口基线；不能用论文数据包中“现状气候+
本世纪中叶人口”的控制表替代。

验证命令：

```bash
make validate-figure7
```

该命令校验本目录及其内部计算。完整曲线重建还需要5套10,000合成年序列和正式
STORM分块；这些大型中间结果不随Git仓库分发。
"""
    (output / "README.md").write_text(readme, encoding="utf-8")

    files = sorted(path for path in output.rglob("*") if path.is_file())
    (output / "SHA256SUMS.txt").write_text(
        "\n".join(
            f"{sha256(path)}  {path.relative_to(output).as_posix()}"
            for path in files
        )
        + "\n",
        encoding="utf-8",
    )


def publish(staged: Path, target: Path, replace: bool) -> dict[str, object]:
    report = validate(staged)
    if not report["all_pass"]:
        raise RuntimeError(
            "staged Figure 7 release failed validation: "
            + json.dumps(report, ensure_ascii=False)
        )
    if target.exists() and not replace:
        raise FileExistsError(
            f"{target} already exists; pass --replace for a validated replacement"
        )
    backup = target.with_name(f".{target.name}.backup")
    if backup.exists():
        raise FileExistsError(f"stale backup blocks publication: {backup}")
    if target.exists():
        target.rename(backup)
    try:
        staged.rename(target)
    except BaseException:
        if backup.exists() and not target.exists():
            backup.rename(target)
        raise
    if backup.exists():
        shutil.rmtree(backup)
    return report


def main() -> None:
    args = parse_args()
    target = args.output.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{target.name}.staging.", dir=target.parent)
    )
    try:
        shutil.rmtree(temporary)
        write_release(temporary)
        report = publish(temporary, target, args.replace)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"figure 7 data -> {target}")


if __name__ == "__main__":
    main()
