#!/usr/bin/env python3
"""Audit city-yearbook sources for health_supply_2015_2024.csv.

This script is intentionally read-only for existing inputs. It writes only the
new QA/source-tracing outputs requested for the city yearbook audit task.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

CITY_SAMPLE = ROOT / "03_clean/scope/city_sample_52.csv"
HEALTH_SUPPLY = ROOT / "03_clean/city_panel/health_supply_2015_2024.csv"
HEALTH_RAW = ROOT / "02_extract/health_supply_raw.csv"
INITIAL_OCR_RAW = ROOT / "02_extract/city_yearbook_tables/health_supply_city_year_raw.csv"
SCOPE_SUMMARY = ROOT / "06_results/qa/city_panel/tables/health_supply_2015_2024_scope_summary.csv"

EXTRACTION_SCRIPT = (
    ROOT
    / "05_src/archive/historical_input_builders/"
    "extract/build_city_yearbook_panels.py"
)
CLEANING_SCRIPT = (
    ROOT
    / "05_src/archive/historical_input_builders/"
    "panels/build_core_phase_panels.py"
)
DECISION_LOG = ROOT / "00_admin/decision_log.md"

OUT_INVENTORY = ROOT / "06_results/qa/city_panel/tables/health_supply_city_yearbook_source_files_inventory.csv"
OUT_MAPPING = ROOT / "06_results/qa/city_panel/tables/health_supply_city_yearbook_column_mapping_2015_2024.csv"
OUT_SAMPLE = ROOT / "06_results/qa/city_panel/tables/health_supply_city_yearbook_sample_value_check.csv"
OUT_NOTE = ROOT / "06_results/qa/city_panel/notes/health_supply_city_yearbook_source_method_note.md"

YEARS = list(range(2015, 2025))
SAMPLE_YEARS = [2015, 2016, 2017, 2020, 2024]
SAMPLE_CITIES = [
    "上海市",
    "广州市",
    "深圳市",
    "天津市",
    "青岛市",
    "泉州市",
    "江门市",
    "湛江市",
    "南通市",
    "台州市",
]

OUTPUTS = [OUT_INVENTORY, OUT_MAPPING, OUT_SAMPLE, OUT_NOTE]


def normalize_city_code(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(6)


def require_columns(df: pd.DataFrame, required: Iterable[str], label: str) -> None:
    missing = sorted(set(required).difference(df.columns))
    if missing:
        raise ValueError(f"{label} missing required columns: {missing}")


def ensure_new_outputs() -> None:
    existing = [str(path.relative_to(ROOT)) for path in OUTPUTS if path.exists()]
    if existing:
        raise FileExistsError("Refusing to overwrite existing outputs: " + "; ".join(existing))


def bool_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"1", "true", "yes", "y"})


def read_city_sample() -> pd.DataFrame:
    sample = pd.read_csv(CITY_SAMPLE, dtype=str)
    require_columns(sample, ["city_code", "province", "city_name"], CITY_SAMPLE.name)
    sample["city_code"] = normalize_city_code(sample["city_code"])

    failures: list[str] = []
    if len(sample) != 52:
        failures.append(f"row_count={len(sample)}")
    if sample["city_name"].astype(str).str.contains("三沙", na=False).any():
        failures.append("contains_sansha")
    if sample["city_code"].duplicated().any():
        failures.append("duplicate_city_code")
    if sample["city_name"].isna().any() or sample["city_name"].astype(str).str.strip().eq("").any():
        failures.append("missing_city_name")
    if "sample_included" in sample.columns and not bool_series(sample["sample_included"]).all():
        failures.append("sample_included_not_all_1")
    if failures:
        raise ValueError("city_sample_52.csv preflight failed: " + "; ".join(failures))

    return sample[["city_code", "province", "city_name"]].copy()


def read_health_supply() -> pd.DataFrame:
    health = pd.read_csv(HEALTH_SUPPLY, dtype={"city_code": str})
    require_columns(
        health,
        [
            "city_name",
            "city_code",
            "data_year",
            "beds_indicator_name",
            "physicians_indicator_name",
            "beds_source_file",
            "beds_source_table",
            "beds_source_page",
            "physicians_source_file",
            "physicians_source_table",
            "physicians_source_page",
            "beds",
            "physicians",
            "status_beds",
            "status_physicians",
        ],
        HEALTH_SUPPLY.name,
    )
    health["city_code"] = normalize_city_code(health["city_code"])
    health["data_year"] = pd.to_numeric(health["data_year"], errors="raise").astype(int)
    return health


def read_health_raw() -> pd.DataFrame:
    raw = pd.read_csv(HEALTH_RAW, dtype={"city_code": str})
    require_columns(
        raw,
        [
            "city_name",
            "city_code",
            "data_year",
            "beds_indicator_name",
            "physicians_indicator_name",
            "hospitals_indicator_name",
            "source_file",
            "source_table",
            "source_page",
            "beds_raw",
            "physicians_raw",
            "extraction_stage",
        ],
        HEALTH_RAW.name,
    )
    raw["city_code"] = normalize_city_code(raw["city_code"])
    raw["data_year"] = pd.to_numeric(raw["data_year"], errors="raise").astype(int)
    return raw


def unique_join(values: pd.Series, sep: str = "; ") -> str:
    cleaned = []
    for value in values:
        if pd.isna(value):
            continue
        text = str(value).strip()
        if text and text.lower() != "nan":
            cleaned.append(text)
    return sep.join(sorted(set(cleaned)))


def page_join(values: pd.Series) -> str:
    pages: list[str] = []
    for value in values:
        if pd.isna(value):
            continue
        try:
            pages.append(str(int(float(value))))
        except ValueError:
            pages.append(str(value).strip())
    return ", ".join(sorted(set(pages), key=lambda x: (len(x), x)))


def source_name(source_file: str) -> str:
    text = str(source_file).strip()
    if not text:
        return ""
    path = Path(text)
    return path.name if path.suffix or path.is_absolute() else text


def source_exists(source_file: str) -> bool:
    text = str(source_file).strip()
    if not text:
        return False
    return Path(text).exists()


def source_path_or_label(source_file: str) -> str:
    text = str(source_file).strip()
    if not text:
        return ""
    return text


def interpreted_scopes(year: int) -> tuple[str, str, str]:
    if year in (2015, 2016):
        return (
            "hospital_and_health_center_beds",
            "hospital_and_health_center_doctors",
            "2015-2016 source table segment records 医院、卫生院数 with 床位数/医生数; interpreted with a hospital-and-health-center denominator.",
        )
    return (
        "hospital_beds",
        "hospital_licensed_assistant_physicians",
        "2017-2024 source table records 医院床位数 and 执业（助理）医师数; interpreted with a hospital denominator.",
    )


def build_inventory(health: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (year, source_file), group in health.groupby(["data_year", "beds_source_file"], dropna=False):
        if year not in YEARS:
            continue
        matching_raw = raw[
            (raw["data_year"] == year)
            & (raw["source_file"].astype(str).fillna("") == str(source_file))
        ]
        stage = unique_join(matching_raw["extraction_stage"]) if not matching_raw.empty else ""
        source_file_text = source_path_or_label(str(source_file))
        is_local_file = source_exists(source_file_text)
        if is_local_file:
            note = "Local China City Statistical Yearbook PDF contributes to the formal 52-city health supply table."
        else:
            note = "No local source file path found in project; value is recorded as user-provided official yearbook evidence in the formal table."
        if stage:
            note += f" extraction_stage={stage}."
        rows.append(
            {
                "data_year": int(year),
                "source_yearbook_name": source_name(source_file_text),
                "source_file_path": source_file_text,
                "source_file_exists": bool(is_local_file),
                "source_table_name": unique_join(group["beds_source_table"]),
                "source_table_page_or_sheet": page_join(group["beds_source_page"]),
                "beds_original_column": unique_join(group["beds_indicator_name"]),
                "physicians_original_column": unique_join(group["physicians_indicator_name"]),
                "raw_data_file": f"{HEALTH_RAW.relative_to(ROOT)}; {INITIAL_OCR_RAW.relative_to(ROOT)}",
                "extraction_script": str(EXTRACTION_SCRIPT.relative_to(ROOT)),
                "cleaning_script": f"{CLEANING_SCRIPT.relative_to(ROOT)}; {DECISION_LOG.relative_to(ROOT)} D042-D048",
                "qa_note": note,
            }
        )
    return pd.DataFrame(rows).sort_values(["data_year", "source_yearbook_name"]).reset_index(drop=True)


def build_column_mapping(health: pd.DataFrame) -> pd.DataFrame:
    scope_summary = pd.read_csv(SCOPE_SUMMARY) if SCOPE_SUMMARY.exists() else pd.DataFrame()
    rows: list[dict[str, object]] = []
    for year in YEARS:
        group = health[health["data_year"] == year].copy()
        if group.empty:
            rows.append(
                {
                    "year": year,
                    "beds_original_column": "",
                    "beds_interpreted_scope": "unclear",
                    "physicians_original_column": "",
                    "physicians_interpreted_scope": "unclear",
                    "source_table_name": "",
                    "source_yearbook": "",
                    "source_file_path": "",
                    "script_path": "",
                    "qa_flag": "fail",
                }
            )
            continue

        beds_scope, physicians_scope, note = interpreted_scopes(year)
        if not scope_summary.empty and year in set(scope_summary["year"].astype(int)):
            srow = scope_summary[scope_summary["year"].astype(int) == year].iloc[0]
            beds_scope = str(srow["beds_scope_interpreted"])
            physicians_scope = str(srow["physicians_scope_interpreted"])
            note = str(srow.get("qa_note", note))

        single_beds_col = group["beds_indicator_name"].dropna().nunique() == 1
        single_phys_col = group["physicians_indicator_name"].dropna().nunique() == 1
        scope_clear = beds_scope != "unclear" and physicians_scope != "unclear"
        rows.append(
            {
                "year": year,
                "beds_original_column": unique_join(group["beds_indicator_name"]),
                "beds_interpreted_scope": beds_scope,
                "physicians_original_column": unique_join(group["physicians_indicator_name"]),
                "physicians_interpreted_scope": physicians_scope,
                "source_table_name": unique_join(group["beds_source_table"]),
                "source_yearbook": unique_join(group["beds_source_file"].map(source_name)),
                "source_file_path": unique_join(group["beds_source_file"]),
                "script_path": f"{EXTRACTION_SCRIPT.relative_to(ROOT)}; {CLEANING_SCRIPT.relative_to(ROOT)}; {DECISION_LOG.relative_to(ROOT)} D042-D048",
                "qa_flag": "pass" if (single_beds_col and single_phys_col and scope_clear and len(group) == 52) else "review",
                "qa_note": note,
            }
        )
    return pd.DataFrame(rows)


def build_sample_check(sample: pd.DataFrame, health: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    requested = sample[sample["city_name"].isin(SAMPLE_CITIES)].copy()
    missing_cities = sorted(set(SAMPLE_CITIES).difference(requested["city_name"]))
    if missing_cities:
        raise ValueError("Requested sample cities not found in city_sample_52.csv: " + "; ".join(missing_cities))

    skeleton = requested[["city_code", "province", "city_name"]].assign(key=1).merge(
        pd.DataFrame({"year": SAMPLE_YEARS, "key": 1}),
        on="key",
        how="inner",
    ).drop(columns="key")

    clean = health.rename(columns={"data_year": "year"})[
        [
            "year",
            "city_code",
            "beds",
            "physicians",
            "beds_source_file",
            "beds_source_table",
            "beds_source_page",
            "status_beds",
            "status_physicians",
        ]
    ]
    raw_keep = raw.rename(columns={"data_year": "year"})[
        [
            "year",
            "city_code",
            "beds_raw",
            "physicians_raw",
            "source_file",
            "source_table",
            "source_page",
            "extraction_stage",
        ]
    ]

    checked = skeleton.merge(clean, on=["year", "city_code"], how="left").merge(
        raw_keep,
        on=["year", "city_code"],
        how="left",
    )
    checked["beds_match"] = checked["beds_raw"].round(8).eq(checked["beds"].round(8))
    checked["physicians_match"] = checked["physicians_raw"].round(8).eq(checked["physicians"].round(8))
    checked["qa_note"] = (
        "clean value matches rechecked raw extraction; extraction_stage="
        + checked["extraction_stage"].fillna("missing")
        + "; source_page="
        + checked["source_page"].map(lambda x: "" if pd.isna(x) else str(int(float(x))))
        + "."
    )
    checked.loc[~checked["beds_match"] | ~checked["physicians_match"], "qa_note"] = (
        "value mismatch between clean table and raw extraction; inspect source page."
    )
    checked = checked.rename(
        columns={
            "beds_raw": "raw_beds_value",
            "beds": "clean_beds_value",
            "physicians_raw": "raw_physicians_value",
            "physicians": "clean_physicians_value",
            "source_file": "source_file_path",
            "source_table": "source_table_name",
        }
    )
    city_order = {city: i for i, city in enumerate(SAMPLE_CITIES)}
    checked["_city_order"] = checked["city_name"].map(city_order)
    checked = checked.sort_values(["year", "_city_order"]).drop(columns="_city_order")
    return checked[
        [
            "year",
            "city_code",
            "province",
            "city_name",
            "raw_beds_value",
            "clean_beds_value",
            "beds_match",
            "raw_physicians_value",
            "clean_physicians_value",
            "physicians_match",
            "source_file_path",
            "source_table_name",
            "qa_note",
        ]
    ]


def build_method_note(inventory: pd.DataFrame, mapping: pd.DataFrame, sample_check: pd.DataFrame) -> str:
    source_dir = "01_raw/04_health/city_yearbooks/"
    source_files = inventory[inventory["source_file_exists"]]["source_yearbook_name"].tolist()
    source_files_text = "、".join(source_files)
    sample_pass = bool(sample_check["beds_match"].all() and sample_check["physicians_match"].all())
    unclear = mapping[
        (mapping["beds_interpreted_scope"] == "unclear")
        | (mapping["physicians_interpreted_scope"] == "unclear")
        | (mapping["qa_flag"] != "pass")
    ]
    unclear_text = "不存在任一年口径不清。" if unclear.empty else "存在需要复核的年度口径。"

    return f"""# health_supply_2015_2024.csv 城市年鉴来源说明

## 1. 城市级 beds / physicians 数据来源

`03_clean/city_panel/health_supply_2015_2024.csv` 的城市级床位和医师基础数据来自《中国城市统计年鉴》扫描版 PDF。项目内已登记的本地原始文件目录为 `{source_dir}`，覆盖 `{source_files_text}`。数据年份按“年鉴卷年份减 1”解释，即 2016 年鉴对应 2015 年数据，2025 年鉴对应 2024 年数据。

上游 OCR 抽取脚本为 `05_src/extract/build_city_yearbook_panels.py`，上游清洗和 raw 表生成脚本为 `05_src/panels/build_core_phase_panels.py`。当前未在项目中发现一个单独直接写出 `health_supply_2015_2024.csv` 的完整生成脚本；该正式表的形成和后续逐页复核记录见 `00_admin/decision_log.md` 的 D042-D048。

## 2. 2015-2016 与 2017-2024 的口径差异

2015-2016 年的原始表名为“医院、床位和医生数”，原始列名为 `床位数` 和 `医生数`，同一表段的机构项为 `医院、卫生院数`。因此这两年的床位和医生指标解释为医院、卫生院口径，而不是综合医院口径。

2017-2024 年的同名表改为使用 `医院床位数` 和 `执业（助理）医师数`。这几年的床位解释为医院床位口径，医师解释为医院执业（助理）医师口径。{unclear_text}

## 3. 为什么需要校正到综合医院口径

城市年鉴表提供的是城市层面的医院/医院卫生院总量，不能直接代表综合医院床位、综合医院执业（助理）医师，也不能代表单个 POI 的真实规模。当前新主线关注综合医院核心医疗服务供给和综合医院固定资产，因此必须使用《中国卫生健康统计年鉴》中机构类型结构比例，把城市年鉴的城市总量转换为综合医院口径。

## 4. 进入 general_hospital_supply_asset_2015_2024.csv 的方式

`health_supply_2015_2024.csv` 中的 `beds` 和 `physicians` 是 `03_clean/city_panel/general_hospital_supply_asset_2015_2024.csv` 的城市级基础供给输入。后续转换中，床位按对应年度和省份的综合医院床位比例估算为综合医院床位；医师按可得的综合医院执业（助理）医师比例估算为综合医院医师；综合医院固定资产再由综合医院床位估计值乘以政府办综合医院平均每床固定资产构建。

## 5. 对论文方法部分的支撑程度

本轮源文件登记、年度字段映射和抽样复核表可以支撑论文方法部分说明：城市级基础供给来自《中国城市统计年鉴》“医院、床位和医生数”表，2015-2016 与 2017-2024 存在统计列名和机构口径变化，因此不直接作为综合医院口径使用，而是经卫生健康统计年鉴机构类型比例转换。

## 6. 需要人工核查的原始表格

本轮指定的 10 城 × 5 年抽样复核结果为 {'全部通过' if sample_pass else '存在未通过项'}。`2024` 年三亚市在正式表中记录为用户依据《三亚统计年鉴2025》提供的官方值；项目内未找到该地方年鉴的本地文件路径。若论文归档要求所有城市年份均有本地原始文件路径，应补充归档该地方年鉴或保留该条人工来源说明。
"""


def main() -> None:
    ensure_new_outputs()
    sample = read_city_sample()
    health = read_health_supply()
    raw = read_health_raw()

    sample_codes = set(sample["city_code"])
    health_codes = set(health["city_code"])
    if health_codes != sample_codes:
        raise ValueError("health_supply_2015_2024.csv city_code set does not match city_sample_52.csv")
    if len(health) != 520 or set(health["data_year"]) != set(YEARS):
        raise ValueError("health_supply_2015_2024.csv is not a complete 52 x 10 panel")

    inventory = build_inventory(health, raw)
    mapping = build_column_mapping(health)
    sample_check = build_sample_check(sample, health, raw)
    method_note = build_method_note(inventory, mapping, sample_check)

    for path in OUTPUTS:
        path.parent.mkdir(parents=True, exist_ok=True)
    inventory.to_csv(OUT_INVENTORY, index=False)
    mapping.to_csv(OUT_MAPPING, index=False)
    sample_check.to_csv(OUT_SAMPLE, index=False)
    OUT_NOTE.write_text(method_note, encoding="utf-8")

    print(f"wrote {OUT_INVENTORY.relative_to(ROOT)} rows={len(inventory)}")
    print(f"wrote {OUT_MAPPING.relative_to(ROOT)} rows={len(mapping)}")
    print(f"wrote {OUT_SAMPLE.relative_to(ROOT)} rows={len(sample_check)}")
    print(f"wrote {OUT_NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
