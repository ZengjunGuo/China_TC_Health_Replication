#!/usr/bin/env python3
"""Export the paper-ready Figure 5b period loss-rate handoff package."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SOURCE = (
    ROOT
    / "release/paper_data/historical"
    / "city_period_impacts_and_diagnostics.csv"
)
DEFAULT_OUTPUT = ROOT / "build/historical_figures/figure5_data"
DATA_NAME = "fig05b_city_period_loss_rate_2015_2024.csv"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    directory = parser.parse_args().output
    out_data = directory / DATA_NAME
    out_qa = directory / ("qa_" + DATA_NAME)
    out_readme = directory / "README.md"
    source = pd.read_csv(SOURCE, dtype={"city_code": "string"})
    required = [
        "city_code",
        "province",
        "city_name",
        "general_hospital_fixed_asset_rmb_2020_period_sum",
        "general_hospital_fixed_asset_potential_direct_loss_rmb_2020",
        "loss_rate_period",
    ]
    missing = sorted(set(required) - set(source.columns))
    if missing:
        raise ValueError(f"Missing required fields: {missing}")
    if len(source) != 52 or source["city_code"].nunique() != 52:
        raise ValueError("Expected 52 unique coastal cities")
    if source[required].isna().any().any():
        raise ValueError("Required Figure 5b fields contain missing values")

    asset = source["general_hospital_fixed_asset_rmb_2020_period_sum"]
    loss = source[
        "general_hospital_fixed_asset_potential_direct_loss_rmb_2020"
    ]
    recomputed_rate = loss / asset
    max_formula_error = float(
        np.max(np.abs(recomputed_rate.to_numpy() - source["loss_rate_period"].to_numpy()))
    )
    if max_formula_error > 1e-12:
        raise ValueError(
            "Formal loss_rate_period does not equal period loss / period asset sum"
        )

    out = source[required].rename(
        columns={
            "general_hospital_fixed_asset_rmb_2020_period_sum": (
                "asset_stock_sum_rmb_2020"
            ),
            "general_hospital_fixed_asset_potential_direct_loss_rmb_2020": (
                "potential_loss_sum_rmb_2020"
            ),
            "loss_rate_period": "period_loss_rate",
        }
    )
    out["potential_loss_sum_100m_rmb_2020"] = (
        out["potential_loss_sum_rmb_2020"] / 1e8
    )
    out["period_loss_rate_percent"] = out["period_loss_rate"] * 100
    out["period_loss_rate_rank"] = (
        out["period_loss_rate"].rank(method="min", ascending=False).astype(int)
    )
    out["n_years"] = 10
    out = out[
        [
            "city_code",
            "province",
            "city_name",
            "asset_stock_sum_rmb_2020",
            "potential_loss_sum_rmb_2020",
            "potential_loss_sum_100m_rmb_2020",
            "period_loss_rate",
            "period_loss_rate_percent",
            "period_loss_rate_rank",
            "n_years",
        ]
    ].sort_values(["period_loss_rate_rank", "city_code"])

    directory.mkdir(parents=True, exist_ok=False)
    out.to_csv(out_data, index=False, encoding="utf-8-sig", float_format="%.12g")

    (directory / "SHA256SUMS.txt").write_text(f"{sha256(out_data)}  {DATA_NAME}\n", encoding="utf-8")
    top = out.iloc[0]
    qa = pd.DataFrame(
        [
            ("source_sha256", sha256(SOURCE)),
            ("n_rows", len(out)),
            ("n_unique_cities", out["city_code"].nunique()),
            ("n_missing_required", int(out.isna().sum().sum())),
            ("n_zero_loss_rate", int(out["period_loss_rate"].eq(0).sum())),
            ("max_formula_absolute_error", max_formula_error),
            ("total_potential_loss_100m_rmb_2020", loss.sum() / 1e8),
            ("total_asset_stock_sum_100m_rmb_2020", asset.sum() / 1e8),
            ("study_area_period_loss_rate_percent", loss.sum() / asset.sum() * 100),
            ("highest_city", top["city_name"]),
            ("highest_period_loss_rate_percent", top["period_loss_rate_percent"]),
        ],
        columns=["check", "value"],
    )
    qa.to_csv(out_qa, index=False, encoding="utf-8-sig")

    out_readme.write_text(
        f"""# 图5b合作制图数据　2015—2024年期间损失率

## 正式口径

城市期间损失率 = 2015—2024年累计综合医院固定资产潜在直接损失 ÷ 同期各年度综合医院固定资产之和。

它等于以各年度资产规模为权重的年度损失率加权平均，不是10个年度损失率的算术平均，也不是“累计损失 ÷ 十年平均资产存量”。

## 制图字段

- 直接使用 `period_loss_rate_percent` 绘制图5b；该字段的单位已经是 `%`，不得再次乘100。
- 若改用 `period_loss_rate`，才乘100一次。
- 用文本字段 `city_code` 与 `03_clean/boundaries/city_52_boundary.gpkg` 连接，不按城市名称连接。
- 图5b色标建议为0—0.80%，标题和色标统一写“期间损失率（%）”。
- 图5c仍画逐年值，但右轴和图例应写“年度损失率（%）”。

## 核对值

- 共 {len(out)} 城，其中 {out.period_loss_rate.eq(0).sum()} 城期间损失率为零。
- 研究区 2015—2024 年累计潜在直接损失为 {loss.sum() / 1e8:.8f} 亿元。
- 研究区期间损失率为 {loss.sum() / asset.sum() * 100:.8f}%。

## 文件

- `fig05b_city_period_loss_rate_2015_2024.csv`：合作作者直接制图主表。
- `qa_fig05b_city_period_loss_rate_2015_2024.csv`：行数、公式、极值和总量核查。

数据源：`release/paper_data/historical/city_period_impacts_and_diagnostics.csv`。
""",
        encoding="utf-8",
    )

    print(f"Wrote {out_data}")
    print(f"Wrote {out_qa}")
    print(f"Wrote {out_readme}")


if __name__ == "__main__":
    main()
