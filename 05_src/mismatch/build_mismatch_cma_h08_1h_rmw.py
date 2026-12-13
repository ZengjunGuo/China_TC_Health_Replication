#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
错配诊断（修正后主线：补 CMA 卫星 RMW、开阔风口径，不做地表粗糙度）：
区位熵 D/R/S 三维 + 四型，沿用D096锁定的综合医院医师供给口径。

三维区位熵（份额分母均为 52 城合计）：
  需求压力 D = 老年(65+)暴露份额 ÷ 老年(65+)人口份额   （暴露取 any-event、≥17.2 m/s 口径）
  损失压力 R = 综合医院资产损失份额 ÷ 资产份额
  灾时供给 S = 综合医院【医师】份额 ÷ 老年暴露份额      （只用综合医院医师；床位供给口径已弃用）

★ 一致 1% 容差（本研究的稳健性约定，对 D、R、S 三维统一施加）：
  区位熵 1.0 为基准；落在均衡带 [LO, HI] = [0.99, 1.01] 的比值视为"≈1（相对均衡）"。
  之所以设此带：区位熵无公认理论切点（参见 IMPLAN、美联储关于 LQ 的说明），1.00x 量级的
  微小偏离多源于聚合/舍入噪声，不应据此翻转分型；故设一对称窄带防止边界误判。判别据此带：
    需求突出  D > 1.01
    供给受限  S < 0.99
    损失偏高  R > 1.01
四型：
  D ≤ 1.01                       → non_prominent（需求不突出）
  D > 1.01 且 S ≥ 0.99           → pressure_supported（有需求压力但医师供给可支撑）
  D > 1.01 且 S < 0.99 且 R > 1.01 → compound_mismatch（复合错配）
  D > 1.01 且 S < 0.99 且 R ≤ 1.01 → single_pressure_supply_constraint（单一压力·供给受限）

口径说明：本分支只改变与致灾相关的两项——exposed65（修正后暴露）与 loss（修正后损失）；
pop65、综合医院资产、医师、床位均与致灾无关，直接取自原诊断（数值一致），保证可比。

输入：
  暴露 04_model/exposure_population_cma_h08_1h_rmw/elderly_population_exposure_city_year_2015_2024.csv
  损失 04_model/impact/health_assets_cma_h08_1h_rmw_constant2020/..._impact_city_year_..._rmb_2020.csv
  原诊断(仅取与致灾无关列) 04_model/mismatch/city_period_mismatch_diagnostic_cma_h08_1h_constant2020.csv
输出：
  04_model/mismatch/city_period_mismatch_diagnostic_cma_h08_1h_rmw_constant2020.csv

运行：python 05_src/mismatch/build_mismatch_cma_h08_1h_rmw.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "04_model/exposure_population_cma_h08_1h_rmw/elderly_population_exposure_city_year_2015_2024.csv"
IMP = ROOT / "04_model/impact/health_assets_cma_h08_1h_rmw_constant2020/general_hospital_fixed_asset_impact_city_year_2015_2024_rmb_2020.csv"
ML = ROOT / "04_model/mismatch/city_period_mismatch_diagnostic_cma_h08_1h_constant2020.csv"
OUT = ROOT / "04_model/mismatch/city_period_mismatch_diagnostic_cma_h08_1h_rmw_constant2020.csv"
LO, HI = 0.99, 1.01   # 一致 1% 均衡带：D/R/S 三维统一施加


def classify(D, S, R):
    """四型分型。一致 1% 容差：D、R 须 > HI(1.01) 才算"突出/偏高"；S < LO(0.99) 才算"受限"。"""
    if not (D > HI):                       # 需求不突出（含 D∈[0.99,1.01] 均衡带）
        return "non_prominent"
    if pd.isna(S) or S >= LO:              # 医师供给充足（含 S∈[0.99,1.01] 均衡带）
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
