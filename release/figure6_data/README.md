# 图 6　城市风灾压力与医疗供给

按 city_code 连接 52 城边界。图 6a 用 matching_type 着色。图 6b 的两轴采用老年人口暴露区位熵与医院资产损失区位熵，气泡面积随 loss_100m_rmb_2020 变化。原始供给区位熵保存在 physician_support_location_quotient，绘图字段 support_colour 的上限为 2。盘锦市暴露为零，供给区位熵留空。

数据源为 ../paper_data/historical/city_period_impacts_and_diagnostics.csv。重建命令为 python 05_src/paper_pipeline/figures/build_historical_figures.py。

以 `make validate-supply` 核对 52 城及表 3。重建命令将结果写到 `build/historical_figures/`，保留原表。
