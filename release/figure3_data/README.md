# 图3绘图数据

`annual_tc_medical_risk_2015_2024.csv`是修订版图 3 的年度表。2018 年损失按订正后的嘉兴床位数重算。用 `05_src/paper_pipeline/figures/build_historical_figures.py` 生成表格，再由`05_src/visualization/plot_annual_tc_medical_risk.py`直接重绘。

图 3a 统计沿海城市的强风覆盖。一个热带气旋在至少一个与研究城市相交的格网内
达到 17.2 m/s，就计入当年的 `tc_event_count`，同一气旋只计一次。
`affected_city_count` 统计当年至少有一个相交格网达到这一风速的城市数。

格网内的老年人口可以为零。2018 年共有 13 个气旋达到上述标准，其中 11 个造成
65 岁及以上人口暴露。人口暴露与综合医院固定资产潜在直接损失沿用 D096 的
RMW 修正风场和 2020 年不变价口径。

运行：

```bash
python 05_src/visualization/plot_annual_tc_medical_risk.py
```

本版重绘尺寸为 6547 × 1495，PNG 的 SHA-256 为
`6121cc63abcc415c5db60829d4e7519ff51e43a9fed68843e062a3562ace65be`。
该值对应订正后的图 3，原稿中的嵌入图保留原样。不同系统字体或渲染环境可能改变 PNG 字节。
