# 中国沿海城市热带气旋风灾与医疗服务供给

2015—2024 年中国沿海 52 城的历史分析采用 CMA 最佳路径和 H08 风场。现状与中叶风险评估采用五套 STORM 事件目录。中叶结果按给定人口和气候条件计算，医院配置固定在 2020 年。

## 复核主要结果

历史期 10 个复合承压城市占老年人口风灾暴露的 23.4%、综合医院固定资产潜在直接损失的 59.2%，医师供给份额为 12.8%。[方法与数据依据](METHODS.md)给出逐年折算公式、四个地方统计对照和表 3。现状气候与中叶情景下的复合承压城市分别为 15 城和 20 城。

在仓库根目录使用 Python 3.12。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r environment/requirements-health-validation.txt
make ci-review PYTHON=python
python 05_src/paper_pipeline/release/check_supply.py --package --table build/table3.csv
```

最后一条命令按城市代码重算区位熵、类型和三列份额，导出未取整的表 3。导出文件需使用新路径。验证无需下载年鉴、风场或行政边界。

## 数据与代码

| 入口 | 用途 |
|---|---|
| [论文数据](release/paper_data/README.md) | 47 张登记表、数据字典、情景和来源 |
| [绘图数据](release/README.md) | 图 3、5b、6、7 的取数和交叉检查 |
| [历史实证](05_src/paper_pipeline/historical/historical_dag.csv) | H01—H19 的入口、输入、输出和依赖 |
| [情景分析](05_src/paper_pipeline/code_registry.csv) | 格网、人口、风场、影响、变化归因和发布校验 |
| [复算条件](REPRODUCIBILITY.md) | 从已有数据重算的命令及外部输入 |

此仓库用于私有复核。原始年鉴、医院点位、轨迹文件、人口栅格与行政界线均需从各自来源获取。仓库未授予公开再分发许可。
