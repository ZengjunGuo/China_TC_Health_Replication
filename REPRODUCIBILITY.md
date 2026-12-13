# 复算条件

## 仓库自带数据

`make ci` 检查登记入口、数值计算、文件散列、47 张表、图 3 和图 7，并从 52 城分项重建表 3，交叉验证图 5b 与图 6。`make test-health` 使用合成输入检查医疗资源处理。`make ci-review` 依次执行两者。

数据版本为 2026.12.12-1。私有复现包的文件登记表仅列随附资源，数值表沿用同一版。图 3 事件数要求风速达标格网与研究城市相交。图 6 色值上限只影响显示。图 7 取组成量均值后再分型。

## 需要另行提供的输入

- H01—H09 需要研究边界、CMA 轨迹、最大风速半径校准资料与 WorldPop 分龄人口。历史模型使用 CLIMADA 6.0.1。
- H10—H14 需要统计年鉴及核订表、医院点位、价格换算数据和历史风场。H10 扫描识别使用 macOS Vision。可直接从核订表进入 H10 面板构建。城市统计口径和地方补充来源见 [METHODS.md](METHODS.md)。
- STORM 阶段使用 CLIMADA 6.1.0、现状和四个未来气候模式的事件目录，以及城市人口预测与城内分配权重。每套目录各 10,000 合成年。数据位置由环境变量指定，见 `.env.example`。环境文件为依赖说明，两个模型环境须分别准备。
- 全部输入输出字段与依赖见 [历史登记表](05_src/paper_pipeline/historical/historical_dag.csv) 和 [情景登记表](05_src/paper_pipeline/code_registry.csv)。原始来源及受限文件不随仓库提供。

## 从项目中间数据重建

在独立目录放置规定的模型文件。H15—H17 读取 520 个城市年度的暴露、损失和综合医院供给结果。若有正式对照目录，计算后将按键比较。分辨率检验需要阶段 01 带缓冲区的完整 0.1° 格网、0.01° 风场及人口和医院资产格网。所有候选输出使用新目录。

```bash
make check-supply-inputs
make build-historical
make check-resolution
make build-history-figures
make build-release-direct PAPER_DATA=build/recomputed/paper_data
make validate-release PAPER_DATA=build/recomputed/paper_data
```

打包时还需同一批情景结果和 QA 清单。可用 `CHINA_TC_HEALTH_SCENARIO_QA` 指定其根目录。重建产物的来源路径和生成时间由实际输入决定。复算图 7 的曲线需要 10,000 年年度序列和事件分块。图 3 的原尺寸渲染依赖宋体和 Times New Roman。版本检查及合成测试不执行完整原始风场重算。
