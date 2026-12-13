# 论文数据与绘图表

数值基准为 2026.12.12-1。医师供给采用逐年同机构范围比例，历史期累计医师人年，现状与中叶固定 2020 年配置。计算与核对依据见 [METHODS.md](../METHODS.md)。

| 目录 | 内容 | 验证命令 |
|---|---|---|
| [paper_data](paper_data/) | 47 张登记表、参数、来源与校验值 | `make validate-release` |
| [figure3_data](figure3_data/) | 强风影响范围、年度暴露和损失 | `make validate-figure3` |
| [figure5_data](figure5_data/) | 分城市期间损失率 | `make validate-supply` |
| [figure6_data](figure6_data/) | 历史分型、供给色值、损失气泡 | `make validate-supply` |
| [figure7_data](figure7_data/) | 现状与中叶分型、2—500 年重现水平 | `make validate-figure7` |

图 3 的事件数按相交格网达到 17.2 m/s 的气旋去重，格网内可以没有老年人口。论文年度总表的同名字段统计全部轨迹事件。图 7 现状风险基线使用 2020 年人口，气候效应对照另用中叶人口。

校验包含表内与跨表关系。重新计算风场、医院资源和人口暴露还需要相应的模型输入及环境。各表的来源和字段定义见 [数据说明](paper_data/README.md)。
