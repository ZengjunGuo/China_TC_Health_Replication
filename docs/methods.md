# Measuring cyclone risk and physician supply

The study covers 52 coastal cities in China. Sansha was excluded from the original 53-city frame because it lacked a continuous statistical series. [City codes](../data/analysis/metadata/study_cities.csv) link the geographic units to the source records.

[![Study design linking cyclone winds, older adults and hospital resources](figures/study-design.png)](figures/study-design.png)

## Wind and exposure

The historical analysis uses China Meteorological Administration best tracks for 2015–2024. An hourly Holland (2008) wind model uses the radius of maximum wind from satellite observations where available and a calibrated relationship elsewhere. Of the 284 tracks, 89 reach 17.2 m/s in at least one cell intersecting a study city.

Exposure counts residents aged 65 or older in the annual union of grid cells reaching the threshold. A resident exposed to two storms in a year contributes once. Adding yearly counts across the decade gives person-years. The English city table divides ten-year totals by ten. The [annual table](../data/annual.csv) also includes residents aged 80 and older.

[![Modeled winds and station observations for six tropical cyclones](figures/cyclone-winds.png)](figures/cyclone-winds.png)

The six event–station comparisons use 523 paired wind observations. Correlations range from 0.64 to 0.94 and root mean square errors from 6.0 to 9.0 m/s. [Full-size figure and panel guide](figures/#cyclone-winds)

## General hospitals

Potential direct loss combines wind intensity, estimated hospital fixed assets and CLIMADA’s regional tropical cyclone damage function for mainland China. Values are in constant 2020 CNY. These estimates describe physical assets. They do not measure hospital closures or patient outcomes.

We estimate general hospital beds using the provincial share for each year. In 2015–2016 the source covers hospitals and health centres together. Later years use hospital beds. Beds and fixed assets per bed determine the asset proxy.

To estimate physicians in general hospitals, multiply the citywide count of licensed physicians and assistant physicians by the national fraction working in general hospitals in the same year. Both counts in the fraction use the same occupational definition. The denominator includes all healthcare institutions. The 2015 and 2016 city yearbooks report the input as doctors.

For example, the [2020 national table](https://www.nhc.gov.cn/mohwsbwstjxxzx/tjtjnj/202305/03b91f308f7843e681e70c63e86781ff/files/1740022548902_91015.pdf#page=26) reports 1,589,521 physicians in general hospitals out of 4,085,689 across all institutions. Applying the 38.9046% share gives an estimated 342,026 across the 52 cities. Within a year the national factor cancels from city shares. Across years we apply the appropriate factor first, then sum physician-years. This [ratio estimate](https://www150.statcan.gc.ca/n1/pub/12-001-x/1994001/article/14436-eng.pdf#page=8) assumes the national fraction approximates each city’s fraction. [WHO workforce definitions](https://iris.who.int/bitstream/handle/10665/259360/9789241513111-eng.pdf#page=37) describe the institutional denominator.

### Local source checks

[Jiaxing’s 2018 table](https://zjjcmspublic.oss-cn-hangzhou-zwynet-d01-a.internet.cloud.zj.gov.cn/jcms_files/jcms1/web2778/site/attach/0/4b6d8167b9ea43f7828147ad4b3bc1dc.pdf#page=1) records 82 hospitals, 23,050 hospital beds and 12,340 citywide physicians. Sanya’s 2025 yearbook reports 4,410 hospital beds and 3,911 citywide physicians for 2024 in [Table 13-5](https://tjj.sanya.gov.cn/tjjsite/attachment/2025nj/2025-256.png) and [Table 13-6](https://tjj.sanya.gov.cn/tjjsite/attachment/2025nj/2025-257.png).

Jiaxing reports general hospital physicians separately in four years. The mean absolute percentage error across those four comparisons is 1.97%, calculated before rounding.

| Year and source | Citywide | General hospitals | Estimate | Relative error |
|---|---:|---:|---:|---:|
| [2018](https://zjjcmspublic.oss-cn-hangzhou-zwynet-d01-a.internet.cloud.zj.gov.cn/jcms_files/jcms1/web2778/site/attach/0/4b6d8167b9ea43f7828147ad4b3bc1dc.pdf#page=1) | 12,340 | 4,920 | 4,964 | +0.89% |
| [2021](https://zjjcmspublic.oss-cn-hangzhou-zwynet-d01-a.internet.cloud.zj.gov.cn/jcms_files/jcms1/web3104/site/attach/0/b5f54da523e04a83ad8855322b8a6a2e.pdf#page=1) | 17,729 | 6,694 | 6,842 | +2.22% |
| [2022](https://zjjcmspublic.oss-cn-hangzhou-zwynet-d01-a.internet.cloud.zj.gov.cn/jcms_files/jcms1/web3104/site/attach/0/5c7e29e4d36e4336bb8e91056631f1d7.pdf#page=1) | 20,366 | 7,792 | 7,780 | −0.16% |
| [2023](https://zjjcmspublic.oss-cn-hangzhou-zwynet-d01-a.internet.cloud.zj.gov.cn/jcms_files/jcms1/web3104/site/attach/0/4b67965a3ae046a08819c5dead2293c8.pdf#page=1) | 22,351 | 8,665 | 8,266 | −4.60% |

## City profiles

A location quotient compares a city’s share of one measure with its share of another. Each share uses the same cities and period.

| Quotient | Numerator | Denominator |
|---|---|---|
| Exposure | Share of exposed older residents | Share of older residents |
| Loss | Share of potential hospital losses | Share of hospital assets |
| Support | Share of general hospital physicians | Share of exposed older residents |

Exposure and loss are elevated above 1.05. Support is low below 0.95. Both endpoints belong to the reference band. Panjin has no historical exposure, so its support quotient is undefined. Neither pressure is elevated there.

| Profile | Interpretation | Cities in 2015–2024 |
|---|---|---:|
| `low_pressure` | Neither exposure nor loss is elevated | 22 |
| `supported` | At least one pressure is elevated and support is at least 0.95 | 7 |
| `exposure` | Only exposure is elevated and support is low | 13 |
| `asset_loss` | Only loss is elevated and support is low | 0 |
| `compound` | Both are elevated and support is low | 10 |

The ten cities in the last group account for 23.4% of older adults’ exposure, 59.2% of potential loss and 12.8% of physician supply. The first two quotients compare rates. The support quotient describes the relative distribution of physicians, with no clinical staffing threshold implied.

## Present climate and midcentury

Each STORM catalogue spans 10,000 synthetic years. The baseline pairs present climate with [WorldPop](https://data.worldpop.org/) population estimates for 2020. The midcentury analysis uses four future climate models. [Zhang et al.](https://doi.org/10.6084/m9.figshare.24229933.v2) provide 2050 city totals and ages under the F2-M3 pathway. [Chen et al.](https://doi.org/10.1038/s41597-020-0421-y) provide the relative distribution within cities. Hospital assets and physicians remain fixed at their 2020 configuration.

We average the component quantities across the four models before calculating the city quotients. The compound profile applies to 15 cities in the baseline and 20 at midcentury. These are conditional risk estimates. Differences between the ten-year historical average and the synthetic baseline also reflect the different event samples and population inputs.

[Methods and parameters](../data/analysis/metadata/method_parameters.csv) · [Scenario definitions](../data/analysis/metadata/scenario_definitions.csv) · [Inputs and models](modeling.md)
