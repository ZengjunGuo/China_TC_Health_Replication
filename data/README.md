# Data guide

For a city comparison, start with [cities.csv](cities.csv). Each row describes one city under one set of conditions. Read `city_code` as a six-digit string. To join a boundary file, use the code rather than the English name.

| File | Rows | Unique key |
|---|---:|---|
| [cities.csv](cities.csv) | 156 | `city_code`, `period` |
| [annual.csv](annual.csv) | 10 | `year` |
| [models.csv](models.csv) | 208 | `city_code`, `climate_model` |
| [return_periods.csv](return_periods.csv) | 998 | `metric`, `return_period_years` |

## City and model fields

| Field | Meaning |
|---|---|
| `city_code`, `city`, `province` | Administrative code, English city name and provincial unit |
| `period` | `historical` for the 2015–2024 average, `baseline` for present climate and 2020 population, `midcentury` for future climate and 2050 population |
| `population_65plus` | Residents aged at least 65 |
| `exposed_65plus` | Residents of that age exposed to cyclone winds of at least 17.2 m/s in a year |
| `hospital_assets_cny` | Estimated stock of general hospital fixed assets, constant 2020 CNY |
| `hospital_loss_cny` | Potential direct loss to those assets per year, constant 2020 CNY |
| `physicians` | Estimated number of licensed physicians and assistant physicians working in general hospitals |
| `exposure_rate`, `loss_rate` | Annual exposure divided by population aged 65+, and potential loss divided by hospital assets. Multiply by 100 for percentages. |
| `population_share`, `exposure_share`, `asset_share`, `loss_share`, `physician_share` | Fractions of that period’s 52-city totals, from 0 to 1 |
| `exposure_lq`, `loss_lq`, `support_lq` | Location quotients relative to the same 52 cities. Support is missing where exposure is zero. |
| `profile` | [Pressure and supply category](../docs/methods.md#city-profiles) |
| `climate_model` | Name of one of the four future climate models in models.csv |

Historical counts, assets and losses are annual means. A ratio of these means gives the ratio of the ten-year sums. Scenario rows report expected annual impacts and fixed hospital resources. Summing across periods would count each city three times.

## Annual series and return levels

In [annual.csv](annual.csv), `catalogue_events` counts tracks and `wind_events` counts storms reaching the wind threshold in the study area. The latter can affect cells with zero older residents. The 80+ population is included in the 65+ population. `affected_cities` counts cities with at least one qualifying wind footprint.

In [return_periods.csv](return_periods.csv), select `exposed_65plus` for people or `hospital_loss_cny` for annual aggregate loss. Read across a row to compare the present climate with four climate models. The minimum and maximum describe model spread. Annual exceedance probability is the reciprocal of the return period.

## More detail

The [analysis tables](analysis/) retain the original place names and statistical categories used in the input records. [Figure inputs](figures/) contain the exact series behind the historical and scenario comparisons. Use [build_datasets.py](../workflows/build_datasets.py) to trace the English tables back to those files.
