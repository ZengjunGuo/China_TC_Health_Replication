# Cyclone risk and hospital resources

Start with a city or choose a year. Tables use six-digit city codes. Read them as strings when joining administrative boundaries. All monetary values are in constant 2020 CNY.

| Table | Rows represent | What to compare |
|---|---|---|
| [Historical city profiles](figure6_data/city_pressure_and_supply.csv) | One city | Exposure, potential hospital losses and physician supply over 2015–2024 |
| [Annual series](figure3_data/annual_tc_medical_risk_2015_2024.csv) | One calendar year | Affected cities, storms, exposure and loss rates |
| [Asset loss rates](figure5_data/fig05b_city_period_loss_rate_2015_2024.csv) | One city | Cumulative loss relative to annual fixed assets summed over ten years |
| [Climate scenarios](figure7_data/city_typology.csv) | One city | Present climate and midcentury conditions |
| [Individual models](figure7_data/city_typology_by_climate_model.csv) | One city and one climate model | Differences across projections |
| [Exposure](figure7_data/return_period_exposure.csv) and [loss](figure7_data/return_period_loss.csv) | A return period | Regional risk from rare events |

## Read a city table

Use `tc_health.read_cities(path)` on the historical profiles, paired climate scenarios or individual model table. The result contains annual quantities, rates and location quotients. Historical quantities in the original file cover ten years. The reader converts them to annual averages. Scenario files already contain annual values.

| Python column | Meaning |
|---|---|
| `population_65plus` | Residents aged 65 or older |
| `exposed_65plus` | Residents aged 65 or older exposed at least once during a year |
| `hospital_assets_cny` | Estimated general hospital fixed assets |
| `hospital_loss_cny` | Potential direct damage to those assets |
| `physicians` | Estimated number of physicians in general hospitals |
| `exposure_rate`, `loss_rate` | Fractions of older residents exposed and assets lost |
| `exposure_lq`, `loss_lq`, `support_lq` | Relative exposure, loss and physician supply |
| `profile` | Joint classification for a city within its period and model |

[Python examples](../README.md#explore-a-city) · [Profile definitions](../METHODS.md#city-profiles) · [Full table inventory](paper_data/metadata/table_manifest.csv) · [Field dictionary](paper_data/metadata/variable_dictionary.csv)
