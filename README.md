# TC Health

**Tropical cyclone risk and hospital resources in coastal China**

[City data](release/figure6_data/city_pressure_and_supply.csv) · [Annual estimates](release/figure3_data/annual_tc_medical_risk_2015_2024.csv) · [Climate scenarios](release/figure7_data/city_typology_by_climate_model.csv) · [Python examples](#explore-a-city) · [Methods](METHODS.md) · [Model workflows](REPRODUCIBILITY.md)

Where do cyclone winds expose the most older adults, and how does the distribution of hospital physicians compare? TC Health brings together wind exposure, potential damage to general hospitals and physician supply for 52 coastal cities in China. Explore the 2015–2024 record or compare present and midcentury conditions using five synthetic cyclone catalogues.

## Explore a city

Open the [city table](release/figure6_data/city_pressure_and_supply.csv) directly, or compare three periods in a local checkout. This example uses Shenzhen. Choose another city from the [list of codes](release/paper_data/metadata/study_cities.csv).

```bash
git clone https://github.com/ZengjunGuo/tc-health.git
cd tc-health
python -m pip install .
python examples/compare_cities.py 440300
```

The output reports annual exposure among people aged 65 and older, potential hospital losses in constant 2020 CNY and the number of physicians. The historical row averages ten years. The two scenarios use synthetic cyclones and hold hospital assets and staffing at 2020 levels.

To compare cities, load the table in Python. Each city’s rates are measured against all 52 cities, so filter the rows **after** loading.

```python
from tc_health import read_cities

cities = read_cities("release/figure6_data/city_pressure_and_supply.csv")
print(cities.nlargest(5, "exposure_rate")[["city_name", "exposure_rate", "support_lq"]])

models = read_cities("release/figure7_data/city_typology_by_climate_model.csv")
print(models.loc[models.city_code == "440300", ["climate_model", "hospital_loss_cny"]])
```

## Explore the data

| Question | Open a table |
|---|---|
| Which cities face high exposure and high hospital loss rates? | [City profiles](release/figure6_data/city_pressure_and_supply.csv) |
| How does exposure change from year to year? | [Annual exposure and hospital losses](release/figure3_data/annual_tc_medical_risk_2015_2024.csv) |
| How much do climate models differ for one city? | [City estimates by model](release/figure7_data/city_typology_by_climate_model.csv) |
| What levels of regional loss are associated with rare events? | [Hospital losses by return period](release/figure7_data/return_period_loss.csv) |

Exposure counts residents aged 65 or older in areas where winds reach 17.2 m/s at least once during a year. Estimated losses cover direct damage to general hospital fixed assets, in constant 2020 CNY. [Definitions and sources](METHODS.md)

## Compare your own cities

Install from GitHub with Python 3.10 or later.

```bash
python -m pip install git+https://github.com/ZengjunGuo/tc-health.git
```

`risk_profile` works with any set of cities. Give it one row per city from the same period, a consistent currency and a common wind threshold. These illustrative values show the required inputs.

```python
import pandas as pd
from tc_health import risk_profile

sample = pd.DataFrame({
    "city": ["A", "B", "C"],
    "population_65plus": [10000, 12000, 8000],
    "exposed_65plus": [4200, 1300, 500],
    "hospital_assets_cny": [1.2e8, 1.5e8, 0.8e8],
    "hospital_loss_cny": [2.5e6, 0.6e6, 0.4e6],
    "physicians": [150, 220, 130],
})
result = risk_profile(sample)
print(result[["city", "exposure_lq", "loss_lq", "support_lq", "profile"]])
```

The three location quotients compare each city with the group. An exposure quotient of 2 means twice the regional exposure rate. The loss quotient compares losses per unit of hospital assets in the same way. A support quotient of 0.5 means the city has half as many physicians per exposed resident as the group as a whole.

By default, the compound profile identifies cities with exposure and loss quotients above 1.05 and a support quotient below 0.95. Calculate the quotients before filtering cities so that the reference group stays the same. Where exposure is zero, the support quotient is undefined.

## Work with the models

[Set up a model run](REPRODUCIBILITY.md) · [Read the data guide](release/)

[Wind fields](05_src/hazard/) · [Population exposure](05_src/exposure_population/) · [Hospital resources](05_src/health/) · [Climate scenarios](05_src/future_scenario/) · [Figures](05_src/visualization/)

[Analysis tables](release/paper_data/) are available directly. Running the models from original inputs requires tracks, hospital locations, yearbooks, boundaries and population rasters from their respective providers.
