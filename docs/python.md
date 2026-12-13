# Python and command line

Install the package from GitHub with Python 3.10 or newer. The four tables ship with the package and work offline.

```bash
python -m pip install git+https://github.com/ZengjunGuo/TC-Health-Risk.git
tc-health Shenzhen
tc-health 440300 --period historical
tc-health --period midcentury --csv > midcentury.csv
```

## Read a table

Each call returns a new pandas DataFrame. [Fields and units](../data/)

```python
import tc_health as tc

city = tc.city("Haikou")             # Three rows for one city
history = tc.cities()                # 52 historical annual averages
baseline = tc.cities("baseline")     # Present climate
future = tc.cities("midcentury")     # Mean of four sets of projected impacts
all_periods = tc.cities(None)        # All 156 city and period combinations
regional = tc.annual()               # Annual totals, 2015–2024
models = tc.models()                 # City estimates by climate model

levels = tc.return_periods()
loss = levels.query("metric == 'hospital_loss_cny' and return_period_years == 100")
print(loss[["present_climate_baseline", "midcentury_four_model_mean"]])
```

## Read a local source table

`tc.read_cities(path)` reads the [historical profiles](../data/figures/city_profiles/city_pressure_and_supply.csv), [paired scenarios](../data/figures/scenarios/city_typology.csv) or [individual models](../data/figures/scenarios/city_typology_by_climate_model.csv). It retains each source city name and computes the quotients separately for each period and climate model. It also works with copies downloaded from earlier versions of this repository.

```python
from tc_health import read_cities

profiles = read_cities("data/figures/city_profiles/city_pressure_and_supply.csv")
print(profiles.loc[profiles.city_code == "440300", ["exposure_rate", "loss_rate", "support_lq"]])
```

## Use your own data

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

The reference population is the set of rows you supply. To preserve the 52-city comparison, calculate first and filter afterwards. Each input column needs a positive total. Zero exposure in a city yields a missing support quotient. The default reference band is 0.95 to 1.05 inclusive. Use `risk_profile(sample, tolerance=0.10)` to widen it to 0.90–1.10.
