# TC Health

**Tropical cyclone risk and hospital resources in coastal China**

[City data](data/cities.csv) · [Figures](docs/figures/) · [Python examples](examples/compare_cities.ipynb) · [Methods](docs/methods.md) · [Model workflows](workflows/) · [Tests](https://github.com/ZengjunGuo/tc-health/actions/workflows/ci.yml)

Where are older people most exposed to cyclone winds, and how well does physician supply match that exposure? TC Health links wind fields to population and hospital data for **52 coastal cities in China**. Use the historical record (2015–2024) to compare cities, or explore how their risk changes under four midcentury climate projections.

[![Coastal cities under present and midcentury conditions, with return levels for exposure and potential hospital damage](docs/figures/climate-scenarios.png)](docs/figures/climate-scenarios.png)

With hospital resources held at 2020 levels, **15 cities in the baseline and 20 at midcentury** combine high exposure and loss rates with a low share of physicians relative to exposure. [Explore the scenarios](docs/figures/#present-climate-and-midcentury) · [Download return levels](data/return_periods.csv)

## Explore a city

Open [cities.csv](data/cities.csv) in a spreadsheet, or install the Python package with the four English datasets included. Python 3.10 or later is required.

```bash
python -m pip install git+https://github.com/ZengjunGuo/tc-health.git
tc-health Shenzhen
```

| Shenzhen | People aged 65+ exposed per year | Potential hospital losses per year¹ | Physicians |
|---|---:|---:|---:|
| 2015–2024 average | 380,396 | 13,174,217 | 15,867 |
| Present climate | 255,474 | 8,262,146 | 16,564 |
| Midcentury | 4,212,990 | 23,299,490 | 16,564 |

¹ Constant 2020 CNY. The historical row averages ten years of reconstructed winds. The two scenarios use synthetic storms and hold hospital assets and physician supply at 2020 levels.

## Compare cities in Python

```python
import tc_health as tc

# Where is the largest share of older residents exposed each year?
cities = tc.cities("baseline")
cities["exposed_pct"] = 100 * cities.exposure_rate
print(cities.nlargest(5, "exposed_pct")[["city", "exposed_pct"]])

# How much do the four climate models differ for one city?
models = tc.models().query("city == 'Zhanjiang'")
print(models[["climate_model", "exposed_65plus", "hospital_loss_cny"]])
```

[Use your own city data](docs/python.md#use-your-own-data) · [Plot the ten cities](examples/) · [Read the field guide](data/)

## Where exposure and hospital losses diverge

[![Annual and cumulative exposure among residents aged 65 and older in coastal China, 2015–2024](docs/figures/older-adult-exposure.png)](docs/figures/older-adult-exposure.png)

Each annual map counts residents aged 65 or older in areas where cyclone winds reached 17.2 m/s. The map on the left sums these counts across the decade. [Wind fields and station observations](docs/figures/#cyclone-winds) · [Study design](docs/figures/#study-design)

[![Ten cities account for 23.4% of exposure, 59.2% of potential hospital asset losses and 12.8% of physicians](docs/cities.svg)](examples/compare_cities.py)

Haikou accounted for 16.2% of potential hospital damage but only 1.4% of exposure among older residents. Across the ten cities shown, the shares were **59.2% of potential losses, 23.4% of exposure and 12.8% of physicians**. [How the cities are selected](docs/methods.md#city-profiles)

## Data

| Download CSV | Coverage |
|---|---|
| [Cities](data/cities.csv) | Annual averages, rates and physician supply for 52 cities in three periods |
| [Annual totals](data/annual.csv) | Cyclones, exposure by age and hospital losses across the study area, 2015–2024 |
| [Climate models](data/models.csv) | Four midcentury estimates for each city |
| [Return levels](data/return_periods.csv) | Regional exposure and loss at return periods from 2 to 500 years |

Exposure counts residents aged 65 or older in cells where cyclone winds reach 17.2 m/s at least once during a year. Losses are model estimates of direct damage to general hospital fixed assets. Physician counts estimate staffing in those hospitals. [Data sources and definitions](docs/methods.md)

The [underlying tables](data/analysis/) and [wind and impact models](workflows/) are available separately from the Python interface. Original tracks, hospital locations, yearbooks, boundaries and population rasters must be obtained from their providers. No separate redistribution license is included.
