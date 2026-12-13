# TC Health Risk

**Tropical cyclone winds, older adults and hospital resources in coastal China**

[Zengjun Guo](https://zengjunguo.github.io/) · Peking University

[Quick start](#explore-a-city) · [City data](data/cities.csv) · [Notebook](examples/compare_cities.ipynb) · [Methods](docs/methods.md) · [Model workflows](workflows/) · [Figures](docs/figures/)

Where do tropical cyclone winds put older residents and hospitals at risk, and how many physicians serve those cities? We compare exposure among residents aged 65 and older, potential damage to general hospitals and estimated physician supply across **52 coastal cities in China**. The analysis covers 2015–2024 and compares present climate with midcentury projections.

## Study design

[![Study design linking cyclone tracks and wind fields with population, hospital assets and physician supply](docs/figures/study-design.png)](docs/figures/study-design.png)

Annual maximum winds determine how many older residents experience strong winds at least once a year. Individual storm footprints determine potential damage to hospital assets. The [city profiles](docs/methods.md#city-profiles) compare exposure and loss rates with the availability of physicians per exposed resident.

## Wind field reconstruction and validation

[![Holland wind field, cyclone tracks, mean annual maximum winds and validation against six stations](docs/figures/cyclone-winds.png)](docs/figures/cyclone-winds.png)

We used the Holland (2008) model to reconstruct hourly winds from best tracks published by the China Meteorological Administration. The six station comparisons pair **523 observations** with modeled winds. Correlations range from 0.64 to 0.94 across the six storms. [Wind model](workflows/hazard/) · [Radius of maximum wind](workflows/windfield_refinement/)

## Exposure of older adults

[![Cumulative and annual exposure of residents aged 65 and older in coastal China, 2015–2024](docs/figures/older-adult-exposure.png)](docs/figures/older-adult-exposure.png)

The annual maps count residents aged 65 or older where cyclone winds reached 17.2 m/s. The map on the left sums those counts over the decade in person-years. [Annual estimates](data/annual.csv)

In ten cities, both the exposure rate and the hospital asset loss rate exceeded the regional benchmark, while the share of physicians fell below the share of exposed residents. Together these cities accounted for **23.4% of exposure, 59.2% of potential hospital losses and 12.8% of physicians**. [City estimates](data/cities.csv)

## Present climate and midcentury

[![City profiles and return levels for exposure and hospital losses under present and midcentury conditions](docs/figures/climate-scenarios.png)](docs/figures/climate-scenarios.png)

With hospital assets and physician supply held at 2020 levels, **15 cities in the baseline and 20 at midcentury** meet the same criteria. The curves show how exposure and potential hospital losses vary with return period. The shaded bands span the four climate models. [Model estimates](data/models.csv) · [Return levels](data/return_periods.csv)

## Explore a city

Open [cities.csv](data/cities.csv) in a spreadsheet, or install the Python package with the four English datasets included. Python 3.10 or later is required.

```bash
python -m pip install git+https://github.com/ZengjunGuo/TC-Health-Risk.git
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

[Use your own city data](docs/python.md#use-your-own-data) · [Compare cities](examples/) · [Field definitions](data/)

## Data

| Download CSV | Coverage |
|---|---|
| [Cities](data/cities.csv) | Annual averages, rates and physician supply for 52 cities in three periods |
| [Annual totals](data/annual.csv) | Cyclones, exposure by age and hospital losses across the study area, 2015–2024 |
| [Climate models](data/models.csv) | Four midcentury estimates for each city |
| [Return levels](data/return_periods.csv) | Regional exposure and loss at return periods from 2 to 500 years |

Exposure counts residents aged 65 or older in cells where cyclone winds reach 17.2 m/s at least once during a year. Losses are model estimates of direct damage to general hospital fixed assets. Physician counts estimate staffing in those hospitals. [Data sources and definitions](docs/methods.md)

The [underlying tables](data/analysis/) and [wind and impact models](workflows/) are available separately from the Python interface. Original tracks, hospital locations, yearbooks, boundaries and population rasters must be obtained from their providers. No separate redistribution license is included.

## Related research

[TC Lifeline Risk](https://github.com/ZengjunGuo/TC-Lifeline-Risk) compares physical damage with disruptions to commuting and electricity supply across 3,330 settlements worldwide.
