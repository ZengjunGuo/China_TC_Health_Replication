# TC Health in figures

[Wind model](#cyclone-winds) · [Exposure](#older-adults-exposed-to-cyclone-winds) · [Hospital resources](#hospital-resources) · [Scenarios](#present-climate-and-midcentury) · [Study design](#study-design)

## Cyclone winds

[![Holland wind field, China coastal cyclone tracks, annual maximum winds and station comparisons for six typhoons](cyclone-winds.png)](cyclone-winds.png)

The upper panels show the wind model, historical tracks and mean annual maximum wind speed over 2015–2024. The lower panels compare modeled and observed winds at six stations. Circles mark observations. The dashed line marks closest approach. RMSE is in m/s.

[Full size](cyclone-winds.png) · [Wind model](../../workflows/hazard/) · [Wind and exposure methods](../methods.md#wind-and-exposure)

## Older adults exposed to cyclone winds

[![Cumulative and annual exposure among people aged 65 and older in coastal China from 2015 through 2024](older-adult-exposure.png)](older-adult-exposure.png)

The left map sums exposure over ten years in person-years. The ten maps on the right count each exposed resident once per year, even if several cyclones crossed the same grid cell. The threshold is 17.2 m/s. The two legends use different scales.

[Full size](older-adult-exposure.png) · [Annual series](../../data/annual.csv) · [Exposure model](../../workflows/exposure_population/)

## Hospital resources

[![Shares of exposure, hospital asset losses and physician supply for ten coastal cities](../cities.svg)](../cities.svg)

Each bar shows a city's share of the total across all 52 cities. A city can account for a large share of potential hospital damage even when relatively few older residents are exposed. The physician estimates cover general hospitals.

[City data](../../data/cities.csv) · [Draw the chart](../../examples/compare_cities.py) · [City profiles](../methods.md#city-profiles)

## Present climate and midcentury

[![City profiles in the baseline and midcentury scenarios and return levels for exposure and hospital asset loss](climate-scenarios.png)](climate-scenarios.png)

The maps compare a present-climate baseline with 2020 population and a midcentury scenario with projected 2050 population. Both use the same 2020 hospital assets and physician supply. The curves compare regional exposure and annual aggregate hospital losses. The pink line is the mean across four climate models. Shading spans their minimum and maximum.

[Full size](climate-scenarios.png) · [Model estimates](../../data/models.csv) · [Return levels](../../data/return_periods.csv)

## Study design

[![From historical and synthetic cyclone tracks to wind fields, exposure, hospital damage and physician supply](study-design.png)](study-design.png)

Annual wind footprints determine population exposure. Event footprints determine damage to hospital assets. City profiles compare these two pressures with the distribution of physicians.

[Full size](study-design.png) · [Methods](../methods.md) · [Model workflows](../../workflows/) · [Back to TC Health](../../)
