# Analysis tables

This directory contains 47 registered tables for the coastal China study. For a quick comparison, [choose a city table](../) and use the Python reader. Use these tables for the underlying variables, intermediate inputs and sensitivity analyses.

| Directory | Contents |
|---|---|
| [Historical](historical/) | City totals, annual regional impacts, event losses and trend tests for 2015–2024 |
| [Inputs](inputs/) | Hospital resources, gridded population and wind exceedance probabilities |
| [Midcentury](midcentury/) | Four climate models, ensemble summaries and return levels |
| [Comparison](comparison/) | Climate effects and changes in city profiles |
| [Drivers](drivers/) | Contributions of climate, population size, spatial distribution and ageing |
| [Robustness](robustness/) | Grid resolution, population assumptions, reference bands and convergence |
| [Metadata](metadata/) | [Variable dictionary](metadata/variable_dictionary.csv), [sources](metadata/data_sources.csv), [scenarios](metadata/scenario_definitions.csv) and [city codes](metadata/study_cities.csv) |
| [Quality checks](qa/) | Source and catalogue checks |

Use the [manifest](metadata/table_manifest.csv) to locate files and the [source map](metadata/source_to_table_map.csv) to trace inputs. External paths use logical identifiers. Place names and categories in the underlying records retain their original Chinese labels. Use `city_code` when combining tables.

In the return-level tables, present climate with a midcentury population is a climate control. For the present climate with 2020 population use the [exposure curve](../figure7_data/return_period_exposure.csv).

## Read the estimates

Historical figures use reconstructed winds for 2015–2024 and annual estimates of general hospital resources. For historical staffing shares, add physician-years before calculating each city's share. Monetary values are in constant 2020 CNY.

For the midcentury scenarios, we distribute each city's projected population over the grid using population weights and apply its age structure uniformly within the city. Hospital assets and physician supply remain at their 2020 levels. See [Methods](../../METHODS.md) for definitions and [Model workflows](../../REPRODUCIBILITY.md) for inputs.
