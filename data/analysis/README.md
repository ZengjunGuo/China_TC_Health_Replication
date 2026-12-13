# Analysis tables

This directory contains 47 registered tables for the coastal China study. For most city comparisons the [English CSVs](../) are the shortest route. Use these tables for the underlying variables, intermediate inputs and sensitivity analyses.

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

Use the [manifest](metadata/table_manifest.csv) to locate files and the [source map](metadata/source_to_table_map.csv) to trace inputs. External paths use logical identifiers. Place names and categories in the underlying records retain their original Chinese labels. Join them to [English names](../../workflows/city_names.csv) using `city_code`.

In the return-level tables, present climate with a midcentury population is a climate control. For the present climate with 2020 population use [return_periods.csv](../return_periods.csv).
