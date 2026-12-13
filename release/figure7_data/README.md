# Climate scenarios

[City profiles](city_typology.csv) pair the present climate and 2020 population with a midcentury climate and 2050 population. Hospital resources are fixed at 2020 levels. The midcentury profile uses the arithmetic means of the component quantities across four models before calculating location quotients. [Individual models](city_typology_by_climate_model.csv) preserve the four estimates separately.

The [exposure](return_period_exposure.csv) and [loss](return_period_loss.csv) curves span 2–500 years. Exposure is in people aged 65 and older. Annual aggregate hospital loss is in constant 2020 CNY. The minimum and maximum bound the four model estimates. The present-climate exposure curve uses the 2020 population.

[Input provenance](source_provenance.csv) · [Ensemble settings](figure7_metadata.json)

The range across climate models describes variation among four projections. To study changes in climate alone, keep the population fixed across the comparison. To compare present and midcentury conditions, use the paired city table above.

[Scenario methods](../../METHODS.md#present-climate-and-midcentury) · [Python examples](../../README.md#explore-a-city)
