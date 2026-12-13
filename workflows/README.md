# Model workflows

To use the existing city estimates, [start with the four English datasets](../data/). To change assumptions or study a different set of inputs, follow the [modeling guide](../docs/modeling.md).

| Task | Code |
|---|---|
| Build the English datasets from the underlying tables | [build_datasets.py](build_datasets.py) |
| Reconstruct winds from CMA best tracks | [Hazard](hazard/) and [radius of maximum wind](windfield_refinement/) |
| Estimate population exposure | [Population](exposure_population/) |
| Estimate hospital resources and potential damage | [Hospitals](health/) |
| Run STORM and compare future conditions | [Scenario models](future_scenario/) and [workflow order](pipeline/code_registry.csv) |
| Calculate relative exposure, loss and supply | [Location quotients](pipeline/common/lq.py) and [city profiles](pipeline/figures/build_figure7_data.py) |
| Rebuild historical results | [Historical stages](pipeline/historical/historical_dag.csv) |
| Draw annual time series | [Plotting scripts](visualization/) |

The [historical reference](diagnostics/historical_reference.py) uses an earlier 1% band for a diagnostic comparison. Use the 5% reference band in the [city profiles](../docs/methods.md#city-profiles) for the main analysis.

Run `python workflows/build_datasets.py --check` from the project root to compare all four English tables with their source data. Omit `--check` to regenerate them. The deeper workflows retain source-language place names, statistical headings and category labels where they serve as data keys.
