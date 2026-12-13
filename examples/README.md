# Examples

## Which cities have a larger share of exposure than of physicians?

[Open the notebook](compare_cities.ipynb) to compare all 52 cities, inspect estimates for one city and vary the reference band. The saved outputs can be read directly on GitHub.

## Compare exposure, hospital losses and physician supply

Each circle represents one city. Cities in the upper right have both a higher rate of wind exposure among older adults and a higher rate of potential hospital asset loss than the regional average. The gray bands mark the range from 0.95 to 1.05 around each average.

Color compares the city’s share of physicians with its share of exposed older adults. Pink indicates a smaller share of physicians, green a larger one. Values of 2 or more share the same shade of green. Panjin appears in gray because it had no historical exposure.

Circle size shows potential direct losses in millions of 2020 CNY. The historical plot sums losses over 2015–2024, with Haikou and Zhuhai in the inset. Use `baseline` or `midcentury` to plot expected annual losses for the same 52 cities under either climate scenario.

From the repository root, run

```bash
python -m pip install ".[plots]"
python -m examples.compare_cities --period historical --output cities.svg
```

[Use your own data](../docs/python.md#use-your-own-data) · [What the profiles mean](../docs/methods.md#city-profiles)
