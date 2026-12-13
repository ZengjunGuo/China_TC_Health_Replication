# Examples

## Which cities have a larger share of exposure than of physicians?

[Open the notebook](compare_cities.ipynb) to compare all 52 cities, inspect estimates for one city and vary the reference band. The saved outputs can be read directly on GitHub.

## Plot the three distributions

From a checkout, install the plotting extra and run the example. Change the period to `baseline` or `midcentury` for a different set of cities.

```bash
python -m pip install ".[plots]"
python examples/compare_cities.py --period historical --output cities.svg
```

[![Share of exposure, potential loss and physician supply in the ten cities with compound pressure](../docs/cities.svg)](compare_cities.py)

The bars use the same scale. Every percentage refers to all 52 cities. The values across the top sum the shares of the selected cities before rounding.

[Use your own data](../docs/python.md#use-your-own-data) · [What the profiles mean](../docs/methods.md#city-profiles)
