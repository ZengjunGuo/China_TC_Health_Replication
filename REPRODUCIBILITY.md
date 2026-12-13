# Running the wind and impact models

Use the [Python interface](README.md#explore-a-city) for the existing 52-city data. The workflows below are for changing model inputs, running individual stages or reconstructing the analysis from local data. Run commands from the repository root.

## Historical winds and hospital resources

[Historical workflow](05_src/paper_pipeline/historical/historical_dag.csv) lists inputs, outputs, entry points and dependencies for each stage. The reference simulation used CLIMADA 6.0.1.

| Stages | Inputs | Calculation |
|---|---|---|
| H01–H07 | City boundaries, CMA tracks, satellite size observations | Build the 0.01° grid, calibrate the radius of maximum wind and compute hourly H08 wind footprints |
| H08–H09 | Age-specific WorldPop rasters and wind fields | Count exposed older residents once per grid cell per year at each wind threshold |
| H10–H14 | Statistical yearbooks, hospital points, prices, wind fields | Estimate hospital resources and apply the regional wind damage curve to hospital assets |
| H15–H19 | City-year results, city boundaries and regional assignments | Assemble city and regional summaries, exposure and loss rates, and physician support measures |

The yearbook extraction stage uses macOS Vision. With reviewed city tables, start at panel construction. Definitions and the original statistical sources are in [Methods](METHODS.md).

## Climate scenarios

Use a separate environment for STORM. The [model requirements](environment/requirements-model.in) target CLIMADA 6.1.0. The [scenario workflow](05_src/paper_pipeline/code_registry.csv) lists entry points in dependency order. Each catalogue has ten blocks of 1,000 synthetic years. The computational grid contains 5,228 unique 0.1° cells with 5,904 city–cell intersections.

Set the required paths in your shell using [the environment template](.env.example). The template is not loaded automatically. The raw tracks, source rasters, hospital point records and administrative geometries are external inputs. The grid, hospital allocation and population weights must exist before computing a storm block.

```bash
python 05_src/paper_pipeline/storm/compute_catalogue_wind_loss.py --help
python 05_src/paper_pipeline/storm/run_catalogues.py --help
```

## Rebuild from local intermediate results

With the historical model outputs and city-year tables in place, use a fresh build directory. These targets write new outputs without replacing the distributed tables.

```bash
make check-supply-inputs
make build-historical
make check-resolution
make build-history-figures
```

The resolution comparison requires the buffered 0.1° grid and the 0.01° winds, population and hospital asset layers. Rebuilding the analysis tables additionally requires the scenario outputs and matching QA records. Set `CHINA_TC_HEALTH_SCENARIO_QA` to their directory when needed. Rebuilding the return curves requires annual series and event blocks for all five catalogues.

```bash
make build-release-direct PAPER_DATA=build/recomputed/analysis
make validate-release PAPER_DATA=build/recomputed/analysis
```

## Run tests on a fresh checkout

Python 3.12 is used in [continuous integration](https://github.com/ZengjunGuo/tc-health/actions). To test the distributed data and synthetic hospital inputs locally, run the following.

```bash
python -m pip install -r environment/requirements-health-validation.txt
python -m pip install --no-deps .
python -m unittest discover -s tests
make ci-review PYTHON=python
```

These tests check the data, cross-table relationships and numerical routines. A full run from raw tracks requires the model environments and external files described above.
