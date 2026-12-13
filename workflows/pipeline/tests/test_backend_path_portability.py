from __future__ import annotations

import csv
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
TOOLS_ROOT = PROJECT_ROOT / "workflows/tools"
REGISTRY = PIPELINE_ROOT / "code_registry.csv"
CONFIG = PIPELINE_ROOT / "config.py"
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))
if str(TOOLS_ROOT) not in sys.path:
    sys.path.insert(0, str(TOOLS_ROOT))

from audit_public_repository import machine_path_pattern_names  # noqa: E402
from common import launch_backend  # noqa: E402


def registered_backends() -> list[str]:
    with REGISTRY.open(newline="", encoding="utf-8") as stream:
        rows = csv.DictReader(stream)
        return [
            row["validated_backend"]
            for row in rows
            if row["validated_backend"] and 1 <= int(row["stage_id"]) <= 11
        ]


def load_config(module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, CONFIG)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {CONFIG}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class BackendPathPortabilityTests(unittest.TestCase):
    def test_registered_sources_have_no_workstation_or_volume_literals(self) -> None:
        paths = [PROJECT_ROOT / path for path in registered_backends()]
        paths.append(CONFIG)
        for path in paths:
            source = path.read_text(encoding="utf-8")
            with self.subTest(path=path):
                self.assertEqual(
                    machine_path_pattern_names(source.encode()),
                    [],
                )

    def test_config_default_is_repository_local_and_override_is_effective(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            default_config = load_config("pipeline_portable_config_default")
        self.assertEqual(
            default_config.T9_DATA_ROOT,
            PROJECT_ROOT / "external_data/China_TC_Health_data",
        )

        with tempfile.TemporaryDirectory() as temporary:
            external_root = Path(temporary) / "structured"
            with patch.dict(
                os.environ,
                {"CHINA_TC_HEALTH_T9_DATA": str(external_root),
                 "CHINA_TC_HEALTH_ASSET_DIR": str(external_root / "04_model_future/asset")},
                clear=True,
            ):
                overridden_config = load_config(
                    "pipeline_portable_config_override"
                )
            self.assertEqual(overridden_config.T9_DATA_ROOT, external_root)

    def test_registered_backends_resolve_the_structured_root_override(self) -> None:
        cases = {
            "workflows/future_scenario/build_study_grid.py": {
                "OUTDIR": "04_model_future/grid",
            },
            "workflows/future_scenario/build_health_resource_grid.py": {
                "GRID": "04_model_future/grid",
                "OUTDIR": "04_model_future/asset",
            },
            "workflows/future_scenario/build_population_spatial_weights.py": {
                "DEFAULT_OVERLAY": (
                    "04_model_future/grid/"
                    "city_grid_cell_overlay_52cities_0p1.csv"
                ),
                "DEFAULT_CENTROIDS": (
                    "04_model_future/grid/centroids_52cities_0p1.gpkg"
                ),
            },
            "workflows/future_scenario/build_midcentury_population_grid.py": {
                "DEFAULT_OVERLAY": (
                    "04_model_future/grid/"
                    "city_grid_cell_overlay_52cities_0p1.csv"
                ),
            },
            "workflows/future_scenario/build_baseline_population_grid.py": {
                "CANONICAL_OVERLAY": (
                    "04_model_future/grid/"
                    "city_grid_cell_overlay_52cities_0p1.csv"
                ),
            },
            "workflows/future_scenario/compute_storm_catalogue_block.py": {
                "DEFAULT_OUT_ROOT": (
                    "04_model_future/"
                    "storm_10000_h08_1h_1000km_citygrid"
                ),
            },
            "workflows/future_scenario/run_storm_catalogues.py": {
                "DEFAULT_OUTPUT_ROOT": (
                    "04_model_future/"
                    "storm_10000_h08_1h_1000km_citygrid"
                ),
            },
            "workflows/future_scenario/compute_scenario_impacts.py": {
                "STORM_ROOT": (
                    "04_model_future/"
                    "storm_10000_h08_1h_1000km_citygrid"
                ),
                "SUPPLY_FILE": (
                    "04_model_future/asset/"
                    "city_asset_physicians_2020.csv"
                ),
            },
        }
        with tempfile.TemporaryDirectory() as temporary:
            external_root = Path(temporary) / "structured"
            with patch.dict(
                os.environ,
                {"CHINA_TC_HEALTH_T9_DATA": str(external_root),
                 "CHINA_TC_HEALTH_ASSET_DIR": str(external_root / "04_model_future/asset")},
                clear=True,
            ):
                for backend, expected_constants in cases.items():
                    with self.subTest(backend=backend):
                        namespace = launch_backend.run_backend(
                            backend,
                            run_name="pipeline_path_portability_test",
                        )
                        for constant, suffix in expected_constants.items():
                            self.assertEqual(
                                namespace[constant],
                                external_root / suffix,
                            )

    def test_all_scenario_stages_use_the_same_local_resource_vintage(self):
        expected = PROJECT_ROOT / "04_model/future_scenario/resources_2020"
        with patch.dict(os.environ, {}, clear=True):
            for name, field in [("build_health_resource_grid", "OUTDIR"),
                                ("compute_storm_catalogue_block", "CITY_ASSET_CSV"),
                                ("compute_scenario_impacts", "SUPPLY_FILE")]:
                with self.subTest(name=name):
                    ns = launch_backend.run_backend(
                        f"workflows/future_scenario/{name}.py", run_name="resource_path_test")
                    self.assertEqual(ns[field], expected if field == "OUTDIR" else
                                     expected / "city_asset_physicians_2020.csv")

    def test_chen_raster_has_an_independent_override(self) -> None:
        backend = (
            "workflows/future_scenario/build_population_spatial_weights.py"
        )
        with tempfile.TemporaryDirectory() as temporary:
            raster = Path(temporary) / "chen/grid_pop_count2050.tif"
            with patch.dict(
                os.environ,
                {"CHINA_TC_HEALTH_CHEN_2050_RASTER": str(raster)},
                clear=True,
            ):
                namespace = launch_backend.run_backend(
                    backend,
                    run_name="pipeline_chen_path_test",
                )
            self.assertEqual(namespace["DEFAULT_CHEN_TIF"], raster)


if __name__ == "__main__":
    unittest.main()
