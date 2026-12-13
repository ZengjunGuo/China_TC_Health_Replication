from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from common import launch_backend  # noqa: E402


CURRENT_BACKENDS = (
    "workflows/future_scenario/build_study_grid.py",
    "workflows/future_scenario/build_health_resource_grid.py",
    "workflows/future_scenario/prepare_city_population_projection.py",
    "workflows/future_scenario/build_population_spatial_weights.py",
    "workflows/future_scenario/build_midcentury_population_grid.py",
    "workflows/future_scenario/build_baseline_population_grid.py",
    "workflows/future_scenario/compute_storm_catalogue_block.py",
    "workflows/future_scenario/run_storm_catalogues.py",
    "workflows/future_scenario/compute_scenario_impacts.py",
    "workflows/future_scenario/compare_baseline_midcentury.py",
    "workflows/future_scenario/decompose_exposure_drivers.py",
)


class LaunchBackendTests(unittest.TestCase):
    def test_sibling_import_matches_normal_script_startup(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            backend = project / "backend"
            backend.mkdir()
            (backend / "sibling.py").write_text("VALUE = 42\n", encoding="utf-8")
            (backend / "entry.py").write_text(
                "from sibling import VALUE\nRESULT = VALUE\n",
                encoding="utf-8",
            )

            original_path = sys.path.copy()
            with patch.object(launch_backend, "PROJECT_ROOT", project):
                namespace = launch_backend.run_backend(
                    "backend/entry.py", run_name="pipeline_test"
                )

            self.assertEqual(namespace["RESULT"], 42)
            self.assertEqual(sys.path, original_path)

    def test_missing_backend_does_not_change_import_path(self) -> None:
        original_path = sys.path.copy()
        with self.assertRaises(FileNotFoundError):
            launch_backend.run_backend("does/not/exist.py")
        self.assertEqual(sys.path, original_path)

    def test_all_registered_backends_import_without_running_main(self) -> None:
        for relative_path in CURRENT_BACKENDS:
            with self.subTest(relative_path=relative_path):
                namespace = launch_backend.run_backend(
                    relative_path, run_name="pipeline_import_test"
                )
                self.assertIn("__file__", namespace)


if __name__ == "__main__":
    unittest.main()
