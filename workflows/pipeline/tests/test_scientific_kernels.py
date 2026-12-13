from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from common.event_wind import event_wind  # noqa: E402
from common.exposure import (  # noqa: E402
    annual_max_wind,
    threshold_exposure_components,
)
from common.impact_curve import (  # noqa: E402
    WP3_CURVE_SHA256,
    impact_curve_sha256,
    validate_wp3_impact_function,
)
from common.lq import add_two_stage_diagnostic, lq_states  # noqa: E402
from common.statistics import empirical_return_level  # noqa: E402


class LocationQuotientTests(unittest.TestCase):
    def test_exact_five_percent_boundaries_remain_reference(self) -> None:
        values = pd.Series([0.949999, 0.95, 1.0, 1.05, 1.050001, np.nan])
        self.assertEqual(
            lq_states(values, 0.05).tolist(),
            ["偏低", "接近总体", "接近总体", "接近总体", "偏高", "不适用"],
        )
        self.assertEqual(
            lq_states(values, 0.05, supply=True).tolist(),
            ["受限", "接近总体", "接近总体", "接近总体", "相对充足", "不适用"],
        )

    def test_two_stage_flags_use_same_historical_future_rule(self) -> None:
        frame = pd.DataFrame(
            {
                "D_ratio": [1.06, 1.06, 0.90, 1.00],
                "R_ratio": [1.07, 0.90, 1.07, 1.00],
                "S_ratio": [0.94, 0.94, 0.94, 1.00],
            }
        )
        result = add_two_stage_diagnostic(frame, 0.05)
        self.assertEqual(
            result["pressure_profile"].tolist(),
            [
                "双重影响压力",
                "老年暴露压力",
                "医院资产损失压力",
                "无突出影响压力",
            ],
        )
        self.assertEqual(
            result["core_compound_mismatch"].tolist(),
            [True, False, False, False],
        )

    def test_invalid_tolerance_fails_closed(self) -> None:
        with self.assertRaises(ValueError):
            lq_states(pd.Series([1.0]), -0.01)
        with self.assertRaises(ValueError):
            lq_states(pd.Series([1.0]), 1.0)


class AnnualExposureTests(unittest.TestCase):
    def test_overlap_partial_overlap_and_disjoint_events(self) -> None:
        population = np.array([10.0, 20.0, 30.0, 40.0])
        fully_overlapping = np.array(
            [[20.0, 20.0, 0.0, 0.0], [20.0, 20.0, 0.0, 0.0]]
        )
        partially_overlapping = np.array(
            [[20.0, 20.0, 0.0, 0.0], [0.0, 20.0, 20.0, 0.0]]
        )
        disjoint = np.array(
            [[20.0, 20.0, 0.0, 0.0], [0.0, 0.0, 20.0, 20.0]]
        )
        self.assertEqual(
            threshold_exposure_components(
                population, fully_overlapping, 17.2
            ),
            (60.0, 30.0, 30.0),
        )
        self.assertEqual(
            threshold_exposure_components(
                population, partially_overlapping, 17.2
            ),
            (80.0, 50.0, 60.0),
        )
        self.assertEqual(
            threshold_exposure_components(population, disjoint, 17.2),
            (100.0, 70.0, 100.0),
        )

    def test_annual_union_never_exceeds_population(self) -> None:
        population = np.array([10.0, 20.0, 30.0])
        winds = np.array([[18.0, 0.0, 35.0], [40.0, 18.0, 0.0]])
        _, _, any_event = threshold_exposure_components(
            population, winds, 17.2
        )
        self.assertLessEqual(any_event, population.sum())
        np.testing.assert_array_equal(
            annual_max_wind(winds), np.array([40.0, 18.0, 35.0])
        )


class ReturnLevelTests(unittest.TestCase):
    def test_registered_discrete_rank_has_no_interpolation(self) -> None:
        values = np.arange(1.0, 11.0)
        self.assertEqual(empirical_return_level(values, 10, 2), 6.0)
        self.assertEqual(empirical_return_level(values, 10, 5), 9.0)
        self.assertEqual(empirical_return_level(values, 10, 10), 10.0)
        self.assertTrue(
            np.isnan(empirical_return_level(values, 10, 20))
        )

    def test_rank_is_invariant_to_input_order_and_ignores_nonfinite(self) -> None:
        values = np.array([5.0, np.nan, 1.0, np.inf, 4.0, 3.0, 2.0])
        expected = empirical_return_level(values, 5, 5)
        self.assertEqual(expected, 5.0)
        self.assertEqual(
            empirical_return_level(values[::-1], 5, 5), expected
        )


class ImpactCurveTests(unittest.TestCase):
    @staticmethod
    def wp3_function() -> SimpleNamespace:
        return SimpleNamespace(
            id=8,
            name="China Mainland",
            intensity_unit="m/s",
            intensity=np.arange(0, 125, 5),
            mdd=np.array(
                [
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0001203091473728995,
                    0.0012158109190699637,
                    0.004405913391196121,
                    0.010762619357834733,
                    0.021253697265978894,
                    0.03667102256260912,
                    0.0575551063561946,
                    0.08413108772779701,
                    0.116272044048763,
                    0.1535014587019934,
                    0.19503842220081366,
                    0.2398790488716488,
                    0.2868992189235483,
                    0.3349600299668414,
                    0.3829991110741494,
                    0.43009678935241336,
                    0.4755133402352686,
                    0.5186997271381217,
                    0.5592879931036343,
                ]
            ),
            paa=np.ones(25),
        )

    def test_wp3_id_name_unit_and_curve_are_frozen(self) -> None:
        function = self.wp3_function()
        self.assertEqual(impact_curve_sha256(function), WP3_CURVE_SHA256)
        self.assertEqual(
            validate_wp3_impact_function(function, 8),
            WP3_CURVE_SHA256,
        )

    def test_calibrated_name_preserves_the_curve_requirement(self) -> None:
        function = self.wp3_function()
        function.name = "China Mainland (WP3)"
        self.assertEqual(validate_wp3_impact_function(function, 8), WP3_CURVE_SHA256)
        function.paa[0] = 0.9
        with self.assertRaises(RuntimeError):
            validate_wp3_impact_function(function, 8)

    def test_unrecognized_region_and_unit_are_rejected(self) -> None:
        for field, value in (("name", "China Mainland (WP2)"), ("intensity_unit", "kn")):
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                function = self.wp3_function()
                setattr(function, field, value)
                validate_wp3_impact_function(function, 8)

    def test_curve_or_id_drift_fails_closed(self) -> None:
        function = self.wp3_function()
        function.mdd = function.mdd.copy()
        function.mdd[-1] += 1e-12
        with self.assertRaises(RuntimeError):
            validate_wp3_impact_function(function, 8)
        with self.assertRaises(RuntimeError):
            validate_wp3_impact_function(self.wp3_function(), 7)


class WindRows(np.ndarray):
    def toarray(self):
        return np.asarray(self)


class EventWindTests(unittest.TestCase):
    def setUp(self):
        self.hazard = SimpleNamespace(
            event_name=["B", "A"],
            units="m/s",
            intensity=np.array([[17.2, 24.5, 32.7, 50.0], [0, 0, 0, 0]]).view(WindRows),
        )
        self.tracks = pd.DataFrame({"sid": ["A", "B"], "season": [2017, 2016]})

    def test_track_order_and_domain_maximum(self):
        result = event_wind(self.hazard, self.tracks)
        self.assertEqual(result.sid.tolist(), ["B", "A"])
        self.assertEqual(result.season.tolist(), [2016, 2017])
        self.assertEqual(result.max_wind_mps_max.tolist(), [50.0, 0.0])

    def test_threshold_ties_and_shared_border_cells(self):
        with tempfile.TemporaryDirectory() as folder:
            overlay = Path(folder) / "overlay.csv"
            pd.DataFrame({"centroid_id": [1, 2, 2, 3]}).to_csv(overlay, index=False)
            result = event_wind(self.hazard, self.tracks, overlay)
        for suffix, count in (("17p2", 4), ("24p5", 3), ("32p7", 1)):
            self.assertEqual(result[f"count_city_overlap_ge_{suffix}"].tolist(), [count, 0])

    def test_unpaired_or_repeated_events(self):
        for names in (["B", "B"], ["B"], ["B", "C"]):
            with self.subTest(names=names), self.assertRaises(ValueError):
                self.hazard.event_name = names
                event_wind(self.hazard, self.tracks)
        self.hazard.event_name = ["B", "A"]
        with self.assertRaises(ValueError):
            event_wind(self.hazard, self.tracks.assign(sid="A"))

    def test_invalid_wind_or_unit(self):
        self.hazard.units = "kn"
        with self.assertRaises(ValueError):
            event_wind(self.hazard, self.tracks)
        self.hazard.units = "m/s"
        for invalid in (np.nan, np.inf, -0.1, 121.0):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.hazard.intensity[0, 0] = invalid
                event_wind(self.hazard, self.tracks)

    def test_overlay_indices_are_one_based(self):
        with tempfile.TemporaryDirectory() as folder:
            overlay = Path(folder) / "overlay.csv"
            for value in (0, 5, 1.5):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    pd.DataFrame({"centroid_id": [value]}).to_csv(overlay, index=False)
                    event_wind(self.hazard, self.tracks, overlay)


if __name__ == "__main__":
    unittest.main()
