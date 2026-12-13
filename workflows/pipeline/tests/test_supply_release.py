"""Prevent cross-version mixing of physician and loss fields in published plots."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from release.check_supply import ROOT, P, read, table3, check_figures  # noqa: E402


class SupplyTests(unittest.TestCase):
    def setUp(self):
        self.city = read(ROOT / "data/figures/city_profiles/city_pressure_and_supply.csv")

    def test_table_order_and_values(self):
        result = table3(self.city.sample(frac=1, random_state=2))
        self.assertEqual(result.cities.tolist(), [22, 13, 7, 10])
        np.testing.assert_allclose(result.sum()[1:].to_numpy(), 1)
        self.assertEqual((result.physician_share * 100).round(1).tolist(),
                         [42.4, 25.1, 19.8, 12.8])

    def test_stale_colour_and_uncapped_colour(self):
        self.city["support_colour"] = self.city.physician_support_location_quotient
        with self.assertRaises(AssertionError):
            table3(self.city)

    def test_zero_exposure_is_not_infinite_supply(self):
        self.city.loc["211100", "physician_support_location_quotient"] = np.inf
        with self.assertRaises(AssertionError):
            table3(self.city)

    def test_wrong_period_physicians(self):
        self.city.loc["330400", P] *= 2
        with self.assertRaises(AssertionError):
            table3(self.city)

    def test_swapped_labels_with_same_totals(self):
        sample = self.city.drop_duplicates("matching_type").index[:2]
        self.city.loc[sample, "matching_type"] = self.city.loc[sample, "matching_type"].to_numpy()[::-1]
        with self.assertRaises(ValueError):
            table3(self.city)

    def test_figures(self):
        check_figures(ROOT / "data")


if __name__ == "__main__":
    unittest.main()
