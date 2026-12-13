"""Check the public Python interface against the downloadable tables."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from tc_health import read_cities, risk_profile

ROOT = Path(__file__).resolve().parents[1] / "release"


class Profiles(unittest.TestCase):
    def test_historical_quotients(self):
        file = ROOT / "figure6_data/city_pressure_and_supply.csv"
        result = read_cities(file)
        source = pd.read_csv(file)
        self.assertEqual(len(result), 52)
        for field, original in (("exposure_lq", "exposure"), ("loss_lq", "loss"),
                                ("support_lq", "physician_support")):
            np.testing.assert_allclose(result[field], source[original + "_location_quotient"],
                                       rtol=1e-9, atol=1e-10, equal_nan=True)

    def test_scenarios(self):
        file = ROOT / "figure7_data/city_typology.csv"
        result = read_cities(file)
        source = pd.read_csv(file)
        self.assertEqual(len(result), 104)
        for period in ("baseline", "midcentury"):
            city = result[result.period == period]
            self.assertEqual(city.city_code.nunique(), 52)
            for field, original in (("exposure_lq", "exposure"), ("loss_lq", "loss"),
                                    ("support_lq", "physician_support")):
                np.testing.assert_allclose(city[field], source[f"{period}_{original}_location_quotient"],
                                           rtol=1e-9, atol=1e-10, equal_nan=True)
        with self.assertRaises(ValueError):
            risk_profile(result)

    def test_climate_models(self):
        frame = read_cities(ROOT / "figure7_data/city_typology_by_climate_model.csv")
        self.assertEqual(frame.climate_model.nunique(), 4)
        for _, model in frame.groupby("climate_model"):
            self.assertEqual(len(model), 52)
            self.assertAlmostEqual(model.exposure_share.sum(), 1.0)

    def test_check_input(self):
        with self.assertRaises(ValueError):
            read_cities(ROOT / "figure3_data/annual_tc_medical_risk_2015_2024.csv")
