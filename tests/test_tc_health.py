import io
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np
import pandas as pd

import tc_health as tc


class CityData(unittest.TestCase):
    def test_city_identifiers(self):
        pd.testing.assert_frame_equal(tc.city(" Shenzhen "), tc.city(440300))
        self.assertEqual(tc.city("SHENZHEN").period.tolist(),
                         ["historical", "baseline", "midcentury"])
        with self.assertRaises(KeyError):
            tc.city("unknown")
        with self.assertRaises(ValueError):
            tc.cities("2050")

    def test_coverage_and_profiles(self):
        rows = tc.cities(None)
        self.assertFalse(rows.duplicated(["period", "city_code"]).any())
        self.assertEqual(rows.shape[0], 156)
        for period, expected in [("historical", 10), ("baseline", 15), ("midcentury", 20)]:
            frame = tc.cities(period)
            self.assertEqual(frame.city.nunique(), 52)
            self.assertEqual((frame.profile == "compound").sum(), expected)
            np.testing.assert_allclose(frame.filter(regex="_share$").sum(), 1)
            self.assertEqual(tc.risk_profile(frame).profile.tolist(), frame.profile.tolist())

    def test_documented_profiles(self):
        counts = tc.cities().profile.value_counts()
        guide = (Path(__file__).resolve().parents[1] / "docs/methods.md").read_text()
        rows = [line.split("|") for line in guide.splitlines() if line.startswith("| `")]
        table = {row[1].strip().strip("`"): int(row[3]) for row in rows}
        self.assertEqual(len(table), 5)
        self.assertEqual(sum(table.values()), 52)
        for key, value in table.items():
            self.assertEqual(counts.get(key, 0), value)

    def test_model_average(self):
        models = tc.models()
        self.assertEqual(models.climate_model.nunique(), 4)
        self.assertEqual(len(models), 208)
        for col in ("hospital_loss_cny", "exposed_65plus", "population_65plus", "physicians"):
            avg = models.groupby("city_code")[col].mean()
            ensemble = tc.cities("midcentury").set_index("city_code").sort_index()[col]
            np.testing.assert_allclose(avg, ensemble, rtol=1e-10)
        np.testing.assert_array_equal(tc.cities("baseline").physicians, tc.cities("midcentury").physicians)

    def test_regional_series(self):
        annual = tc.annual()
        self.assertEqual(annual.year.tolist(), list(range(2015, 2025)))
        self.assertEqual(annual.wind_events.sum(), 89)
        self.assertEqual(annual.catalogue_events.sum(), 284)
        for key in ("exposed_65plus", "population_65plus", "hospital_loss_cny", "hospital_assets_cny"):
            np.testing.assert_allclose(tc.cities()[key].sum(), annual[key].mean(), rtol=1e-10)

    def test_return_levels(self):
        for _, group in tc.return_periods().groupby("metric"):
            self.assertEqual(group.return_period_years.tolist(), list(range(2, 501)))
            self.assertTrue(group.midcentury_four_model_mean.between(
                group.midcentury_model_min, group.midcentury_model_max).all())

    def test_command_line(self):
        text = subprocess.check_output([sys.executable, "-m", "tc_health", "Shenzhen", "--csv"], text=True)
        result = pd.read_csv(io.StringIO(text))
        self.assertEqual(result.city.tolist(), ["Shenzhen"] * 3)


class Profiles(unittest.TestCase):
    def test_undefined_support(self):
        panjin = tc.city("Panjin").iloc[0]
        self.assertEqual(panjin.exposed_65plus, 0)
        self.assertTrue(np.isnan(panjin.support_lq))

    def test_invalid_inputs(self):
        for bad in (tc.cities(None), tc.models(), tc.cities().assign(physicians=0),
                    tc.cities().assign(population_65plus=-1), tc.cities().assign(exposed_65plus=np.inf)):
            with self.assertRaises(ValueError):
                tc.risk_profile(bad)

    def test_custom_sample(self):
        x = pd.DataFrame(dict(population_65plus=[100, 100], exposed_65plus=[80, 20],
                              hospital_assets_cny=[500, 500], hospital_loss_cny=[8, 2],
                              physicians=[20, 80]))
        y = tc.risk_profile(x)
        self.assertEqual(y.profile.tolist(), ["compound", "low_pressure"])
        np.testing.assert_allclose(y.support_lq, [.25, 4])
        self.assertNotIn("support_lq", x)

    def test_exact_thresholds(self):
        x = pd.DataFrame(dict(population_65plus=[200, 200], exposed_65plus=[105, 95],
                              hospital_assets_cny=[500, 500], hospital_loss_cny=[105, 95],
                              physicians=[100, 100]))
        self.assertEqual(tc.risk_profile(x).profile.tolist(), ["low_pressure", "low_pressure"])


if __name__ == "__main__":
    unittest.main()
