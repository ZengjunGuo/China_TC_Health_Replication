"""Check the city coordinates, physician colors and loss units in each plot."""

import importlib.util
import unittest

import numpy as np

from examples.compare_cities import plot
from tc_health import cities


@unittest.skipUnless(importlib.util.find_spec("matplotlib"), "requires the plots extra")
class CityPlotTests(unittest.TestCase):
    def test_city_profiles(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.collections import PathCollection

        for period in ("historical", "baseline", "midcentury"):
            with self.subTest(period=period):
                df = cities(period)
                fig = plot(period)
                self.addCleanup(plt.close, fig)
                main = fig.axes[0]
                self.assertEqual(len(main.child_axes), int(period == "historical"))
                count = 0
                for panel in [main, *main.child_axes]:
                    points, = [c for c in panel.collections
                               if isinstance(c, PathCollection) and len(c.get_offsets())]
                    xy = points.get_offsets()
                    count += len(xy)
                    for values, (lo, hi) in zip(xy.T, (panel.get_xlim(), panel.get_ylim())):
                        self.assertTrue(((values >= lo) & (values <= hi)).all())
                    in_main = df.loss_lq <= main.get_ylim()[1]
                    rows = df[in_main if panel is main else ~in_main]
                    np.testing.assert_allclose(xy, rows[["exposure_lq", "loss_lq"]])
                    np.testing.assert_allclose(np.ma.filled(points.get_array(), np.nan),
                                               rows.support_lq, equal_nan=True)
                    self.assertEqual(points.get_clim(), (0, 2))
                    years, scale = (10, 300) if period == "historical" else (1, 30)
                    loss = rows.hospital_loss_cny * years / 1e6
                    np.testing.assert_allclose(points.get_sizes(), 18 + 350 * loss / scale)
                self.assertEqual(count, 52)
