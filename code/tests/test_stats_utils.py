"""Reference checks for scripts/stats_utils.py (run: python -m unittest discover -s tests)."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import stats_utils as su  # noqa: E402


class TDistribution(unittest.TestCase):
    # t_{0.975, df} and t_{0.95, df} from scipy.stats.t.ppf; agreement to 1e-7 (bisection on a continued-fraction CDF; ~1e-9 residual) (scipy in the 'ecam' conda env, 3 Dec 2026)
    TABLE = {1: (12.706204736432095, 6.313751514800932), 2: (4.302652729911275, 2.919985580355516),
             5: (2.5705818366147395, 2.015048372669157), 10: (2.2281388519649385, 1.8124611228107335),
             30: (2.0422724563012373, 1.6972608943617378), 419: (1.9656418415415788, 1.6484984103848834)}

    def test_quantiles_match_table(self):
        for df, (q975, q95) in self.TABLE.items():
            self.assertAlmostEqual(su.t_ppf(0.975, df), q975, places=7, msg=f'df={df}')
            self.assertAlmostEqual(su.t_ppf(0.95, df), q95, places=7, msg=f'df={df}')

    def test_cdf_symmetry_and_median(self):
        for df in (1, 3, 17, 200):
            self.assertAlmostEqual(su.t_cdf(0.0, df), 0.5, places=12)
            for t in (0.3, 1.7, 4.2):
                self.assertAlmostEqual(su.t_cdf(t, df) + su.t_cdf(-t, df), 1.0, places=12)

    def test_cauchy_closed_form(self):
        for t in (-3.0, -0.5, 0.25, 2.0):
            self.assertAlmostEqual(su.t_cdf(t, 1), 0.5 + np.arctan(t) / np.pi, places=10)


class Intervals(unittest.TestCase):
    def test_mean_ci_known_sample(self):
        v = [1.0, 2.0, 3.0, 4.0, 5.0]
        ci = su.mean_ci(v)
        half = 2.776445105 * np.std(v, ddof=1) / np.sqrt(5)
        self.assertAlmostEqual(ci['low'], 3 - half, places=6)
        self.assertAlmostEqual(ci['high'], 3 + half, places=6)

    def test_tost_decisions(self):
        rng = np.random.default_rng(0)
        tight = rng.normal(0.0, 0.01, 400)
        self.assertTrue(su.tost(tight, margin=0.005)['equivalent'])
        shifted = rng.normal(0.02, 0.01, 400)
        self.assertFalse(su.tost(shifted, margin=0.005)['equivalent'])

    def test_wilson_reference(self):
        w = su.wilson(0, 120)
        self.assertEqual(w['low'], 0.0)
        z2 = 1.959963984540054 ** 2
        self.assertAlmostEqual(w['high'], z2 / (120 + z2), places=12)   # closed form for k = 0
        w = su.wilson(5, 10)
        self.assertAlmostEqual(w['low'], 0.236593, places=5)
        self.assertAlmostEqual(w['high'], 0.763407, places=5)


if __name__ == '__main__':
    unittest.main()
