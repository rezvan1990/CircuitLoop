"""Unit and integration tests for CircuitLoop forecasting and LP optimization."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import circuitloop as c


class Experiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = c.simulate()
        cls.supply, cls.scores, cls.series = c.forecast(cls.data)

    def test_data(self) -> None:
        self.assertEqual(self.data.shape, (630, 6))
        self.assertTrue(np.isfinite(self.data[:-6]).all())
        self.assertTrue(np.isnan(self.data[-6:, 5]).all())

    def test_reproducibility(self) -> None:
        data2 = c.simulate(seed=42)
        np.testing.assert_array_equal(self.data[:-6], data2[:-6])
        supply2, scores2, series2 = c.forecast(data2)
        np.testing.assert_array_equal(self.supply, supply2)
        self.assertEqual(self.scores, scores2)
        self.assertEqual(self.series, series2)

    def test_benchmark(self) -> None:
        self.assertLess(self.scores[0], self.scores[1])
        np.testing.assert_allclose(self.scores, [2.86, 7.49], atol=0.01)

    def test_extended_model_evaluation(self) -> None:
        ev = c.evaluate_models(self.data)
        # Random Forest should outperform both Ridge and Historical Mean on held-out MAE & R^2
        self.assertLess(ev["random_forest"]["mae"], ev["ridge"]["mae"])
        self.assertLess(ev["ridge"]["mae"], ev["historical_mean"]["mae"])
        self.assertGreater(ev["random_forest"]["r2"], ev["ridge"]["r2"])
        self.assertAlmostEqual(sum(ev["feature_importances"].values()), 1.0, places=3)
        self.assertEqual(len(ev["per_site"]), 6)

    def test_feasibility_and_cost(self) -> None:
        for scale in c.SCALES:
            previous = 0.0
            for radius in c.RADII:
                p = c.plan(self.supply, radius, scale)
                f = np.array(p["flow"])
                self.assertTrue((f >= 0).all())
                self.assertTrue((f[c.KM > radius] == 0).all())
                self.assertTrue((f.sum(1) <= self.supply + 1e-7).all())
                self.assertTrue((f.sum(0) <= c.CAPACITY * scale / 100 + 1e-7).all())
                self.assertAlmostEqual(p["savings"], (f * (c.EXTERNAL - c.RATE)).sum(), delta=0.006)
                self.assertGreaterEqual(p["savings"], previous)
                previous = p["savings"]

    def test_monotonicity_in_capacity(self) -> None:
        for radius in c.RADII:
            previous = 0.0
            for scale in c.SCALES:
                sav = c.plan(self.supply, radius, scale)["savings"]
                self.assertGreaterEqual(sav, previous)
                previous = sav

    def test_fallback(self) -> None:
        p0 = c.plan(self.supply, 0, 100)
        p1 = c.plan(self.supply, 100, 0)
        self.assertEqual(p0["savings"], 0.0)
        self.assertEqual(p1["savings"], 0.0)
        self.assertEqual(float(np.sum(p0["flow"])), 0.0)
        self.assertEqual(float(np.sum(p1["flow"])), 0.0)

    def test_zero_supply(self) -> None:
        p = c.plan([0.0] * 6, 60, 100)
        self.assertEqual(p["savings"], 0.0)
        self.assertEqual(float(np.sum(p["flow"])), 0.0)

    def test_bad_data(self) -> None:
        with self.assertRaises(ValueError):
            c.plan([-1] * 6, 60, 100)
        with self.assertRaises(ValueError):
            c.plan([10.0] * 5, 60, 100)
        with self.assertRaises(ValueError):
            c.plan([np.nan] + [10.0] * 5, 60, 100)
        with self.assertRaises(ValueError):
            c.plan(self.supply, -10, 100)
        with self.assertRaises(ValueError):
            c.plan(self.supply, 60, -5)
        with self.assertRaises(ValueError):
            c.plan(self.supply, np.inf, 100)

    def test_build_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bundle = c.build(output_root=tmp_path)
            self.assertTrue((tmp_path / "factory_weeks.csv").exists())
            self.assertTrue((tmp_path / "results.json").exists())
            loaded = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(len(loaded["plans"]), 25)
            self.assertEqual(loaded["supply"], bundle["supply"])


if __name__ == "__main__":
    unittest.main()
