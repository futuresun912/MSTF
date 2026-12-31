"""Structural checks for the experiments, independent of which model wins."""
import csv
import unittest

import numpy as np

from experiments import RESULTS
from experiments.synthetic.figure3 import multi_view


def records(name):
    with (RESULTS / f"{name}.csv").open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for k, v in row.items():
            if k not in ("solver", "method") and v != "authors":
                if not np.isfinite(float(v)):
                    raise ValueError(f"Nonfinite {k}")
    return rows


class EvidenceTest(unittest.TestCase):
    def test_full_width_grid(self):
        rows = records("figure3_width")
        grid = {(8100 + 10*k + i, k, r) for k in (4, 5, 6)
                for i in range(5) for r in range(1, 11)}
        self.assertEqual(len(rows), len(grid))
        for row in rows:
            r = int(row["rank"])
            grid.remove((int(row["seed"]), int(row["teacher"]), r))
            self.assertEqual(r/20, float(row["alpha"]))
            self.assertTrue(1 <= int(row["sweeps"]) <= 140)
            self.assertGreaterEqual(float(row["population_rmse"]), 0)
        self.assertFalse(grid)

    def test_view_budget(self):
        rows = records("figure3_views")
        grid = {(8200 + 10*v + i, v, m) for v in range(2, 7)
                for i in range(1, 6) for m in ("MSTF", "vMSTF")}
        for row in rows:
            v = int(row["views"])
            grid.remove((int(row["seed"]), v, row["method"]))
            self.assertEqual(int(row["sweeps"]), 3)
            self.assertGreater(float(row["cpu_s"]), 0)
            self.assertEqual(int(row["full_width"]), 5**v)
            self.assertEqual(int(row["projected_width"]), 2**v)
        self.assertFalse(grid)
        for views, y in multi_view(8201, 6):
            self.assertEqual(len(views), 6)
            self.assertTrue(all(x.shape == (100, 4) for x in views))
            self.assertTrue(np.isfinite(y).all())

    def test_rank_pairs(self):
        base = records("balance")
        arms = {solver: {r["seed"]: r for r in base if r["solver"] == solver}
                for solver in ("als", "paired", "balanced")}
        self.assertEqual(len(base), 75)
        for arm in arms.values():
            self.assertEqual(len(arm), 25)
            self.assertEqual(set(arm), set(arms["als"]))
        for seed, old in arms["als"].items():
            new = arms["paired"][seed]
            self.assertEqual(old["selected"], new["selected"])
            self.assertEqual(old["sweeps"], new["sweeps"])
            for key in ("objective", "support_f1", "population_relative_rmse"):
                np.testing.assert_allclose(float(old[key]), float(new[key]), rtol=1e-8)
