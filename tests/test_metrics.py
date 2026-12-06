"""Unit tests for shared metrics and the test-split lock. Run: python -m pytest tests"""

from __future__ import annotations

import unittest

import numpy as np

from src.dataset import class_weights, load_split
from src.metrics import basic_metrics, bootstrap_ci, holm, mcnemar_exact


class MetricTests(unittest.TestCase):
    def test_basic_metrics(self) -> None:
        y = np.array([0, 0, 1, 1, 2, 2])
        p = np.array([0, 1, 1, 1, 2, 0])
        m = basic_metrics(y, p)
        self.assertAlmostEqual(m["accuracy"], 4 / 6)
        self.assertEqual(m["confusion_matrix"][0], [1, 1, 0, 0, 0, 0, 0, 0])
        self.assertAlmostEqual(m["confusion_matrix_row_normalized"][1][1], 1.0)
        self.assertEqual(m["per_class"]["cassette"]["support"], 2)

    def test_mcnemar_exact(self) -> None:
        y = np.zeros(20, dtype=int)
        a = np.zeros(20, dtype=int)          # always right
        b = np.r_[np.ones(10, dtype=int), np.zeros(10, dtype=int)]  # wrong on 10
        r = mcnemar_exact(y, a, b)
        self.assertEqual((r["a_right_b_wrong"], r["a_wrong_b_right"]), (10, 0))
        self.assertAlmostEqual(r["p_value"], 2 * 0.5**10)
        self.assertEqual(mcnemar_exact(y, a, a)["p_value"], 1.0)

    def test_holm(self) -> None:
        out = holm({"x": 0.01, "y": 0.04, "z": 0.03})
        self.assertAlmostEqual(out["x"]["p_holm"], 0.03)
        self.assertAlmostEqual(out["z"]["p_holm"], 0.06)
        self.assertAlmostEqual(out["y"]["p_holm"], 0.06)  # monotone
        self.assertTrue(out["x"]["significant"])
        self.assertFalse(out["y"]["significant"])

    def test_bootstrap_groups(self) -> None:
        y = np.array([0] * 10 + [1] * 10)
        p = y.copy()
        ci = bootstrap_ci(y, p, np.repeat(np.arange(4), 5), n_boot=200)
        self.assertEqual(ci["accuracy_ci95"], [1.0, 1.0])
        self.assertEqual(ci["n_groups"], 4)

    def test_class_weights_balanced(self) -> None:
        w = class_weights(np.array([0, 0, 0, 1]))
        self.assertAlmostEqual(w[0], 4 / (8 * 3))
        self.assertAlmostEqual(w[1], 4 / 8)


class TestLockTests(unittest.TestCase):
    def test_test_split_is_locked(self) -> None:
        for s in ("test", "test_own"):
            with self.assertRaises(PermissionError):
                load_split(s)


if __name__ == "__main__":
    unittest.main()
