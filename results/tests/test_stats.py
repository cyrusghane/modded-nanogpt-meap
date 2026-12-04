"""The statistics helpers, checked against textbook values."""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import summarize as S  # noqa: E402


class MeanAndSd(unittest.TestCase):
    def test_mean(self):
        self.assertEqual(S.mean([2, 4, 4, 4, 5, 5, 7, 9]), 5)

    def test_sd_is_the_sample_sd(self):
        self.assertAlmostEqual(S.sd([2, 4, 4, 4, 5, 5, 7, 9]), math.sqrt(32 / 7), places=12)

    def test_millinats(self):
        self.assertAlmostEqual(S.mn(0.003), 3.0, places=12)


class StudentTail(unittest.TestCase):
    """t_upper(t, df) is P(T > t). The critical values below are the usual 5% one-sided table entries."""

    def test_half_at_zero(self):
        for df in (2, 5, 30):
            self.assertAlmostEqual(S.t_upper(0.0, df), 0.5, places=4)

    def test_five_percent_points(self):
        for df, crit in ((2, 2.920), (5, 2.015), (10, 1.812), (30, 1.697)):
            self.assertAlmostEqual(S.t_upper(crit, df), 0.05, places=3)

    def test_one_percent_point(self):
        self.assertAlmostEqual(S.t_upper(3.365, 5), 0.01, places=3)

    def test_symmetry(self):
        self.assertAlmostEqual(S.t_upper(-1.3, 7) + S.t_upper(1.3, 7), 1.0, places=4)

    def test_far_tail_is_small_and_positive(self):
        p = S.t_upper(13.0, 5)
        self.assertTrue(0 < p < 1e-4)


class PairsNeeded(unittest.TestCase):
    def test_textbook_case(self):
        # Two-sided 5%, 80% power, effect of one sd: (1.96 + 0.84)^2 = 7.85, so 8.
        self.assertEqual(S.pairs_needed(1.0, 1.0), 8)

    def test_halving_the_effect_quadruples_the_pairs(self):
        self.assertAlmostEqual(S.pairs_needed(0.5, 1.0) / S.pairs_needed(1.0, 1.0), 4, delta=0.1)


class Tidy(unittest.TestCase):
    def test_rounds_nested_floats(self):
        out = S.tidy({"a": 0.1 + 0.2, "b": [(1, 2.00000000004)], "c": "text", "d": 3})
        self.assertEqual(out, {"a": 0.3, "b": [[1, 2.0]], "c": "text", "d": 3})


if __name__ == "__main__":
    unittest.main()
