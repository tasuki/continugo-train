"""Bounded search curves, settings, and legacy diagnostic provenance."""
import math
import unittest

import numpy as np

from continugo_train.loop import LoopConfig
from continugo_train.selfplay import SelfplayConfig
from continugo_train.utility import (
    UTILITY_DEFAULTS,
    bounded_utility,
    expected_score_value,
    head_utility,
    score_center,
)


class UtilityTests(unittest.TestCase):
    def test_defaults_are_forwarded_and_invalid_settings_rejected(self):
        config = SelfplayConfig()
        for settings in (config.search(), config.native_settings(), config.evaluation_search()):
            for key, value in UTILITY_DEFAULTS.items():
                self.assertEqual(settings[key], value)
            self.assertNotIn("score_weight", settings)
        for key in UTILITY_DEFAULTS:
            for invalid in (float("nan"), float("inf"), -1):
                with self.subTest(key=key, invalid=invalid), self.assertRaises(ValueError):
                    LoopConfig(**{key: invalid}).validate()
        with self.assertRaises(ValueError):
            LoopConfig(win_loss_utility_factor=0, static_score_utility_factor=0,
                       dynamic_score_utility_factor=0).validate()

    def test_widths_nudge_and_cap(self):
        for size in (9, 13, 19):
            for width in (2 * size, .75 * size):
                self.assertEqual(expected_score_value(width, 0, 0, width), .5)
            self.assertEqual(score_center(100, size), 100 - .75 * size)
            self.assertEqual(score_center(-100, size), -score_center(100, size))
        self.assertEqual(score_center(50, 19), 40)
        self.assertEqual(score_center(0, 19), 0)

    def test_gaussian_expectation_matches_independent_dense_integration(self):
        z = np.linspace(-8, 8, 32001)
        pdf = np.exp(-z * z / 2) / math.sqrt(2 * math.pi)
        for mean, sigma, center, width in ((20, 10, 0, 38), (50, 30, 40, 14.25),
                                          (-30, 80, -10, 6.75), (0, 80, 0, 18)):
            curve = 2 / math.pi * np.arctan((mean + sigma * z - center) / width)
            reference = np.trapezoid(curve * pdf, z)
            # KataGo-style finite quadrature, not an exact Gaussian integral.
            self.assertAlmostEqual(expected_score_value(mean, sigma, center, width), reference, delta=5e-6)

    def test_common_center_perspectives_bounds_and_outcome_scale(self):
        for mean in (-2, -.1, 0, .1, 2):
            a = bounded_utility(.8, mean, .3, 19, center_points=40)
            b = bounded_utility(-.8, -mean, .3, 19, center_points=-40)
            self.assertAlmostEqual(a, -b)
            self.assertLessEqual(abs(a), 1.4)
        self.assertEqual(head_utility(.8, 0, 0, 19), .8)
        self.assertEqual(head_utility(.8, 0, 0, 19, {"score_weight": .5}), .4)


if __name__ == "__main__":
    unittest.main()
