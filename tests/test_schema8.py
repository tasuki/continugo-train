"""Schema 8 geometry across Rust packets, Python policy and D4 training."""

import math
import tempfile
import unittest
from pathlib import Path

import torch

from continugo_train.augmentation import augment_sample
from continugo_train.data import TrainingSample
from continugo_train.features import FeatureClient, inspect_game, load_position, ownership_weights
from continugo_train.model import cell_ids


def transform(x, y, symmetry):
    if symmetry // 4:
        x = 1000 - x
    for _ in range(symmetry % 4):
        x, y = y, 1000 - x
    return x, y


def coordinate(spot):
    alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return "".join(alphabet[c // 52] + alphabet[c % 52] for c in spot)


class CenteredSchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_default_grid_history_area_and_exact_ramps(self):
        with tempfile.TemporaryDirectory() as temp, FeatureClient() as client:
            for size in (9, 11, 13, 15, 17, 19):
                path = Path(temp) / f"features-{size}.sgf"
                radius = 500 // size
                stone = coordinate((radius, radius))
                path.write_text(f"(;FF[9071]GM[9071]SZ[{size}];B[{stone}])")
                for density in (2, 4):
                    sample = load_position(path, 1, actions=[500500, 0], samples_per_diameter=density)
                    width = size * density
                    self.assertEqual((sample.feature_schema, sample.resolution), (8, width))
                    self.assertEqual(inspect_game(path, density)["resolution"], width)
                    torch.testing.assert_close(sample.coarse[2], sample.coarse[1], rtol=0, atol=0)
                    area = (sample.coarse[1] * ownership_weights(width)).sum().item()
                    self.assertAlmostEqual(area, math.pi * radius**2 / 1_000_000, places=8)
                    torch.testing.assert_close(sample.coarse[13, 0], torch.arange(width).div(40).clamp(max=1))
                    torch.testing.assert_close(sample.exact[0, -4:], torch.full((4,), min(1, (width - 1) / 80)))
                    self.assertFalse(sample.legal[1])
                    legacy = client.load(path, 0, density=density, cells=[], feature_schema=7)
                    self.assertEqual(legacy.resolution, (999 * density + 2 * radius - 1) // (2 * radius) + 1)

    def test_reflected_boundary_move_has_a_complete_target_cell(self):
        with tempfile.TemporaryDirectory() as temp, FeatureClient() as client:
            path = Path(temp) / "game.sgf"
            plays = [(221, 312), (760, 820), (500, 500)]

            def write(symmetry):
                a, b, target = [coordinate(transform(*p, symmetry)) for p in plays]
                path.write_text(
                    f"(;FF[9071]GM[9071]SZ[9];B[{a}];W[{b}];B[{target}]"
                    + r'C[{"policy":[["' + target + r'",7\],["",1\]\]}])'
                )

            write(0)
            sample = client.load(path, 2)
            indices, visits = sample.policy_targets()
            original = TrainingSample(sample.coarse, sample.exact, sample.legal, indices, visits,
                                      0.0, "boundary", 2, sample.actions, 9, 0.0,
                                      torch.zeros_like(sample.coarse[0]))
            width = sample.resolution
            selected_cell = int(cell_ids(torch.tensor([500500]), width)[0])
            for symmetry in range(8):
                # Force a new path; a persistent client caches its last replay.
                path = Path(temp) / f"symmetry-{symmetry}.sgf"
                write(symmetry)
                reference = client.load(path, 2, cells=[selected_cell])
                augmented = augment_sample(original, symmetry)
                self.assertEqual(int(augmented.actions[indices[0]]), 500500)
                candidate = (cell_ids(augmented.actions, width) == selected_cell)
                actions, order = augmented.actions[candidate].sort()
                torch.testing.assert_close(actions, reference.actions, rtol=0, atol=0)
                torch.testing.assert_close(augmented.legal[candidate][order], reference.legal)
                torch.testing.assert_close(augmented.exact[candidate][order], reference.exact)
                torch.testing.assert_close(augmented.coarse[:5], reference.coarse[:5], rtol=0, atol=1e-7)
                torch.testing.assert_close(augmented.coarse[-4:], reference.coarse[-4:], rtol=0, atol=0)
