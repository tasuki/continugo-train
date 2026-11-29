"""Rating rebuilds must use the evaluator's frozen protocol, not new defaults."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from continugo_train import rating_store, ratings
from continugo_train.evaluation import EvaluationConfig


class FrozenRatingProtocolTests(unittest.TestCase):
    def test_legacy_search_accepts_only_extra_default_penalty(self):
        search = {"simulations": 128, "score_weight": 0.5}
        for version in (1, 2):
            settings = {"version": version, "search": search}
            self.assertTrue(ratings.search_matches(search, settings))
            self.assertTrue(ratings.search_matches(
                {**search, "useless_move_penalty_points": 0.5}, settings
            ))
            for recorded in (
                None,
                {**search, "useless_move_penalty_points": 0},
                {**search, "useless_move_penalty_points": 0.6},
                {**search, "simulations": 129, "useless_move_penalty_points": 0.5},
                {**search, "unknown": 1},
                {"simulations": 128, "useless_move_penalty_points": 0.5},
            ):
                self.assertFalse(ratings.search_matches(recorded, settings))

    def test_v3_search_requires_exact_penalty_metadata(self):
        search = {"simulations": 128, "useless_move_penalty_points": 0.5}
        settings = {"version": 3, "search": search}
        self.assertTrue(ratings.search_matches(search, settings))
        self.assertFalse(ratings.search_matches({"simulations": 128}, settings))
        self.assertFalse(ratings.search_matches(
            {**search, "useless_move_penalty_points": 0}, settings
        ))

    def test_refresh_preserves_v2_even_when_new_defaults_include_move_penalty(self):
        with tempfile.TemporaryDirectory() as directory:
            store = Path(directory)
            (store / "ratings").mkdir()
            config = EvaluationConfig()
            with patch.object(ratings.archive, "digest", return_value="a" * 64):
                frozen = ratings.protocol(config, version=2)
                torch.save({
                    "rating_protocol": frozen,
                    "runtime_changes": [{"previous_protocol": frozen, "protocol": frozen}],
                }, store / "ratings/evaluator.pt")
                with (
                    patch.object(rating_store, "saved_sources", return_value={}),
                    patch("continugo_train.lineage_ratings.refresh", return_value={}),
                    patch("continugo_train.plot_ratings.update"),
                ):
                    cache, summary = rating_store.refresh(store, config, visualize=False)
                self.assertEqual(cache["protocol"], frozen)
                self.assertEqual(cache["protocols"], [frozen])
                self.assertNotIn("useless_move_penalty_points", cache["protocol"]["search"])
                self.assertEqual(summary, {})


if __name__ == "__main__":
    unittest.main()
