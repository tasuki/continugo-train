"""Protocols are provenance for generation, not an SGF-validation requirement."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from continugo_train import rating_store, ratings
from continugo_train.evaluation import EvaluationConfig


class RatingProtocolTests(unittest.TestCase):
    def test_generation_protocol_keeps_legacy_search_fields(self):
        config = EvaluationConfig()
        with patch.object(ratings.archive, "digest", return_value="a" * 64):
            legacy = ratings.protocol(config, version=2)
            current = ratings.protocol(config, version=3)
        self.assertNotIn("useless_move_penalty_points", legacy["search"])
        self.assertIn("useless_move_penalty_points", current["search"])

    def test_refresh_needs_no_protocol_or_validation_state(self):
        with tempfile.TemporaryDirectory() as directory:
            store = Path(directory) / "lineage"
            (store / "ratings").mkdir(parents=True)
            # This is deliberately not a checkpoint; fitting must never load it.
            (store / "ratings/evaluator.pt").write_bytes(b"not-needed-for-ratings")
            with (
                patch("continugo_train.lineage_ratings.sources", return_value={}),
                patch("continugo_train.lineage_ratings.refresh", return_value={}),
                patch("continugo_train.plot_ratings.update"),
                patch("subprocess.Popen", side_effect=AssertionError("no native replay")),
            ):
                state, summary = rating_store.refresh(store, EvaluationConfig(),
                                                     {"protocol": "obsolete"}, visualize=False)
            self.assertEqual(state, {"states": {}})
            self.assertEqual(summary, {})


if __name__ == "__main__":
    unittest.main()
