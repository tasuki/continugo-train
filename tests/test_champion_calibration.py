import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from continugo_train import champion_calibration as calibration
from continugo_train import joint_ratings
from continugo_train.evaluation import EvaluationConfig
from continugo_train.ratings import REFERENCE_ID


def evidence(a, b, wins, losses):
    return ([{"black": a, "white": b, "result": "B+1"}] * wins
            + [{"black": a, "white": b, "result": "W+1"}] * losses)


class ChampionCalibrationTests(unittest.TestCase):
    def test_covariance_matches_existing_fit_and_deviations(self):
        records = evidence("a", REFERENCE_ID, 20, 10) + evidence("b", "a", 15, 15)
        states, players, covariance = joint_ratings.fit_with_covariance(records)
        self.assertEqual(states, joint_ratings.fit(records))
        self.assertNotIn(REFERENCE_ID, players)
        for i, name in enumerate(players):
            self.assertAlmostEqual(math.sqrt(covariance[i, i]), states[name]["deviation"])
        self.assertGreater(covariance[0, 1], 0)
        np.testing.assert_allclose(covariance, covariance.T)

    def test_empty_fit_has_empty_covariance(self):
        states, players, covariance = joint_ratings.fit_with_covariance([])
        self.assertEqual(states, joint_ratings.fit([]))
        self.assertEqual(players, [])
        self.assertEqual(covariance.shape, (0, 0))

    def test_selection_accounts_for_shared_origin_uncertainty(self):
        records = evidence("a", REFERENCE_ID, 20, 10) + evidence("b", "a", 500, 500)
        states, players, covariance = joint_ratings.fit_with_covariance(records)
        original = covariance.copy()
        choice = calibration.select_match(states, players, covariance, ["a", "b"], 40)
        self.assertIn(REFERENCE_ID, choice["players"])
        # Independently calculate the actual forecast matrix update and trace gain.
        contrast = np.zeros(len(players))
        for name, sign in zip(choice["players"], [1, -1]):
            if name in players:
                contrast[players.index(name)] = sign
        p = choice["expected_score_first"]
        precision = 40 * (math.log(10) / 400)**2 * p * (1 - p)
        updated = np.linalg.inv(np.linalg.inv(covariance) + precision * np.outer(contrast, contrast))
        self.assertAlmostEqual(choice["expected_variance_reduction"],
                               np.trace(covariance) - np.trace(updated))
        np.testing.assert_array_equal(original, covariance)

    def test_run_resumes_partial_batch_and_stops_at_exact_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "champions.json").write_text('{"champion":"a"}\n')
            job = {"seed": 20, "candidate_name": "a", "opponent_name": "random",
                   "games": 40, "ratings_refreshed": False}
            state = {"games": 80, "batch_games": 40, "jobs": [job], "complete": False,
                     "targets": ["a"], "config": {}}
            runner = Mock(root=root, state=state, config=EvaluationConfig())

            def add(runner):
                new = {**job, "seed": 40, "ratings_refreshed": False}
                state["jobs"].append(new)
                return new

            states = {"a": {"rating": 500, "deviation": 30, "games": 100}}
            with (patch.object(calibration, "add_job", side_effect=add) as choose,
                  patch.object(calibration.gate, "evaluate") as play,
                  patch.object(calibration.rating_store, "refresh", return_value=({"states": states}, {}))):
                calibration.run(runner)
            self.assertEqual(play.call_count, 2)
            self.assertEqual(choose.call_count, 1)
            self.assertTrue(state["complete"])
            self.assertTrue(all(j["ratings_refreshed"] for j in state["jobs"]))
            self.assertEqual((root / "champions.json").read_text(), '{"champion":"a"}\n')
            self.assertEqual(state["latest_estimates"]["a"]["two_sigma"], 60)


if __name__ == "__main__":
    unittest.main()
