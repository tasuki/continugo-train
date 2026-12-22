import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from continugo_train.rated_tournament import ANCHOR, initialize, refresh


class TournamentRatingsTests(unittest.TestCase):
    def test_explicit_seven_model_schedule_reserves_525_paired_seeds(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = Path(temporary)
            (store / "ratings").mkdir()
            participants = [ANCHOR, *[f"cg13-r{r:04d}" for r in range(10, 61, 10)]]
            (store / "networks09.csv").write_text(
                f"network,rating,games\n{ANCHOR},1824.3,40\n"
            )
            torch.save({
                "config": {}, "feature_spec": {}, "runtime_fingerprints": {},
                "models": dict.fromkeys(participants, {}),
                "checkpoints": dict.fromkeys(participants, {}),
            }, store / "ratings/evaluator.pt")
            registry = {"next_seed": 1000}
            with (
                patch("continugo_train.rated_tournament.EvaluationConfig.validate"),
                patch("continugo_train.rated_tournament.ratings.protocol", return_value={}),
                patch("continugo_train.rated_tournament.load_champions", return_value=registry),
                patch("continugo_train.rated_tournament.save_champions") as save,
            ):
                state = initialize(store, 19, 50, store / "ratings/tournament19.pt", participants)
            self.assertEqual(state["participants"], participants)
            self.assertEqual(len(state["jobs"]), 21)
            self.assertEqual(sum(job["games"] for job in state["jobs"]), 1050)
            self.assertEqual([job["seed"] for job in state["jobs"]], list(range(1000, 1525, 25)))
            self.assertEqual(registry["next_seed"], 1525)
            save.assert_called_once_with(store, registry)
            self.assertEqual(state["config"]["sizes"], (19,))
            self.assertEqual(state["anchor_rating"], 1600)

    def test_csv_order_is_natural_and_does_not_change_the_schedule(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = Path(temporary) / "lineage"
            store.mkdir()
            opponents = ["cg10-r1", "cg9-r10", "cg9-r2"]
            participants = [ANCHOR, *opponents]
            for size in (13, 19):
                state = {
                    "board_size": size, "participants": participants.copy(),
                    "jobs": [{
                        "candidate_name": ANCHOR, "opponent_name": opponent,
                        "gate": {"games": [{"candidate_black": True, "result": "B+1"}]},
                    } for opponent in opponents],
                }
                refresh(SimpleNamespace(root=store, state=state, check=Mock()))
                for directory in (store, store.parent):
                    with (directory / f"networks{size}.csv").open() as stream:
                        self.assertEqual([row["network"] for row in csv.DictReader(stream)],
                                         ["cg9-r2", "cg9-r10", "cg10-r1", ANCHOR])
                self.assertEqual(state["participants"], participants)

    def test_board_fit_is_independent_and_anchor_is_exact(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = Path(temporary) / "artifacts/20261122"
            store.mkdir(parents=True)
            nine = store / "networks09.csv"
            nine.write_text("unchanged nine ratings")
            state = {
                "board_size": 13, "anchor_rating": 1824.3,
                "participants": [ANCHOR, "cg13-r0005", "cg13-r0010"],
                "jobs": [{
                    "candidate_name": ANCHOR, "opponent_name": "cg13-r0005",
                    "gate": {"games": [
                        {"candidate_black": True, "result": "B+1"},
                        {"candidate_black": False, "result": "B+1"},
                    ]},
                }],
            }
            runner = SimpleNamespace(root=store, state=state, check=Mock())
            refresh(runner)
            with (store / "networks13.csv").open() as stream:
                rows = {r["network"]: r for r in csv.DictReader(stream)}
            self.assertEqual(set(rows), {ANCHOR, "cg13-r0005"})
            self.assertEqual(rows[ANCHOR]["rating"], "1600")
            self.assertEqual(state["anchor_rating"], 1824.3)
            self.assertEqual(float(rows[ANCHOR]["deviation"]), 0)
            self.assertEqual(rows["cg13-r0005"]["rating"], "1600")
            for row in rows.values():
                for key in ("rating", "deviation"):
                    self.assertEqual(row[key], str(int(row[key])))
            self.assertGreater(float(rows["cg13-r0005"]["deviation"]), 0)
            self.assertEqual(int(rows[ANCHOR]["games"]), 2)
            self.assertEqual(nine.read_text(), "unchanged nine ratings")
            self.assertTrue((store.parent / "networks13.csv").exists())


if __name__ == "__main__":
    unittest.main()
