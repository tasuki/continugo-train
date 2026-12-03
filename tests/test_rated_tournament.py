import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from continugo_train.rated_tournament import ANCHOR, refresh


class TournamentRatingsTests(unittest.TestCase):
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
            self.assertEqual(float(rows[ANCHOR]["rating"]), 1824.3)
            self.assertEqual(float(rows[ANCHOR]["deviation"]), 0)
            self.assertAlmostEqual(float(rows["cg13-r0005"]["rating"]), 1824.3)
            self.assertGreater(float(rows["cg13-r0005"]["deviation"]), 0)
            self.assertEqual(int(rows[ANCHOR]["games"]), 2)
            self.assertEqual(nine.read_text(), "unchanged nine ratings")
            self.assertTrue((store.parent / "networks13.csv").exists())


if __name__ == "__main__":
    unittest.main()
