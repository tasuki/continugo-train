import tempfile
import unittest
from pathlib import Path

from continugo_train.champion_wins_view import game_index
from continugo_train.rated_paths import board_directory, game_paths


class RatedPathsTests(unittest.TestCase):
    def test_board_directory_handles_legacy_and_sized_bases(self):
        for base in ("sgfs/2026-12-02", "sgfs/09/2026-12-02"):
            for size in (9, 13, 19):
                self.assertEqual(board_directory(base, size), f"sgfs/{size:02d}/2026-12-02")

    def test_discovery_and_links_cover_board_sizes_and_legacy(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "artifacts"
            relatives = [
                "11/sgfs/09/day/a-vs-b-seed1.sgf",
                "sgfs/13/day/b-vs-a-seed2.sgf",
                "sgfs/19/day/a-vs-b-seed3.sgf",
                "sgfs/legacy/a-vs-b-seed4.sgf",
            ]
            for relative in relatives:
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("game")
            self.assertEqual(len(game_paths(root)), 3)
            self.assertEqual(len(game_paths(root, size=9)), 1)
            self.assertEqual(len(game_paths(root, size=13)), 1)
            self.assertEqual(len(game_paths(root, size=19)), 1)
            self.assertEqual(len(game_paths(root / "11")), 1)
            games = game_index(root, ["random", "a", "b"])["games"]["1:2"]
            self.assertEqual({game["sgf"] for game in games}, set(relatives))


if __name__ == "__main__":
    unittest.main()
