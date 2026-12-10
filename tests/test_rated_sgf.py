import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from continugo_train import rated_sgf, ratings


class RecordedResultTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "a-vs-b-seed1.sgf"

    def test_outcome_needs_no_models_metadata_inspector_or_legal_moves(self):
        self.path.write_text("(;SZ[9]RE[W+2.5];B[illegal])")
        with patch("subprocess.Popen", side_effect=AssertionError("no native replay")):
            self.assertEqual(rated_sgf.outcome(self.path),
                             {"black": "a", "white": "b", "result": "W+2.5"})

    def test_draw_and_unfinished_results(self):
        for value, expected in [("0", "0"), ("Void", None), ("?", None), ("", None)]:
            with self.subTest(value=value):
                self.path.write_text(f"(;SZ[9]RE[{value}])")
                self.assertEqual(rated_sgf.outcome(self.path)["result"], expected)
        self.path.write_text("(;SZ[9])")
        self.assertIsNone(rated_sgf.outcome(self.path)["result"])

    def test_native_unadopted_files_are_not_rated(self):
        self.assertIsNone(rated_sgf.outcome(self.path.with_name("game-000001.sgf")))

    def test_adoption_counts_moves_without_replay_or_counting_comment_text(self):
        self.path.write_text('(;SZ[9]RE[B+1]C[fake ;W[ and escaped \\] text];B[];W[])')
        with patch("subprocess.Popen", side_effect=AssertionError("no native replay")):
            info = rated_sgf.match_info(self.path)
        self.assertEqual(info["moves"], 2)
        self.assertEqual(info["result"], "B+1")

    def test_legacy_ingest_reads_recorded_result_without_protocol_validation(self):
        self.path.write_text('(;SZ[9]RE[B+1]C[{"model":"a","opponent":"b"}];B[illegal])')
        with patch("subprocess.Popen", side_effect=AssertionError("no native replay")):
            game = ratings._recorded_game(self.path)
        self.assertEqual((game["black"], game["white"], game["result"]), ("a", "b", "B+1"))


if __name__ == "__main__":
    unittest.main()
