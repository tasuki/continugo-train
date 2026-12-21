import csv
import hashlib
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from continugo_train import training_behavior as behavior
from continugo_train.paths import ROOT

BINARY = ROOT / "target/release/behavior-audit"


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


class BehaviorCsvFormattingTests(unittest.TestCase):
    def test_decimal_statistics_have_three_decimal_places_only_in_export(self):
        source = {"all_eye_rate": 1 / 3, "losing_eye_rate": "0.00049",
                  "winning_eye_rate": 1, "mean_moves": 123.456789, "all_moves": 123,
                  "median_moves": 123.5, "mean_benson_stones": "45.123456"}
        result = behavior.csv_row(source)
        self.assertEqual(result["all_eye_rate"], "0.333")
        self.assertEqual(result["losing_eye_rate"], "0.000")
        self.assertEqual(result["winning_eye_rate"], "1.000")
        self.assertEqual(result["mean_moves"], "123.457")
        self.assertEqual(result["median_moves"], "123.500")
        self.assertEqual(result["mean_benson_stones"], "45.123")
        self.assertEqual(source["mean_moves"], 123.456789)
        self.assertEqual(result["all_moves"], 123)
        self.assertEqual(source["all_eye_rate"], 1 / 3)

    def test_missing_rates_remain_blank(self):
        result = behavior.csv_row({"all_eye_rate": ""})
        for field in behavior.DECIMAL_FIELDS:
            self.assertEqual(result[field], "")


@unittest.skipUnless(BINARY.is_file(), "build behavior-audit first")
class TrainingBehaviorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store = self.root / "artifacts/lineage"
        self.store.mkdir(parents=True)
        self.loop = self.root / "runs/20260101-cg13/loop"
        self.loop.mkdir(parents=True)
        (self.loop.parent / "launch.json").write_text(
            json.dumps({"family": "cg13", "config": {"model_store": str(self.store)}})
        )
        self.state = {"config": {"model_store": str(self.store)}, "iterations": []}

    def game(self, name, size=9, annotated=True):
        path = self.loop / name
        path.parent.mkdir(parents=True, exist_ok=True)
        comments = ('C[{"win_pct":5}]', 'C[{"win_pct":95}]') if annotated else ("", "")
        text = f"(;FF[9071]GM[9071]SZ[{size}]C[{name}]\n;B[]{comments[0]}\n;W[]{comments[1]}\n)"
        path.write_text(text)
        return {
            "path": name,
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "board_size": size,
            "moves": 2,
        }

    def publish(self, records, complete=True):
        self.state["iterations"] = [{"number": 1, "completed": complete, "games": records}]
        torch.save(self.state, self.loop / "loop.pt")

    def export(self, **kwargs):
        return behavior.export_store(self.store, binary=BINARY, **kwargs)

    def test_public_csv_does_not_change_with_analyzer_identity(self):
        first = self.game("iteration-0001/a.sgf")
        self.publish([first])
        self.export()
        path = self.store / "behavior.csv"
        before = path.read_bytes()
        self.assertNotIn(b"sha256", before)
        original = behavior.digest
        with patch.object(
            behavior, "digest", side_effect=lambda p: "f" * 64 if p == BINARY else original(p)
        ):
            # Force binary identity recomputation without changing audit semantics.
            cache_path = self.store / ".behavior-cache.json"
            cache = json.loads(cache_path.read_text())
            cache.pop("binary_stamp", None)
            cache_path.write_text(json.dumps(cache))
            self.export()
        self.assertEqual(path.read_bytes(), before)
        cache = json.loads((self.store / ".behavior-cache.json").read_text())
        self.assertEqual(
            cache["runs"][self.loop.parent.name]["rows"][0]["analyzer_sha256"], "f" * 64
        )

    def test_selected_retry_paths_only_and_canonical_global_iteration(self):
        first = self.game("iteration-0001/selfplay/attempt-0002/game-1.sgf")
        second = self.game("iteration-0001/selfplay/attempt-0003/game-2.sgf", size=13)
        abandoned = self.loop / "iteration-0001/selfplay/attempt-0001/abandoned.sgf"
        abandoned.parent.mkdir(parents=True)
        abandoned.write_text("not even valid SGF; never selected")
        self.publish([first, second])
        (self.store / "volume.csv").write_text(
            "run,family,iteration,global_iteration\n20260101-cg13,cg13,1,101\n"
        )
        before = (self.loop / "loop.pt").read_bytes()
        self.export()
        row = rows(self.store / "behavior.csv")[0]
        self.assertEqual(row["global_iteration"], "101")
        self.assertEqual(row["board_sizes"], "9,13")
        self.assertEqual(
            [row[k] for k in ("expected_games", "recorded_games", "audited_games")], ["2"] * 3
        )
        self.assertEqual(row["coverage_complete"], "1")
        self.assertEqual(row["all_moves"], "4")
        self.assertEqual(row["all_passes"], "4")
        self.assertEqual(row["losing_moves"], "2")
        self.assertEqual(row["winning_moves"], "2")
        self.assertEqual(float(row["mean_moves"]), 2)
        self.assertEqual(float(row["median_moves"]), 2)
        self.assertEqual((self.loop / "loop.pt").read_bytes(), before)
        stamp = (self.store / "behavior.csv").stat().st_mtime_ns
        with (
            patch.object(torch, "load", side_effect=AssertionError("unchanged state read")),
            patch.object(
                behavior.subprocess, "Popen", side_effect=AssertionError("replayed unchanged SGF")
            ),
        ):
            self.export()
        self.assertEqual((self.store / "behavior.csv").stat().st_mtime_ns, stamp)

    def test_missing_estimates_and_partial_slots_keep_denominators_explicit(self):
        first = self.game("iteration-0001/selfplay/attempt-0001/a.sgf", annotated=False)
        self.publish([first, None], complete=False)
        self.export()
        row = rows(self.store / "behavior.csv")[0]
        self.assertEqual(row["coverage_complete"], "0")
        self.assertEqual(row["iteration_complete"], "0")
        self.assertEqual(row["expected_games"], "2")
        self.assertEqual(row["recorded_games"], "1")
        self.assertEqual(row["audited_games"], "1")
        self.assertEqual(row["annotated_moves"], "0")
        self.assertEqual(row["losing_moves"], "0")
        self.assertEqual(row["losing_eye_rate"], "")
        self.assertEqual(row["winning_eye_rate"], "")
        self.assertEqual(float(row["all_eye_rate"]), 0)

    def test_final_benson_mean_uses_natural_endings_including_zero_not_truncations(self):
        records = []
        for n in (1, 70):
            text = (ROOT / f"tests/fixtures/benson/r15-game-{n}.sgf").read_text()
            moves = len(re.findall(r";[BW]\[", text))
            name = f"iteration-0001/game-{n}.sgf"
            (self.loop / "iteration-0001").mkdir(exist_ok=True)
            (self.loop / name).write_text(text)
            records.append(
                {
                    "path": name,
                    "sha256": hashlib.sha256(text.encode()).hexdigest(),
                    "board_size": 13,
                    "moves": moves,
                }
            )
        truncated = self.game("iteration-0001/truncated.sgf")
        path = self.loop / truncated["path"]
        text = "(;FF[9071]GM[9071]SZ[9];B[])"
        path.write_text(text)
        records.append(
            {**truncated, "moves": 1, "sha256": hashlib.sha256(text.encode()).hexdigest()}
        )
        self.publish(records)
        self.export()
        row = rows(self.store / "behavior.csv")[0]
        self.assertEqual(row["audited_games"], "3")
        self.assertEqual(row["benson_games"], "2")
        self.assertEqual(row["benson_stones"], "1")
        self.assertEqual(float(row["mean_benson_stones"]), 0.5)

    def test_old_schema_and_cache_are_backfilled_without_losing_eye_rows(self):
        first = self.game("iteration-0001/a.sgf")
        self.publish([first])
        self.export()
        path = self.store / "behavior.csv"
        old_rows = rows(path)
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=behavior.EYE_FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(old_rows)
        cache_path = self.store / ".behavior-cache.json"
        cache = json.loads(cache_path.read_text())
        cache["version"] = 1
        cache["analyzer"] = "old-analyzer"
        cache.pop("binary_stamp", None)
        for run in cache["runs"].values():
            run.pop("signature", None)
        cache_path.write_text(json.dumps(cache))
        self.export()
        row = rows(path)[0]
        self.assertEqual(row["all_moves"], old_rows[0]["all_moves"])
        self.assertEqual(row["benson_games"], "1")
        self.assertEqual(row["mean_benson_stones"], "0.000")

    def test_native_audit_verifies_hash_before_first_cache_entry(self):
        first = self.game("iteration-0001/selfplay/attempt-0002/a.sgf")
        self.publish([{**first, "sha256": "0" * 64}])
        with self.assertRaisesRegex(ValueError, "SGF hash mismatch"):
            self.export()
        self.assertFalse((self.store / "behavior.csv").exists())

    def test_changed_sgf_is_rejected_without_overwriting_csv(self):
        first = self.game("iteration-0001/selfplay/attempt-0002/a.sgf")
        self.publish([first])
        self.export()
        previous = (self.store / "behavior.csv").read_bytes()
        path = self.loop / first["path"]
        path.write_text(path.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "SGF hash mismatch"):
            self.export()
        self.assertEqual((self.store / "behavior.csv").read_bytes(), previous)

    def test_cached_receipts_and_portable_csv_survive_source_archival(self):
        first = self.game("iteration-0001/selfplay/attempt-0002/a.sgf")
        self.publish([first])
        self.export()
        (self.loop / first["path"]).unlink()
        self.export()
        row = rows(self.store / "behavior.csv")[0]
        self.assertEqual(row["available_games"], "0")
        self.assertEqual(row["audited_games"], "1")
        self.assertEqual(row["coverage_complete"], "1")
        before = (self.store / "behavior.csv").read_bytes()
        (self.store / ".behavior-cache.json").unlink()
        (self.loop / "loop.pt").unlink()
        with patch.object(torch, "load", side_effect=AssertionError("archived state read")):
            self.export()
        self.assertEqual((self.store / "behavior.csv").read_bytes(), before)

    def test_hash_free_csv_cannot_validate_selection_after_cache_loss(self):
        first = self.game("iteration-0001/selfplay/attempt-0002/a.sgf")
        self.publish([first])
        self.export()
        (self.loop / first["path"]).unlink()
        (self.store / ".behavior-cache.json").unlink()
        self.export()
        row = rows(self.store / "behavior.csv")[0]
        self.assertEqual(row["coverage_complete"], "0")
        self.assertEqual(row["audited_games"], "0")
        self.assertEqual(row["available_games"], "0")
        self.publish([{**first, "sha256": "0" * 64}])
        self.export()
        row = rows(self.store / "behavior.csv")[0]
        self.assertEqual(row["coverage_complete"], "0")
        self.assertEqual(row["audited_games"], "0")
        self.assertEqual(row["losing_eye_rate"], "")

    def test_repeated_games_count_as_actual_games_not_deduplicated_volume(self):
        first = self.game("iteration-0001/selfplay/attempt-0002/a.sgf")
        self.publish([first, first])
        self.export()
        row = rows(self.store / "behavior.csv")[0]
        self.assertEqual(row["audited_games"], "2")
        self.assertEqual(row["all_moves"], "4")

    def test_duplicate_path_cannot_hide_conflicting_receipts_or_metadata(self):
        first = self.game("iteration-0001/selfplay/attempt-0002/a.sgf")
        self.publish([first, {**first, "sha256": "0" * 64}])
        with self.assertRaisesRegex(ValueError, "conflicting SGF receipts"):
            self.export()
        self.publish([{**first, "board_size": 13}, first])
        with self.assertRaisesRegex(ValueError, "board/move count"):
            self.export()
        self.assertFalse((self.store / "behavior.csv").exists())

    def test_reporting_failure_cannot_abort_training(self):
        with patch.object(behavior, "export_store", side_effect=RuntimeError("disk error")):
            behavior.update(self.loop, state=self.state)


if __name__ == "__main__":
    unittest.main()
