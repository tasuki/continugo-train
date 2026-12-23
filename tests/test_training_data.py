import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from continugo_train import plot_metrics, timing, training_data


def epoch(number, loss=3, saved=True):
    text = "".join(
        f"epoch={number}/3 {phase}: loss={loss} policy_ce=2 value_mse=1 score_mse=0.2 ownership_mse=0.3\n"
        for phase in ("train", "validation")
    )
    return text + (f"saved /job/epoch-{number:04d}.pt; network=test\n" if saved else "")


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


class TrainingDataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store = self.root / "artifacts/lineage"
        self.store.mkdir(parents=True)

    def run_fixture(self, family="cg2", *, complete=True):
        run = self.root / "runs" / ("20260101-" + family)
        loop = run / "loop"
        loop.mkdir(parents=True)
        (run / "launch.json").write_text(
            json.dumps({"family": family, "config": {"model_store": str(self.store)}})
        )
        state = {
            "config": {"model_store": str(self.store)},
            "iterations": [
                {
                    "number": 1,
                    "completed": complete,
                    "games": [{"moves": 20, "result": "0"}, {"moves": 30, "result": None}],
                }
            ],
        }
        torch.save(state, loop / "loop.pt")
        log = loop / "iteration-0001/train-attempt-0001/training.log"
        log.parent.mkdir(parents=True)
        log.write_text(epoch(1) + epoch(2, saved=False))
        journal = timing.journal(loop, 1)
        journal.write_text(
            "".join(
                json.dumps({"phase": phase, "seconds": seconds, "completed": True}) + "\n"
                for phase, seconds in {
                    "selfplay": 5,
                    "training": 3,
                    "evaluation": 3,
                    "arena": 1,
                    "iteration": 12,
                }.items()
            )
        )
        return loop, state, log

    def test_backfill_saved_epochs_timing_and_draws_without_touching_state(self):
        loop, _, _ = self.run_fixture()
        original = (loop / "loop.pt").read_bytes()
        tables = training_data.export_store(self.store)
        self.assertEqual(len(tables["metrics"]), 2)
        row = read_csv(self.store / "metrics.csv")[0]
        self.assertEqual(
            (
                row["family"],
                row["iteration"],
                row["global_iteration"],
                row["epoch"],
                row["global_epoch"],
            ),
            ("cg2", "1", "1", "1", "1"),
        )
        row = read_csv(self.store / "timing.csv")[0]
        self.assertEqual(float(row["moves_per_second"]), 10)
        self.assertEqual(float(row["reporting"]), 2)
        self.assertEqual(float(row["arena"]), 1)
        self.assertEqual(float(row["other"]), 1)
        self.assertEqual((row["estimated"], row["complete"]), ("0", "1"))
        row = read_csv(self.store / "draws.csv")[0]
        self.assertEqual((row["games"], row["draws"], row["truncated"]), ("2", "1", "1"))
        self.assertEqual((loop / "loop.pt").read_bytes(), original)
        self.assertEqual(training_data.manifest(self.root)["lineages"][0]["id"], "lineage")

    def test_score_diagnostics_backfill_legacy_cache_and_survive_archive(self):
        loop, _, log = self.run_fixture()
        training_data.export_store(self.store)
        log.write_text(
            epoch(1).replace("score_mse=0.2", "score_mse=0.2 score_nll=-1.7 score_one_sigma_coverage=0.75")
            + epoch(2)
            + epoch(3, saved=False).replace("score_mse=0.2", "score_mse=0.2 score_nll=-1.9")
        )
        # Simulate the frozen exporter having already cached these same logs.
        cache_path = self.store / ".training-cache.json"
        cache = json.loads(cache_path.read_text())
        entry = cache["runs"][str(loop)]
        entry.pop("score-metrics")
        entry["signature"] = training_data.signature(loop, self.store)
        cache_path.write_text(json.dumps(cache))
        training_data.export_store(self.store)
        path = self.store / "metrics.csv"
        rows = read_csv(path)
        self.assertEqual(
            [(r["epoch"], r["phase"], r["score_nll"], r["score_one_sigma_coverage"]) for r in rows],
            [("1", "train", "-1.7", "0.75"), ("1", "validation", "-1.7", "0.75"),
             ("2", "train", "", ""), ("2", "validation", "", "")],
        )
        self.assertFalse((self.store / "score-metrics.csv").exists())
        cache_path.unlink()
        (loop / "loop.pt").unlink()
        # A previous export may have stored the same data in two CSVs.
        sidecar = self.store / "score-metrics.csv"
        training_data.write_csv(sidecar, training_data.LEGACY_SCORE_METRICS, [
            {name: row[name] for name in training_data.LEGACY_SCORE_METRICS} for row in rows[:2]
        ])
        training_data.write_csv(path, training_data.CORE_METRICS, [
            {name: row[name] for name in training_data.CORE_METRICS} for row in rows
        ])
        training_data.export_store(self.store)
        self.assertEqual(read_csv(path), rows)
        sidecar.unlink()
        cache_path.unlink()
        training_data.export_store(self.store)
        self.assertEqual(read_csv(path), rows)

    def test_rating_axis_uses_portable_checkpoint_counters_including_inherited_data(self):
        metadata = self.store / "models/cg2/r0001/metadata.json"
        metadata.parent.mkdir(parents=True)
        metadata.write_text(
            json.dumps(
                {
                    "family": "cg2",
                    "progress": {"data_positions": 1_000_123, "samples_seen": 9_000_000, "training_games": 12345},
                }
            )
        )
        (self.store / "networks09.csv").write_text("network,rating\ncg2-r0001,500\n")
        # A volume sum would be wrong: d also includes ancestral/bootstrap data.
        (self.store / "volume.csv").write_text("family,positions\ncg2,123\n")
        with patch.object(torch, "load", side_effect=AssertionError("checkpoint loaded")):
            lineage = training_data.manifest(self.root)["lineages"][0]
        self.assertEqual(
            lineage["progress"], {"cg2-r0001": {"family": "cg2", "data_positions": 1_000_123}}
        )

    def test_runtime_hook_publishes_training_windows_after_each_round(self):
        loop, state, _ = self.run_fixture()
        iteration = state["iterations"][0]
        iteration["replay"] = [{"game_id": "a", "eligible_positions": 100}]
        iteration["replay_splits"] = {"a": "train"}
        torch.save(state, loop / "loop.pt")
        training_data.update(loop, state=state)
        self.assertEqual(len(read_csv(self.store / "training-windows.csv")), 1)
        state["iterations"].append({**iteration, "number": 2})
        torch.save(state, loop / "replacement.pt")
        (loop / "replacement.pt").replace(loop / "loop.pt")
        training_data.update(loop, state=state)
        rows = read_csv(self.store / "training-windows.csv")
        self.assertEqual([row["iteration"] for row in rows], ["1", "2"])

    def test_training_window_counts_actual_replay_train_split(self):
        loop, state, _ = self.run_fixture()
        iteration = state["iterations"][0]
        iteration["replay"] = [
            {"game_id": "a", "eligible_positions": 100},
            {"game_id": "b", "eligible_positions": 200},
            {"game_id": "c", "eligible_positions": 300},
        ]
        iteration["replay_splits"] = {"a": "train", "b": "validation", "c": "train"}
        torch.save(state, loop / "loop.pt")
        training_data.export_store(self.store)
        rows = read_csv(self.store / "training-windows.csv")
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["games"], rows[0]["positions"]), ("2", "400"))
        metadata = self.store / "models/cg2/r0001/metadata.json"
        metadata.parent.mkdir(parents=True)
        metadata.write_text(json.dumps({
            "family": "cg2", "progress": {"data_positions": 1000},
            "source": {"run": loop.parent.name, "iteration": 1},
        }))
        self.assertEqual(training_data.rating_progress(self.store)["cg2-r0001"]["training_window_games"], 2)
        # Unknown split evidence must not silently undercount the window.
        del iteration["replay_splits"]["c"]
        torch.save(state, loop / "replacement.pt")
        (loop / "replacement.pt").replace(loop / "loop.pt")
        training_data.export_store(self.store)
        self.assertEqual(read_csv(self.store / "training-windows.csv"), [])

    def test_generated_games_survive_dataset_reset_and_deduplicate_board_views(self):
        # CSV order is not authoritative; global_iteration is. Count all generated
        # games, not just eligible/train-split games retained in a checkpoint.
        (self.store / "volume.csv").write_text(
            "run,family,iteration,global_iteration,games,eligible_games\n"
            "new,cg14,1,3,150,100\n"
            "old,cg13,1,1,200,190\n"
            "old,cg13,2,2,175,160\n"
        )
        for family, run, iteration, positions, retained in [
            ("cg13", "old", 2, 2000, 300),
            ("cg14", "new", 1, 3000, 50),
        ]:
            path = self.store / f"models/{family}/r{iteration:04d}/metadata.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({
                "family": family,
                "progress": {"data_positions": positions, "training_games": retained},
                "source": {"run": run, "iteration": iteration},
            }))
        progress = training_data.rating_progress(self.store)
        self.assertEqual(progress["cg13-r0002"]["generated_games"], 375)
        self.assertEqual(progress["cg14-r0001"]["generated_games"], 525)
        self.assertNotIn("training_games", progress["cg14-r0001"])

    def test_rating_progress_keeps_pruned_metadata_and_omits_unknown_counters(self):
        directory = self.store / "ratings"
        directory.mkdir()
        (directory / "pruned-models.json").write_text(
            json.dumps(
                {
                    "sha1": {
                        "id": "cg1-r0005",
                        "family": "cg1",
                        "progress": {"data_positions": 500},
                    },
                    "sha2": {"id": "cg1-r0010", "progress": {"data_positions": None}},
                    "sha3": {"id": "cg1-r0015", "progress": {"data_positions": 700}},
                }
            )
        )
        self.assertEqual(
            training_data.rating_progress(self.store),
            {
                "cg1-r0005": {"family": "cg1", "data_positions": 500},
                "cg1-r0015": {"family": "cg1", "data_positions": 700},
            },
        )
        metadata = self.store / "models/cg1/r0005/metadata.json"
        metadata.parent.mkdir(parents=True)
        metadata.write_text(json.dumps({"family": "cg1", "progress": {"data_positions": 600}}))
        self.assertEqual(
            training_data.rating_progress(self.store)["cg1-r0005"]["data_positions"], 600
        )
        for invalid in (-1, 1.5, True):
            with self.subTest(invalid=invalid):
                metadata.write_text(json.dumps({"progress": {"data_positions": invalid}}))
                with self.assertRaisesRegex(ValueError, "invalid cumulative"):
                    training_data.rating_progress(self.store)

    def test_legacy_launch_receipt_and_saved_provenance(self):
        loop, _, _ = self.run_fixture()
        (loop.parent / "launch.json").write_text('{"pid": 1, "command": "old launcher"}')
        metadata = self.store / "models/cg2/r0001/metadata.json"
        metadata.parent.mkdir(parents=True)
        metadata.write_text(json.dumps({"family": "cg2", "source": {"run": loop.parent.name}}))
        tables = training_data.export_store(self.store, extra=[loop])
        self.assertEqual(tables["metrics"][0]["family"], "cg2")

    def test_natural_family_order_epoch_gaps_retries_and_incremental_archive(self):
        loop10, _, log10 = self.run_fixture("cg10")
        loop2, _, log2 = self.run_fixture("cg2")
        log2.write_text(epoch(1) + epoch(3))
        retry = log2.parent.parent / "train-attempt-0002/training.log"
        retry.parent.mkdir()
        retry.write_text(epoch(1, loss=7))
        training_data.export_store(self.store)
        rows = read_csv(self.store / "metrics.csv")
        self.assertEqual(
            [
                (r["family"], r["epoch"], r["global_epoch"], r["global_iteration"])
                for r in rows[::2]
            ],
            [("cg2", "1", "1", "1"), ("cg2", "3", "3", "1"), ("cg10", "1", "4", "2")],
        )
        self.assertEqual(rows[0]["loss"], "7.0")
        stamp = (self.store / "metrics.csv").stat().st_mtime_ns
        with patch.object(torch, "load", side_effect=AssertionError("unchanged state reread")):
            training_data.export_store(self.store)
        self.assertEqual((self.store / "metrics.csv").stat().st_mtime_ns, stamp)
        (loop2 / "loop.pt").unlink()
        log10.write_text(epoch(1, loss=9))
        training_data.export_store(self.store)
        rows = read_csv(self.store / "metrics.csv")
        self.assertEqual(len(rows), 6)  # Archived cg2 survives a later refresh.
        self.assertEqual(rows[-1]["loss"], "9.0")
        self.assertEqual(rows[-1]["global_iteration"], "2")
        self.assertTrue((loop10 / "loop.pt").exists())

    def test_partial_batch_has_no_rate_and_current_state_avoids_reload(self):
        loop, state, _ = self.run_fixture(complete=False)
        state["iterations"][0]["games"][1] = None
        with patch.object(torch, "load", side_effect=AssertionError("in-memory state ignored")):
            tables = training_data.export_store(self.store, current={loop: state})
        self.assertEqual(tables["draws"], [])
        self.assertEqual(tables["timing"][0]["moves_per_second"], "")
        self.assertEqual(tables["timing"][0]["complete"], 0)

    def test_tracked_csvs_survive_checkout_without_runs_or_caches(self):
        loop, _, _ = self.run_fixture()
        training_data.export_store(self.store)
        before = {
            name: (self.store / f"{name}.csv").read_bytes()
            for name in ("metrics", "timing", "draws")
        }
        (self.store / ".training-cache.json").unlink()
        (loop / "loop.pt").unlink()
        frontier = "board_size,global_iteration,family,iteration,target_family,target_iteration\n9,1,cg2,1,cg2,1\n"
        (self.store / "window-frontiers.csv").write_text(frontier)
        with patch.object(torch, "load", side_effect=AssertionError("archived state read")):
            training_data.export_store(self.store)
        for name, content in before.items():
            self.assertEqual((self.store / f"{name}.csv").read_bytes(), content)
        self.assertEqual((self.store / "window-frontiers.csv").read_text(), frontier)

    def test_volume_numbering_is_canonical_when_earlier_state_is_unavailable(self):
        loop, _, _ = self.run_fixture()
        (self.store / "volume.csv").write_text(
            f"run,family,iteration,global_iteration\n{loop.parent.name},cg2,1,101\n"
        )
        tables = training_data.export_store(self.store)
        self.assertEqual(tables["metrics"][0]["global_iteration"], 101)
        self.assertEqual(tables["timing"][0]["global_iteration"], 101)

    def test_interrupted_selfplay_without_success_has_no_rate(self):
        loop, state, _ = self.run_fixture(complete=False)
        timing.journal(loop, 1).write_text('{"phase":"selfplay","seconds":5,"completed":false}\n')
        tables = training_data.export_store(self.store, current={loop: state})
        self.assertEqual(tables["timing"][0]["moves"], 50)
        self.assertEqual(tables["timing"][0]["moves_per_second"], "")

    def test_exact_frontiers_and_unknown_evidence_not_guessed(self):
        loop, _, _ = self.run_fixture()
        frontier = {
            "oldest": [1, loop.parent.name, 1],
            "unmapped_games": 0,
            "unknown_split_games": 0,
        }
        row = {
            "run": loop.parent.name,
            "family": "cg2",
            "iteration": 1,
            "training_window": {"9": frontier, "13": {**frontier, "unmapped_games": 1}},
        }
        (self.store / ".volume-cache.json").write_text(
            json.dumps({"runs": {str(loop): {"family": "cg2", "rows": [row]}}})
        )
        training_data.export_store(self.store)
        rows = read_csv(self.store / "window-frontiers.csv")
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["board_size"], rows[0]["global_iteration"]), ("9", "1"))

    def test_metrics_hook_publishes_csv_even_when_png_generation_fails(self):
        loop, _, log = self.run_fixture()
        with patch.object(plot_metrics, "plot", side_effect=RuntimeError("no matplotlib")):
            plot_metrics.update(log.parent)
        self.assertTrue((self.store / "metrics.csv").is_file())
        with patch.object(training_data, "export_store", side_effect=RuntimeError("disk error")):
            training_data.update(loop)  # Must not abort a training stage.


if __name__ == "__main__":
    unittest.main()
