"""Lineage volume append/recovery and exact, training-only per-size frontiers."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from continugo_train import loop, plot_volume


def game(identity, size=9, moves=10, eligible=True, checksum=None):
    return {"game_id": identity, "sha256": checksum or identity, "board_size": size, "moves": moves,
            "eligible": eligible, "eligible_positions": moves if eligible else 0}


def iteration(number, games, replay=(), splits=None, completed=True):
    return {"number": number, "games": games, "replay": list(replay),
            "replay_splits": splits or {}, "completed": completed}


class VolumeTests(unittest.TestCase):
    def make_run(self, root, name, family, items):
        store = root / "artifacts/lineage"
        directory = root / "runs" / name / "loop"
        directory.mkdir(parents=True)
        state = {"config": {"model_store": str(store)}, "iterations": items}
        loop.atomic_checkpoint(directory / "loop.pt", state)
        metadata = store / "models" / family / "r0001/metadata.json"
        metadata.parent.mkdir(parents=True, exist_ok=True)
        metadata.write_text(json.dumps({"family": family, "source": {"run": name}}))
        return directory, state

    def test_completed_rows_and_exact_training_frontiers_cross_run_boundary(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            a, validation, b = game("a"), game("validation"), game("b", 19, 20)
            c = game("c", 9, 15)
            self.make_run(root, "first-cg9", "cg9", [
                iteration(1, [a, validation]), iteration(2, [b])])
            self.make_run(root, "second-cg10", "cg10", [
                iteration(1, [c], [a, validation, b, c],
                          {"a": "train", "validation": "validation", "b": "train", "c": "train"}),
                iteration(2, [game("partial"), None], completed=False),
                iteration(3, [game("selfplay-done")], completed=False)])
            runs = plot_volume.source_runs(root / "artifacts/lineage")
            self.assertEqual([family for _, family in runs], ["cg9", "cg10"])
            rows, _ = plot_volume.collect(runs)
            plot_volume.append_csv(rows, root / "volume.csv")
            with (root / "volume.csv").open(newline="") as stream:
                exported = list(csv.DictReader(stream))[-1]
        self.assertEqual(len(exported), 8)
        self.assertFalse(any("window" in key for key in exported))
        self.assertEqual([row["global_iteration"] for row in rows], [1, 2, 3])
        self.assertEqual(rows[-1]["positions"], 15)
        window = rows[-1]["training_window"]
        self.assertEqual(window["9"]["oldest"], [1, "first-cg9", 1])
        self.assertEqual(window["19"]["oldest"], [2, "first-cg9", 2])
        self.assertEqual(window["9"]["games"], 2)
        self.assertEqual(window["9"]["positions"], 25)
        self.assertEqual(rows[1]["board_sizes"]["19"]["positions"], 20)

    def test_csv_appends_once_and_warm_refresh_does_not_reload_old_runs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = root / "artifacts/lineage"
            self.make_run(root, "first-cg9", "cg9", [iteration(1, [game("a")])])
            directory, state = self.make_run(root, "second-cg10", "cg10", [iteration(1, [game("b")])])
            with patch.object(plot_volume, "plot"):
                plot_volume.update_store(store)
            csv_path = store / "volume.csv"
            first = csv_path.read_bytes()
            inode = csv_path.stat().st_ino
            with patch.object(torch, "load", side_effect=AssertionError("reloaded unchanged run")), \
                 patch.object(plot_volume, "plot") as draw:
                plot_volume.update_store(store)
            draw.assert_called_once()
            self.assertEqual(csv_path.read_bytes(), first)
            self.assertEqual(csv_path.stat().st_ino, inode)
            state["iterations"].append(iteration(2, [game("c", 13)]))
            loop.atomic_checkpoint(directory / "loop.pt", state)
            with patch.object(torch, "load", wraps=torch.load) as load, patch.object(plot_volume, "plot"):
                plot_volume.update_store(store)
            self.assertEqual(load.call_count, 1)
            self.assertEqual(load.call_args.args[0], directory / "loop.pt")
            self.assertTrue(csv_path.read_bytes().startswith(first))
            self.assertEqual(csv_path.stat().st_ino, inode)
            with csv_path.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[-1]["global_iteration"], "3")
            self.assertNotIn("board_sizes", rows[-1])
            self.assertNotIn("training_window", rows[-1])
            self.assertEqual(len(rows[-1]), 8)
            self.assertFalse(any("window" in key for key in rows[-1]))
            self.assertFalse(any(value.startswith(("{", "[")) for row in rows for value in row.values()))
            csv_path.unlink()
            with patch.object(torch, "load", side_effect=AssertionError("reloaded")), \
                 patch.object(plot_volume, "plot"):
                plot_volume.update_store(store)
            with csv_path.open(newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 3)
            # Once recorded, volume survives model pruning and archived loop states.
            (store / "models/cg9/r0001/metadata.json").unlink()
            (root / "runs/first-cg9/loop/loop.pt").unlink()
            before = csv_path.read_bytes()
            with patch.object(torch, "load", side_effect=AssertionError("reloaded")), \
                 patch.object(plot_volume, "plot"):
                plot_volume.update_store(store)
            self.assertEqual(csv_path.read_bytes(), before)

    def test_atomic_replacement_is_detected_even_when_size_and_timestamps_match(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory, state = self.make_run(
                Path(temporary), "run-cg9", "cg9", [iteration(1, [game("a")])]
            )
            path = directory / "loop.pt"
            runs = [(directory, "cg9")]
            _, cached = plot_volume.collect(runs)
            before = path.stat()
            state["iterations"].append(iteration(2, [game("b")]))
            loop.atomic_checkpoint(path, state)
            after = path.stat()
            self.assertNotEqual(before.st_ino, after.st_ino)
            real_stat = Path.stat

            def same_metadata(file, *args, **kwargs):
                result = real_stat(file, *args, **kwargs)
                if file == path:
                    return SimpleNamespace(
                        st_dev=result.st_dev, st_ino=result.st_ino,
                        st_size=before.st_size, st_mtime_ns=before.st_mtime_ns,
                        st_ctime_ns=before.st_ctime_ns,
                    )
                return result

            with patch.object(Path, "stat", same_metadata), \
                 patch.object(torch, "load", wraps=torch.load) as load:
                rows, _ = plot_volume.collect(runs, cached)
            load.assert_called_once()
            self.assertEqual(len(rows), 2)

    def test_repeated_canonical_game_is_traced_by_exact_sgf_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            old = game("same-two-pass-game", checksum="old-file")
            retained = game("same-two-pass-game", checksum="retained-file")
            current = game("current", checksum="current-file")
            directory, _ = self.make_run(root, "run-cg10", "cg10", [
                iteration(1, [old]), iteration(2, [retained]),
                iteration(3, [current], [retained, current],
                          {"same-two-pass-game": "train", "current": "train"})])
            rows = plot_volume.collect_rows([directory])
        self.assertEqual(rows[-1]["training_window"]["9"]["oldest"], [2, "run-cg10", 2])
        self.assertEqual(rows[0]["training_window"], {})
        self.assertEqual(rows[1]["training_window"], {})

    def test_unknown_bootstrap_or_missing_splits_are_not_guessed(self):
        item = iteration(4, [], [game("known"), game("bootstrap", 13), game("unknown-split", 19)],
                         {"known": "train", "bootstrap": "train"})
        window = plot_volume.window_frontiers(item, {"known": [2, "run", 2]})
        self.assertEqual(window["9"]["oldest"], [2, "run", 2])
        self.assertEqual(window["13"]["unmapped_games"], 1)
        self.assertEqual(window["19"]["unknown_split_games"], 1)
        self.assertIsNone(window["19"]["oldest"])

    def test_stars_replace_circles_and_label_each_size(self):
        a, b, c = game("a"), game("b", 19), game("c")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory, _ = self.make_run(root, "run-cg10", "cg10", [
                iteration(1, [a]), iteration(2, [b]),
                iteration(3, [c], [a, b, c], {"a": "train", "b": "train", "c": "train"})])
            rows = plot_volume.collect_rows([directory])
            with patch.object(plot_volume, "save_figure") as save:
                plot_volume.plot(rows, root / "volume.png")
            plt, figure, _ = save.call_args.args
            try:
                for axis in figure.axes:
                    stars = [line for line in axis.lines if line.get_marker() == "*" and len(line.get_xdata())]
                    self.assertEqual([list(line.get_xdata()) for line in stars], [[1], [2]])
                    circles = [line for line in axis.lines if line.get_marker() == "o"]
                    self.assertEqual(list(circles[0].get_xdata()), [3])
                    self.assertIn("SZ 9", [text.get_text() for text in axis.texts])
                    self.assertIn("SZ 19", [text.get_text() for text in axis.texts])
            finally:
                plt.close(figure)

    def test_loop_updates_volume_at_latest_iteration_even_without_model_saving(self):
        runner = SimpleNamespace(config=SimpleNamespace(save_model_every=0), root=Path("loop"),
                                 state={"iterations": [{"number": 1}, {"number": 2}]})
        with patch.object(plot_volume, "update") as update:
            loop.LoopRunner.save_milestone(runner, runner.state["iterations"][0])
            update.assert_not_called()
            loop.LoopRunner.save_milestone(runner, runner.state["iterations"][1])
            update.assert_called_once_with(runner.root, state=runner.state)


if __name__ == "__main__":
    unittest.main()
