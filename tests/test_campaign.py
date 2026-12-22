"""Shared campaign policy: freezing, forks, cache compatibility and recovery."""

import errno
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
from test_features import SGF

from continugo_train import campaign, loop
from continugo_train.feature_cache import CacheReader, build_cache, sidecar_path
from continugo_train.features import feature_binary


class CampaignTests(unittest.TestCase):
    def test_fork_preserves_state_without_mutating_parent(self):
        parent = {
            "progress": {"family": "old", "samples_seen": 123, "data_positions": 12},
            "model": {"weight": torch.tensor([1.0, 2.0])},
            "optimizer": {"state": {0: {"momentum_buffer": torch.tensor([3.0])}}},
            "options": {"augmentation": "d4"},
            "game_splits": {"game": "validation"},
        }
        fork = campaign.fork_checkpoint(parent, "new", Path("parent.pt"), "digest")
        self.assertEqual(parent["progress"]["family"], "old")
        self.assertEqual(fork["progress"], dict(parent["progress"], family="new"))
        self.assertTrue(torch.equal(parent["model"]["weight"], fork["model"]["weight"]))
        self.assertTrue(
            torch.equal(
                parent["optimizer"]["state"][0]["momentum_buffer"],
                fork["optimizer"]["state"][0]["momentum_buffer"],
            )
        )
        self.assertEqual(fork["game_splits"], parent["game_splits"])
        fork["model"]["weight"][0] = 9
        self.assertEqual(parent["model"]["weight"][0].item(), 1)

    def test_freeze_builds_once_and_rejects_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "runs/test"
            run.mkdir(parents=True)
            (root / "python/continugo_train").mkdir(parents=True)
            (root / "python/continugo_train/test.py").write_text("frozen")
            (root / "target/release").mkdir(parents=True)
            for name in campaign.BINARIES:
                (root / "target/release" / name).write_text(name)
            recipe = {"family": "test"}
            with (
                patch.object(campaign.subprocess, "run") as build,
                patch.object(campaign.subprocess, "check_output", return_value="revision\n"),
            ):
                campaign.freeze(root, run, recipe)
                (root / "python/continugo_train/test.py").write_text("edited")
                campaign.freeze(root, run, recipe)
                build.assert_called_once()
                self.assertEqual((run / "runtime/continugo_train/test.py").read_text(), "frozen")
                with self.assertRaisesRegex(ValueError, "Recipe changed"):
                    campaign.freeze(root, run, {"family": "different"})
                (run / "bin/features").write_text("changed")
                with self.assertRaisesRegex(ValueError, "Frozen campaign file changed"):
                    campaign.freeze(root, run, recipe)

    def test_standalone_checkpoint_uses_defaults_and_preserves_corpus_and_state(self):
        from dataclasses import asdict

        from continugo_train.train import Options

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "runs/continued"
            run.mkdir(parents=True)
            rows = []
            for i, split in enumerate(("train", "validation")):
                path = root / f"game-{i}.sgf"
                path.write_text(f"game {i}")
                rows.append({"path": str(path), "game_id": str(i) * 64,
                             "file_sha256": campaign.sha(path), "plies": (0, 1), "split": split})
            saved = {
                "progress": {"family": "scratch", "samples_seen": 123, "data_positions": 456},
                "model": {"weight": torch.tensor([1.0])},
                "optimizer": {"state": {0: {"momentum_buffer": torch.tensor([2.0])}}},
                "options": asdict(Options()), "manifest": rows,
            }
            source = root / "source.pt"
            torch.save(saved, source)
            recipe = {"source_checkpoint": "source.pt", "parent_sha256": campaign.sha(source),
                      "family": "cg14", "rating_every": 5}
            campaign.dump(run / "runtime.json", {"hashes": {}})
            with patch.object(loop, "load_training", return_value=saved), patch.object(
                campaign, "seed_cache", return_value="cache"
            ):
                receipt = campaign.prepare(root, run, recipe)
                actual = torch.load(run / "parent.pt", weights_only=True)
                self.assertEqual(actual["progress"], dict(saved["progress"], family="cg14"))
                self.assertTrue(torch.equal(actual["model"]["weight"], saved["model"]["weight"]))
                self.assertTrue(torch.equal(
                    actual["optimizer"]["state"][0]["momentum_buffer"],
                    saved["optimizer"]["state"][0]["momentum_buffer"],
                ))
                self.assertEqual(actual["manifest"], rows)
                self.assertEqual(receipt["config"]["model_store"], str(root / "artifacts/20261122"))
                defaults = asdict(loop.LoopConfig())
                for key in defaults.keys() - {"selfplay_binary", "feature_binary", "model_store", "sizes"}:
                    self.assertEqual(receipt["config"][key], defaults[key], key)
                self.assertEqual(receipt["initial_replay_counts"], {
                    split: {"games": 1, "positions": 2} for split in ("train", "validation")
                })
                self.assertEqual(campaign.prepare(root, run, recipe), receipt)
            source.write_bytes(b"changed")
            (run / "launch.json").unlink()
            with self.assertRaisesRegex(ValueError, "Parent checkpoint changed"):
                campaign.prepare(root, run, recipe)

    def test_checkpoint_manifest_recovers_loop_recency_not_path_order(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "loop"
            source.mkdir()
            rows = [
                {"path": str(source / "iteration-0001/a.sgf"), "file_sha256": "old"},
                {"path": str(source / "bootstrap/game-000000.sgf"), "file_sha256": "seed"},
                {"path": str(source / "iteration-0002/a.sgf"), "file_sha256": "new"},
            ]
            torch.save({"iterations": [
                {"number": 1, "games": [{"sha256": "old"}]},
                {"number": 2, "games": [{"sha256": "new"}]},
            ], "bootstrap": [{"sha256": "seed", "source": "rank-000000.sgf"}]}, source / "loop.pt")
            ordered = campaign.ordered_checkpoint_manifest({"manifest": rows})
            self.assertEqual([r["file_sha256"] for r in ordered], ["new", "old", "seed"])
            (source / "loop.pt").unlink()
            with self.assertRaisesRegex(ValueError, "source loop provenance"):
                campaign.ordered_checkpoint_manifest({"manifest": rows})

    def test_incompatible_seed_cache_is_rebuilt_locally(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original, target = root / "old/game.sgf", root / "new/game.sgf"
            target.parent.mkdir()
            source_cache = sidecar_path(original)
            source_cache.parent.mkdir(parents=True)
            source_cache.write_bytes(b"old cache")
            record = {"source": str(original), "path": str(target), "sha256": "digest"}
            with (
                patch("continugo_train.feature_cache.CacheReader") as reader,
                patch("continugo_train.feature_cache.build_cache") as build,
            ):
                reader.side_effect = [
                    ValueError("incompatible extractor"),
                    unittest.mock.MagicMock(),
                ]
                result = campaign.seed_cache(record, root / "features", 4)
                build.assert_called_once_with(target, density=4, binary=root / "features")
                self.assertEqual(result, str(sidecar_path(target)))
                self.assertEqual(source_cache.read_bytes(), b"old cache")

    def test_seed_and_bootstrap_hardlinks_survive_ancestor_cache_deletion(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / "cg14/game.sgf"
            previous = root / "cg15/loop/bootstrap/game.sgf"
            run = root / "cg16"
            seed = run / "seed-data/rank-000000.sgf"
            loop_root = run / "loop"
            for path in (original, previous, seed):
                path.parent.mkdir(parents=True)
                path.write_text(SGF)
            loop_root.mkdir()
            binary = feature_binary()
            build_cache(original, binary=binary)
            old_cache = sidecar_path(original)
            previous_cache = sidecar_path(previous)
            previous_cache.parent.mkdir()
            previous_cache.symlink_to(old_cache)

            digest = campaign.sha(seed)
            local_cache = sidecar_path(seed)
            record = {"source": str(previous), "path": str(seed), "sha256": digest}
            self.assertEqual(campaign.seed_cache(record, binary, 4), str(local_cache))
            self.assertFalse(local_cache.is_symlink())
            self.assertTrue(local_cache.samefile(old_cache))
            previous_cache.unlink()
            old_cache.unlink()

            checkpoint = run / "parent.pt"
            checkpoint.write_bytes(b"checkpoint")
            initial = {
                "path": "initial.pt",
                "source": str(checkpoint),
                "sha256": campaign.sha(checkpoint),
            }
            record = {"path": "bootstrap/game-000000.sgf", "source": str(seed), "sha256": digest}
            state = {
                "config": {"feature_binary": str(binary)},
                "feature_spec": {"samples_per_diameter": 4},
                "initial_checkpoint": initial,
                "initial_actor_checkpoint": initial,
                "snapshots_ready": False,
                "bootstrap": [record],
            }
            runner = campaign.campaign_runner(run, {})(loop_root, state, None)
            runner.snapshots()
            snapshot = loop_root / record["path"]
            snapshot_cache = sidecar_path(snapshot)
            self.assertFalse(snapshot_cache.is_symlink())
            self.assertTrue(snapshot_cache.samefile(local_cache))
            local_cache.unlink()
            seed.unlink()
            runner.snapshots()
            with CacheReader(snapshot, binary=binary) as reader:
                self.assertEqual(reader.load(0).ply, 0)

    def test_cross_filesystem_seed_cache_is_rebuilt_locally(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original, target = root / "old/game.sgf", root / "new/game.sgf"
            for path in (original, target):
                path.parent.mkdir()
                path.write_text(SGF)
            binary = feature_binary()
            build_cache(original, binary=binary)
            record = {"source": str(original), "path": str(target), "sha256": campaign.sha(target)}
            with patch.object(Path, "hardlink_to", side_effect=OSError(errno.EXDEV, "cross-device")):
                result = campaign.seed_cache(record, binary, 4)
            self.assertEqual(result, str(sidecar_path(target)))
            self.assertFalse(sidecar_path(target).samefile(sidecar_path(original)))
            with CacheReader(target, binary=binary) as reader:
                self.assertEqual(reader.load(0).ply, 0)

    def test_shared_runner_preserves_bootstrap_order_and_disabled_ratings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            receipt = {"rating_every": 0, "runtime_hashes": {}}
            state = {
                "config": {},
                "bootstrap": [{"source": "rank-000002.sgf"}, {"source": "rank-000001.sgf"}],
            }
            runner = campaign.campaign_runner(root, receipt)(root, state, None)
            self.assertEqual(state["bootstrap"][0]["source"], "rank-000001.sgf")
            with (
                patch.object(loop.LoopRunner, "save_milestone"),
                patch.object(runner, "execute") as execute,
                patch.object(runner, "save"),
            ):
                runner.save_milestone({"number": 5})
                execute.assert_called_once()
                self.assertEqual(execute.call_args.args[0][2], "continugo_train.empty_board.timeline")

    def test_explicit_replay_ranks_survive_campaign_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cls = campaign.campaign_runner(root, {"rating_every": 0, "runtime_hashes": {}})
            state = {"config": {}, "bootstrap": [
                {"source": "rank-000000.sgf", "replay_rank": 1},
                {"source": "rank-000001.sgf", "replay_rank": 0},
            ]}
            cls(root, state, None)
            self.assertEqual(state["bootstrap"][0]["source"], "rank-000001.sgf")
            state["bootstrap"][0]["replay_rank"] = 1
            with self.assertRaisesRegex(ValueError, "duplicate bootstrap replay ranks"):
                cls(root, state, None)

    def report_runner(self, root, every=5, lineage="20261122"):
        run = root / "runs/test"
        (run / "loop").mkdir(parents=True)
        state = {"config": {"model_store": str(root / "artifacts" / lineage)},
                 "bootstrap": [], "iterations": []}
        receipt = {"rating_every": every, "family": "cg14", "runtime_hashes": {}}
        return campaign.campaign_runner(run, receipt, repository=root)(run / "loop", state, None)

    def test_timeline_refreshes_even_without_a_rating_boundary(self):
        for every in (0, 5):
            with self.subTest(every=every), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                runner = self.report_runner(root, every, lineage="new-lineage")
                iteration = {"number": 6}
                with patch.object(loop.LoopRunner, "save_milestone"), \
                     patch.object(runner, "save"), patch.object(runner, "execute") as execute:
                    runner.save_milestone(iteration)
                    runner.save_milestone(iteration)
                execute.assert_called_once()
                command, logfile, environment = execute.call_args.args
                self.assertEqual(command[2], "continugo_train.empty_board.timeline")
                self.assertEqual(command[-2:], ["--output", str(root / "artifacts/empty-board")])
                self.assertEqual(environment["PYTHONPATH"], str(root / "python"))
                self.assertEqual(environment["CONTINUGO_FEATURE_BIN"], str(root / "target/release/features"))
                self.assertEqual(logfile.name, "empty-board-timeline.log")
                self.assertEqual(iteration["empty_board_reports"], {"timeline": True})

    def test_report_order_is_save_timeline_policy_then_ratings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = self.report_runner(root)
            registry = root / "artifacts/20261122/champions.json"
            registry.parent.mkdir(parents=True)
            events = []
            def execute(command, *_args):
                events.append(command[2])
                if command[2] == "continugo_train.empty_board.policy_value":
                    self.assertEqual(command[-2:], ["--include-model", "20261122/cg14-r0005"])
                if command[2] == "continugo_train.rate_saved":
                    campaign.dump(registry, {"evaluated": {"cg14-r0005": {"complete": True}}})
            iteration = {"number": 5}
            with patch.object(loop.LoopRunner, "save_milestone", side_effect=lambda _: events.append("save")), \
                 patch.object(runner, "save"), patch.object(runner, "execute", side_effect=execute), \
                 patch("continugo_train.timing.measure", return_value=nullcontext()), \
                 patch("continugo_train.plot_timing.update"):
                runner.save_milestone(iteration)
                self.assertEqual(events, ["save", "continugo_train.empty_board.timeline",
                                          "continugo_train.empty_board.policy_value", "continugo_train.rate_saved"])
                runner.save_milestone(iteration)
                self.assertEqual(events[-1], "save")
                self.assertEqual(len(events), 5)

    def test_failed_policy_refresh_is_retried_before_ratings(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = self.report_runner(Path(directory))
            iteration = {"number": 5}
            with patch.object(loop.LoopRunner, "save_milestone"), patch.object(runner, "save"), \
                 patch.object(runner, "execute", side_effect=[None, RuntimeError("report failed")]) as execute:
                with self.assertRaisesRegex(RuntimeError, "report failed"):
                    runner.save_milestone(iteration)
                self.assertEqual(iteration["empty_board_reports"], {"timeline": True})
                self.assertEqual(execute.call_count, 2)
            with patch.object(loop.LoopRunner, "save_milestone"), patch.object(runner, "save"), \
                 patch.object(runner, "execute", side_effect=RuntimeError("retry")) as execute:
                with self.assertRaisesRegex(RuntimeError, "retry"):
                    runner.save_milestone(iteration)
                self.assertEqual(execute.call_args.args[0][2], "continugo_train.empty_board.policy_value")

    def test_resume_skips_redundant_historical_timeline_refreshes(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = self.report_runner(Path(directory), every=0)
            runner.state["iterations"] = [{"number": 4}, {"number": 6}]
            with patch.object(loop.LoopRunner, "save_milestone"), patch.object(runner, "save"), \
                 patch.object(runner, "execute") as execute:
                runner.save_milestone(runner.state["iterations"][0])
                execute.assert_not_called()
                runner.save_milestone(runner.state["iterations"][1])
                execute.assert_called_once()

    def test_fresh_preparation_uses_defaults_and_commits_independent_checkpoint(self):
        from dataclasses import asdict

        from continugo_train.model import NetworkConfig
        from continugo_train.train import Options, feature_spec

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "runs/fresh"
            run.mkdir(parents=True)
            recipe = {"fresh": True, "family": "cg11", "lineage": "new",
                      "bootstrap": {"games": 2, "rollouts": 1}, "rating_every": 5}
            campaign.dump(run / "runtime.json", {"hashes": {}})
            saved = {
                "initialization": {"mode": "fresh"}, "progress": {"family": "cg11"},
                "feature_spec": feature_spec(Options().samples_per_diameter),
                "options": asdict(Options()), "config": asdict(NetworkConfig()),
                "model": {"weight": torch.tensor([1.0])},
                "metrics": {"train": {"loss": 1.0}, "validation": {"loss": 1.0}},
            }
            commands = []

            def execute(command, logfile, lock_fd, environment):
                commands.append(command)
                self.assertEqual(lock_fd, 123)
                if "--engine" in command:
                    (run / "bootstrap").mkdir()
                    campaign.dump(run / "bootstrap-stats.json", {"completed": 2})
                else:
                    (run / "initial-training").mkdir()
                    (run / "initial-training/latest.pt").write_bytes(b"fresh")

            with (
                patch.object(loop, "run_process", side_effect=execute),
                patch("continugo_train.data.inspect_corpus", return_value=(
                    [object(), object()], {"unlabeled": 0, "no_policy": 0, "duplicate_game": 0}
                )),
                patch.object(torch, "load", return_value=saved),
            ):
                receipt = campaign.prepare(root, run, recipe, 123)
                self.assertTrue(receipt["fresh"])
                self.assertIsNone(receipt["source_checkpoint"])
                self.assertEqual(receipt["inherited_corpus"], [])
                self.assertEqual(receipt["config"]["model_store"], str(root / "artifacts/new"))
                self.assertEqual(receipt["config"]["games_per_iteration"], loop.LoopConfig().games_per_iteration)
                self.assertEqual(len(commands), 2)
                for flag in ("--epochs", "--batch-size", "--channels", "--warm-start", "--resume"):
                    self.assertNotIn(flag, commands[1])
                # Committed preparation no longer launches generation/training, even
                # after the loop has initialized the formerly empty lineage store.
                (root / "artifacts/new").mkdir(parents=True)
                self.assertEqual(campaign.prepare(root, run, recipe, 123), receipt)
                self.assertEqual(len(commands), 2)

    def test_fresh_preparation_rejects_existing_store_or_partial_bootstrap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "runs/fresh"
            run.mkdir(parents=True)
            store = root / "artifacts/new"
            store.mkdir(parents=True)
            recipe = {"fresh": True, "family": "cg11", "lineage": "new"}
            campaign.dump(run / "runtime.json", {"hashes": {}})
            with patch.object(loop, "run_process") as execute:
                with self.assertRaisesRegex(ValueError, "store already exists"):
                    campaign.prepare(root, run, recipe)
                store.rmdir()
                (run / "bootstrap").mkdir()
                with self.assertRaisesRegex(ValueError, "Partial bootstrap"):
                    campaign.prepare(root, run, recipe)
                execute.assert_not_called()

    def test_first_lineage_evaluation_initializes_then_resumes(self):
        from continugo_train.rate_saved import parse_args

        with tempfile.TemporaryDirectory() as directory:
            store = Path(directory)
            first = parse_args(campaign.rating_arguments(store, "cg11", 5))
            self.assertFalse(first.resume)
            self.assertEqual(first.family, "cg11")
            self.assertEqual(first.sizes, (9,))
            self.assertEqual(first.include_family, "cg11")
            self.assertEqual(first.family_evaluation_every, 5)
            self.assertEqual(first.model_store, store)
            (store / "ratings").mkdir()
            (store / "ratings/evaluator.pt").touch()
            resumed = parse_args(campaign.rating_arguments(store, "cg11", 5))
            self.assertTrue(resumed.resume)
            self.assertIsNone(resumed.family)
            self.assertEqual(resumed.include_family, "cg11")
            self.assertEqual(resumed.family_evaluation_every, 5)

    def test_frozen_environment_resolves_viewer_outside_campaign(self):
        root = Path("/project/continugo-train")
        run = root / "runs/test"
        with patch.dict(campaign.os.environ, {}, clear=True):
            environment = campaign.frozen_environment(root, run)
        self.assertEqual(environment["PYTHONPATH"], str(run / "runtime"))
        self.assertEqual(
            environment["CONTINUGO_VIEWER_BUNDLE"],
            "/project/continugo/frontend/viewer/dist/continugo-viewer.js",
        )
        with patch.dict(
            campaign.os.environ, {"CONTINUGO_VIEWER_BUNDLE": "custom/viewer.js"}, clear=True
        ):
            environment = campaign.frozen_environment(root, run)
        self.assertEqual(
            environment["CONTINUGO_VIEWER_BUNDLE"], str(Path("custom/viewer.js").resolve())
        )

    def test_prepare_resume_is_independent_of_source_loop(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "parent.pt").write_bytes(b"checkpoint")
            receipt = {"boundary_checkpoint_sha256": campaign.sha(root / "parent.pt")}
            campaign.dump(root / "launch.json", receipt)
            campaign.dump(root / "runtime.json", {"hashes": {}})
            self.assertEqual(campaign.prepare(root, root, {}), receipt)
            (root / "parent.pt").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "boundary checkpoint changed"):
                campaign.prepare(root, root, {})


if __name__ == "__main__":
    unittest.main()
