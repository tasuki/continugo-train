import copy
import importlib.util
import io
import json
import random
import signal
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
from contextlib import redirect_stdout
from dataclasses import asdict, fields
from pathlib import Path
from unittest.mock import patch

import torch
from test_features import SGF
from test_train import fixtures

from continugo_train import loop
from continugo_train import train as trainer
from continugo_train.data import scan_corpus
from continugo_train.features import inspect_game
from continugo_train.model import NetworkConfig, PolicyValueNet
from continugo_train.progress import data_history, network_name
from continugo_train.progress import initialize as initialize_progress
from continugo_train.train import Options, atomic_checkpoint, feature_spec


class FakeJobs:
    """Fast fault injection around real SGF inspection/corpus/checkpoint metadata."""

    def __init__(self):
        self.calls = []
        self.fault = None
        self.names = {}

    @staticmethod
    def bundle(directory, checkpoint, _saved):
        for name in ["encoder.onnx", "policy.onnx"]:
            if (directory / name).read_text() != loop.digest(checkpoint):
                raise ValueError("wrong fake export checkpoint")

    def __call__(self, command, logfile, _lock_fd, _environment=None):
        self.calls.append(command)
        logfile.parent.mkdir(parents=True, exist_ok=True)
        logfile.write_text(repr(command))
        if "continugo_train.export" in command:
            args = command[command.index("--checkpoint") + 1]
            output = Path(command[command.index("--output") + 1])
            output.mkdir()
            self.names[loop.digest(args)] = network_name(loop.load_training(args))
            for name in ["encoder.onnx", "policy.onnx"]:
                (output / name).write_text(loop.digest(args))
        elif "continugo_train.train" in command:
            self.train(command[3:])
        else:
            self.selfplay(command)

    def selfplay(self, command):
        def value(name):
            return command[command.index("--" + name.replace("_", "-")) + 1]

        output = Path(value("output"))
        size = int(value("sizes"))  # Fake jobs deliberately use only size 13.
        seed = int(value("seed"))
        search = {
            name: type(default)(value(name)) for name, default in loop.LoopConfig().search().items()
        }
        model = (Path(value("model")) / "encoder.onnx").read_text()
        for index in range(int(value("games"))):
            offset = (seed + index) % 8
            letter = "STUVWXYZ"[offset]
            text = SGF.replace("dSdS", f"d{letter}d{letter}")
            text = text.replace('["",3', '["",8')
            text = text.replace(";B[]", r';B[]C[{"policy":[["",8\]\]}]')
            root = {"seed": seed + index, "model": model, "search": search}
            if ("--policy-search-probability" in command
                    and float(value("policy_search_probability")) > 0):
                probability = float(value("policy_search_probability"))
                full = int(value("policy_simulations"))
                root["policy_search"] = {
                    "simulations": full, "probability": probability,
                    **{name.removeprefix("policy_"): type(default)(value(name))
                       for name, default in loop.LoopConfig().policy_settings().items()
                       if name not in {"policy_simulations", "policy_search_probability"}
                       and "--" + name.replace("_", "-") in command},
                }
                nodes = []
                for ply, (color, coordinate) in enumerate(
                    (("B", f"d{letter}d{letter}"), ("W", ""), ("B", ""))
                ):
                    enabled = probability == 1 or ply == 0
                    count = full if enabled else search["simulations"]
                    comment = json.dumps(
                        {"policy": [[coordinate, count]], "train_policy": enabled}
                    ).replace("]", "\\]")
                    nodes.append(f";{color}[{coordinate}]C[{comment}]")
                text = "(;FF[9071]GM[9071]SZ[13]RE[B+169.0]" + "".join(nodes) + ")"
            if self.fault == "wrong_model":
                root["model"] = "0" * 64
            text = text.replace("SZ[13]", "SZ[13]C[" + json.dumps(root) + "]")
            if self.fault == "unlabeled":
                text = text.replace("RE[B+169.0]", "")
                text = text[: text.rindex(";B[]")] + ")"
            path = output / f"game-{index + 1:06d}-size{size}-seed{seed + index}.sgf"
            if self.fault == "partial_selfplay" and index == 1:
                path.write_text("(;broken")
                self.fault = None
                raise KeyboardInterrupt
            path.write_text(text)

    def train(self, argv):
        args = trainer.parse_args(argv)
        output = args.output
        output.mkdir(exist_ok=True)
        if self.fault == "no_epoch":
            (output / "training.log").write_text("interrupted first epoch")
            self.fault = None
            raise KeyboardInterrupt
        parent = loop.load_training(args.resume or args.warm_start)
        state = copy.deepcopy(parent)
        options = Options(**parent["options"])
        for field in fields(Options):
            value = getattr(args, field.name)
            if value is not None:
                setattr(options, field.name, value)
        generated = (
            torch.load(args.generated_data, weights_only=True) if args.generated_data else None
        )
        history = trainer.checkpoint_splits(parent)
        pool_splits = {
            **parent.get("replay_pool_splits", {}),
            **(generated or {}).get("replay_pool_splits", {}),
        }
        corpus = scan_corpus(
            args.data,
            options.samples_per_diameter,
            options.seed,
            options.validation_fraction,
            split_history=history,
            split_assignments=pool_splits,
        )
        completed = state["epoch"] if args.resume else 0
        if not args.resume:
            state.update(
                run_id=uuid.uuid4().hex,
                global_step=0,
                initialization={
                    "mode": "warm_start",
                    "optimizer": args.warm_start_optimizer,
                    "source": {"sha256": loop.digest(args.warm_start)},
                },
            )
        known_data = data_history(parent, trainer.checkpoint_splits(parent))
        generated = (
            torch.load(args.generated_data, weights_only=True) if args.generated_data else None
        )
        progress = initialize_progress(
            parent,
            corpus.train + corpus.validation,
            known_data,
            resuming=bool(args.resume),
            family=args.network_family,
            data_positions=generated["data_positions"] if generated else args.data_positions,
        )
        all_data_ids = known_data | {g.game_id for g in corpus.train + corpus.validation}
        if generated:
            all_data_ids |= set(generated["game_ids"])
        state.update(
            options=asdict(options),
            corpus_fingerprint=corpus.fingerprint,
            manifest=corpus.manifest(),
            split_history=corpus.split_history,
            replay_pool_splits={**pool_splits, **corpus.split_history},
            data_game_ids=sorted(all_data_ids),
        )
        for epoch in range(completed + 1, args.epochs + 1):
            if progress["samples_seen"] is not None:
                progress["samples_seen"] += 1
            state.update(
                epoch=epoch,
                global_step=state["global_step"] + 1,
                progress=dict(progress),
                metrics={"train": {"samples": 1}},
            )
            atomic_checkpoint(output / f"epoch-{epoch:04d}.pt", state)
            if self.fault == "epoch_gap":
                # Epoch publication succeeded but aliases and supervisor commit did not.
                (output / ".train.lock").write_text("2000000000")
                self.fault = None
                raise KeyboardInterrupt
            atomic_checkpoint(output / "latest.pt", state)


class LoopHarness(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(0)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.corpus = self.root / "sgf"
        self.corpus.mkdir()
        fixtures(self.corpus)
        corpus = scan_corpus([str(self.corpus)], 4, 0, 0.25)
        self.model = PolicyValueNet(
            NetworkConfig(channels=4, blocks=1, policy_hidden=4, value_hidden=4)
        )
        # Pass-biased plumbing model for the real CPU integration test, not strength.
        with torch.no_grad():
            self.model.pass_head.bias.fill_(30)
        optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01, momentum=0.9)
        self.source = self.root / "source.pt"
        atomic_checkpoint(
            self.source,
            {
                "options": asdict(
                    Options(
                        batch_size=1,
                        workers=0,
                        shuffle_buffer=0,
                        steps_per_epoch=1,
                        positions_per_game=1,
                        validation_positions_per_game=1,
                    )
                ),
                "config": asdict(self.model.config),
                "model": self.model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": 1,
                "global_step": 1,
                "run_id": "source",
                "progress": {"family": "test1", "samples_seen": 1, "data_positions": 8},
                "feature_spec": feature_spec(4),
                "corpus_fingerprint": corpus.fingerprint,
                "manifest": corpus.manifest(),
                "best_validation": 1.0,
                "rng_cpu": torch.get_rng_state(),
                "rng_python": random.getstate(),
                "rng_cuda": [],
            },
        )
        self.jobs = FakeJobs()

    def args(self, output, resume=False, extra=()):
        base = ["--output", str(output)]
        if resume:
            base += ["--resume"]
        else:
            base += [
                "--checkpoint",
                str(self.source),
                "--bootstrap-data",
                str(self.corpus),
                "--model-store",
                str(self.root / "models"),
                "--save-model-every",
                "0",
                "--sizes",
                "13",
                "--size-weights",
                "uniform",
                "--games-per-iteration",
                "4",
                "--seed",
                "204",
                "--simulations",
                "8",
                "--policy-search-probability",
                "0",
                "--max-moves",
                "32",
                "--device",
                "cpu",
                "--train-epochs",
                "1",
                "--steps-per-epoch",
                "1",
                "--batch-size",
                "1",
                "--workers",
                "0",
                "--shuffle-buffer",
                "0",
                "--positions-per-game",
                "1",
                "--validation-positions-per-game",
                "1",
                "--threads",
                "1",
            ]
        return loop.parse_args([*base, *extra])

    def run_loop(self, output, resume=False, extra=()):
        with (
            patch.object(loop, "run_process", self.jobs),
            patch.object(loop, "verify_export", self.jobs.bundle),
            patch.object(loop.plot_timing, "update"),
            patch.object(loop.plot_volume, "update"),
            redirect_stdout(io.StringIO()),
        ):
            return loop.run_loop(self.args(output, resume, extra))

    def stage_calls(self, name):
        return [command for command in self.jobs.calls if name in command]


class LoopTests(LoopHarness):
    def test_move_temperature_settings_are_forwarded_and_frozen(self):
        defaults = loop.LoopConfig()
        self.assertEqual(
            (defaults.chosen_move_temperature_early, defaults.chosen_move_temperature,
             defaults.chosen_move_temperature_halflife),
            (0.5, 0.1, 19.0),
        )
        output = self.root / "temperatures"
        self.run_loop(output, extra=[
            "--chosen-move-temperature-early", "0.9",
            "--chosen-move-temperature", "0.1",
            "--chosen-move-temperature-halflife", "38",
        ])
        generation = next(c for c in self.jobs.calls if "--engine" in c)
        for name, expected in [("early", "0.9"), ("halflife", "38.0")]:
            flag = "--chosen-move-temperature-" + name
            self.assertEqual(generation[generation.index(flag) + 1], expected)
        self.run_loop(output, resume=True)
        with self.assertRaisesRegex(ValueError, "conflicting override"):
            self.run_loop(output, resume=True, extra=["--chosen-move-temperature", "0.2"])
        for name in ("chosen_move_temperature_early", "chosen_move_temperature",
                     "chosen_move_temperature_halflife"):
            for bad in (-1.0, float("nan"), float("inf")):
                with self.assertRaisesRegex(ValueError, "temperature"):
                    loop.LoopConfig(**{name: bad}).validate()
        with self.assertRaisesRegex(ValueError, "half-life"):
            loop.LoopConfig(chosen_move_temperature_halflife=0).validate()
        loop.LoopConfig(chosen_move_temperature=0, chosen_move_temperature_early=0).validate()

    def test_old_loop_missing_temperature_settings_keeps_legacy_sampling(self):
        output = self.root / "legacy-temperature"
        self.run_loop(output)
        state = torch.load(output / "loop.pt", weights_only=True)
        for name in ("chosen_move_temperature_early", "chosen_move_temperature",
                     "chosen_move_temperature_halflife"):
            del state["config"][name]
        atomic_checkpoint(output / "loop.pt", state)
        restored = self.run_loop(output, resume=True)
        self.assertEqual(restored["config"]["chosen_move_temperature_early"], 1.0)
        self.assertEqual(restored["config"]["chosen_move_temperature"], 1.0)
        self.assertEqual(restored["config"]["chosen_move_temperature_halflife"], 19.0)

    def test_randomized_policy_caps_are_frozen_and_replayed_with_masks(self):
        defaults = loop.LoopConfig()
        self.assertEqual(
            (defaults.simulations, defaults.policy_simulations, defaults.policy_search_probability),
            (100, 500, 0.25),
        )
        defaults.validate()
        self.assertEqual(defaults.feature_cache, "require")
        output = self.root / "randomized"
        state = self.run_loop(
            output, extra=["--simulations", "32", "--policy-search-probability", "0.25"]
        )
        iteration = state["iterations"][0]
        for record in iteration["games"]:
            info = inspect_game(output / record["path"])
            self.assertEqual(info["policy_visit_totals"], [500, 32, 32])
            self.assertEqual(info["policy_training_plies"], [0])
            self.assertEqual(info["eligible_plies"], [0, 1, 2])
            self.assertEqual(record["policy_positions"], 1)
            altered = dict(info, policy_visit_totals=[32, 32, 32])
            self.assertFalse(defaults.valid_policy_visits(altered))
        self.run_loop(output, resume=True)
        with self.assertRaisesRegex(ValueError, "conflicting override"):
            self.run_loop(output, resume=True, extra=["--policy-search-probability", "0"])
        saved = loop.load_training(output / iteration["checkpoint"]["path"])
        self.assertEqual(saved["options"]["feature_cache"], "require")
        generation = next(c for c in self.jobs.calls if "--engine" in c)
        self.assertEqual(generation[generation.index("--feature-cache-density") + 1], "4")
        self.assertNotIn("--no-feature-cache", generation)
        generated = [g for g in saved["manifest"] if "selfplay" in g["path"]]
        self.assertTrue(generated)
        self.assertTrue(all(g["policy_plies"] == (0,) for g in generated))

    def test_reduced_budgets_require_native_schedule_audit(self):
        config = loop.LoopConfig()
        reduced = {
            "moves": 5,
            "policy_training_plies": [0, 3],
            "policy_visit_totals": [500, 100, 100, 356, 100],
            "root_comment": {"reduce_visits": "post-move-win-pct-v1"},
        }
        self.assertFalse(config.valid_policy_visits(reduced))  # Frozen old extractor.
        self.assertFalse(config.valid_policy_visits(dict(reduced, reduced_visit_schedule_valid=False)))
        self.assertTrue(config.valid_policy_visits(dict(reduced, reduced_visit_schedule_valid=True)))
        self.assertFalse(config.valid_policy_visits(dict(reduced, root_comment={})))

    def test_cache_opt_out_reaches_generation_and_training(self):
        output = self.root / "uncached"
        state = self.run_loop(output, extra=["--feature-cache", "off"])
        generation = next(c for c in self.jobs.calls if "--engine" in c)
        self.assertIn("--no-feature-cache", generation)
        saved = loop.load_training(output / state["iterations"][0]["checkpoint"]["path"])
        self.assertEqual(saved["options"]["feature_cache"], "off")

    def test_tier_overrides_are_forwarded_validated_and_frozen(self):
        output = self.root / "tier-overrides"
        state = self.run_loop(output, extra=[
            "--simulations", "32", "--policy-search-probability", "0.25",
            "--top-cells", "24", "--exploration-cells", "6",
            "--policy-top-cells", "40", "--policy-exploration-cells", "12",
            "--policy-independent-exploration", "0.2",
            "--policy-chosen-move-temperature-early", "0.6",
            "--policy-chosen-move-temperature", "0.12",
            "--policy-chosen-move-temperature-halflife", "25",
        ])
        generation = next(c for c in self.jobs.calls if "--engine" in c)
        config = loop.LoopConfig(**state["config"])
        for name, value in config.policy_settings().items():
            self.assertEqual(generation[generation.index("--" + name.replace("_", "-")) + 1], str(value))
        self.run_loop(output, resume=True)
        with self.assertRaisesRegex(ValueError, "conflicting override"):
            self.run_loop(output, resume=True, extra=["--policy-independent-exploration", "0.3"])
        for name, bad in [
            ("policy_independent_exploration", 0), ("policy_independent_exploration", 1.1),
            ("policy_independent_exploration", float("nan")),
            ("policy_chosen_move_temperature", -1),
            ("policy_chosen_move_temperature_early", float("inf")),
            ("policy_chosen_move_temperature_halflife", 0),
            ("top_cells", 0), ("exploration_cells", -1), ("policy_top_cells", 0),
            ("policy_exploration_cells", -1),
        ]:
            with self.subTest(name=name, bad=bad), self.assertRaises(ValueError):
                loop.LoopConfig(**{name: bad}).validate()
        loop.LoopConfig(exploration_cells=0, policy_exploration_cells=0).validate()

    def test_old_loop_missing_tier_overrides_preserves_shared_profile(self):
        output = self.root / "legacy-tiers"
        self.run_loop(output)
        state = torch.load(output / "loop.pt", weights_only=True)
        names = ["top_cells", "exploration_cells", *(
            name for name in loop.LoopConfig().policy_settings()
            if name not in {"policy_simulations", "policy_search_probability"}
        )]
        for name in names:
            del state["config"][name]
        atomic_checkpoint(output / "loop.pt", state)
        restored = self.run_loop(output, resume=True)
        self.assertTrue(all(restored["config"][name] is None for name in names))
        config = loop.LoopConfig(**restored["config"])
        self.assertNotIn("top_cells", config.search())
        self.assertEqual(config.policy_search(), None)  # harness uses fixed-budget play

    def test_old_loop_missing_policy_settings_stays_fixed_budget(self):
        output = self.root / "legacy-caps"
        self.run_loop(output)
        state = torch.load(output / "loop.pt", weights_only=True)
        for name in ("policy_simulations", "policy_search_probability"):
            del state["config"][name]
        atomic_checkpoint(output / "loop.pt", state)
        restored = self.run_loop(output, resume=True)
        self.assertEqual(restored["config"]["policy_search_probability"], 0)

    def test_randomized_policy_budget_validation(self):
        for settings in [
            {"simulations": 8},
            {"policy_simulations": 16},
            {"policy_simulations": 2**32},
            {"policy_search_probability": float("nan")},
            {"policy_search_probability": -0.1},
            {"policy_search_probability": 1.1},
        ]:
            with self.assertRaisesRegex(ValueError, "policy search"):
                loop.LoopConfig(**settings).validate()
        loop.LoopConfig(simulations=8, policy_search_probability=0).validate()

    def test_stop_at_round_boundary_keeps_total_target_and_can_resume(self):
        output = self.root / "boundary"
        state = self.run_loop(output, extra=["--iterations", "3", "--stop-after-iteration", "2"])
        self.assertEqual(state["target_iterations"], 3)
        self.assertEqual(len(state["iterations"]), 2)
        self.assertTrue(all(it["completed"] for it in state["iterations"]))
        self.assertEqual(state["actor"]["checkpoint"], state["iterations"][-1]["checkpoint"])
        calls = len(self.jobs.calls)
        self.run_loop(output, resume=True, extra=["--stop-after-iteration", "2"])
        self.assertEqual(len(self.jobs.calls), calls)
        for stop in ["0", "1", "4"]:
            with self.assertRaisesRegex(ValueError, "stop-after-iteration"):
                self.run_loop(output, resume=True, extra=["--stop-after-iteration", stop])
        state = self.run_loop(output, resume=True)
        self.assertEqual(len(state["iterations"]), 3)
        self.assertTrue(state["iterations"][-1]["completed"])

    def test_katago_window_uses_current_d_and_freezes_combined_window(self):
        output = self.root / "katago-window"
        with (
            patch.object(loop, "inspect_corpus", wraps=loop.inspect_corpus) as inspect,
            patch.object(loop, "scan_corpus", wraps=loop.scan_corpus) as scan,
        ):
            state = self.run_loop(output)
        self.assertEqual(inspect.call_count, 1)  # Bootstrap only; no duplicate window scan.
        self.assertEqual(scan.call_count, 1)
        first = state["iterations"][0]
        budget = first["replay_budget"]
        self.assertNotIn("training_window_fraction", state["config"])
        self.assertEqual(budget["policy"], "katago")
        self.assertEqual(budget["cumulative_data_positions"], first["data_positions"])
        self.assertEqual(
            budget["window_target"], loop.training_window_size(first["data_positions"])
        )
        self.assertEqual(
            budget["window_selected"], budget["training_selected"] + budget["validation_selected"]
        )
        self.assertNotIn("training_target", budget)
        self.assertGreater(budget["validation_selected"], 0)
        parent = loop.load_training(output / first["parent_checkpoint"]["path"])
        self.assertGreater(budget["window_target"], parent["progress"]["data_positions"])
        pins = dict(state["replay_pool_splits"])
        corpus = first["corpus_fingerprint"]
        resumed = self.run_loop(output, resume=True, extra=["--iterations", "2"])
        self.assertEqual(resumed["iterations"][0]["corpus_fingerprint"], corpus)
        self.assertTrue(
            all(resumed["replay_pool_splits"][key] == value for key, value in pins.items())
        )
        second = resumed["iterations"][1]
        self.assertEqual(
            second["replay_budget"]["window_target"],
            loop.training_window_size(second["data_positions"]),
        )
        saved = loop.load_training(output / second["checkpoint"]["path"])
        self.assertEqual(saved["progress"]["data_positions"], second["data_positions"])

    def test_window_pins_survive_resume_and_removed_config_is_discarded(self):
        output = self.root / "growing"
        state = self.run_loop(output)
        first = state["iterations"][0]
        parent = loop.load_training(output / first["parent_checkpoint"]["path"])
        self.assertEqual(
            first["replay_budget"]["window_target"], loop.training_window_size(first["data_positions"])
        )
        state["config"].update(training_window_fraction=0.5, window_games=2, window_iterations=1)
        atomic_checkpoint(output / "loop.pt", state)
        self.assertGreater(first["replay_budget"]["validation_selected"], 0)
        pins = dict(state["replay_pool_splits"])
        first_saved = loop.load_training(output / first["checkpoint"]["path"])
        self.assertEqual(pins, first_saved["replay_pool_splits"])
        expected_used = set(trainer.checkpoint_splits(parent)) | set(first["replay_splits"])
        self.assertEqual(set(trainer.checkpoint_splits(first_saved)), expected_used)
        state = self.run_loop(output, resume=True, extra=["--iterations", "2"])
        self.assertTrue(all(state["replay_pool_splits"][k] == v for k, v in pins.items()))
        for name in ("training_window_fraction", "window_games", "window_iterations"):
            self.assertNotIn(name, state["config"])
        second = state["iterations"][1]
        saved = loop.load_training(output / second["checkpoint"]["path"])
        for game in saved["manifest"]:
            self.assertEqual(game["split"], state["replay_pool_splits"][game["game_id"]])
        frozen = second["corpus_fingerprint"]
        resumed = self.run_loop(output, resume=True)
        self.assertEqual(resumed["iterations"][1]["corpus_fingerprint"], frozen)

    def test_two_iterations_handoff_replay_window_and_idempotent_resume(self):
        output = self.root / "loop"
        state = self.run_loop(output)
        first = state["iterations"][0]
        committed = [
            first["checkpoint"],
            *first["games"],
            first["model"]["encoder"],
            first["model"]["policy"],
        ]
        before = {record["path"]: loop.digest(output / record["path"]) for record in committed}
        state = self.run_loop(output, resume=True, extra=["--iterations", "2"])
        second = state["iterations"][1]
        self.assertEqual(second["parent_checkpoint"], first["checkpoint"])
        self.assertEqual(second["parent_model"], first["model"])
        self.assertEqual(first["data_positions"], 20)
        self.assertEqual(second["data_positions"], 32)
        saved = loop.load_training(output / second["checkpoint"]["path"])
        self.assertEqual(
            saved["progress"], {"family": "test1", "samples_seen": 3, "data_positions": 32}
        )
        self.assertEqual(second["model"]["network_name"], "test1-b1c4-s3-d32")
        for record in second["games"]:
            info = inspect_game(output / record["path"])
            self.assertEqual(info["root_comment"]["model"], first["checkpoint"]["sha256"])
        self.assertTrue(
            all(
                r["path"].startswith(("iteration-0001/", "iteration-0002/", "bootstrap/"))
                for r in second["replay"]
            )
        )
        self.assertLessEqual(len(second["replay"]), 16)
        self.assertEqual(before, {path: loop.digest(output / path) for path in before})
        calls = len(self.jobs.calls)
        self.run_loop(output, resume=True)
        self.assertEqual(len(self.jobs.calls), calls)

    def test_generated_rows_outside_replay_are_known_to_future_offline_imports(self):
        output = self.root / "small-replay"
        with patch.object(loop, "training_window_size", return_value=4):
            state = self.run_loop(output)
        iteration = state["iterations"][0]
        checkpoint = output / iteration["checkpoint"]["path"]
        saved = loop.load_training(checkpoint)
        self.assertTrue(set(saved["data_game_ids"]) - set(saved["split_history"]))
        self.assertEqual(saved["progress"]["data_positions"], 20)
        with redirect_stdout(io.StringIO()):
            imported = trainer.train(
                trainer.parse_args(
                    [
                        "--warm-start",
                        str(checkpoint),
                        "--data",
                        str(self.corpus),
                        str(output / "iteration-0001/selfplay"),
                        "--output",
                        str(self.root / "offline-import"),
                        "--feature-cache",
                        "auto",
                        "--size-weights",
                        "uniform",
                        "--epochs",
                        "1",
                        "--device",
                        "cpu",
                        "--threads",
                        "1",
                    ]
                )
            )
        continued = loop.load_training(imported)
        self.assertEqual(continued["progress"]["data_positions"], 20)
        self.assertEqual(continued["progress"]["samples_seen"], 3)

    def test_truncated_generation_counts_positions_without_training_or_double_counting(self):
        output = self.root / "truncated"
        self.jobs.fault = "unlabeled"
        with self.assertRaisesRegex(ValueError, "no completed policy-labeled games"):
            self.run_loop(output, extra=["--max-moves", "2"])
        state = torch.load(output / "loop.pt", weights_only=True)
        iteration = state["iterations"][0]
        self.assertTrue(all(not record["eligible"] for record in iteration["games"]))
        self.assertEqual(iteration["data_positions"], state["initial_data_positions"] + 8)
        calls = len(self.jobs.calls)
        with self.assertRaisesRegex(ValueError, "no completed policy-labeled games"):
            self.run_loop(output, resume=True)
        resumed = torch.load(output / "loop.pt", weights_only=True)
        self.assertEqual(resumed["iterations"][0]["data_positions"], iteration["data_positions"])
        self.assertEqual(len(self.jobs.calls), calls)

    def test_partial_selfplay_only_regenerates_missing_or_invalid_uncommitted_games(self):
        output = self.root / "partial"
        self.jobs.fault = "partial_selfplay"
        with self.assertRaises(KeyboardInterrupt):
            self.run_loop(output)
        paths = sorted(output.rglob("*.sgf"))
        before = {str(path): path.read_bytes() for path in paths}
        state = self.run_loop(output, resume=True)
        attempts = state["iterations"][0]["selfplay_attempts"]
        self.assertEqual(attempts[1]["indices"], [1, 2, 3])
        self.assertEqual(before, {str(path): path.read_bytes() for path in paths})
        self.assertTrue(all(state["iterations"][0]["games"]))

    def test_epoch_boundary_resume_preserves_snapshot_despite_alias_publication_gap(self):
        output = self.root / "epoch-gap"
        self.jobs.fault = "epoch_gap"
        with self.assertRaises(KeyboardInterrupt):
            self.run_loop(output, extra=["--train-epochs", "2"])
        epoch = next(output.rglob("epoch-0001.pt"))
        before = epoch.read_bytes()
        self.assertFalse((epoch.parent / "latest.pt").exists())
        state = self.run_loop(output, resume=True)
        calls = self.stage_calls("continugo_train.train")
        self.assertEqual(len(calls), 2)
        self.assertIn("--resume", calls[-1])
        self.assertEqual(epoch.read_bytes(), before)
        self.assertFalse((epoch.parent / ".train.lock").exists())
        saved = loop.load_training(output / state["iterations"][0]["checkpoint"]["path"])
        self.assertEqual(saved["epoch"], 2)
        self.assertEqual(saved["progress"]["samples_seen"], 3)
        self.assertEqual(saved["progress"]["data_positions"], 20)

    def test_resumed_epoch_cannot_drop_ancestral_splits_absent_from_its_window(self):
        output = self.root / "lost-history"
        self.jobs.fault = "epoch_gap"
        with (
            patch.object(loop, "training_window_size", return_value=10),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.run_loop(output, extra=["--train-epochs", "2"])
        path = next(output.rglob("epoch-0001.pt"))
        saved = loop.load_training(path)
        current_ids = {g["game_id"] for g in saved["manifest"]}
        absent = next(
            identity for identity in saved["split_history"] if identity not in current_ids
        )
        del saved["split_history"][absent]
        atomic_checkpoint(path, saved)
        with self.assertRaisesRegex(ValueError, "does not match its frozen job"):
            self.run_loop(output, resume=True)

    def test_failed_first_epoch_gets_a_new_attempt_without_overwriting_old_files(self):
        output = self.root / "no-epoch"
        self.jobs.fault = "no_epoch"
        with self.assertRaises(KeyboardInterrupt):
            self.run_loop(output)
        log = next(output.rglob("training.log"))
        before = log.read_bytes()
        state = self.run_loop(output, resume=True)
        self.assertEqual(len(state["iterations"][0]["train_attempts"]), 2)
        self.assertEqual(log.read_bytes(), before)
        self.assertIn("--warm-start", self.stage_calls("continugo_train.train")[-1])

    def test_atomic_exports_are_adopted_after_supervisor_commit_gaps(self):
        for initial in [True, False]:
            with self.subTest(initial=initial):
                output = self.root / f"export-gap-{initial}"
                save = loop.LoopRunner.save
                failed = False

                def gap(runner, initial=initial, save=save):
                    nonlocal failed
                    ready = (
                        runner.state["initial_model"]
                        if initial
                        else (runner.state["iterations"] and runner.state["iterations"][0]["model"])
                    )
                    if ready and not failed:
                        failed = True
                        raise KeyboardInterrupt
                    save(runner)

                with (
                    patch.object(loop.LoopRunner, "save", gap),
                    self.assertRaises(KeyboardInterrupt),
                ):
                    self.run_loop(output)
                count = len(self.stage_calls("continugo_train.export"))
                self.run_loop(output, resume=True)
                self.assertEqual(
                    len(self.stage_calls("continugo_train.export")), count + int(initial)
                )

    def test_snapshots_survive_missing_original_source_and_bootstrap_files(self):
        output = self.root / "snapshots"
        save = loop.LoopRunner.save

        def gap(runner):
            if runner.state["snapshots_ready"]:
                raise KeyboardInterrupt
            save(runner)

        with patch.object(loop.LoopRunner, "save", gap), self.assertRaises(KeyboardInterrupt):
            self.run_loop(output)
        self.source.unlink()
        for path in self.corpus.glob("*.sgf"):
            path.unlink()
        state = self.run_loop(output, resume=True)
        self.assertTrue(state["iterations"][0]["model"])

    def test_committed_artifact_changes_and_configuration_overrides_fail(self):
        output = self.root / "immutable"
        state = self.run_loop(output)
        with self.assertRaisesRegex(ValueError, "resume restores --seed"):
            self.run_loop(output, resume=True, extra=["--seed", "999"])
        calls = len(self.jobs.calls)
        for record in [state["iterations"][0]["games"][0], state["initial_model"]["encoder"]]:
            path = output / record["path"]
            before = path.read_bytes()
            path.write_bytes(before + b"\n")
            with self.assertRaisesRegex(ValueError, "artifact missing or changed"):
                self.run_loop(output, resume=True)
            path.write_bytes(before)
        self.assertEqual(len(self.jobs.calls), calls)

    def test_wrong_model_metadata_and_no_new_completed_labels_do_not_train(self):
        for fault, extra, message in [
            ("wrong_model", [], "planned job/model"),
            ("unlabeled", ["--max-moves", "2"], "no completed policy-labeled games"),
        ]:
            with self.subTest(fault=fault):
                self.jobs = FakeJobs()
                self.jobs.fault = fault
                with self.assertRaisesRegex(ValueError, message):
                    self.run_loop(self.root / fault, extra=extra)
                self.assertFalse(self.stage_calls("continugo_train.train"))

    def test_configuration_and_live_training_lock_guards(self):
        for index, extra in enumerate(
            [
                ["--sizes", "8"],
                ["--iterations", "0"],
                ["--games-per-iteration", "0"],
                ["--inference-batch-size", "33"],
                ["--widening-exponent", "1"],
            ]
        ):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                self.run_loop(self.root / f"invalid-{index}", extra=extra)
        output = self.root / "live-trainer"
        self.jobs.fault = "epoch_gap"
        with self.assertRaises(KeyboardInterrupt):
            self.run_loop(output, extra=["--train-epochs", "2"])
        lock = next(output.rglob(".train.lock"))
        lock.write_text(str(loop.os.getpid()))
        with self.assertRaisesRegex(ValueError, "may still be alive"):
            self.run_loop(output, resume=True)
        self.assertTrue(lock.exists())

    def test_replay_selection_is_bounded_balanced_and_prefers_newest_duplicate(self):
        records = [
            {"game_id": "a", "board_size": 9, "eligible": True, "version": "new"},
            {"game_id": "a", "board_size": 9, "eligible": True, "version": "old"},
            {"game_id": "b", "board_size": 9, "eligible": True},
            {"game_id": "c", "board_size": 13, "eligible": True},
            {"game_id": "d", "board_size": 19, "eligible": True},
            {"game_id": "e", "board_size": 19, "eligible": False},
        ]
        selected = loop.select_replay(records, 4, "9:2,13:2,19:1")
        self.assertEqual([r["game_id"] for r in selected], ["a", "c", "d", "b"])
        self.assertEqual(selected[0]["version"], "new")

    def test_child_inherits_lock_and_interrupt_handler_reaps_process_group(self):
        output = self.root / "locking"
        output.mkdir()
        with loop.loop_lock(output) as descriptor:
            child = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(30)"], pass_fds=(descriptor,)
            )
        try:
            with self.assertRaisesRegex(ValueError, "locked"), loop.loop_lock(output):
                pass
        finally:
            child.terminate()
            child.wait(timeout=5)
        with (
            loop.loop_lock(output) as descriptor,
            patch.object(loop.subprocess, "Popen") as popen,
            patch.object(loop.os, "killpg") as kill,
        ):
            popen.return_value.pid = 1234
            popen.return_value.wait.side_effect = [KeyboardInterrupt, 0]
            with self.assertRaises(KeyboardInterrupt):
                loop.run_process(["fake"], output / "child.log", descriptor)
            kill.assert_called_once_with(1234, signal.SIGINT)

    def test_first_selfplay_interrupt_drains_without_signalling_child(self):
        output = self.root / "draining"
        output.mkdir()
        stop = output / "selfplay.stop"

        def wait(timeout=None):
            if not stop.exists():
                raise KeyboardInterrupt
            return 0

        with (
            patch.object(loop.subprocess, "Popen") as popen,
            patch.object(loop.os, "killpg") as kill,
        ):
            popen.return_value.wait.side_effect = wait
            with self.assertRaises(KeyboardInterrupt):
                loop.run_process(["native", "--engine", "neural"], output / "selfplay.log", ())
            kill.assert_not_called()
            self.assertIn("--stop-file", popen.call_args.args[0])
            self.assertFalse(stop.exists())

    def test_second_selfplay_interrupt_forces_child_cleanup(self):
        output = self.root / "force-draining"
        output.mkdir()
        with (
            patch.object(loop.subprocess, "Popen") as popen,
            patch.object(loop.os, "killpg") as kill,
        ):
            popen.return_value.pid = 1234
            popen.return_value.wait.side_effect = [KeyboardInterrupt, KeyboardInterrupt, 0]
            with self.assertRaises(KeyboardInterrupt):
                loop.run_process(["native", "--engine", "neural"], output / "selfplay.log", ())
            kill.assert_called_once_with(1234, signal.SIGINT)
            self.assertFalse((output / "selfplay.stop").exists())

    @unittest.skipUnless(
        importlib.util.find_spec("onnx") and importlib.util.find_spec("onnxruntime"),
        "install inference extra",
    )
    def test_real_cpu_two_iteration_loop_across_sizes_and_restart(self):
        # Legacy metadata omits the activation; warm-start now writes explicit
        # ReLU. Compare canonical configs rather than rejecting the added default.
        legacy = torch.load(self.source, weights_only=True)
        legacy["config"].pop("value_activation", None)
        # This tests process/checkpoint plumbing, not playing strength. Random
        # critics can prefer placements to a terminal jigo despite a pass-biased
        # policy. Use constant heads and overwhelming pass exploration instead.
        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.zero_()
            self.model.pass_head.bias.fill_(30)
        legacy["model"] = self.model.state_dict()
        atomic_checkpoint(self.source, legacy)
        output = self.root / "real"
        arguments = [
            "--output",
            str(output),
            "--checkpoint",
            str(self.source),
            "--bootstrap-data",
            str(self.corpus),
            "--device",
            "cpu",
            "--model-store",
            str(self.root / "real-models"),
            "--sizes",
            "9,13,19",
            "--size-weights",
            "9:2,13:2,19:1",
            "--feature-cache",
            "auto",
            "--games-per-iteration",
            "6",
            "--seed",
            "600",
            "--simulations",
            "32",
            "--widening",
            "0.01",
            "--cpuct",
            "10000",
            # Temperature-one self-play can still sample the independently
            # explored placement. Allow room to reach two natural passes rather
            # than requiring both opening samples to be passes.
            "--max-moves",
            "16",
            "--concurrent-games",
            "6",
            "--inference-batch-size",
            "6",
            "--train-epochs",
            "1",
            "--steps-per-epoch",
            "1",
            "--positions-per-game",
            "1",
            "--validation-positions-per-game",
            "1",
            "--batch-size",
            "1",
            "--workers",
            "0",
            "--shuffle-buffer",
            "0",
            "--threads",
            "1",
        ]
        # Interrupt a real supervisor after native SGFs start appearing. Its
        # handler must reap the child group and release the inherited loop lock.
        with (self.root / "interrupted-process.log").open("w") as logfile:
            process = subprocess.Popen(
                [sys.executable, "-m", "continugo_train.loop", *arguments],
                stdout=logfile,
                stderr=subprocess.STDOUT,
            )
            deadline = time.monotonic() + 60
            try:
                while process.poll() is None and not list(
                    output.glob("iteration-0001/selfplay/*/*.sgf")
                ):
                    if time.monotonic() >= deadline:
                        self.fail("native self-play did not produce SGFs before timeout")
                    time.sleep(0.02)
                self.assertIsNone(process.poll(), "loop ended before interruption injection")
                process.send_signal(signal.SIGINT)
                self.assertEqual(process.wait(timeout=30), 130)
            finally:
                if process.poll() is None:
                    process.send_signal(signal.SIGINT)
                    process.wait(timeout=30)
        partial = {
            path: path.read_bytes() for path in output.glob("iteration-0001/selfplay/*/*.sgf")
        }
        # Real subprocesses, exports, SGFs and million-coordinate SGD steps.
        with redirect_stdout(io.StringIO()):
            first = loop.run_loop(loop.parse_args(["--output", str(output), "--resume"]))
            self.assertEqual(partial, {path: path.read_bytes() for path in partial})
            before = loop.digest(output / first["iterations"][0]["checkpoint"]["path"])
            state = loop.run_loop(
                loop.parse_args(["--output", str(output), "--resume", "--iterations", "2"])
            )
            loop.run_loop(loop.parse_args(["--output", str(output), "--resume"]))
        self.assertEqual(before, loop.digest(output / state["iterations"][0]["checkpoint"]["path"]))
        for number, iteration in enumerate(state["iterations"], 1):
            self.assertTrue(iteration["completed"])
            self.assertTrue(any(game["eligible"] for game in iteration["games"]))
            for game in iteration["games"]:
                info = inspect_game(output / game["path"])
                self.assertTrue(info["labeled"], (number, game["path"]))
                self.assertTrue(info["eligible_plies"], (number, game["path"]))
            self.assertEqual({g["board_size"] for g in iteration["games"]}, {(9, 13, 19)[number - 1]})
            saved = loop.load_training(output / iteration["checkpoint"]["path"])
            self.assertEqual(
                saved["initialization"]["source"]["sha256"],
                iteration["parent_checkpoint"]["sha256"],
            )
            self.assertEqual(saved["epoch"], 1)
            self.assertEqual(
                iteration["replay_budget"]["training_selected"],
                sum(len(game["plies"]) for game in saved["manifest"] if game["split"] == "train"),
            )
            self.assertTrue(
                all(
                    saved["replay_pool_splits"][game["game_id"]] == game["split"]
                    for game in saved["manifest"]
                )
            )
            self.assertTrue(iteration["model"])
            self.assertTrue(
                all(r["path"].startswith(("iteration-", "bootstrap/")) for r in iteration["replay"])
            )


if __name__ == "__main__":
    unittest.main()
