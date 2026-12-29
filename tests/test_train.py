import copy
import hashlib
import io
import random
import tempfile
import time
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
from test_features import KO_SGF, SGF

from continugo_train import data
from continugo_train import train as trainer
from continugo_train.features import COARSE_PLANES, MOVE_FEATURES, FeatureClient, inspect_game
from continugo_train.train import atomic_checkpoint, parse_args, train


def fixtures(directory, letters="STUV"):
    paths = []
    for offset, letter in enumerate(letters):
        text = SGF.replace("dSdS", f"d{letter}d{letter}")
        path = directory / f"game-{offset}.sgf"
        path.write_text(text)
        paths.append(path)
    return paths


class OfflineDataTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.paths = fixtures(self.root)

    def test_game_holdout_deduplicates_moves_ignores_unlabeled_and_no_policy(self):
        (self.root / "copy.sgf").write_text(SGF.replace("SZ[13]", "SZ[13]PB[copy]"))
        (self.root / "unlabeled.sgf").write_text(SGF.replace("RE[B+169.0]", ""))
        (self.root / "random.sgf").write_text("(;FF[9071]GM[9071]SZ[13]RE[0];B[];W[])")
        corpus = data.scan_corpus([str(self.root)], 4, 7, 0.25)
        self.assertEqual(len(corpus.train) + len(corpus.validation), 4)
        self.assertEqual(corpus.skipped, {"duplicate_game": 1, "unlabeled": 1, "no_policy": 1})
        self.assertFalse({g.game_id for g in corpus.train} & {g.game_id for g in corpus.validation})
        repeated = data.scan_corpus([str(self.root)], 4, 7, 0.25)
        self.assertEqual(corpus.fingerprint, repeated.fingerprint)
        self.assertTrue(all(g.plies == (0, 1) for g in corpus.train + corpus.validation))
        # Position accounting sees no-policy and unlabeled inputs too; duplicate
        # recovery copies still count once. Eligibility only affects training.
        expected = {
            info["game_id"]: info["moves"]
            for info in (inspect_game(path) for path in self.root.glob("*.sgf"))
        }
        self.assertEqual(corpus.generated_positions, expected)
        from continugo_train.progress import initialize

        progress = initialize(
            None,
            corpus.train + corpus.validation,
            {},
            generated_positions=corpus.generated_positions,
        )
        self.assertEqual(progress["data_positions"], sum(expected.values()))
        self.assertEqual(progress["samples_seen"], 0)

    def test_split_history_survives_changing_windows_seeds_and_copied_games(self):
        original = data.scan_corpus([str(p) for p in self.paths], 4, 0, 0.25)
        window = self.root / "window"
        window.mkdir()
        new_paths = fixtures(window, "WXYZ")
        changed = data.scan_corpus(
            [str(p) for p in new_paths],
            4,
            7,
            0.5,
            split_history=original.split_history,
        )
        self.assertEqual(len(changed.split_history), 8)
        copied = self.root / "copied.sgf"
        old_validation = Path(original.validation[0].path)
        copied.write_text(old_validation.read_text().replace("SZ[13]", "SZ[13]PB[copy]"))
        replay = data.scan_corpus(
            [str(p) for p in [*self.paths, *new_paths, copied]],
            4,
            42,
            0.75,
            split_history=changed.split_history,
        )
        self.assertEqual(replay.skipped["duplicate_game"], 1)
        self.assertEqual(replay.split_history, changed.split_history)
        self.assertEqual(
            {g.game_id for g in replay.validation},
            {
                identity
                for identity, split in changed.split_history.items()
                if split == "validation"
            },
        )
        # A window containing only previously trained games cannot invent a holdout.
        with self.assertRaisesRegex(ValueError, "inherited split"):
            data.scan_corpus(
                [g.path for g in original.train],
                4,
                42,
                0.75,
                split_history=original.split_history,
            )

    def test_metadata_server_reuses_game_and_rejects_changed_input_on_reopen(self):
        path = self.paths[0]
        info = inspect_game(path)
        self.assertEqual(info["eligible_plies"], [0, 1])
        self.assertEqual(info["moves"], 3)
        with FeatureClient() as client:
            first = client.load(path, 0, file_sha256=info["file_sha256"])
            self.assertEqual(first.outcome, 1)
            del first
            with self.assertRaises(ValueError):
                client.load(path, 99, file_sha256=info["file_sha256"])
            # Still serves the same validated immutable snapshot, not another replay.
            path.write_text("not a game")
            second = client.load(path, 1, file_sha256=info["file_sha256"])
            self.assertEqual(second.outcome, -1)
        self.assertEqual(client.process.poll(), 0)
        with FeatureClient() as fresh, self.assertRaisesRegex(ValueError, "changed"):
            fresh.load(path, 0, file_sha256=info["file_sha256"])

    def test_historical_ko_mask_reaches_training_without_changing_stored_visits(self):
        path = self.root / "ko.sgf"
        path.write_text(KO_SGF)
        with FeatureClient() as client:
            sample = client.load(path, 9)
        # Isolate supervision plumbing from scoring: replay/features above are real.
        sample = replace(
            sample,
            outcome=1.0,
            score=0.25,
            ownership=torch.zeros(sample.resolution, sample.resolution),
        )
        games, _ = data.inspect_corpus([str(self.paths[0])], 4)
        for counts, weight in (([7, 1], 1.0), ([7, 0], 0.0)):
            current = replace(sample, visits=torch.tensor(counts))
            with patch.object(data, "SampleReader") as reader:
                reader.return_value.__enter__.return_value.load.return_value = current
                loaded = list(data._serial_samples([(games[0], [0])], 4, None))
            self.assertEqual(loaded[0].policy_weight, weight)
            self.assertEqual(loaded[0].visits.tolist(), [0, counts[1]])
            self.assertEqual(current.visits.tolist(), counts)
            self.assertEqual(loaded[0].outcome, 1.0)
            self.assertEqual(loaded[0].score, 0.25)
            self.assertIsNotNone(loaded[0].ownership)

    def test_fractional_policy_weight_reaches_batches(self):
        self.paths[0].write_text(SGF.replace('{"policy":', '{"policy_weight":0.25,"policy":', 1))
        games, _ = data.inspect_corpus([str(self.paths[0])], 4)
        samples = list(
            data._serial_samples([(games[0], [0, 1])], 4, None, feature_cache="off")
        )
        self.assertEqual(data.collate(samples).policy_weights.tolist(), [0.25, 1.0])

    def test_cheap_positions_retain_value_labels_and_policy_mask_reaches_batches(self):
        text = SGF.replace('{"policy":', '{"train_policy":false,"policy":', 1)
        self.paths[0].write_text(text)
        info = inspect_game(self.paths[0])
        self.assertEqual(info["eligible_plies"], [0, 1])
        self.assertEqual(info["policy_training_plies"], [1])
        games, _ = data.inspect_corpus([str(self.paths[0])], 4)
        self.assertEqual(games[0].policy_plies, (1,))
        for workers in (0, 2):
            samples = list(
                data._parallel_samples([(games[0], [0, 1])], 4, workers, None, feature_cache="off")
            )
            self.assertEqual([s.policy_weight for s in samples], [0.0, 1.0])
            self.assertEqual([s.outcome for s in samples], [1.0, -1.0])
            self.assertTrue(all(s.ownership is not None and s.score is not None for s in samples))
            batch = data.collate(samples)
            self.assertEqual(batch.to("cpu").policy_weights.tolist(), [0.0, 1.0])
            self.assertEqual(batch.visits.sum(1).tolist(), [8.0, 3.0])

        # An all-cheap corpus still takes real value/score/ownership SGD steps.
        self.paths[0].write_text(SGF.replace('{"policy":', '{"train_policy":false,"policy":'))
        games, _ = data.inspect_corpus([str(self.paths[0])], 4)
        model = trainer.PolicyValueNet(
            trainer.NetworkConfig(channels=4, blocks=1, policy_hidden=4, value_hidden=4)
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        options = trainer.Options(
            batch_size=2,
            workers=0,
            shuffle_buffer=0,
            positions_per_game=0,
            steps_per_epoch=0,
            size_weights="uniform",
            feature_cache="off",
        )
        result = trainer.run_phase(
            model, optimizer, games, options, 0, torch.device("cpu"), None, True
        )
        self.assertEqual(result["samples"], 2)
        self.assertEqual(result["policy_samples"], 0)
        self.assertEqual(result["policy_ce"], 0)
        self.assertGreater(result["value_mse"], 0)

    def test_collate_pads_sparse_targets_and_rejects_mixed_resolutions(self):
        def sample(resolution, indices, visits, count=3):
            return data.TrainingSample(
                torch.zeros(len(COARSE_PLANES), resolution, resolution),
                torch.zeros(count, len(MOVE_FEATURES)),
                torch.ones(count, dtype=torch.bool),
                torch.tensor(indices),
                torch.tensor(visits),
                1.0,
                "fixture",
                0,
                torch.arange(count),
                13,
                1.0,
                torch.ones(resolution, resolution),
            )

        first = sample(4, [0, 3], [7.0, 1.0])
        second = sample(4, [1], [3.0], count=1)
        batch = data.collate([first, second])
        self.assertEqual(batch.coarse.shape, (2, len(COARSE_PLANES), 4, 4))
        self.assertEqual(batch.exact.shape, (2, 3, len(MOVE_FEATURES)))
        self.assertEqual(batch.indices.tolist(), [[0, 3], [3, 3]])
        self.assertEqual(batch.legal.tolist(), [[True, True, True], [True, False, False]])
        self.assertEqual(batch.actions.tolist(), [[0, 1, 2], [0, 0, 0]])
        self.assertEqual(batch.visits.tolist(), [[7.0, 1.0], [3.0, 0.0]])
        with self.assertRaises(ValueError):
            data.collate([first, sample(7, [3], [1.0])])

    def test_parallel_order_is_stable_and_early_close_and_errors_clean_up(self):
        closed = []

        def serial(shard, *_):
            try:
                for game, plies in shard:
                    for ply in plies:
                        time.sleep(0.001 if game % 2 else 0.003)
                        yield (game, ply)
            finally:
                closed.append(True)

        plans = [(i, [0, 1, 2]) for i in range(4)]
        with patch.object(data, "_serial_samples", serial):
            first = list(data._parallel_samples(plans, 4, 2, None))
            second = list(data._parallel_samples(plans, 4, 2, None))
            self.assertEqual(first, second)
            with closing(data._parallel_samples(plans, 4, 2, None)) as stream:
                next(stream)
        self.assertEqual(len(closed), 6)

        def failing(*_):
            raise ValueError("worker failed")
            yield  # Make this a generator.

        with (
            patch.object(data, "_serial_samples", failing),
            self.assertRaisesRegex(ValueError, "worker failed"),
        ):
            list(data._parallel_samples(plans, 4, 2, None))

    def test_prefetch_preserves_real_augmented_batch_payloads(self):
        games, _ = data.inspect_corpus([str(self.paths[0])], 4)
        for workers in (0, 2):

            def source(workers=workers):
                return data.batches(
                    games,
                    batch_size=1,
                    seed=71,
                    epoch=2,
                    training=True,
                    density=4,
                    workers=workers,
                    shuffle_buffer=2,
                    feature_cache="off",
                    augmentation="d4",
                )

            with closing(source()) as direct:
                expected = list(direct)
            with closing(data.prefetch_batches(source())) as prefetched:
                actual = list(prefetched)
            self.assertEqual(len(actual), len(expected))
            for left, right in zip(expected, actual, strict=True):
                for name, value in vars(left).items():
                    torch.testing.assert_close(value, getattr(right, name), rtol=0, atol=0)

    def test_buckets_flush_leftovers_without_losing_samples(self):
        game = data.GameEntry("unused", "0" * 64, "hash", 13, 76, 4, (0, 1, 2))

        def serial(*_):
            for i, resolution in enumerate([4, 7, 4, 7, 4]):
                yield data.TrainingSample(
                    torch.full((len(COARSE_PLANES), resolution, resolution), float(i)),
                    torch.zeros(0, len(MOVE_FEATURES)),
                    torch.ones(0, dtype=torch.bool),
                    torch.tensor([0]),
                    torch.ones(1),
                    0.0,
                    "fixture",
                    i,
                    torch.empty(0, dtype=torch.int64),
                    13,
                    0.0,
                    torch.zeros(resolution, resolution),
                )

        with patch.object(data, "_serial_samples", serial):
            stream = data.batches(
                [game],
                batch_size=2,
                seed=0,
                epoch=0,
                training=True,
                density=4,
                workers=0,
                shuffle_buffer=2,
            )
            seen = []
            for batch in stream:
                seen.extend(batch.coarse[:, 0, 0, 0].tolist())
                self.assertIn(batch.coarse.shape[-1], [4, 7])
            self.assertEqual(sorted(seen), [0.0, 1.0, 2.0, 3.0, 4.0])


class OfflineTrainerTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.corpus = self.root / "sgf"
        self.corpus.mkdir()
        fixtures(self.corpus)

    def run_training(self, output, epochs=1, resume=None, warm_start=None, extra=()):
        arguments = [
            "--data",
            str(self.corpus),
            "--output",
            str(output),
            "--epochs",
            str(epochs),
            "--device",
            "cpu",
            "--threads",
            "1",
            "--feature-cache",
            "auto",
            "--size-weights",
            "uniform",
        ]
        if resume:
            arguments += ["--resume", str(resume)]
        elif warm_start:
            arguments += ["--warm-start", str(warm_start)]
        else:
            arguments += [
                "--channels",
                "4",
                "--blocks",
                "1",
                "--policy-hidden",
                "4",
                "--value-hidden",
                "4",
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
                "--steps-per-epoch",
                "1",
            ]
        with redirect_stdout(io.StringIO()):
            return train(parse_args([*arguments, *extra]))

    def test_fresh_h_training_and_resume_preserve_layout(self):
        output = self.root / "wide"
        latest = self.run_training(output, extra=["--channels", "64", "--blocks", "8"])
        saved = torch.load(latest, weights_only=True)
        self.assertEqual(saved["config"]["half_channels"], 96)
        self.assertEqual(saved["model"]["trunk.1.expand.weight"].shape, (96, 64, 1, 1))
        with self.assertRaisesRegex(ValueError, "checkpoint architecture conflicts with --half-channels"):
            self.run_training(output, epochs=2, resume=latest, extra=["--half-channels", "0"])
        latest = self.run_training(output, epochs=2, resume=latest)
        resumed = torch.load(latest, weights_only=True)
        self.assertEqual(resumed["config"], saved["config"])
        self.assertFalse(torch.equal(resumed["model"]["trunk.1.expand.weight"],
                                     saved["model"]["trunk.1.expand.weight"]))

    def test_explicit_auto_caches_all_games_even_after_an_uncached_parent(self):
        from continugo_train.feature_cache import CacheReader, sidecar_path

        source = self.run_training(self.root / "uncached", extra=["--feature-cache", "off"])
        self.assertFalse((self.corpus / "features").exists())
        latest = self.run_training(self.root / "auto", warm_start=source)
        saved = torch.load(latest, weights_only=True)
        self.assertEqual(saved["options"]["feature_cache"], "auto")
        for game in saved["manifest"]:
            self.assertTrue(sidecar_path(game["path"]).is_file())
            with CacheReader(game["path"]) as reader:
                self.assertEqual(sorted(reader.records), list(game["plies"]))
        self.assertIn("Feature cache: 4 built", (latest.parent / "training.log").read_text())

    def test_plots_update_after_each_durable_saved_epoch(self):
        output = self.root / "live"
        observed = []

        def update(run):
            self.assertEqual(run, output)
            count = len(observed) + 1
            self.assertTrue((run / f"epoch-{count:04d}.pt").is_file())
            self.assertIn(f"epoch-{count:04d}.pt; network=", (run / "training.log").read_text())
            observed.append(count)

        with patch("continugo_train.plot_metrics.update", update):
            self.run_training(output, epochs=2)
        self.assertEqual(observed, [1, 2])

    def test_checkpoints_resume_cpu_training_exactly_and_keep_optimizer_and_split(self):
        continuous = self.run_training(self.root / "continuous", epochs=2)
        resumed = self.run_training(self.root / "resumed")
        self.assertTrue((resumed.parent / "best.pt").is_file())
        self.run_training(resumed.parent, epochs=2, resume=resumed)
        expected = torch.load(continuous, weights_only=True)
        actual = torch.load(resumed, weights_only=True)
        self.assertEqual(actual["epoch"], 2)
        self.assertEqual(actual["global_step"], 2)
        self.assertEqual(actual["progress"], expected["progress"])
        self.assertEqual(
            actual["progress"], {"family": "cg1", "samples_seen": 2, "data_positions": 12}
        )
        self.assertEqual(actual["corpus_fingerprint"], expected["corpus_fingerprint"])
        self.assertEqual(actual["optimizer"]["param_groups"], expected["optimizer"]["param_groups"])
        for name in expected["model"]:
            torch.testing.assert_close(
                actual["model"][name], expected["model"][name], atol=0, rtol=0
            )
        for key, value in expected["optimizer"]["state"].items():
            torch.testing.assert_close(
                actual["optimizer"]["state"][key]["momentum_buffer"],
                value["momentum_buffer"],
                atol=0,
                rtol=0,
            )
        train_ids = {g["game_id"] for g in actual["manifest"] if g["split"] == "train"}
        val_ids = {g["game_id"] for g in actual["manifest"] if g["split"] == "validation"}
        self.assertFalse(train_ids & val_ids)
        self.run_training(
            resumed.parent,
            epochs=3,
            resume=resumed,
            extra=[
                "--lr",
                "0.005",
                "--batch-size",
                "2",
                "--chunk-size",
                "32768",
                "--steps-per-epoch",
                "2",
                "--positions-per-game",
                "0",
            ],
        )
        adjusted = torch.load(resumed, weights_only=True)
        self.assertEqual(adjusted["global_step"], 4)
        self.assertEqual(adjusted["progress"]["samples_seen"], 6)  # Two two-row minibatches.
        self.assertEqual(adjusted["progress"]["data_positions"], 12)
        self.assertEqual(adjusted["optimizer"]["param_groups"][0]["lr"], 0.005)
        self.assertEqual(adjusted["options"]["batch_size"], 2)
        self.assertEqual(adjusted["config"]["chunk_size"], 32768)

    def test_legacy_resume_keeps_uniform_sampling_and_rejects_mix_changes(self):
        checkpoint = self.run_training(self.root / "legacy")
        state = torch.load(checkpoint, weights_only=True)
        del state["options"]["size_weights"]
        legacy = checkpoint.parent / "legacy.pt"
        atomic_checkpoint(legacy, state)
        with self.assertRaisesRegex(ValueError, "resume restores --size-weights"):
            self.run_training(
                checkpoint.parent,
                epochs=2,
                resume=legacy,
                extra=["--size-weights", "9:2,13:2,19:1"],
            )
        continued = self.run_training(checkpoint.parent, epochs=2, resume=legacy)
        self.assertEqual(
            torch.load(continued, weights_only=True)["options"]["size_weights"], "uniform"
        )

    def test_resume_rejects_corpus_and_feature_changes_and_fresh_run_overwrite(self):
        checkpoint = self.run_training(self.root / "run")
        before = checkpoint.read_bytes()
        with self.assertRaisesRegex(ValueError, "not empty"):
            self.run_training(checkpoint.parent)
        state = torch.load(checkpoint, weights_only=True)
        state["feature_spec"]["coarse"][0] = "wrong-feature"
        incompatible = checkpoint.parent / "incompatible.pt"
        atomic_checkpoint(incompatible, state)
        with self.assertRaisesRegex(ValueError, "incompatible feature"):
            self.run_training(checkpoint.parent, epochs=2, resume=incompatible)
        path = self.corpus / "game-0.sgf"
        path.write_text(path.read_text().replace("SZ[13]", "SZ[13]PB[changed]"))
        with self.assertRaisesRegex(ValueError, "corpus/targets changed"):
            self.run_training(checkpoint.parent, epochs=2, resume=checkpoint)
        self.assertEqual(checkpoint.read_bytes(), before)

    def test_warm_start_new_corpus_resets_state_keeps_weights_and_resumes_exactly(self):
        checkpoint = self.run_training(self.root / "parent", epochs=2)
        parent = torch.load(checkpoint, weights_only=True)
        # Pre-warm-start checkpoints remain usable; derive their split ledger.
        parent.pop("split_history")
        parent.pop("initialization")
        parent["best_validation"] = -1.0
        source = checkpoint.parent / "legacy.pt"
        atomic_checkpoint(source, parent)
        before = source.read_bytes()
        window = self.root / "new-games"
        window.mkdir()
        fixtures(window, "WXYZ")
        extra = [
            "--data",
            str(self.corpus),
            str(window),
            "--seed",
            "7",
            "--validation-fraction",
            "0.5",
            "--validation-positions-per-game",
            "2",
            "--lr",
            "0.005",
            "--momentum",
            "0.7",
            "--weight-decay",
            "0.001",
            "--chunk-size",
            "32768",
        ]
        captured = {}
        original_phase = trainer.run_phase

        def phase(model, optimizer, *args):
            if not captured:
                captured["model"] = copy.deepcopy(model.state_dict())
                captured["optimizer"] = copy.deepcopy(optimizer.state_dict())
            return original_phase(model, optimizer, *args)

        with patch.object(trainer, "run_phase", side_effect=phase):
            warmed = self.run_training(self.root / "warm", warm_start=source, extra=extra)
        actual = torch.load(warmed, weights_only=True)
        self.assertEqual(captured["optimizer"]["state"], {})
        for name, value in parent["model"].items():
            torch.testing.assert_close(captured["model"][name], value, atol=0, rtol=0)
        self.assertNotEqual(actual["run_id"], parent["run_id"])
        self.assertEqual(actual["epoch"], 1)
        self.assertEqual(actual["global_step"], 1)
        self.assertEqual(
            actual["progress"]["samples_seen"], 3
        )  # Includes the parent, despite SGD reset.
        self.assertEqual(actual["progress"]["data_positions"], 24)
        self.assertEqual(actual["config"]["channels"], parent["config"]["channels"])
        self.assertEqual(actual["config"]["chunk_size"], 32768)
        self.assertNotEqual(actual["corpus_fingerprint"], parent["corpus_fingerprint"])
        self.assertEqual(actual["best_validation"], actual["metrics"]["validation"]["loss"])
        self.assertTrue((warmed.parent / "best.pt").is_file())
        origin = actual["initialization"]
        self.assertEqual(origin["mode"], "warm_start")
        self.assertEqual(origin["optimizer"], "reset")
        self.assertEqual(origin["source"]["sha256"], hashlib.sha256(before).hexdigest())
        self.assertEqual(origin["source"]["run_id"], parent["run_id"])
        self.assertEqual(origin["source"]["epoch"], 2)
        self.assertEqual(origin["source"]["global_step"], 2)
        self.assertEqual(source.read_bytes(), before)
        for game in parent["manifest"]:
            self.assertEqual(actual["split_history"][game["game_id"]], game["split"])
        groups = actual["optimizer"]["param_groups"][0]
        self.assertEqual(
            (groups["lr"], groups["momentum"], groups["weight_decay"]), (0.005, 0.7, 0.001)
        )
        self.assertTrue(
            any(not torch.equal(actual["model"][k], v) for k, v in parent["model"].items())
        )

        # A warm-start run's own strict resume must match uninterrupted training.
        continuous = self.run_training(
            self.root / "warm-continuous", epochs=2, warm_start=source, extra=extra
        )
        self.run_training(
            warmed.parent, epochs=2, resume=warmed, extra=["--data", str(self.corpus), str(window)]
        )
        resumed = torch.load(warmed, weights_only=True)
        continuous = torch.load(continuous, weights_only=True)
        self.assertEqual(resumed["global_step"], 2)
        self.assertEqual(resumed["progress"], continuous["progress"])
        self.assertEqual(resumed["progress"]["samples_seen"], 4)
        self.assertEqual(resumed["progress"]["data_positions"], 24)
        self.assertEqual(resumed["initialization"], origin)
        self.assertEqual(resumed["split_history"], actual["split_history"])
        for name in continuous["model"]:
            torch.testing.assert_close(
                resumed["model"][name], continuous["model"][name], atol=0, rtol=0
            )
        for key, value in continuous["optimizer"]["state"].items():
            torch.testing.assert_close(
                resumed["optimizer"]["state"][key]["momentum_buffer"],
                value["momentum_buffer"],
                atol=0,
                rtol=0,
            )
        with self.assertRaisesRegex(ValueError, "corpus/targets changed"):
            self.run_training(
                checkpoint.parent,
                epochs=3,
                resume=checkpoint,
                extra=["--data", str(self.corpus), str(window)],
            )

    def test_warm_start_can_keep_momentum_but_reseeds_rng_and_resets_counters(self):
        checkpoint = self.run_training(self.root / "parent", epochs=2)
        parent = torch.load(checkpoint, weights_only=True)
        original_phase = trainer.run_phase
        captured = {}

        def phase(model, optimizer, *args):
            if not captured:
                captured["optimizer"] = copy.deepcopy(optimizer.state_dict())
                captured["python_rng"] = random.getstate()
                captured["torch_rng"] = torch.get_rng_state()
            return original_phase(model, optimizer, *args)

        with patch.object(trainer, "run_phase", side_effect=phase):
            warmed = self.run_training(
                self.root / "keep",
                warm_start=checkpoint,
                extra=[
                    "--warm-start-optimizer",
                    "keep",
                    "--seed",
                    "123",
                    "--lr",
                    "0.003",
                    "--momentum",
                    "0.8",
                    "--weight-decay",
                    "0.002",
                ],
            )
        actual = torch.load(warmed, weights_only=True)
        self.assertEqual(actual["epoch"], 1)
        self.assertEqual(actual["global_step"], 1)
        self.assertEqual(actual["initialization"]["optimizer"], "keep")
        for key, value in parent["optimizer"]["state"].items():
            torch.testing.assert_close(
                captured["optimizer"]["state"][key]["momentum_buffer"],
                value["momentum_buffer"],
                atol=0,
                rtol=0,
            )
        group = captured["optimizer"]["param_groups"][0]
        self.assertEqual(
            (group["lr"], group["momentum"], group["weight_decay"]), (0.003, 0.8, 0.002)
        )
        self.assertEqual(captured["python_rng"], random.Random(123).getstate())
        self.assertFalse(torch.equal(captured["torch_rng"], parent["rng_cpu"]))

    def test_jigo_objective_warm_start_preserves_architecture_weights_and_momentum(self):
        checkpoint = self.run_training(self.root / "parent")
        parent = torch.load(checkpoint, weights_only=True)
        del parent["outcome_semantics"]  # Historical draw-zero checkpoint.
        legacy = self.root / "legacy.pt"
        atomic_checkpoint(legacy, parent)
        before = legacy.read_bytes()
        with self.assertRaisesRegex(ValueError, "use --warm-start"):
            self.run_training(self.root, epochs=2, resume=legacy)
        original_phase = trainer.run_phase
        captured = {}

        def phase(model, optimizer, *args):
            if not captured:
                captured["model"] = copy.deepcopy(model.state_dict())
                captured["optimizer"] = copy.deepcopy(optimizer.state_dict())
            return original_phase(model, optimizer, *args)

        with patch.object(trainer, "run_phase", side_effect=phase):
            warmed = self.run_training(
                self.root / "jigo",
                warm_start=legacy,
                extra=["--warm-start-optimizer", "keep"],
            )
        self.assertEqual(captured["model"].keys(), parent["model"].keys())
        for name, value in parent["model"].items():
            torch.testing.assert_close(captured["model"][name], value, atol=0, rtol=0)
        for key, state in parent["optimizer"]["state"].items():
            torch.testing.assert_close(
                captured["optimizer"]["state"][key]["momentum_buffer"],
                state["momentum_buffer"],
                atol=0,
                rtol=0,
            )
        saved = torch.load(warmed, weights_only=True)
        self.assertEqual(saved["outcome_semantics"], "jigo-loss-v1")
        self.assertTrue(saved["initialization"]["outcome_change"]["architecture_unchanged"])
        self.assertEqual(saved["split_history"], parent["split_history"])
        self.assertEqual(legacy.read_bytes(), before)
        self.run_training(warmed.parent, epochs=2, resume=warmed)

    def test_explicit_value_activation_warm_start_keeps_weights_momentum_and_provenance(self):
        checkpoint = self.run_training(
            self.root / "parent", epochs=2, extra=["--value-activation", "relu"]
        )
        parent = torch.load(checkpoint, weights_only=True)
        legacy = self.root / "legacy.pt"
        atomic_checkpoint(legacy, parent)
        before = legacy.read_bytes()
        captured = {}
        original_phase = trainer.run_phase

        def phase(model, optimizer, *args):
            if not captured:
                captured["model"] = copy.deepcopy(model.state_dict())
                captured["optimizer"] = copy.deepcopy(optimizer.state_dict())
                captured["config"] = model.config
            return original_phase(model, optimizer, *args)

        with patch.object(trainer, "run_phase", side_effect=phase):
            warmed = self.run_training(
                self.root / "leaky",
                warm_start=legacy,
                extra=["--warm-start-optimizer", "keep", "--value-activation", "leaky_relu"],
            )
        self.assertEqual(captured["config"].value_activation, "leaky_relu")
        for name, value in parent["model"].items():
            torch.testing.assert_close(captured["model"][name], value, atol=0, rtol=0)
        for key, value in parent["optimizer"]["state"].items():
            torch.testing.assert_close(
                captured["optimizer"]["state"][key]["momentum_buffer"],
                value["momentum_buffer"],
                atol=0,
                rtol=0,
            )
        actual = torch.load(warmed, weights_only=True)
        self.assertEqual(actual["config"]["value_activation"], "leaky_relu")
        self.assertEqual(
            actual["initialization"]["value_activation_change"],
            {
                "from": "relu",
                "to": "leaky_relu",
                "negative_slope": 0.1,
            },
        )
        self.assertEqual(actual["split_history"], parent["split_history"])
        self.assertEqual(actual["progress"]["data_positions"], parent["progress"]["data_positions"])
        self.assertEqual(legacy.read_bytes(), before)
        with self.assertRaisesRegex(ValueError, "resume restores --value-activation"):
            self.run_training(
                warmed.parent, epochs=2, resume=warmed, extra=["--value-activation", "relu"]
            )
        resumed = self.run_training(warmed.parent, epochs=2, resume=warmed)
        self.assertEqual(
            torch.load(resumed, weights_only=True)["config"]["value_activation"], "leaky_relu"
        )

    def test_warm_start_persists_splits_for_games_absent_from_a_replay_window(self):
        checkpoint = self.run_training(self.root / "parent")
        parent = torch.load(checkpoint, weights_only=True)
        window = self.root / "window"
        window.mkdir()
        fixtures(window, "WXYZ")
        first = self.run_training(
            self.root / "first-window",
            warm_start=checkpoint,
            extra=["--data", str(window), "--seed", "17", "--validation-fraction", "0.5"],
        )
        first_state = torch.load(first, weights_only=True)
        self.assertEqual(len(first_state["manifest"]), 4)
        self.assertEqual(len(first_state["split_history"]), 8)
        second = self.run_training(
            self.root / "second-window",
            warm_start=first,
            extra=["--seed", "13", "--validation-fraction", "0.75"],
        )
        second_state = torch.load(second, weights_only=True)
        self.assertEqual(second_state["split_history"], first_state["split_history"])
        self.assertEqual(
            {g["game_id"]: g["split"] for g in second_state["manifest"]},
            {g["game_id"]: g["split"] for g in parent["manifest"]},
        )

    def test_warm_start_guards_sources_features_architecture_and_output(self):
        with redirect_stderr(io.StringIO()):
            for extra in [
                ["--resume", "a.pt", "--warm-start", "b.pt"],
                ["--warm-start-optimizer", "keep"],
            ]:
                with self.assertRaises(SystemExit):
                    parse_args(["--data", str(self.corpus), *extra])
        checkpoint = self.run_training(self.root / "parent")
        before = checkpoint.read_bytes()
        with self.assertRaisesRegex(ValueError, "not empty"):
            self.run_training(checkpoint.parent, warm_start=checkpoint)
        for extra, message in [
            (["--samples-per-diameter", "8"], "incompatible feature"),
            (["--channels", "8"], "architecture conflicts"),
        ]:
            with self.assertRaisesRegex(ValueError, message):
                self.run_training(self.root / "invalid", warm_start=checkpoint, extra=extra)
        state = torch.load(checkpoint, weights_only=True)
        state["feature_spec"]["coarse"][0] = "wrong-feature"
        bad = checkpoint.parent / "incompatible.pt"
        atomic_checkpoint(bad, state)
        with self.assertRaisesRegex(ValueError, "incompatible feature"):
            self.run_training(self.root / "invalid", warm_start=bad)
        state = torch.load(checkpoint, weights_only=True)
        identity = state["manifest"][0]["game_id"]
        state["split_history"][identity] = (
            "validation" if state["manifest"][0]["split"] == "train" else "train"
        )
        atomic_checkpoint(bad, state)
        with self.assertRaisesRegex(ValueError, "conflicting split history"):
            self.run_training(self.root / "invalid", warm_start=bad)
        atomic_checkpoint(bad, {"model": {}})
        with self.assertRaisesRegex(ValueError, "not an offline-training checkpoint"):
            self.run_training(self.root / "invalid", warm_start=bad)
        self.assertEqual(checkpoint.read_bytes(), before)
        self.assertFalse((self.root / "invalid" / ".train.lock").exists())


if __name__ == "__main__":
    unittest.main()
