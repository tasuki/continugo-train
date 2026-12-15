import hashlib
import importlib.util
import json
import os
import re
import shutil
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from native_settings import run as run_native
from test_features import SGF

from continugo_train.export import export_checkpoint, runtime_path
from continugo_train.features import FeatureClient, load_position
from continugo_train.model import NetworkConfig, PolicyValueNet, cell_ids
from continugo_train.runtime import gpu_library, gpu_root, inference_environment
from continugo_train.train import feature_spec

ROOT = Path(__file__).resolve().parents[1]
INFER_BINARY = Path(os.environ.get("CONTINUGO_INFER_BIN", ROOT / "target/release/infer"))
GPU_READY = (gpu_root() / "nvidia/cudnn/lib/libcudnn.so.8").is_file() and torch.cuda.is_available()


@unittest.skipUnless(
    importlib.util.find_spec("onnxruntime") and importlib.util.find_spec("onnx"),
    "install the inference extra",
)
class NativeInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        # This untrained fixture ranks playable interior cells above board margins,
        # so top-only inference exercises the fine scorer without random rescue.
        torch.manual_seed(34)
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.root = Path(cls.directory.name)
        cls.model = PolicyValueNet(
            NetworkConfig(
                channels=4,
                blocks=1,
                policy_hidden=4,
                value_hidden=4,
                gpool_every=1,
                gpool_channels=2,
            )
        ).eval()
        cls.checkpoint = cls.root / "checkpoint.pt"
        torch.save(
            {
                "config": asdict(cls.model.config),
                "model": cls.model.state_dict(),
                "feature_spec": feature_spec(4),
                "epoch": 1,
            },
            cls.checkpoint,
        )
        cls.bundle = cls.root / "onnx"
        cls.error = export_checkpoint(cls.checkpoint, cls.bundle)
        cls.library = runtime_path()

    def infer(
        self,
        source,
        actions,
        model=None,
        value_only=False,
        device="cpu",
        library=None,
        environment=None,
        extra=(),
    ):
        return run_native(
            [
                str(INFER_BINARY),
                "--model",
                str(model or self.bundle),
                "--ort-library",
                str(library or self.library),
                "--device",
                device,
                "--sgf",
                str(source),
                "--ply",
                "1",
                "--actions",
                ",".join(map(str, actions)),
                *(["--value-only"] if value_only else []),
                *extra,
            ],
            env=environment,
            check=False,
            capture_output=True,
            text=True,
        )

    def test_opt_in_html_replay_preserves_selfplay_sgf_and_supports_arena(self):
        directory = self.root / "nn-view"
        common = [
            "--model",
            str(self.bundle),
            "--engine",
            "neural",
            "--device",
            "cpu",
            "--ort-library",
            str(self.library),
            "--games",
            "1",
            "--sizes",
            "9",
            "--size-weights",
            "uniform",
            "--max-moves",
            "2",
            "--simulations",
            "1",
            "--concurrent-games",
            "1",
        ]
        binary = str(ROOT / "target/release/continugo-train")
        baseline = run_native(
            [binary, *common, "--output", str(directory / "plain")],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(baseline.returncode, 0, baseline.stderr)
        viewed = run_native(
            [
                binary,
                *common,
                "--output",
                str(directory / "viewed"),
                "--nn-html",
                "--nn-checkpoint",
                str(self.checkpoint),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(viewed.returncode, 0, viewed.stderr)
        self.assertEqual(
            next((directory / "plain").glob("*.sgf")).read_bytes(),
            next((directory / "viewed").glob("*.sgf")).read_bytes(),
        )
        self.assertEqual(len(list((directory / "viewed").glob("*.nn.html"))), 1)
        arena = run_native(
            [
                str(ROOT / "target/release/arena"),
                "--candidate",
                str(self.bundle),
                "--incumbent",
                str(self.bundle),
                "--device",
                "cpu",
                "--ort-library",
                str(self.library),
                "--games",
                "2",
                "--sizes",
                "9",
                "--size-weights",
                "uniform",
                "--max-moves",
                "2",
                "--simulations",
                "1",
                "--nn-html",
                "--nn-checkpoint",
                str(self.checkpoint),
                "--nn-opponent-checkpoint",
                str(self.checkpoint),
                "--output",
                str(directory / "arena"),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(arena.returncode, 0, arena.stderr)
        self.assertEqual(len(list((directory / "arena").glob("*.nn.html"))), 2)

    def test_cached_parallel_queries_match_uncached_serial_results(self):
        source = self.root / "cache.sgf"
        source.write_text(SGF)
        common = ["--iterations", "3"]
        actions = [0, 200200, 500500, 500501, 65535, 65536, 900900, 1000000]
        serial = self.infer(
            source, actions, extra=[*common, "--feature-threads", "1", "--cache-bytes", "0"]
        )
        cached = self.infer(
            source, actions, extra=[*common, "--feature-threads", "4", "--cache-bytes", "1073741824"]
        )
        self.assertEqual(serial.returncode, 0, serial.stderr)
        self.assertEqual(cached.returncode, 0, cached.stderr)
        self.assertEqual(json.loads(serial.stdout), json.loads(cached.stdout))
        self.assertIn("encoder_positions: 3", serial.stderr)
        self.assertIn("cache_hits: 0", serial.stderr)
        self.assertIn("encoder_positions: 1", cached.stderr)
        self.assertIn("cache_hits: 2", cached.stderr)
        self.assertIn("cache_misses: 1", cached.stderr)
        value = self.infer(
            source, actions, value_only=True, extra=[*common, "--cache-bytes", "1073741824"]
        )
        self.assertEqual(value.returncode, 0, value.stderr)
        self.assertIn("encoder_positions: 1", value.stderr)
        self.assertIn("cache_hits: 2", value.stderr)
        self.assertAlmostEqual(
            json.loads(value.stdout)["value"], json.loads(cached.stdout)["value"], places=7
        )

    def test_structured_profile_excludes_warmup_and_preserves_outputs(self):
        source = self.root / "profile.sgf"
        source.write_text(SGF)
        for value_only in (False, True):
            result = self.infer(
                source,
                [1000000],
                value_only=value_only,
                extra=[
                    "--profile-json",
                    "--cache-bytes",
                    "0",
                    "--warmup",
                    "1",
                    "--iterations",
                    "2",
                ],
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["iterations"], 2)
            self.assertGreater(report["seconds"], 0)
            self.assertEqual(report["stats"]["encoder_positions"], 2)
            self.assertEqual(report["stats"]["value_calls" if value_only else "calls"], 2)
            self.assertEqual(report["stats"]["cache_hits"], 0)
            stages = report["stats"]["coarse_stages"]
            self.assertEqual(stages["positions"], 2)
            self.assertEqual(stages["preparation"]["calls"], 2)
            self.assertNotIn("group_construction", stages)
            self.assertNotIn("spans_and_capturability", stages)
            self.assertEqual(stages["liberty_spans"]["calls"], stages["groups"])
            self.assertEqual(stages["capturability"]["calls"], 0)
            self.assertEqual(stages["liberty_area"]["calls"], stages["groups"])
            if value_only:
                self.assertEqual(report["stats"]["scorer_batches"], 0)
            plain = self.infer(source, [1000000], value_only=value_only)
            for key in ("iterations", "seconds", "stats"):
                report.pop(key)
            self.assertEqual(report, json.loads(plain.stdout))
            cached = self.infer(
                source,
                [1000000],
                value_only=value_only,
                extra=[
                    "--profile-json",
                    "--cache-bytes",
                    "1073741824",
                    "--warmup",
                    "1",
                    "--iterations",
                    "2",
                ],
            )
            self.assertEqual(cached.returncode, 0, cached.stderr)
            stats = json.loads(cached.stdout)["stats"]
            self.assertEqual(stats["cache_hits"], 2)
            self.assertEqual(stats["coarse_stages"]["positions"], 0)
            self.assertEqual(stats["coarse_seconds"], 0)

    def test_geometry_is_default_with_explicit_complete_cell_reference(self):
        source = self.root / "geometry-default.sgf"
        source.write_text(SGF)
        flags = ["--profile-json", "--feature-threads", "1", "--cache-bytes", "0"]
        plain = self.infer(source, [1000000], extra=flags)
        explicit = self.infer(source, [1000000], extra=[*flags, "--geometry-budget", "16"])
        complete = self.infer(source, [1000000], extra=[*flags, "--complete-cells"])
        for result in (plain, explicit, complete):
            self.assertEqual(result.returncode, 0, result.stderr)
        a, b, full = [json.loads(result.stdout) for result in (plain, explicit, complete)]
        self.assertEqual(a["proposal_policy"], "geometry-v2-frontier")
        self.assertEqual(a["geometry_budget"], 16)
        self.assertEqual(a["logits"], b["logits"])
        self.assertEqual(a["cells"], b["cells"])
        self.assertEqual(a["stats"]["exact_coordinates"], b["stats"]["exact_coordinates"])
        self.assertLess(a["stats"]["exact_coordinates"], full["stats"]["exact_coordinates"] / 2)
        self.assertEqual(full["proposal_policy"], "complete-cells-v1")
        self.assertNotIn("geometry_budget", full)
        self.assertEqual(a["logits"], full["logits"])  # global pass mass is unchanged
        self.assertEqual(a["value"], full["value"])
        self.assertEqual(a["score"], full["score"])
        for report in (a, b, full):
            self.assertAlmostEqual(report["policy_mass"], 1.0, places=5)
        conflict = self.infer(
            source, [1000000], extra=["--complete-cells", "--geometry-budget", "8"]
        )
        self.assertNotEqual(conflict.returncode, 0)

    def test_complete_cell_native_outputs_match_torch_across_sizes(self):
        self.assertLess(self.error, 1e-5)
        for size in [9, 13, 19]:
            source = self.root / f"size-{size}.sgf"
            source.write_text(SGF.replace("SZ[13]", f"SZ[{size}]").replace("RE[B+169.0]", ""))
            geometry = load_position(source, 1, actions=[500500])
            preview = self.infer(source, [1000000], extra=["--complete-cells"])
            self.assertEqual(preview.returncode, 0, preview.stderr)
            selected = json.loads(preview.stdout)["cells"]
            self.assertTrue(selected)
            actions = [
                0,
                999999,
                200200,
                200200 + geometry.diameter,
                200200 + geometry.diameter - 1,
                500500,
                500501,
                65535,
                65536,
                900900,
                1000000,
            ]
            # Complete cells give the same exact local denominators as a
            # full-domain oracle, without a million post-move area integrations.
            # Include probe cells too, so unavailable coordinates are checked.
            cells = set(selected) | set(
                cell_ids(torch.tensor(actions[:-1]), geometry.resolution).tolist()
            )
            with FeatureClient() as client:
                sample = client.load(source, 1, cells=sorted(cells))
            owners = cell_ids(sample.actions, sample.resolution)
            columns = {int(action): i for i, action in enumerate(sample.actions)}
            for cell in selected:
                legal = sample.actions[(owners == cell) & sample.legal]
                self.assertGreater(legal.numel(), 0)
                actions += legal[[0, legal.numel() // 2, -1]].tolist()
            with torch.inference_mode():
                logits, value = self.model(*sample.network_inputs())
                spatial, pass_logit, _, score, stdev = self.model.encode_search(sample.coarse[None])
                coarse_logp = self.model.coarse_logits(spatial, pass_logit).log_softmax(dim=1)
                # Native inference preserves the global placement/pass strata,
                # then conditions only the placement distribution on legal cells.
                placement_shift = coarse_logp[0, :-1].logsumexp(0) - coarse_logp[
                    0, selected
                ].logsumexp(0)
            native = self.infer(source, actions, extra=["--complete-cells"])
            self.assertEqual(native.returncode, 0, native.stderr)
            result = json.loads(native.stdout)
            self.assertEqual(result["cells"], selected)
            self.assertAlmostEqual(result["policy_mass"], 1.0, places=5)
            self.assertAlmostEqual(
                result["logits"][actions.index(1000000)], coarse_logp[0, -1].item(), places=5
            )
            self.assertAlmostEqual(result["value"], value.item(), places=5)
            self.assertAlmostEqual(result["score"], score.item(), places=5)
            self.assertAlmostEqual(result["score_stdev"], stdev.item(), places=5)
            value_only = self.infer(source, actions, value_only=True)
            self.assertEqual(value_only.returncode, 0, value_only.stderr)
            self.assertAlmostEqual(
                json.loads(value_only.stdout)["value"], result["value"], places=7
            )
            self.assertAlmostEqual(
                json.loads(value_only.stdout)["score"], result["score"], places=7
            )
            self.assertAlmostEqual(
                json.loads(value_only.stdout)["score_stdev"], result["score_stdev"], places=7
            )
            self.assertIn("calls: 0, value_calls: 1", value_only.stderr)
            for action, actual in zip(actions, result["logits"], strict=True):
                column = len(sample.actions) if action == 1000000 else columns[action]
                expected = logits[0, column].item()
                if action < 1000000:
                    expected += placement_shift.item()
                cell = (
                    cell_ids(torch.tensor(action), sample.resolution).item()
                    if action < 1000000
                    else None
                )
                if not np.isfinite(expected) or (action < 1000000 and cell not in selected):
                    self.assertIsNone(actual)
                else:
                    self.assertIsNotNone(actual)
                    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
            self.assertLess(int(re.search(r"exact_coordinates: (\d+)", native.stderr)[1]), 50000)

    def test_legacy_exports_keep_original_twelve_plane_inputs(self):
        source = self.root / "legacy-schema.sgf"
        source.write_text(SGF)
        torch.manual_seed(24)
        model = PolicyValueNet(replace(self.model.config, input_planes=12, move_features=10, global_inputs=0,
                                       score_distribution="tanh-sigmoid")).eval()
        for schema in (4,):
            checkpoint = self.root / f"schema{schema}.pt"
            torch.save(
                {
                    "config": asdict(model.config),
                    "model": model.state_dict(),
                    "feature_spec": feature_spec(4, schema=schema),
                    "epoch": 1,
                },
                checkpoint,
            )
            bundle = self.root / f"schema{schema}-model"
            export_checkpoint(checkpoint, bundle)
            sample = load_position(source, 1, actions=[500500], feature_schema=schema)
            self.assertEqual(sample.coarse.shape[0], 12)
            with torch.inference_mode():
                _, _, value, score, _ = model.encode_search(sample.coarse[None])
            native = self.infer(source, [500500, 1000000], model=bundle)
            self.assertEqual(native.returncode, 0, native.stderr)
            result = json.loads(native.stdout)
            self.assertEqual(result["proposal_policy"], "complete-cells-v1")
            self.assertNotIn("geometry_budget", result)
            self.assertAlmostEqual(result["value"], value.item(), places=6)
            self.assertAlmostEqual(result["score"], score.item(), places=6)
            # The pipelined worker must also preserve the complete-cell legacy
            # path, not only geometry-based schemas 5/6.
            self.check_batches(model=bundle)

    def test_leaky_value_head_export_matches_native_cpu_and_cuda(self):
        source = self.root / "leaky.sgf"
        source.write_text(SGF)
        model = PolicyValueNet(replace(self.model.config, value_activation="leaky_relu")).eval()
        model.load_state_dict(self.model.state_dict())
        with torch.no_grad():
            model.value_shared[0].weight.fill_(0.001)
            model.value_shared[0].bias.fill_(-1)
            model.value_head[0].weight.fill_(0.1)
            model.value_head[0].bias.zero_()
        checkpoint = self.root / "leaky.pt"
        torch.save(
            {
                "config": asdict(model.config),
                "model": model.state_dict(),
                "feature_spec": feature_spec(4),
                "epoch": 1,
            },
            checkpoint,
        )
        bundle = self.root / "leaky-model"
        self.assertLess(export_checkpoint(checkpoint, bundle), 1e-5)
        sample = load_position(source, 1, actions=[500500])
        with torch.inference_mode():
            outputs = model.encode_search(sample.coarse[None])
            expected = outputs[2].item()
            expected_score = outputs[3].item()
        self.assertLess(expected, -0.01)  # Would be zero with the old ReLU.
        devices = ["cpu", "cuda"] if GPU_READY else ["cpu"]
        for device in devices:
            library, environment = inference_environment(device)
            result = self.infer(
                source,
                [1000000],
                model=bundle,
                value_only=True,
                device=device,
                library=library,
                environment=environment,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertAlmostEqual(json.loads(result.stdout)["value"], expected, places=5)
            self.assertAlmostEqual(json.loads(result.stdout)["score"], expected_score, places=5)

    def test_score_search_diagnostic_is_seeded_and_labels_visits_without_changing_input(self):
        source = self.root / "score-search.sgf"
        source.write_text(SGF)
        before = source.read_bytes()
        for weight in (None, 0, 0.3, 1):
            extra = ["--simulations", "8", "--seed", "73"]
            if weight is not None:
                extra += ["--win-loss-utility-factor", str(1 - weight),
                          "--static-score-utility-factor", str(weight),
                          "--dynamic-score-utility-factor", "0"]
            runs = [self.infer(source, [1000000], extra=extra) for _ in range(2)]
            for result in runs:
                self.assertEqual(result.returncode, 0, result.stderr)
            a, b = [json.loads(result.stdout) for result in runs]
            self.assertEqual(a["visits"], b["visits"])
            self.assertEqual(a["best"], b["best"])
            self.assertEqual(sum(v["visits"] for v in a["visits"]), 8)
            from continugo_train.utility import head_utility, score_center

            self.assertAlmostEqual(
                a["utility"],
                head_utility(a["value"], a["score"], a["score_stdev"], 13, a["search"]),
            )
            self.assertAlmostEqual(
                a["eye_fill_visit_fraction"],
                sum(v["visits"] for v in a["visits"] if v["eye_fill"]) / 8,
            )
            self.assertEqual(a["search"]["static_score_utility_factor"], .1 if weight is None else weight)
            self.assertEqual(a["search"]["dynamic_score_utility_factor"], .3 if weight is None else 0)
            self.assertAlmostEqual(abs(a["score_center_black"]), abs(score_center(a["score"] * 13**2, 13, a["search"])))
            self.assertNotIn("score_weight", a["search"])
        self.assertEqual(source.read_bytes(), before)

    def test_legacy_cell_budgets_are_not_exported_and_runtime_preserves_pass_mass(self):
        source = self.root / "pass-mass.sgf"
        source.write_text(SGF.replace("SZ[13]", "SZ[9]").replace("RE[B+169.0]", ""))
        for top, exploration in [(1, 1), (32, 8)]:
            model = PolicyValueNet(
                NetworkConfig(
                    channels=4,
                    blocks=1,
                    policy_hidden=4,
                    value_hidden=4,
                )
            ).eval()
            for parameter in model.parameters():
                parameter.data.zero_()
            # A simple border-distance policy prefers playable interior cells.
            # Keep residual blocks zero; pass the border sum through the stem/head.
            model.trunk[0].weight.data[0, -4:, 1, 1] = 1
            model.trunk[-2].weight.data.fill_(1)
            model.policy_spatial.weight.data[0, 0, 0, 0] = 1
            model.cell_head[-1].weight.data[0, 0, 0, 0] = 1
            with FeatureClient() as client:
                sample = client.load(source, 1, cells=[])
            with torch.inference_mode():
                spatial, _, *_ = model.encode_training(sample.coarse[None], torch.tensor([sample.komi]))
                cells = model.cell_head(spatial).flatten()
                threshold = cells.topk(32).values[-1].item()
                # Set exactly ten percent global pass before cell pruning.
                model.pass_head.bias.data.fill_(torch.logsumexp(cells, 0).item() - np.log(9))
            checkpoint = self.root / f"mass-{top}.pt"
            torch.save(
                {
                    "config": dict(asdict(model.config), top_cells=top, exploration_cells=exploration),
                    "model": model.state_dict(),
                    "feature_spec": feature_spec(4),
                    "epoch": 1,
                },
                checkpoint,
            )
            bundle = self.root / f"mass-{top}"
            export_checkpoint(checkpoint, bundle)
            # Even re-exporting an old checkpoint strips its search configuration.
            import onnx

            for name in ("encoder.onnx", "policy.onnx"):
                graph = onnx.load(bundle / name)
                metadata = json.loads(next(p.value for p in graph.metadata_props if p.key == "continugo"))
                self.assertNotIn("top_cells", metadata["config"])
                self.assertNotIn("exploration_cells", metadata["config"])
                # Historical bundles remain loadable, but cannot set runtime budgets.
                metadata["config"].update(top_cells=top, exploration_cells=exploration)
                onnx.helper.set_model_props(graph, {"continugo": json.dumps(metadata, sort_keys=True)})
                onnx.save(graph, bundle / name)
            result = self.infer(source, [1000000], model=bundle, extra=["--profile-json"])
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertTrue(report["cells"])
            self.assertEqual(report["stats"]["selected_cells"], 32)
            # Equal-scored interior cells can differ by ONNX accumulation roundoff.
            self.assertTrue(all(cells[c].item() >= threshold - 1e-5 for c in report["cells"]))
            self.assertAlmostEqual(np.exp(report["logits"][0]), 0.1, places=6)
            self.assertAlmostEqual(report["policy_mass"], 1.0, places=6)
            # Size one has no legal placements, even though the coarse head
            # assigns some mass to placements. Fallback must be exactly pass.
            impossible = self.root / "no-placement.sgf"
            impossible.write_text("(;FF[9071]GM[9071]SZ[1];B[])")
            result = self.infer(impossible, [1000000], model=bundle)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["cells"], [])
            self.assertEqual(report["logits"], [0.0])
            self.assertEqual(report["policy_mass"], 1.0)

    def check_search(self, device="cpu", library=None, environment=None):
        output = self.root / f"games-{device}"
        result = run_native(
            [
                str(ROOT / "target/release/continugo-train"),
                "--engine",
                "neural",
                "--model",
                str(self.bundle),
                "--ort-library",
                str(library or self.library),
                "--device",
                device,
                "--sizes",
                "9",
                "--simulations",
                "4",
                "--max-moves",
                "2",
                "--output",
                str(output),
            ],
            env=environment,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("calls: 2, value_calls: 10", result.stderr)
        self.assertIn("requests: 0", result.stderr)  # One actual game bypasses the queue.
        # The chosen first move was already a value-only leaf: its next root
        # reuses that context rather than rebuilding coarse facts/encoding.
        self.assertIn("encoder_positions: 9", result.stderr)
        self.assertIn("cache_hits: 3", result.stderr)
        source = next(output.glob("*.sgf"))
        # Rust replays and validates every move/policy before exposing tensors.
        sample = load_position(source, 0)
        self.assertEqual(sample.visits.sum().item(), 4)
        self.assertIsNone(sample.outcome)
        identity = hashlib.sha256(self.checkpoint.read_bytes()).hexdigest()
        self.assertIn('"model":"' + identity + '"', source.read_text())
        comments = re.findall(r";[BW]\[[^\]]*\]C\[((?:\\.|[^\]\\])*)\]", source.read_text())
        self.assertEqual(len(comments), 2)
        # Add a legal next node so replay can expose the last post-move position.
        continued = self.root / f"annotation-check-{device}.sgf"
        continued.write_text(source.read_text().rstrip().removesuffix(")") + ";B[])")
        board_points = sample.board_size ** 2
        for ply, comment in enumerate(comments, 1):
            annotation = json.loads(comment.replace("\\]", "]").replace("\\\\", "\\"))
            self.assertEqual(list(annotation)[:3], ["win_pct", "score", "policy"])
            estimate = run_native(
                [
                    str(INFER_BINARY),
                    "--model",
                    str(self.bundle),
                    "--sgf",
                    str(continued),
                    "--ply",
                    str(ply),
                    "--device",
                    device,
                    "--ort-library",
                    str(library or self.library),
                    "--value-only",
                ],
                env=environment,
                check=True,
                capture_output=True,
                text=True,
            )
            estimate = json.loads(estimate.stdout)
            self.assertAlmostEqual(annotation["win_pct"], 50 * (1 - estimate["value"]), delta=0.051)
            self.assertAlmostEqual(
                annotation["score"], -estimate["score"] * board_points, delta=0.051
            )
        saved = torch.load(self.checkpoint, weights_only=True)
        from continugo_train.progress import network_name

        self.assertIn(f"PB[neural-{network_name(saved)}]", source.read_text())
        self.assertEqual(len(list(output.iterdir())), 1)  # SGF only, no sidecar.

    def test_native_search_generates_replayable_sparse_visit_targets(self):
        self.check_search()

    def check_batches(self, device="cpu", library=None, environment=None, model=None):
        environment = dict(environment or os.environ)
        environment.update(
            CONTINUGO_TEST_MODEL=str(model or self.bundle),
            CONTINUGO_TEST_DEVICE=device,
            ORT_DYLIB_PATH=str(library or self.library),
        )
        result = run_native(
            [
                "cargo",
                "test",
                "--locked",
                "--release",
                "--test",
                "batching",
                "--",
                "--ignored",
                "--nocapture",
            ],
            check=False,
            cwd=ROOT,
            env=environment,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_native_batched_outputs_and_worker_lifecycle(self):
        self.check_batches()

    def test_selfplay_stop_file_drains_games_and_keeps_a_contiguous_prefix(self):
        import subprocess
        import time

        from continugo_train.selfplay import SelfplayConfig, arguments

        output = self.root / "drained-selfplay"
        stop = self.root / "drained-selfplay.stop"
        stats = self.root / "drained-selfplay.json"
        command = [
            str(ROOT / "target/release/continugo-train"),
            *arguments(SelfplayConfig(policy_search_probability=0.0).native_settings()),
            "--engine", "neural", "--model", str(self.bundle),
            "--ort-library", str(self.library), "--device", "cpu",
            "--games", "1000", "--sizes", "9", "--size-weights", "uniform",
            "--seed", "8120", "--simulations", "2", "--max-moves", "2",
            "--concurrent-games", "4", "--inference-batch-size", "4",
            "--no-feature-cache", "--output", str(output),
            "--stop-file", str(stop), "--stats-json", str(stats),
        ]
        with (self.root / "drained-selfplay.log").open("w") as log:
            process = subprocess.Popen(command, stdout=log, stderr=log)
            try:
                deadline = time.monotonic() + 30
                while not list(output.glob("*.sgf")):
                    self.assertIsNone(process.poll(), "self-play exited before saving a game")
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.002)
                stop.touch()
                self.assertEqual(process.wait(timeout=30), 0)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
        records = sorted(output.glob("*.sgf"))
        self.assertTrue(0 < len(records) < 1000)
        self.assertEqual([int(p.name.split("-")[1]) for p in records], list(range(1, len(records) + 1)))
        summary = json.loads(stats.read_text())
        self.assertEqual(summary["games"], len(records))
        self.assertEqual(summary["requested_games"], 1000)
        self.assertTrue(summary["stopped_early"])
        self.assertEqual(summary["truncated"], len(records) - summary["completed"])

    @unittest.skipUnless(GPU_READY, "requires setup-gpu and an NVIDIA GPU")
    def test_cuda_batched_outputs_and_worker_lifecycle(self):
        library, environment = inference_environment("cuda", gpu_library())
        self.check_batches("cuda", library, environment)

    def test_concurrent_games_keep_stable_seeds_and_replayable_records(self):
        def run(name, concurrency, batch):
            output = self.root / name
            result = run_native(
                [
                    str(ROOT / "target/release/continugo-train"),
                    "--engine",
                    "neural",
                    "--model",
                    str(self.bundle),
                    "--ort-library",
                    str(self.library),
                    "--device",
                    "cpu",
                    "--games",
                    "7",
                    "--sizes",
                    "9,13,19",
                    "--seed",
                    "300",
                    "--simulations",
                    "4",
                    "--max-moves",
                    "3",
                    *(["--concurrent-games", str(concurrency)] if concurrency is not None else []),
                    *(["--inference-batch-size", str(batch)] if batch is not None else []),
                    "--inference-batch-wait-ms",
                    "20",
                    "--output",
                    str(output),
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            files = {path.name: path.read_text() for path in output.glob("*.sgf")}
            self.assertEqual(len(files), 7)
            self.assertEqual(len(list(output.iterdir())), 7)
            return output, files, result.stderr

        _, sequential, _ = run("sequential", 1, 1)
        _, concurrent, _ = run("concurrent-single", 6, 1)
        self.assertEqual(sequential, concurrent)
        output, batched, stats = run("concurrent-batched", 6, 6)
        self.assertEqual(sequential.keys(), batched.keys())
        # Mixed-resolution policy buckets may be singletons, especially when
        # value requests bypass the pipeline on cache hits. Coalescing depends
        # on scheduling; validate the cap, not an incidental minimum occupancy.
        self.assertIn(int(re.search(r"scorer_max_batch: (\d+)", stats)[1]), range(1, 7))
        default_output, default_records, default_stats = run("concurrent-defaults", None, None)
        self.assertEqual(sequential.keys(), default_records.keys())
        self.assertIn("concurrent_games=32 batch_size=32", default_stats)
        self.assertIn(int(re.search(r"scorer_max_batch: (\d+)", default_stats)[1]), range(1, 33))
        for folder, records in ((output, batched), (default_output, default_records)):
            for name in records:
                sample = load_position(folder / name, 0)
                self.assertEqual(sample.visits.sum().item(), 4)
        # Output failure cancels new games but drains in-flight queries and joins.
        failure = run_native(
            [
                str(ROOT / "target/release/continugo-train"),
                "--engine",
                "neural",
                "--model",
                str(self.bundle),
                "--ort-library",
                str(self.library),
                "--device",
                "cpu",
                "--games",
                "7",
                "--sizes",
                "9,13,19",
                "--seed",
                "300",
                "--simulations",
                "1",
                "--max-moves",
                "1",
                "--concurrent-games",
                "4",
                "--output",
                str(output),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertNotEqual(failure.returncode, 0)
        self.assertIn("exists", failure.stderr.lower())

    def test_cuda_request_fails_instead_of_falling_back_on_cpu_runtime(self):
        source = self.root / "no-cuda.sgf"
        source.write_text(SGF)
        result = self.infer(source, [500500], device="cuda")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no CUDA execution provider", result.stderr)

    @unittest.skipUnless(GPU_READY, "requires setup-gpu and an NVIDIA GPU")
    def test_cuda_matches_cpu_and_runs_heavy_operators_on_gpu(self):
        library, environment = inference_environment("cuda", gpu_library())
        for size in [9, 13, 19]:
            source = self.root / f"cuda-{size}.sgf"
            source.write_text(SGF.replace("SZ[13]", f"SZ[{size}]").replace("RE[B+169.0]", ""))
            profile = self.root / f"profile-{size}"
            profile.mkdir()
            env = dict(environment, CONTINUGO_ORT_PROFILE=str(profile))
            actions = [0, 200200, 500500, 500501, 65535, 65536, 900900, 1000000]
            cpu = self.infer(source, actions)
            gpu = self.infer(source, actions, device="cuda", library=library, environment=env)
            self.assertEqual(cpu.returncode, 0, cpu.stderr)
            self.assertEqual(gpu.returncode, 0, gpu.stderr)
            expected, actual = json.loads(cpu.stdout), json.loads(gpu.stdout)
            self.assertEqual(actual["device"], "cuda")
            np.testing.assert_allclose(actual["value"], expected["value"], rtol=1e-4, atol=1e-5)
            for left, right in zip(expected["logits"], actual["logits"], strict=True):
                if left is None:
                    self.assertIsNone(right)
                else:
                    np.testing.assert_allclose(right, left, rtol=1e-4, atol=1e-5)
            value_only = self.infer(
                source,
                actions,
                value_only=True,
                device="cuda",
                library=library,
                environment=environment,
            )
            self.assertEqual(value_only.returncode, 0, value_only.stderr)
            np.testing.assert_allclose(
                json.loads(value_only.stdout)["value"], actual["value"], rtol=1e-5, atol=1e-6
            )
            events = [
                event for path in profile.glob("*.json") for event in json.loads(path.read_text())
            ]
            compute = [
                event["args"]
                for event in events
                if event.get("args", {}).get("provider")
                and event["args"].get("op_name")
                in {"Conv", "FusedConv", "Gemm", "MatMul", "GridSample"}
            ]
            self.assertTrue(compute)
            self.assertTrue(any(event["op_name"] == "GridSample" for event in compute))
            self.assertTrue(
                all(event["provider"] == "CUDAExecutionProvider" for event in compute), compute
            )

    @unittest.skipUnless(GPU_READY, "requires setup-gpu and an NVIDIA GPU")
    def test_cuda_selfplay_records_are_replayable(self):
        library, environment = inference_environment("cuda", gpu_library())
        self.check_search("cuda", library, environment)

    def test_rejects_mixed_or_incompatible_graphs_and_existing_export(self):
        import onnx

        with self.assertRaisesRegex(ValueError, "already exists"):
            export_checkpoint(self.checkpoint, self.bundle)
        bad = self.root / "bad"
        shutil.copytree(self.bundle, bad)
        source = self.root / "diagnostic.sgf"
        source.write_text(SGF)
        graph = onnx.load(bad / "encoder.onnx")
        metadata = json.loads(graph.metadata_props[0].value)
        metadata["feature_spec"]["moves"][0] = "wrong-feature"
        graph.metadata_props[0].value = json.dumps(metadata)
        onnx.save(graph, bad / "encoder.onnx")
        result = self.infer(source, [500500], bad)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("mixed model", result.stderr)
        graph = onnx.load(bad / "policy.onnx")
        graph.metadata_props[0].value = json.dumps(metadata)
        onnx.save(graph, bad / "policy.onnx")
        result = self.infer(source, [500500], bad)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("incompatible feature", result.stderr)
        # Old dense bundles have no cell-policy version: never silently load them.
        metadata["feature_spec"]["moves"][0] = "legal"
        del metadata["feature_spec"]["policy"]
        for name in ["encoder.onnx", "policy.onnx"]:
            graph = onnx.load(bad / name)
            graph.metadata_props[0].value = json.dumps(metadata)
            onnx.save(graph, bad / name)
        result = self.infer(source, [500500], bad)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("retrain/re-export", result.stderr)
        old = torch.load(self.checkpoint, weights_only=True)
        del old["feature_spec"]["policy"]
        checkpoint = self.root / "old-dense.pt"
        torch.save(old, checkpoint)
        with self.assertRaisesRegex(ValueError, "incompatible features"):
            export_checkpoint(checkpoint, self.root / "old-export")


if __name__ == "__main__":
    unittest.main()
