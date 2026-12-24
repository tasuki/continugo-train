"""Report rendering is compact, noninteractive where requested, and cache preserving."""
import base64
import hashlib
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from continugo_train.empty_board import policy_value, policy_value_data, timeline


class EmptyBoardTests(unittest.TestCase):
    def test_timeline_is_only_static_contact_sheets(self):
        rows = {lineage: [{"id": "model", "board_size": 9, "pass": .1,
                           "shared_src": "data:image/png;base64,HIGHLEGENDSHEETS"}]
                for lineage in ("older", "newer")}
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(timeline, "HERE", Path(directory)):
                timeline.build_html(rows, .9)
            page = (Path(directory) / "policy-timeline.html").read_text()
        self.assertEqual(page.count("<figure>"), len(rows))
        self.assertEqual(page.count('src="data:image/png;base64,HIGHLEGENDSHEETS"'), len(rows))
        self.assertNotIn("onclick", page)
        self.assertNotIn("<script", page)
        self.assertNotIn("Playback", page)
        self.assertNotIn("slider", page)
        self.assertIn("shared across all snapshots", page)

    def test_policy_publish_only_builds_a_small_index_and_preserves_images_and_scales(self):
        child = {"xy": [500, 500], "black_value": .25,
                 "black_win_probability": .625, "black_score_points": 2.5}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "artifacts/empty-board"
            models = []
            for round_number in (5, 10):
                name = f"cg1-r{round_number:04d}"
                path = root / f"artifacts/lineage/models/cg1/r{round_number:04d}/checkpoint.pt"
                path.parent.mkdir(parents=True)
                path.write_bytes(b"checkpoint")
                models.append((path, {"family": "cg1", "round": round_number}, name, None))
            checkpoint, _, name, _ = models[0]
            checksum = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            raw = {"id": name, "identity": policy_value.identity(checksum, 9),
                   "resolution": 2, "checkpoint": str(checkpoint.relative_to(root)), "root_black_value": .2,
                   "policy": [.1, .2, .3, .3, .1],
                   "children": [child, None, child, child, child]}
            cache = output / f"policy-value-cache/{name}-size9.json"
            cache.parent.mkdir(parents=True)
            cache.write_text(json.dumps(raw))
            with patch.multiple(policy_value, HERE=output, ROOT=root), \
                 patch.object(policy_value, "selected_models", return_value=models), \
                 patch.object(policy_value, "load_checkpoint", side_effect=AssertionError("loaded model")), \
                 patch.object(policy_value, "FeaturePool", side_effect=AssertionError("started feature server")), \
                 patch.object(policy_value, "heatmap", wraps=policy_value.heatmap) as render:
                policy_value.main(publish_only=True)
            index = policy_value_data.catalog(root, lineage="lineage", family="cg1")
            self.assertEqual([model["sizes"] for model in index["models"]], [[9], []])
            self.assertNotIn("_image", json.dumps(index))
            record = policy_value_data.panels(root, name)["panels"][9]
            self.assertEqual(policy_value_data.panels(root, "cg1-r0010"), {"panels": {}})
            self.assertFalse((output / "policy-value.html").exists())
            self.assertFalse((output / "policy-value.json").exists())
            self.assertEqual(cache.read_text(), json.dumps(raw))
        policy_calls = [c for c in render.call_args_list if c.args[0] == "Raw coarse policy"]
        self.assertEqual(len(policy_calls), 1)
        self.assertEqual(policy_calls[0].kwargs["limits"], (0, .15))
        score_call = next(c for c in render.call_args_list if c.args[0] == "Black child score")
        self.assertEqual(score_call.kwargs["limits"], (-20, 20))
        np.testing.assert_allclose(score_call.args[1], [[2.5, np.nan], [2.5, 2.5]])
        self.assertNotIn("policy", record)
        self.assertNotIn("children", record)
        self.assertEqual(record["policy_max"], .3)
        for kind in ("policy", "value", "score"):
            self.assertTrue(record[kind + "_image"].startswith("data:image/png;base64,"))
        scales = index["scales"]
        self.assertEqual(scales["policy_max"], .15)
        image = np.asarray(Image.open(io.BytesIO(base64.b64decode(scales["policy"].split(",")[1]))))
        # A tick at log1p(1000*f)/log(1001) must have the map color for f*max.
        for fraction in (.01, .1, 1):
            column = round(np.log1p(1000 * fraction) / np.log(1001) * 511)
            expected = policy_value.heatmap("tick", [[fraction]], limits=(0, 1), log=True)["src"]
            pixel = np.asarray(Image.open(io.BytesIO(base64.b64decode(expected.split(",")[1]))))[0, 0]
            np.testing.assert_allclose(image[0, column], pixel, atol=1)

    def test_timeline_reuses_unchanged_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoint.pt"
            checkpoint.write_bytes(b"unchanged checkpoint")
            record = {"id": "model", "checkpoint": checkpoint.name, "board_size": 9,
                      "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                      "probabilities": [[.25]], "max": .25,
                      "shared_src": "shared", "local_src": "local"}
            previous = {"komi": 0, "player": "Black", "global_max": .25,
                        "lineages": {"lineage": [record]}}
            (root / "data.json").write_text(json.dumps(previous))
            meta = {"network_name": "model", "source": {}, "progress": {}}
            with patch.multiple(timeline, HERE=root, ROOT=root), \
                 patch.object(timeline, "lineage_stores", return_value=[root / "artifacts/lineage"]), \
                 patch.object(timeline, "records", return_value=[
                     (root / "metadata.json", meta, "model", "promotion", 9)]), \
                 patch.object(timeline, "FeatureClient", side_effect=AssertionError("started server")), \
                 patch.object(timeline, "load_checkpoint", side_effect=AssertionError("reevaluated")), \
                 patch.object(timeline, "heatmap", side_effect=AssertionError("recolored")), \
                 patch.object(timeline, "build_html"):
                timeline.main()
            result = json.loads((root / "data.json").read_text())["lineages"]["lineage"][0]
            self.assertEqual(result["promoted_at"], "promotion")
            self.assertEqual(result["probabilities"], [[.25]])
            self.assertFalse((root / "overview.png").exists())
            self.assertFalse((root / "overview.sha256").exists())

    def test_policy_cache_is_published_without_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoint.pt"
            checkpoint.write_bytes(b"model")
            checksum = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            cache = root / "policy-value-cache/model-size9.json"
            cache.parent.mkdir()
            result = {"id": "model", "identity": policy_value.identity(checksum, 9)}
            cache.write_text(json.dumps(result))
            with patch.multiple(policy_value, HERE=root, BOARD_SIZES=(9,)), \
                 patch.object(policy_value, "selected_models", return_value=[
                     (checkpoint, {}, "model", None)]), \
                 patch.object(policy_value, "evaluate", side_effect=AssertionError("reevaluated")), \
                 patch.object(policy_value, "FeaturePool", side_effect=AssertionError("started server")), \
                 patch.object(policy_value, "load_checkpoint", side_effect=AssertionError("loaded model")), \
                 patch.object(policy_value, "publish_dashboard") as build:
                policy_value.main()
            build.assert_called_once()
            self.assertEqual(cache.read_text(), json.dumps(result))

    def test_rendered_panels_reused_and_invalidated(self):
        child = {"xy": None, "black_value": .2, "black_score_points": 2.5}
        raw = {"id": "model", "identity": policy_value.identity("hash", 9),
               "resolution": 1, "checkpoint": "model.pt", "root_black_value": .1,
               "policy": [.8, .2], "children": [child, child]}
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(policy_value, "HERE", Path(directory)):
            memo = {}
            first = policy_value.rendered_panel(raw, memo)
            with patch.object(policy_value, "heatmap", side_effect=AssertionError("recolored")):
                self.assertEqual(policy_value.rendered_panel(raw, memo), first)
                self.assertEqual(policy_value.rendered_panel(raw, {}), first)
            raw["identity"] = policy_value.identity("different-hash", 9)
            with patch.object(policy_value, "heatmap", wraps=policy_value.heatmap) as render:
                policy_value.rendered_panel(raw, memo)
            self.assertEqual(render.call_count, 3)
            with patch.object(policy_value, "RENDER_VERSION", 999), \
                 patch.object(policy_value, "heatmap", wraps=policy_value.heatmap) as render:
                policy_value.rendered_panel(raw, {})
            self.assertEqual(render.call_count, 3)

    def test_feature_pool_is_parallel_ordered_and_closes_clients(self):
        barrier = threading.Barrier(2)
        clients = []
        class Client:
            def __init__(self):
                self.busy = threading.Lock()
                self.first = True
                self.closed = False
                clients.append(self)

            def __enter__(self):
                return self

            def __exit__(self, *_):
                self.closed = True

            def load(self, path, *_args, **_kwargs):
                if not self.busy.acquire(blocking=False):
                    raise AssertionError("concurrent requests on one client")
                try:
                    if self.first:
                        self.first = False
                        barrier.wait(timeout=5)
                    return path
                finally:
                    self.busy.release()

        with patch.object(policy_value, "FeatureClient", Client), policy_value.FeaturePool(2) as pool:
            self.assertEqual(pool.load(list(range(7)), 1), list(range(7)))
            self.assertEqual(pool.load([9], 1), [9])
        self.assertTrue(all(c.closed for c in clients))

    def test_batched_evaluation_preserves_position_order_and_values(self):
        def sample(value, ply):
            return SimpleNamespace(coarse=torch.full((1, 2, 2), float(value)),
                                   player=ply, ply=ply, resolution=2, komi=0.)

        class Network:
            feature_schema = 7
            def __init__(self):
                self.batches = []

            def eval(self):
                return self

            def _encode(self, coarse, komi):
                self.batches.append(len(coarse))
                pooled = coarse[:, :, 0, 0]
                return None, pooled, coarse, torch.zeros(len(coarse)), pooled[:, 0] / 10

            def coarse_logits(self, spatial, pass_logit):
                return torch.zeros(len(spatial), 5)

            def score_head(self, pooled):
                return pooled / 100

        pool = SimpleNamespace(clients=[SimpleNamespace(load=lambda *_a, **_kw: sample(0, 0))])
        pool.load = lambda paths, *_a, **_kw: [
            sample(int(p.stem.split("-")[1]) + 1, 1) for p in paths]
        results = []
        with tempfile.TemporaryDirectory() as directory, \
             patch.multiple(policy_value, HERE=Path(directory), ROOT=Path(directory)):
            for batch_size in (1, 3):
                net = Network()
                result = policy_value.evaluate(Path(directory) / "model.pt", {"source": {}},
                                               "model", 9, model_bundle=(net, 4, "hash"),
                                               feature_pool=pool, batch_size=batch_size)
                self.assertEqual(net.batches, [1, 1, 1, 1, 1, 1] if batch_size == 1 else [1, 3, 2])
                self.assertIsNone(result["children"][-1]["xy"])
                self.assertAlmostEqual(result["children"][-1]["black_value"], -.5)
                self.assertAlmostEqual(result["children"][-1]["black_score_points"], -4.05, places=5)
                results.append(result)
        self.assertEqual(results[0], results[1])

    def test_model_loaded_once_and_raw_summary_not_written_per_grid(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model.pt"
            checkpoint.write_bytes(b"model")
            def evaluate(_checkpoint, _meta, name, size, **kwargs):
                self.assertEqual(kwargs["model_bundle"], "bundle")
                return {"id": name, "identity": policy_value.identity("hash", size)}
            with patch.multiple(policy_value, HERE=root, BOARD_SIZES=(9, 11, 13)), \
                 patch.object(policy_value, "selected_models", return_value=[
                     (checkpoint, {}, "model", None)]), \
                 patch.object(policy_value, "FeaturePool"), \
                 patch.object(policy_value, "load_checkpoint", return_value="bundle") as load, \
                 patch.object(policy_value, "evaluate", side_effect=evaluate) as infer, \
                 patch.object(policy_value, "publish_dashboard") as build, \
                 patch.object(policy_value, "atomic_text", wraps=policy_value.atomic_text) as write:
                policy_value.main()
            load.assert_called_once_with(checkpoint)
            self.assertEqual(infer.call_count, 3)
            self.assertEqual(build.call_count, 4)
            self.assertEqual(write.call_count, 2)  # Initial and final, not every grid.
            self.assertEqual(len(json.loads((root / "policy-value.json").read_text())), 3)

    def test_every_fifth_round_and_rated_models_in_family_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "artifacts/20261122"
            # Deliberately create checkpoints out of order; cg11 need not be rated.
            for family, number in (("cg14", 10), ("cg11", 15), ("cg11", 6),
                                   ("cg13", 10), ("cg12", 59), ("cg11", 5),
                                   ("cg13", 5), ("cg11", 10), ("cg12", 60), ("cg14", 5), ("cg13", 6)):
                path = store / "models" / family / f"r{number:04d}" / "metadata.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"family": family, "round": number}))
            (store / "networks09.csv").write_text(
                "network,games\ncg13-r0005,10\ncg13-r0010,0\ncg14-r0010,10\n")
            (store / "networks13.csv").write_text("network,games\ncg14-r0005,10\n")
            with patch.object(policy_value, "ROOT", root):
                names = [name for _, _, name, _ in policy_value.selected_models()]
                included = [name for _, _, name, _ in policy_value.selected_models(
                    ["cg13-r0006", "cg11-r0005"])]
                with self.assertRaises(FileNotFoundError):
                    list(policy_value.selected_models(["cg14-r0099"]))
                with self.assertRaises(ValueError):
                    list(policy_value.selected_models(["../not-a-model"]))
        self.assertEqual(included, ["cg11-r0005", "cg11-r0010", "cg11-r0015", "cg12-r0060",
                                    "cg13-r0005", "cg13-r0006", "cg13-r0010", "cg14-r0005", "cg14-r0010"])
        self.assertEqual(names, ["cg11-r0005", "cg11-r0010", "cg11-r0015", "cg12-r0060",
                                 "cg13-r0005", "cg13-r0010", "cg14-r0005", "cg14-r0010"])

    def test_discovery_orders_lineages_and_numeric_families_without_allowlists(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for lineage, family, number in (("lineage10", "cg2", 5),
                                             ("lineage2", "cg10", 10),
                                             ("lineage2", "cg2", 5),
                                             ("lineage2", "cg10", 5)):
                path = root / "artifacts" / lineage / "models" / family / f"r{number:04d}" / "metadata.json"
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps({"family": family, "round": number,
                                            "source": {"run": "run", "iteration": number}}))
            with patch.object(policy_value, "ROOT", root):
                models = list(policy_value.selected_models())
                self.assertEqual([name for _, _, name, _ in models],
                                 ["lineage2/cg2-r0005", "cg10-r0005", "cg10-r0010", "lineage10/cg2-r0005"])
                with self.assertRaisesRegex(ValueError, "ambiguous"):
                    list(policy_value.selected_models(["cg2-r0005"]))
                self.assertEqual(len(list(policy_value.selected_models(["lineage10/cg2-r0005"]))), 4)
            with patch.object(timeline, "ROOT", root), \
                 patch.object(timeline, "source_board_sizes", return_value={5: [15], 10: [9]}):
                self.assertEqual([r[2] for r in timeline.records("lineage2")],
                                 ["cg2-r0005", "cg10-r0005", "cg10-r0010"])
            self.assertEqual([p.name for p in timeline.lineage_stores(root)], ["lineage2", "lineage10"])

    def test_partial_raw_summary_saved_on_interruption(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model.pt"
            checkpoint.write_bytes(b"model")
            record = {"id": "model", "identity": policy_value.identity("hash", 9)}
            with patch.multiple(policy_value, HERE=root, BOARD_SIZES=(9, 11)), \
                 patch.object(policy_value, "selected_models", return_value=[
                     (checkpoint, {}, "model", None)]), \
                 patch.object(policy_value, "FeaturePool"), \
                 patch.object(policy_value, "load_checkpoint"), \
                 patch.object(policy_value, "evaluate", side_effect=[record, KeyboardInterrupt]), \
                 patch.object(policy_value, "publish_dashboard"), \
                 self.assertRaises(KeyboardInterrupt):
                policy_value.main()
            self.assertEqual(json.loads((root / "policy-value.json").read_text()), [record | {"rating": None}])


if __name__ == "__main__":
    unittest.main()
