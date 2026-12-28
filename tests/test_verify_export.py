"""Legacy checkpoint search settings are not exported model metadata."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from continugo_train import export, loop


class VerifyExportTests(unittest.TestCase):
    def test_legacy_search_fields_are_ignored_but_model_fields_are_checked(self):
        saved = {
            "epoch": 1,
            "config": {"channels": 64, "top_cells": 32, "exploration_cells": 16},
            "feature_spec": {"schema": 7},
            "model": {},
        }
        metadata = {
            "checkpoint_sha256": "digest",
            "epoch": 1,
            "network_name": "test",
            "progress": {},
            "config": {"channels": 64},
            "feature_spec": {"schema": 7},
        }
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for name in ("encoder.onnx", "policy.onnx"):
                (directory / name).touch()
            graph = SimpleNamespace(metadata_props=[SimpleNamespace(
                key=export.METADATA_KEY, value=json.dumps(metadata)
            )])
            with (
                patch("onnx.load", return_value=graph),
                patch("onnx.checker.check_model"),
                patch.object(loop, "digest", return_value="digest"),
                patch.object(loop, "network_name", return_value="test"),
                patch.object(loop, "checkpoint_progress", return_value={}),
                patch.object(loop.NetworkConfig, "from_checkpoint"),
                patch.object(loop, "PolicyValueNet"),
                patch.object(export, "verify") as verify,
            ):
                loop.verify_export(directory, directory / "checkpoint.pt", saved)
                verify.assert_called_once()
                for key, value in (("config", {"channels": 32}),
                                   ("checkpoint_sha256", "wrong")):
                    with self.subTest(key=key):
                        graph.metadata_props[0].value = json.dumps({**metadata, key: value})
                        with self.assertRaisesRegex(ValueError, "does not match"):
                            loop.verify_export(directory, directory / "checkpoint.pt", saved)
                self.assertEqual(saved["config"]["exploration_cells"], 16)
