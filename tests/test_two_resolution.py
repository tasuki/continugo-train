import importlib.util
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import torch

from continugo_train.export import export_checkpoint
from continugo_train.model import NetworkConfig, PolicyValueNet, WideHalfResolution
from continugo_train.train import feature_spec, parse_args


class TwoResolutionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(73)

    def test_default_matches_h_and_keeps_heads_on_full_grid(self):
        model = PolicyValueNet().eval()
        stage = model.trunk[1]
        self.assertIsInstance(stage, WideHalfResolution)
        self.assertEqual(len(stage.blocks), 7)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1_305_095)
        self.assertEqual(model.global_projection.out_features, 64 + 96)
        for width in (36, 39, 52):
            with self.subTest(width=width), torch.no_grad():
                seen = []
                hooks = [
                    block.register_forward_pre_hook(
                        lambda _, args, seen=seen: seen.append((args[0].shape, args[1].shape))
                    )
                    for block in (stage.r1, *stage.blocks)
                ]
                coarse = torch.randn(2, model.config.input_planes, width, width)
                spatial, passed, _, _, ownership, _ = model.encode_training(
                    coarse, torch.tensor([0.0, 0.1])
                )
                for hook in hooks:
                    hook.remove()
                half = (width + 1) // 2
                self.assertEqual(seen, [((2, 64, width, width), (2, 64, 1, 1))]
                                 + [((2, 96, half, half), (2, 96, 1, 1))] * 7)
                self.assertEqual(spatial.shape, (2, 16, width, width))
                self.assertEqual(ownership.shape, (2, width, width))
                self.assertEqual(model.coarse_logits(spatial, passed).shape, (2, width**2 + 1))

    def test_layout_round_trips_and_missing_field_restores_old_layout(self):
        for half_channels in (0, 96):
            model = PolicyValueNet(NetworkConfig(half_channels=half_channels))
            settings = asdict(model.config)
            if half_channels == 0:
                # Checkpoints predating H had no layout field.
                settings.pop("half_channels")
                self.assertIn("trunk.8.conv2.weight", model.state_dict())
            restored = NetworkConfig.from_checkpoint(settings)
            self.assertEqual(restored, model.config)
            PolicyValueNet(restored).load_state_dict(model.state_dict())
        args = parse_args(["--data", "unused", "--half-channels", "0"])
        self.assertEqual(args.half_channels, 0)
        for invalid in (-1, True):
            with self.assertRaises(ValueError):
                NetworkConfig(half_channels=invalid)

    @unittest.skipUnless(
        importlib.util.find_spec("onnx") and importlib.util.find_spec("onnxruntime"),
        "install the inference extra",
    )
    def test_default_checkpoint_exports_with_dynamic_onnx_parity(self):
        model = PolicyValueNet().eval()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model.pt"
            torch.save({"config": asdict(model.config), "model": model.state_dict(),
                        "feature_spec": feature_spec(4), "epoch": 1}, checkpoint)
            export_checkpoint(checkpoint, root / "onnx")
