"""Fresh evaluation heads widen without changing checkpoint architectures."""

import unittest
from dataclasses import asdict

from continugo_train.model import NetworkConfig, PolicyValueNet


class ValueHeadDefaultTests(unittest.TestCase):
    def test_fresh_network_uses_wider_evaluation_branch(self):
        config = NetworkConfig()
        self.assertEqual(config.value_channels, 32)
        self.assertEqual(config.value_hidden, 64)
        self.assertEqual(config.policy_hidden, 16)
        model = PolicyValueNet(config)
        self.assertEqual(model.value_spatial[0].out_channels, 32)
        self.assertEqual(model.value_shared[0].in_features, 96)
        self.assertEqual(model.value_shared[0].out_features, 64)

    def test_cell_budgets_are_search_settings_not_network_config(self):
        settings = asdict(NetworkConfig())
        self.assertNotIn("top_cells", settings)
        self.assertNotIn("exploration_cells", settings)
        restored = NetworkConfig.from_checkpoint(dict(settings, top_cells=7, exploration_cells=9))
        self.assertEqual(restored, NetworkConfig())

    def test_checkpoint_retains_explicit_small_heads(self):
        config = NetworkConfig(value_channels=16, value_hidden=32)
        restored = NetworkConfig.from_checkpoint(asdict(config))
        self.assertEqual(restored, config)
        model = PolicyValueNet(config)
        loaded = PolicyValueNet(restored)
        loaded.load_state_dict(model.state_dict(), strict=True)
        self.assertEqual(loaded.value_spatial[0].out_channels, 16)
        self.assertEqual(loaded.value_shared[0].out_features, 32)


if __name__ == "__main__":
    unittest.main()
