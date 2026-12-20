import unittest
from dataclasses import asdict
from unittest.mock import patch

from continugo_train import runtime
from continugo_train.evaluation import EvaluationConfig
from continugo_train.loop import LoopConfig
from continugo_train.selfplay import SelfplayConfig, diagnostic_settings


class SelfplayConfigTests(unittest.TestCase):
    def test_selfplay_uses_the_same_settings_inside_and_outside_the_loop(self):
        base, training = SelfplayConfig(), LoopConfig()
        for key in base.__dataclass_fields__:
            self.assertEqual(getattr(training, key), getattr(base, key), key)

    def test_default_cache_budget_is_twenty_gib(self):
        for config in (SelfplayConfig(), LoopConfig(), EvaluationConfig()):
            with self.subTest(config=type(config).__name__):
                self.assertEqual(config.cache_bytes, 5 * 1024**3)

    def test_launchers_use_workflow_settings(self):
        for command, config, settings in (
            ("selfplay", LoopConfig(), LoopConfig().native_settings()),
            ("arena", EvaluationConfig(), EvaluationConfig().arena_settings()),
        ):
            with self.subTest(command=command), patch.object(
                runtime, "inference_environment", return_value=(None, {}),
            ), patch.object(runtime.os, "execvpe") as execute:
                runtime.main([command, "--device", "cpu", "--output", "unused"])
                argv = execute.call_args.args[1]
                for name, value in settings.items():
                    self.assertEqual(argv[argv.index("--" + name.replace("_", "-")) + 1], str(value))
                self.assertEqual(config.widening, SelfplayConfig.widening)
                self.assertEqual(config.independent_exploration, 0.1)

    def test_search_tiers_and_evaluation_are_separate(self):
        config = SelfplayConfig()
        self.assertEqual((config.top_cells, config.exploration_cells), (32, 0))
        self.assertEqual((config.independent_exploration, config.chosen_move_temperature_early,
                          config.chosen_move_temperature), (0.1, 0.5, 0.1))
        policy = config.policy_search()
        self.assertEqual((policy["top_cells"], policy["exploration_cells"]), (32, 16))
        self.assertEqual((policy["independent_exploration"], policy["chosen_move_temperature_early"],
                          policy["chosen_move_temperature"]), (0.25, 0.75, 0.15))
        self.assertEqual(policy["chosen_move_temperature_halflife"], 19.0)
        evaluation = EvaluationConfig().arena_settings()
        self.assertEqual(evaluation["independent_exploration"], 0.1)
        self.assertEqual(diagnostic_settings()["independent_exploration"], 0.1)
        self.assertNotIn("top_cells", evaluation)
        self.assertNotIn("exploration_cells", evaluation)
        self.assertFalse(any(k.startswith("policy_") for k in evaluation))

    def test_recorded_settings_win_over_defaults(self):
        frozen = asdict(EvaluationConfig(gate_simulations=91, gate_max_moves=611, komi=-2.5))
        self.assertEqual(asdict(EvaluationConfig.from_config(frozen)), frozen)
