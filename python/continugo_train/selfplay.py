"""Workflow playing defaults, including the native shared utility defaults.

Historical search-effort settings remain explicit native worker arguments.
"""

from dataclasses import dataclass

from .sampling import DEFAULT_SIZE_WEIGHTS, DEFAULT_SIZES

DEFAULT_TOP_CELLS = 32
DEFAULT_EXPLORATION_CELLS = 0
POLICY_EXPLORATION_CELLS = 16


@dataclass(frozen=True)
class SelfplayConfig:
    simulations: int = 100
    cpuct: float = 1.5
    widening: float = 3.0
    widening_exponent: float = 0.5
    proposal_attempts: int = 128
    independent_exploration: float = 0.10
    top_cells: int | None = DEFAULT_TOP_CELLS
    exploration_cells: int | None = DEFAULT_EXPLORATION_CELLS
    win_loss_utility_factor: float = 1.0
    static_score_utility_factor: float = 0.1
    dynamic_score_utility_factor: float = 0.3
    dynamic_score_center_zero_weight: float = 0.2
    dynamic_score_center_scale: float = 0.75
    useless_move_penalty_points: float = 5.0
    chosen_move_temperature_early: float = 0.50
    chosen_move_temperature: float = 0.10
    chosen_move_temperature_halflife: float = 19.0
    max_moves: int = 1024
    komi: float = 7.0
    komi_stddev: float = 2.0
    policy_simulations: int = 500
    policy_search_probability: float = 0.25
    policy_independent_exploration: float | None = 0.25
    policy_top_cells: int | None = DEFAULT_TOP_CELLS
    policy_exploration_cells: int | None = POLICY_EXPLORATION_CELLS
    policy_chosen_move_temperature_early: float | None = 0.75
    policy_chosen_move_temperature: float | None = 0.15
    policy_chosen_move_temperature_halflife: float | None = 19.0
    concurrent_games: int = 32
    inference_batch_size: int = 32
    inference_batch_wait_ms: int = 2
    inference_threads: int = 1
    feature_threads: int = 6
    cache_bytes: int = 10 * 1024**3

    def search(self):
        return {name: getattr(self, name) for name in (
            "simulations", "cpuct", "widening", "widening_exponent", "proposal_attempts",
            "independent_exploration", "top_cells", "exploration_cells",
            "win_loss_utility_factor", "static_score_utility_factor", "dynamic_score_utility_factor",
            "dynamic_score_center_zero_weight", "dynamic_score_center_scale",
            "useless_move_penalty_points", "chosen_move_temperature_early",
            "chosen_move_temperature", "chosen_move_temperature_halflife",
        ) if getattr(self, name) is not None}

    def policy_settings(self):
        return {name: getattr(self, name) for name in (
            "policy_simulations", "policy_search_probability", "policy_independent_exploration",
            "policy_top_cells", "policy_exploration_cells", "policy_chosen_move_temperature_early",
            "policy_chosen_move_temperature", "policy_chosen_move_temperature_halflife",
        ) if getattr(self, name) is not None}

    def policy_search(self):
        if not self.policy_search_probability:
            return None
        return {
            "simulations": self.policy_simulations,
            "probability": self.policy_search_probability,
            **{name.removeprefix("policy_"): value for name, value in self.policy_settings().items()
               if name not in {"policy_simulations", "policy_search_probability"}},
        }

    def inference(self):
        return {name: getattr(self, name) for name in (
            "concurrent_games", "inference_batch_size", "inference_batch_wait_ms",
            "inference_threads", "feature_threads", "cache_bytes",
        )}

    def native_settings(self, *, neural=True):
        settings = {name: getattr(self, name) for name in SelfplayConfig.__dataclass_fields__}
        settings.update(sizes=",".join(map(str, DEFAULT_SIZES)), size_weights=DEFAULT_SIZE_WEIGHTS)
        if not neural:
            settings["concurrent_games"] = 1
        return settings

    def evaluation_search(self):
        return {k: v for k, v in SelfplayConfig.search(self).items()
                if not k.startswith("chosen_move_") and k not in {"top_cells", "exploration_cells"}}


def diagnostic_settings():
    config = SelfplayConfig(independent_exploration=0.5)
    return {k: v for k, v in config.evaluation_search().items() if k != "simulations"} | {
        "threads": config.inference_threads,
        "feature_threads": config.feature_threads,
        "cache_bytes": config.cache_bytes,
    }


def arguments(settings):
    return [arg for key, value in settings.items() if value is not None
            for arg in ("--" + key.replace("_", "-"), str(value))]
