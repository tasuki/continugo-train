"""Search utility for diagnostics; native search is authoritative.

The legacy linear helper remains solely for inspecting older recorded games.
"""

import math

SCORE_LINEAR_POINTS = 100.0
UTILITY_DEFAULTS = {
    "win_loss_utility_factor": 1.0,
    "static_score_utility_factor": 0.1,
    "dynamic_score_utility_factor": 0.3,
    "dynamic_score_center_zero_weight": 0.2,
    "dynamic_score_center_scale": 0.75,
}
_NORMAL_WEIGHTS = [math.exp(-0.5 * (i / 10) ** 2) for i in range(1, 51)]
_NORMAL_TOTAL = 1 + 2 * sum(_NORMAL_WEIGHTS)


def score_utility(mean: float, stdev: float, board_size: int) -> float:
    """Historical linear score utility; not the current search objective."""
    return mean * board_size**2 / SCORE_LINEAR_POINTS


def score_center(root_points, board_size, settings=None):
    cfg = UTILITY_DEFAULTS | (settings or {})
    cap = cfg["dynamic_score_center_scale"] * board_size
    return root_points - max(-cap, min(cap, root_points * cfg["dynamic_score_center_zero_weight"]))


def expected_score_value(mean, stdev, center, width):
    def curve(points):
        return 2 / math.pi * math.atan((points - center) / width)

    if stdev == 0:
        return curve(mean)
    total = curve(mean)
    for i, weight in enumerate(_NORMAL_WEIGHTS, 1):
        delta = stdev * (i / 10)
        total += weight * (curve(mean + delta) + curve(mean - delta))
    return total / _NORMAL_TOTAL


def bounded_utility(value, mean, stdev, board_size, *, center_points, settings=None):
    """Center and score in the same player's perspective; scores area-normalized."""
    cfg = UTILITY_DEFAULTS | (settings or {})
    area = board_size**2
    return (
        cfg["win_loss_utility_factor"] * value
        + cfg["static_score_utility_factor"]
        * expected_score_value(mean * area, stdev * area, 0, 2 * board_size)
        + cfg["dynamic_score_utility_factor"]
        * expected_score_value(mean * area, stdev * area, center_points,
                               cfg["dynamic_score_center_scale"] * board_size)
    )


def head_utility(value, mean, stdev, board_size, settings=None):
    """Replay head diagnostic, centered at this queried position's own prediction.

    This is not a reconstruction of any historical MCTS root center or backup.
    Recorded legacy score_weight metadata retains its historical interpretation.
    """
    settings = settings or {}
    if "score_weight" in settings and "static_score_utility_factor" not in settings:
        weight = settings["score_weight"]
        return (1 - weight) * value + weight * score_utility(mean, stdev, board_size)
    center = score_center(mean * board_size**2, board_size, settings)
    return bounded_utility(value, mean, stdev, board_size, center_points=center, settings=settings)
