"""Linear score utility: one unit per 100 board points, without clipping.

Inputs are board-area-normalized. Uncertainty does not affect the expectation
of a linear objective; both search and diagnostics use the mean exactly.
"""

SCORE_LINEAR_POINTS = 100.0


def score_utility(mean: float, stdev: float, board_size: int) -> float:
    return mean * board_size**2 / SCORE_LINEAR_POINTS
