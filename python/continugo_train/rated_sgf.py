"""Read recorded rated-game results, without replaying or validating games."""

import re
from pathlib import Path

# Skip property values (including comments) when counting move nodes.
TOKENS = re.compile(r"\[(?:\\.|[^\]\\])*\]|;\s*([BW])(?=\[)", re.DOTALL)


def properties(path):
    # Lazy import avoids the champion table / rating-store import cycle.
    from .champion_wins import root_properties

    return root_properties(Path(path))


def result(root):
    value = root.get("RE", [None])[0]
    return None if value in (None, "", "Void", "?") else value


def outcome(path):
    """Players come from the adopted filename; RE is the recorded outcome."""
    from .rating_store import GAME_NAME

    path = Path(path)
    match = GAME_NAME.fullmatch(path.name)
    if match is None:
        return None  # Native game-* files have not been adopted yet.
    return {"black": match["black"], "white": match["white"], "result": result(properties(path))}


def match_info(path):
    """Minimal arena-adoption metadata; no rules engine, hashes or protocol checks."""
    path = Path(path)
    root = properties(path)
    recorded = result(root)
    return {
        "board_size": int(root["SZ"][0]),
        "result": recorded,
        "moves": sum(token[1] is not None for token in TOKENS.finditer(path.read_text())),
        "completed": recorded is not None,
        "labeled": recorded is not None,
        "black_player": root.get("PB", [None])[0],
        "white_player": root.get("PW", [None])[0],
    }
