"""Observed champion head-to-head wins, independent of fitted rating scales."""

import json
import re
from pathlib import Path
from functools import lru_cache

from .rated_paths import game_paths
from .rating_store import GAME_NAME
from .ratings import _atomic_csv

# Parse root properties only: comments may contain escaped brackets and fake REs.
PROPERTY = re.compile(r"\s*([A-Z]+)((?:\s*\[(?:\\.|[^\]\\])*\])+)", re.DOTALL)
VALUE = re.compile(r"\[((?:\\.|[^\]\\])*)\]", re.DOTALL)


def root_properties(path):
    # Neural move annotations can be megabytes; read only through the root.
    with path.open() as stream:
        text = ""
        while True:
            chunk = stream.read(4096)
            text += chunk
            if not text.startswith("(;"):
                raise ValueError(f"invalid SGF root: {path}")
            position = 2
            properties = {}
            while match := PROPERTY.match(text, position):
                if match[1] in properties:
                    raise ValueError(f"duplicate SGF root property: {path}")
                properties[match[1]] = [re.sub(r"\\(.)", r"\1", value, flags=re.DOTALL)
                                        for value in VALUE.findall(match[2])]
                position = match.end()
            if text[position:].lstrip().startswith((";", ")")):
                break
            if not chunk:
                raise ValueError(f"invalid SGF root properties: {path}")
    return properties


def root_result(path):
    values = root_properties(path).get("RE", [])
    if len(values) > 1:
        raise ValueError(f"invalid SGF result: {path}")
    result = values[0] if values else None
    if result not in (None, "", "0", "Void", "?") and not re.fullmatch(
        r"[BW]\+(?:\d+(?:\.\d+)?|R|Resign|T|Time|F|Forfeit)", result
    ):
        raise ValueError(f"unrecognized SGF result {result!r}: {path}")
    return result


@lru_cache(maxsize=32768)
def _dashboard_properties(path, mtime_ns, ctime_ns, size):
    """Reuse parsed headers, but never trust a changed or replaced SGF."""
    return root_properties(path)


@lru_cache(maxsize=32768)
def _dashboard_moves(path, mtime_ns, ctime_ns, size):
    from .rated_sgf import TOKENS

    return sum(token[1] is not None for token in TOKENS.finditer(path.read_text()))


def _network_sort_key(name):
    parts = re.split(r"([0-9]+)", name)
    parts[1::2] = map(int, parts[1::2])
    return parts, name


def dashboard_data(artifacts_root, sizes=(9, 13, 19), *, family="", lineage="", network="",
                   opponent="", include_games=True):
    """Counts for champions, one family, or a network against all its opponents."""
    from urllib.parse import quote

    root = Path(artifacts_root).resolve()
    stores = sorted(path.parent for path in root.glob("*/champions.json"))
    names = ["random"]
    for store in stores:
        history = json.loads((store / "champions.json").read_text())["history"]
        names.extend(entry["model"] for entry in history if entry["model"] != "random")
    if len(set(names)) != len(names):
        raise ValueError("ambiguous champion names across lineages")
    known = set(names)
    if family or network:
        names = ["random"]
        if lineage:
            stores = [store for store in stores if store.name == lineage]
    def included(name):
        if network:
            return True
        if family:
            return name == "random" or bool(re.fullmatch(re.escape(family) + r"-r\d+", name))
        return name in known

    boards = {size: {"played": set(), "wins": {}, "games": {}, "counts": {}} for size in sizes}
    for store in [*stores, root]:
        for path in game_paths(store):
            match = GAME_NAME.fullmatch(path.name)
            if path.is_symlink() or match is None:
                continue
            black, white = match["black"], match["white"]
            if not included(black) or not included(white) or black == white:
                continue
            if network and network not in (black, white):
                continue
            if opponent and opponent not in (black, white):
                continue
            if family or network:
                known.update((black, white))
            stamp = path.stat()
            properties = _dashboard_properties(path, stamp.st_mtime_ns,
                                               stamp.st_ctime_ns, stamp.st_size)
            size = int(properties.get("SZ", [9])[0])
            if size not in boards:
                if not network:
                    continue
                boards[size] = {"played": set(), "wins": {}, "games": {}, "counts": {}}
            board = boards[size]
            board["played"].update(((black, white), (white, black)))
            result = properties.get("RE", [None])[0]
            if result and result.startswith(("B+", "W+")):
                pair = (black, white) if result.startswith("B+") else (white, black)
                board["wins"][pair] = board["wins"].get(pair, 0) + 1
            pair = tuple(sorted((black, white)))
            board["counts"][pair] = board["counts"].get(pair, 0) + 1
            if not include_games:
                continue
            report = path.with_suffix(".nn.html")
            board["games"].setdefault(pair, []).append({
                "name": path.name, "path": path.relative_to(root.parent).as_posix(),
                "black": black, "white": white, "result": result,
                "moves": _dashboard_moves(path, stamp.st_mtime_ns,
                                          stamp.st_ctime_ns, stamp.st_size),
                "date": path.parent.name,
                "sgf": quote(path.relative_to(root).as_posix(), safe="/"),
                "nn": quote(report.relative_to(root).as_posix(), safe="/")
                if report.is_file() and not report.is_symlink() else None,
            })
    if family or network:
        names += sorted((name for name in known if name != "random" and included(name)),
                        key=_network_sort_key)
    result = []
    for size, board in boards.items():
        active = {name for pair in board["played"] for name in pair}
        players = [name for name in names if name in active]
        indices = {name: i for i, name in enumerate(players)}
        result.append({
            "size": size, "names": players,
            "wins": [[str(board["wins"].get((a, b), 0))
                      if (a, b) in board["played"] else "" for b in players]
                     for a in players],
            "game_counts": {f"{min(indices[a], indices[b])}:{max(indices[a], indices[b])}": count
                            for (a, b), count in board["counts"].items()},
            "games": {f"{min(indices[a], indices[b])}:{max(indices[a], indices[b])}": games
                      for (a, b), games in board["games"].items()} if include_games else {},
        })
    return {"boards": result, "network": network}


def update(artifacts_root):
    """Atomically rebuild from SGFs; blank means no games (or self-pairing).

    Random appears once, first; model labels omit the lineage.
    Draws/truncations count as encounters, but never as wins.
    """
    root = Path(artifacts_root)
    stores = sorted(path.parent for path in root.glob("*/champions.json"))
    random = ("", "random")
    champions = [random]
    for store in stores:
        history = json.loads((store / "champions.json").read_text())["history"]
        champions.extend((store.name, entry["model"]) for entry in history
                         if entry["model"] != "random")
    if len(set(champions)) != len(champions):
        raise ValueError("duplicate champion in promotion history")
    wins, played = {}, set()
    known = set(champions)
    by_name = {}
    for key in champions:
        by_name.setdefault(key[1], []).append(key)

    def identify(store, name):
        if name == "random":
            return random
        local = (store.name, name)
        if local in known:
            return local
        candidates = by_name.get(name, [])
        if len(candidates) > 1:
            raise ValueError(f"ambiguous cross-lineage champion: {name}")
        return candidates[0] if candidates else None

    for store in [*stores, root]:
        for path in game_paths(store):
            match = GAME_NAME.fullmatch(path.name)
            if match is None:
                if path.name.startswith("game-"):
                    continue  # An arena may be writing files not yet adopted as rated evidence.
                raise ValueError(f"unexpected rated SGF path: {path}")
            black, white = [identify(store, match[color]) for color in ("black", "white")]
            if black not in known or white not in known:
                continue
            result = root_result(path)
            played.update(((black, white), (white, black)))
            if result and result.startswith(("B+", "W+")):
                pair = (black, white) if result.startswith("B+") else (white, black)
                wins[pair] = wins.get(pair, 0) + 1
    labels = {key: key[1] for key in champions}
    columns = ["champion", *(labels[key] for key in champions)]
    rows = [
        {"champion": labels[row], **{
            labels[col]: wins.get((row, col), 0) if row != col and (row, col) in played else ""
            for col in champions
        }}
        for row in champions
    ]
    output = root / "champion-wins.csv"
    _atomic_csv(output, columns, rows)
    return output
