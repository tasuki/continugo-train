"""Read-only self-play browsing, using loop provenance rather than directory guesses."""
import csv
import json
import math
import re
from functools import lru_cache
from pathlib import Path


def identifier(value):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value or ""):
        raise ValueError("Invalid lineage or family")
    return value


@lru_cache(maxsize=8)
def snapshot(path, signature):
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    return state["iterations"]


def campaign_runs(root, lineage):
    """Use prepared launch receipts, not directory names or completed CSV rows."""
    root = Path(root).resolve()
    store = root / "artifacts" / identifier(lineage)
    for receipt in sorted((root / "runs").glob("*/launch.json")):
        try:
            launch = json.loads(receipt.read_text())
            model_store = Path(launch["config"]["model_store"])
            if not model_store.is_absolute():
                model_store = root / model_store
            if model_store.resolve() != store:
                continue
            family = identifier(launch["family"])
            identifier(receipt.parent.name)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if (receipt.parent / "loop/loop.pt").is_file():
            yield receipt.parent.name, family


@lru_cache(maxsize=1024)
def live_game(path, signature):
    from .rated_sgf import match_info

    path = Path(path)
    # Native writers may still be writing a record. Never expose a partial SGF.
    if not path.read_text().rstrip().endswith(")"):
        return None
    info = match_info(path)
    return {key: info[key] for key in ("board_size", "moves", "result")}


def iteration_games(directory, item):
    """Merge adopted records with finished output from recorded attempt jobs."""
    games = {index: {key: game[key] for key in ("path", "board_size", "moves")}
             for index, game in enumerate(item.get("games", [])) if game is not None}
    for attempt in item.get("selfplay_attempts", []):
        folder = (directory / attempt["path"]).resolve()
        if not folder.is_relative_to(directory.resolve()):
            continue
        indices = attempt["indices"]
        for path in sorted(folder.glob("game-*-size*-seed*.sgf")):
            match = re.fullmatch(r"game-(\d+)-size\d+-seed\d+\.sgf", path.name)
            if not match or not path.resolve().is_relative_to(directory.resolve()):
                continue
            local = int(match[1]) - 1
            if not 0 <= local < len(indices) or indices[local] in games:
                continue
            try:
                stat = path.stat()
                info = live_game(str(path), (stat.st_ino, stat.st_mtime_ns, stat.st_size))
            except (OSError, ValueError, KeyError, IndexError):
                continue
            if info is not None:
                games[indices[local]] = {"path": str(path.relative_to(directory)), **info}
    return tuple(dict(record, game=index + 1) for index, record in sorted(games.items()))


def family_runs(root, lineage, family):
    root = Path(root).resolve()
    lineage, family = identifier(lineage), identifier(family)
    volume = root / "artifacts" / lineage / "volume.csv"
    runs = {run for run, candidate in campaign_runs(root, lineage) if candidate == family}
    if volume.is_file():
        with volume.open(newline="") as stream:
            runs.update(row["run"] for row in csv.DictReader(stream) if row["family"] == family)
    if not runs:
        raise FileNotFoundError("Family has no self-play history")
    for run in sorted(runs):
        directory = root / "runs" / identifier(run) / "loop"
        path = directory / "loop.pt"
        if path.is_file():
            stat = path.stat()
            items = snapshot(str(path), (stat.st_ino, stat.st_mtime_ns, stat.st_size))
            rows = [(item["number"], iteration_games(directory, item)) for item in items]
            yield directory, [(number, games) for number, games in rows if games]


def recorded_number(value):
    if type(value) not in (int, float):
        return None
    try:
        return value if math.isfinite(value) else None
    except OverflowError:
        return None


def evaluations(sgf):
    """Recorded post-move estimates, converted from mover to Black perspective."""
    tokens = re.compile(r"\(|\)|;|([A-Z]+)\s*((?:\[(?:\\.|[^\]\\])*\]\s*)+)", re.DOTALL)
    values = re.compile(r"\[((?:\\.|[^\]\\])*)\]", re.DOTALL)
    rows = [None]
    color = None
    for token in tokens.finditer(sgf):
        if token[0] == ")":
            break  # First continuation only, as in the board viewer.
        if token[0] == ";":
            color = None
        elif token[1] in ("B", "W"):
            color = token[1]
            rows.append(None)
        elif token[1] == "C" and color is not None:
            text = values.search(token[2])[1]
            text = re.sub(r"\\(?:\r\n|[\r\n])", "", text)
            text = re.sub(r"\\(.)", r"\1", text, flags=re.DOTALL)
            try:
                annotation = json.loads(text)
                win, score, stddev = (
                    recorded_number(annotation.get(key))
                    for key in ("win_pct", "score", "score_stddev")
                )
                rows[-1] = {
                    "win_pct": win if color == "B" or win is None else 100 - win,
                    "score": score if color == "B" or score is None else -score,
                }
                if stddev is not None and stddev >= 0:
                    rows[-1]["score_stddev"] = stddev
                policy = annotation.get("policy")
                if isinstance(policy, list) and all(
                    isinstance(pair, list) and len(pair) == 2 and isinstance(pair[0], str)
                    and type(pair[1]) is int and pair[1] >= 0 for pair in policy
                ):
                    rows[-1].update(
                        pass_visits=sum(visits for coordinate, visits in policy if coordinate == ""),
                        policy_visits=sum(visits for _, visits in policy),
                    )
            except (ValueError, TypeError, AttributeError):
                pass
    return rows


def rated_game(root, source):
    """Replay a recorded mutual game, without running inference."""
    root = Path(root).resolve()
    path = (root / source).resolve()
    if not path.is_relative_to(root / "artifacts") or path.suffix.lower() != ".sgf":
        raise ValueError("Invalid game path")
    from .rated_sgf import match_info, properties

    sgf = path.read_text()
    info = match_info(path)
    komi = properties(path).get("KM", [None])[0]
    return {"sgf": sgf, "moves": info["moves"], "board_size": info["board_size"],
            "komi": float(komi) if komi is not None else None,
            "evaluations": evaluations(sgf)}


def browse(root, lineage, family, iteration=None, game=None):
    runs = list(family_runs(root, lineage, family))
    if iteration is None:
        return {"iterations": [
            {"run": directory.parent.name, "iteration": number, "games": len(games),
             "board_sizes": sorted({g["board_size"] for g in games})}
            for directory, rows in runs for number, games in rows
        ]}
    matches = [(directory, games) for directory, rows in runs for number, games in rows
               if number == int(iteration)]
    if len(matches) != 1:
        raise FileNotFoundError("Iteration is unavailable or ambiguous")
    directory, games = matches[0]

    def source(record):
        path = (directory / record["path"]).resolve()
        if not path.is_relative_to(Path(root).resolve()):
            raise ValueError("Game source outside repository")
        return path

    if game is None:
        rows = []
        for record in games:
            path = source(record)
            available = path.is_file()
            result = None
            if available:
                try:
                    stat = path.stat()
                    info = live_game(str(path), (stat.st_ino, stat.st_mtime_ns, stat.st_size))
                    result = info.get("result") if info else None
                except (OSError, ValueError, KeyError, IndexError):
                    pass
            rows.append({"game": record["game"], "board_size": record["board_size"],
                         "moves": record["moves"], "result": result, "available": available})
        return {"games": rows}
    index = int(game)
    record = next((record for record in games if record["game"] == index), None)
    if record is None:
        raise FileNotFoundError("Unknown game")
    path = source(record)
    if not path.is_file():
        raise FileNotFoundError("SGF is archived or unavailable")
    from .rated_sgf import properties

    sgf = path.read_text()
    komi = properties(path).get("KM", [None])[0]
    return {"sgf": sgf, "moves": record["moves"], "board_size": record["board_size"],
            "komi": float(komi) if komi is not None else None,
            "evaluations": evaluations(sgf)}
