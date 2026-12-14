"""Read-only self-play browsing, using loop provenance rather than directory guesses."""
import csv
from functools import lru_cache
from pathlib import Path
import re


def identifier(value):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value or ""):
        raise ValueError("Invalid lineage or family")
    return value


@lru_cache(maxsize=8)
def snapshot(path, signature):
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    return tuple((item["number"], tuple({key: game[key] for key in
                  ("path", "board_size", "moves")}
                 for game in item.get("games", []) if game is not None))
                 for item in state["iterations"] if any(item.get("games") or []))


def family_runs(root, lineage, family):
    root = Path(root).resolve()
    lineage, family = identifier(lineage), identifier(family)
    volume = root / "artifacts" / lineage / "volume.csv"
    if not volume.is_file():
        raise FileNotFoundError("Lineage has no self-play history")
    with volume.open(newline="") as stream:
        runs = sorted({row["run"] for row in csv.DictReader(stream) if row["family"] == family})
    if not runs:
        raise FileNotFoundError("Family has no self-play history")
    for run in runs:
        directory = root / "runs" / identifier(run) / "loop"
        path = directory / "loop.pt"
        if path.is_file():
            stat = path.stat()
            yield directory, snapshot(str(path), (stat.st_ino, stat.st_mtime_ns, stat.st_size))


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
        return {"games": [{"game": index, "board_size": g["board_size"], "moves": g["moves"],
                           "available": source(g).is_file()}
                          for index, g in enumerate(games, 1)]}
    index = int(game)
    if not 1 <= index <= len(games):
        raise FileNotFoundError("Unknown game")
    record = games[index - 1]
    path = source(record)
    if not path.is_file():
        raise FileNotFoundError("SGF is archived or unavailable")
    return {"sgf": path.read_text(), "moves": record["moves"], "board_size": record["board_size"]}
