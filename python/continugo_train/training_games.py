"""Read-only browsing from launch receipts, volume exports and recorded SGFs."""
import csv
import json
import math
import os
import re
from functools import lru_cache
from pathlib import Path


def identifier(value):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value or ""):
        raise ValueError("Invalid lineage or family")
    return value


GAME_FILE = re.compile(r"game-(?P<local>\d+)-size(?P<size>\d+)-seed(?P<seed>\d+)\.sgf")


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
        if (receipt.parent / "loop").is_dir():
            yield receipt.parent.name, family


def registered_game_runs(root, lineage):
    """Opt in to game browsing before a campaign has a launch or volume entry."""
    root = Path(root).resolve()
    lineage = identifier(lineage)
    runs = root / "runs"
    for receipt in sorted(runs.glob("*/selfplay-source.json")):
        try:
            if receipt.is_symlink() or receipt.parent.is_symlink():
                continue
            source = json.loads(receipt.read_text())
            if source["lineage"] != lineage:
                continue
            run, family = identifier(receipt.parent.name), identifier(source["family"])
            loop = receipt.parent / "loop"
            if loop.is_dir() and not loop.is_symlink():
                yield run, family
        except (OSError, ValueError, KeyError, TypeError):
            continue


def loop_running(directory):
    """Check the runner's open lock descriptor without acquiring its lock."""
    lock = directory.resolve() / ".loop.lock"
    try:
        pid = int(lock.read_text())
        if pid <= 0:
            return False
        for fd in (Path("/proc") / str(pid) / "fd").iterdir():
            try:
                if fd.readlink() == lock:
                    return True
            except OSError:
                continue
    except (OSError, ValueError):
        pass
    return False


@lru_cache(maxsize=1024)
def live_game(path, signature):
    from .rated_sgf import match_info

    path = Path(path)
    # Native writers may still be writing a record. Never expose a partial SGF.
    if not path.read_text().rstrip().endswith(")"):
        return None
    info = match_info(path)
    return {key: info[key] for key in ("board_size", "moves", "result")}


def family_run_directories(root, lineage, family, run=None):
    root = Path(root).resolve()
    lineage, family = identifier(lineage), identifier(family)
    volume = root / "artifacts" / lineage / "volume.csv"
    registered = {run for run, candidate in registered_game_runs(root, lineage) if candidate == family}
    runs = {run for run, candidate in campaign_runs(root, lineage) if candidate == family} | registered
    completed = {}
    if volume.is_file():
        with volume.open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row["family"] != family:
                    continue
                name = row["run"]
                runs.add(name)
                if (number := row.get("iteration")) and number.isdecimal():
                    completed[name] = max(completed.get(name, 0), int(number))
    if not runs:
        raise FileNotFoundError("Family has no self-play history")
    if run is not None:
        runs.intersection_update({identifier(run)})
    for name in sorted(runs):
        directory = root / "runs" / identifier(name) / "loop"
        if directory.is_dir() and directory.resolve().is_relative_to(root / "runs"):
            yield directory, completed.get(name, 0), name in registered


def matching_entries(directory, pattern, *, folders=False):
    try:
        entries = os.scandir(directory)
    except (FileNotFoundError, NotADirectoryError):
        return
    with entries:
        for entry in entries:
            match = re.fullmatch(pattern, entry.name)
            if match and (entry.is_dir if folders else entry.is_file)(follow_symlinks=False):
                yield entry, match


def game_files(iteration):
    selfplay = iteration / "selfplay"
    if iteration.is_symlink() or selfplay.is_symlink():
        return
    attempts = sorted(matching_entries(selfplay, r"attempt-(\d+)", folders=True),
                      key=lambda pair: int(pair[1][1]))
    for attempt, _ in attempts:
        yield from matching_entries(attempt.path, GAME_FILE)


def iteration_summaries(directory, completed, registered=False):
    """Count on-disk self-play SGFs and board sizes from their names."""
    rows = []
    for entry, iteration in matching_entries(directory, r"iteration-(\d+)", folders=True):
        games, sizes = 0, set()
        for _, game in game_files(Path(entry.path)):
            games += 1
            sizes.add(int(game["size"]))
        if games:
            number = int(iteration[1])
            row = {"run": directory.parent.name, "iteration": number,
                   "games": games, "board_sizes": sorted(sizes)}
            if registered and number > completed:
                row["unlisted"] = True
            rows.append(row)
    rows.sort(key=lambda row: row["iteration"])
    if rows and rows[-1]["iteration"] > completed and loop_running(directory):
        rows[-1]["in_progress"] = True
    return rows


def iteration_sources(iteration):
    """Recover iteration-wide slots from local numbers and consecutive seeds."""
    sources, first_seed = {}, None
    for entry, match in game_files(iteration):
        local, seed = int(match["local"]), int(match["seed"])
        if local < 1:
            continue
        if first_seed is None:
            # The first attempt with output starts at slot 1. Its local number
            # anchors the seed even if it hasn't written file 000001 yet.
            first_seed = seed - local + 1
        number = seed - first_seed + 1
        if number > 0:
            sources.setdefault(number, []).append(Path(entry.path))
    return sources


def read_game(sources):
    for path in sources:
        try:
            stat = path.stat()
            info = live_game(str(path), (stat.st_ino, stat.st_mtime_ns, stat.st_size))
        except (OSError, ValueError, KeyError, IndexError):
            continue
        if info is not None:
            return path, info
    return None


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


def browse(root, lineage, family, iteration=None, game=None, *, run=None):
    directories = family_run_directories(root, lineage, family, run)
    if iteration is None:
        return {"iterations": [row for directory, completed, registered in directories
                               for row in iteration_summaries(directory, completed, registered)]}
    number = int(iteration)
    matches = [sources for directory, _, _ in directories
               if (sources := iteration_sources(directory / f"iteration-{number:04d}"))]
    if len(matches) != 1:
        raise FileNotFoundError("Iteration is unavailable or ambiguous")
    sources = matches[0]
    if game is None:
        rows = []
        for index, paths in sorted(sources.items()):
            if record := read_game(paths):
                _, info = record
                rows.append({"game": index, **info, "available": True})
        return {"games": rows}
    record = read_game(sources.get(int(game), ()))
    if record is None:
        raise FileNotFoundError("Game is unavailable")
    path, info = record
    from .rated_sgf import properties

    sgf = path.read_text()
    komi = properties(path).get("KM", [None])[0]
    return {"sgf": sgf, "moves": info["moves"], "board_size": info["board_size"],
            "komi": float(komi) if komi is not None else None,
            "evaluations": evaluations(sgf)}
