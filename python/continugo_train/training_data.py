"""Rebuildable lineage-wide CSVs for /training; never modifies training state."""

import argparse
import csv
import fcntl
import io
import json
import sys
from pathlib import Path

from . import plot_metrics, plot_timing, plot_volume
from .paths import ROOT, plot_directory
from .timing import journal as timing_journal

VERSION = 3
IDENTITY = ("family", "iteration", "global_iteration", "run")
EPOCH_IDENTITY = (*IDENTITY, "epoch", "global_epoch", "phase")
CORE_METRICS = (*EPOCH_IDENTITY, *(name for name, _ in plot_metrics.METRICS))
METRICS = (*CORE_METRICS, *plot_metrics.SCORE_DIAGNOSTICS)
LEGACY_SCORE_METRICS = (*EPOCH_IDENTITY, *plot_metrics.SCORE_DIAGNOSTICS)
TIMING = (
    *IDENTITY,
    "estimated",
    "complete",
    *plot_timing.PHASES,
    "games",
    "moves",
    "moves_per_second",
)
DRAWS = (*IDENTITY, "games", "draws", "truncated")
WINDOWS = (*IDENTITY, "games", "positions")
TABLES = (
    ("metrics", METRICS),
    ("timing", TIMING),
    ("draws", DRAWS),
    ("training-windows", WINDOWS),
)
FRONTIERS = (
    "board_size",
    "global_iteration",
    "family",
    "iteration",
    "target_family",
    "target_iteration",
)


def atomic_text(path, text):
    if path.exists() and path.read_text() == text:
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def write_csv(path, fields, rows):
    """Publish complete snapshots: live epochs/retries and timing totals can change."""
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, stream.getvalue())


def discover_runs(store, extra=()):
    runs = dict(plot_volume.source_runs(store, extra))
    # Provenance includes saved models only. Launch receipts also cover unsaved actors.
    for launch in (store.parent.parent / "runs").glob("*/launch.json"):
        receipt = json.loads(launch.read_text())
        destination = receipt.get("config", {}).get("model_store")
        if destination and Path(destination).resolve() == store.resolve():
            directory = plot_volume.loop_directory(launch.parent)
            if (directory / "loop.pt").is_file():
                runs[directory] = receipt["family"]
    # Keep runs whose last saved checkpoint has been pruned.
    volume = store / "volume.csv"
    if volume.exists():
        with volume.open(newline="") as stream:
            for row in csv.DictReader(stream):
                directory = plot_volume.loop_directory(store.parent.parent / "runs" / row["run"])
                if (directory / "loop.pt").is_file():
                    runs.setdefault(directory, row["family"])
    return runs


def signature(directory, store):
    campaign = directory.parent if directory.name == "loop" else directory
    paths = {
        directory / "loop.pt",
        campaign / "launch.json",
        campaign / "initial-training/training.log",
        store / "ratings/evaluator.log",
    }
    for pattern in (
        "iteration-*/train-attempt-*/training.log",
        "iteration-*/timing.jsonl",
        "iteration-*/train-attempt-*.log",
        "iteration-*/model-export.log",
        "iteration-*/ratings.log",
        "iteration-*/selfplay/attempt-*/selfplay.log",
    ):
        paths.update(directory.glob(pattern))
    return [
        [str(p), s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]
        for p in sorted(paths)
        if p.is_file()
        for s in [p.stat()]
    ]


def summarize(directory, family, state):
    losses, score_metrics, draws, windows = [], [], [], []
    campaign = directory.parent if directory.name == "loop" else directory
    try:
        jobs = plot_metrics.collect_jobs(campaign)
    except ValueError as error:
        if "no saved-epoch" not in str(error):
            raise
        jobs = []
    for job in jobs:
        number = int(job.label.split()[-1]) if job.label.startswith("Round ") else 0
        for epoch, phases in sorted(job.epochs.items()):
            for phase, values in phases.items():
                key = {"iteration": number, "epoch": epoch, "phase": phase}
                losses.append({**key, **{name: values[name] for name, _ in plot_metrics.METRICS}})
                diagnostics = {
                    name: values[name] for name in plot_metrics.SCORE_DIAGNOSTICS if name in values
                }
                if diagnostics:
                    score_metrics.append({**key, **diagnostics})
    iterations = {item["number"]: item for item in state["iterations"]}
    for number, item in iterations.items():
        replay, splits = item.get("replay"), item.get("replay_splits", {})
        if item.get("completed") and replay is not None and all(
            splits.get(g["game_id"]) in {"train", "validation"} for g in replay
        ):
            training = [g for g in replay if splits[g["game_id"]] == "train"]
            windows.append({
                "iteration": number,
                "games": len(training),
                "positions": sum(g["eligible_positions"] for g in training),
            })
        games = item.get("games") or []
        if games and all(g is not None for g in games):
            draws.append(
                {
                    "iteration": number,
                    "games": len(games),
                    "draws": sum(g["result"] == "0" for g in games),
                    "truncated": sum(g["result"] is None for g in games),
                }
            )
    try:
        timings = plot_timing.collect(directory, state=state, family=family)
    except ValueError as error:
        if "no iteration timing evidence" not in str(error):
            raise
        timings = []
    times = []
    for row in timings:
        games = iterations[row.number].get("games") or []
        # Never combine a partial batch numerator with a whole-stage denominator.
        full = bool(games) and all(g is not None for g in games)
        moves = sum(g["moves"] for g in games) if full else ""
        seconds = row.seconds["selfplay"]
        selfplay_done = row.estimated or any(
            e["phase"] == "selfplay" and e["completed"]
            for e in plot_timing.read_events(timing_journal(directory, row.number))
        )
        times.append(
            {
                "iteration": row.number,
                "estimated": int(row.estimated),
                "complete": int(row.complete),
                **row.seconds,
                "games": len(games) if full else "",
                "moves": moves,
                "moves_per_second": moves / seconds
                if full and seconds > 0 and selfplay_done
                else "",
            }
        )
    return {
        "family": family,
        "metrics": losses,
        "score-metrics": score_metrics,
        "timing": times,
        "draws": draws,
        "training-windows": windows,
        "last_completed": max(
            (n for n, item in iterations.items() if item.get("completed")), default=0
        ),
    }


def csv_history(store, runs):
    """Tracked CSVs remain usable on checkouts without gitignored runs/caches."""
    by_run = {}
    for table, fields in (("score-metrics", LEGACY_SCORE_METRICS), *TABLES):
        path = store / f"{table}.csv"
        if not path.exists():
            continue
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != list(fields) and not (
                table == "metrics" and reader.fieldnames == list(CORE_METRICS)
            ):
                continue
            for row in reader:
                key = (row["family"], row["run"])
                entry = by_run.setdefault(
                    key,
                    {
                        "family": row["family"],
                        **{name: [] for name, _ in TABLES},
                        "score-metrics": [],
                        "last_completed": 0,
                    },
                )
                integers = {
                    "iteration",
                    "epoch",
                    "estimated",
                    "complete",
                    "games",
                    "moves",
                    "positions",
                    "draws",
                    "truncated",
                }
                record = {}
                for key, value in row.items():
                    if key in ("family", "global_iteration", "run", "global_epoch"):
                        continue
                    record[key] = (
                        value
                        if value == "" or key == "phase"
                        else (int(value) if key in integers else float(value))
                    )
                if table == "metrics":
                    # Keep v3 cache core rows usable by old frozen tooling, while
                    # recovering optional fields from the joined CSV when archived.
                    extra = {name: record.pop(name, "") for name in plot_metrics.SCORE_DIAGNOSTICS}
                    if any(value != "" for value in extra.values()):
                        entry["score-metrics"].append({
                            **{name: record[name] for name in ("iteration", "epoch", "phase")},
                            **extra,
                        })
                entry[table].append(record)
                if table == "timing" and record["complete"]:
                    entry["last_completed"] = max(entry["last_completed"], record["iteration"])
    volume = store / "volume.csv"
    if volume.exists():
        with volume.open(newline="") as stream:
            for row in csv.DictReader(stream):
                entry = by_run.get((row["family"], row["run"]))
                if entry:
                    entry["last_completed"] = max(entry["last_completed"], int(row["iteration"]))
    result = {}
    for (family, name), entry in by_run.items():
        directory = next(
            (p for p, f in runs.items() if f == family and plot_volume.run_name(p) == name),
            store.parent.parent / "runs" / name / "loop",
        )
        result[str(directory)] = entry
    return result


def export_store(store, *, extra=(), current=None):
    """Incremental per-run cache; historical CSV rows survive archived loop states."""
    import torch

    store = Path(store).resolve()
    store.mkdir(parents=True, exist_ok=True)
    current = current or {}
    with (store / ".training.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cache_path = store / ".training-cache.json"
        cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
        entries = cache.get("runs", {}) if cache.get("version") == VERSION else {}
        runs = discover_runs(store, extra)
        known = {(e["family"], plot_volume.run_name(Path(p))): p for p, e in entries.items()}
        for path, entry in csv_history(store, runs).items():
            identity = (entry["family"], plot_volume.run_name(Path(path)))
            if identity not in known:
                entries[path] = entry
                known[identity] = path
            elif entry["score-metrics"] and "score-metrics" not in entries[known[identity]]:
                entries[known[identity]]["score-metrics"] = entry["score-metrics"]
                entries[known[identity]].pop("signature", None)
        for directory, family in runs.items():
            old = known.get((family, plot_volume.run_name(directory)))
            if old and old != str(directory):
                entries[str(directory)] = entries.pop(old)
        for path, entry in entries.items():
            runs.setdefault(Path(path), entry["family"])
        for directory, family in runs.items():
            key = str(directory)
            if not (directory / "loop.pt").exists():
                continue
            stamp = signature(directory, store)
            previous = entries.get(key, {})
            if (
                previous.get("signature") == stamp
                and previous.get("family") == family
                and "score-metrics" in previous
            ):
                continue
            state = current.get(directory)
            if state is None:
                state = torch.load(directory / "loop.pt", map_location="cpu", weights_only=True)
            summary = summarize(directory, family, state)
            # A live writer may advance during collection. Publish the snapshot,
            # but don't mark it current against evidence we haven't read yet.
            stable = stamp if signature(directory, store) == stamp else None
            entries[key] = {**summary, "signature": stable}
        tables = {name: [] for name, _ in TABLES}
        # Reuse canonical volume numbering, including earlier archived runs
        # that have no training-export cache yet.
        volume_offsets = {}
        volume_path = store / "volume.csv"
        if volume_path.exists():
            with volume_path.open(newline="") as stream:
                for row in csv.DictReader(stream):
                    volume_offsets[row["run"]] = int(row["global_iteration"]) - int(
                        row["iteration"]
                    )
        offset = epoch_offset = 0
        for path, entry in sorted(
            entries.items(),
            key=lambda item: (
                plot_volume.natural_order(item[1]["family"]),
                plot_volume.natural_order(plot_volume.run_name(Path(item[0]))),
            ),
        ):
            identity = {"family": entry["family"], "run": plot_volume.run_name(Path(path))}
            run_offset = volume_offsets.get(identity["run"], offset)
            local_epoch_offset = 0
            rounds = {}
            for row in entry["metrics"]:
                rounds[row["iteration"]] = max(rounds.get(row["iteration"], 0), row["epoch"])
            starts = {}
            for number, epochs in sorted(rounds.items()):
                starts[number] = local_epoch_offset
                local_epoch_offset += epochs
            diagnostics = {}
            for row in entry.get("score-metrics", []):
                key = (row["iteration"], row["epoch"], row["phase"])
                diagnostics.setdefault(key, {}).update({
                    name: row[name] for name in plot_metrics.SCORE_DIAGNOSTICS
                    if row.get(name, "") != ""
                })
            for table, rows in tables.items():
                for row in entry.get(table, []):
                    record = {**identity, "global_iteration": run_offset + row["iteration"], **row}
                    if table == "metrics":
                        key = (row["iteration"], row["epoch"], row["phase"])
                        record.update(diagnostics.get(key, {}))
                        record["global_epoch"] = (
                            epoch_offset + starts[row["iteration"]] + row["epoch"]
                        )
                    rows.append(record)
            offset = max(offset, run_offset + entry["last_completed"])
            epoch_offset += local_epoch_offset
        for name, fields in TABLES:
            write_csv(store / f"{name}.csv", fields, tables[name])
        export_frontiers(store)
        atomic_text(cache_path, json.dumps({"version": VERSION, "runs": entries}) + "\n")
    return tables


def export_frontiers(store):
    """Project the existing exact volume-window evidence, not an estimated cutoff."""
    cache = store / ".volume-cache.json"
    rows = []
    if not cache.exists() and (store / "window-frontiers.csv").exists():
        return  # Keep the tracked projection when the internal cache isn't present.
    if cache.exists():
        entries = json.loads(cache.read_text()).get("runs", {})
        ordered = sorted(
            entries.values(),
            key=lambda e: (
                plot_volume.natural_order(e["family"]),
                plot_volume.natural_order(e.get("rows", [{}])[0].get("run", ""))
                if e.get("rows")
                else (),
            ),
        )
        history, offset = {}, 0
        latest = None
        for entry in ordered:
            for row in entry.get("rows", []):
                history[row["run"], row["iteration"]] = {
                    **row,
                    "global_iteration": offset + row["iteration"],
                }
                latest = row
            offset += max((r["iteration"] for r in entry.get("rows", [])), default=0)
        if latest:
            for size, frontier in latest.get("training_window", {}).items():
                oldest = frontier.get("oldest")
                origin = history.get((oldest[1], oldest[2])) if oldest else None
                if (
                    origin
                    and not frontier["unmapped_games"]
                    and not frontier["unknown_split_games"]
                ):
                    rows.append(
                        {
                            "board_size": size,
                            "global_iteration": origin["global_iteration"],
                            "family": origin["family"],
                            "iteration": origin["iteration"],
                            "target_family": latest["family"],
                            "target_iteration": latest["iteration"],
                        }
                    )
    write_csv(store / "window-frontiers.csv", FRONTIERS, rows)


def update(run, *, state=None):
    """Best-effort runtime hook, also used by the trainer after every saved epoch."""
    try:
        import torch

        directory = plot_volume.loop_directory(plot_directory(run))
        if not (directory / "loop.pt").is_file():
            return  # Standalone offline trainer, not a lineage loop.
        store = state.get("config", {}).get("model_store") if state is not None else None
        if state is None:
            # Modern launch receipts identify the store without loading loop.pt
            # before acquiring the export lock (or rereading unchanged history).
            launch = directory.parent / "launch.json"
            if launch.exists():
                store = json.loads(launch.read_text()).get("config", {}).get("model_store")
            if not store:
                snapshot = torch.load(directory / "loop.pt", map_location="cpu", weights_only=True)
                store = snapshot.get("config", {}).get("model_store")
        if store:
            export_store(
                store, extra=[directory], current={directory: state} if state is not None else None
            )
    except Exception as error:  # noqa: BLE001 — reporting must not stop training
        print(f"WARNING: training CSVs not updated: {error}", file=sys.stderr)


def refresh(root=ROOT):
    for store in sorted((Path(root) / "artifacts").glob("*")):
        if store.is_dir() and ((store / "models").is_dir() or (store / "volume.csv").is_file()):
            export_store(store)
    from .training_behavior import refresh as refresh_behavior

    refresh_behavior(root)


def recent_iterations(store):
    """Compact index shared by all Recent 100 views, including sparse tabs."""
    rounds = {}
    for name in ("volume", "timing", "metrics"):
        try:
            text = (store / f"{name}.csv").read_text()
        except FileNotFoundError:
            continue
        # Like the browser CSV parser, ignore an unfinished live tail.
        for row in csv.DictReader(text[:text.rfind("\n") + 1].splitlines()):
            if None in row or None in row.values():
                continue
            try:
                position = int(row["global_iteration"])
                identity = (row["family"], int(row["iteration"]), row.get("run") or "")
            except (KeyError, ValueError, TypeError):
                continue
            rounds.setdefault(position, set()).add(identity)
    return [
        {"family": family, "iteration": iteration, "run": run, "global_iteration": position}
        for position in sorted(rounds, reverse=True)[:100]
        for family, iteration, run in sorted(rounds[position])
    ]


def volume_rows(store):
    try:
        with (Path(store) / "volume.csv").open(newline="") as stream:
            return list(csv.DictReader(stream))
    except FileNotFoundError:
        return []


def cumulative_generated_games(store, *, volume=None):
    """Count completed self-play generation, never replay membership or split IDs."""
    rows = volume_rows(store) if volume is None else volume
    if not rows or not {"run", "iteration", "global_iteration", "games"}.issubset(rows[0]):
        return {}
    total, counts, seen = 0, {}, set()
    for row in sorted(rows, key=lambda row: int(row["global_iteration"])):
        key = (row["run"], int(row["iteration"]))
        if key in seen:
            raise ValueError(f"duplicate self-play volume iteration: {key}")
        seen.add(key)
        games = int(row["games"])
        if games < 0:
            raise ValueError(f"invalid generated-game count: {key}")
        total += games
        counts[key] = total
    return counts


def rating_progress(store, *, volume=None):
    """Checkpoint d counters plus lineage-wide generated games from volume history."""
    store = Path(store)
    generated = cumulative_generated_games(store, volume=volume)
    windows_path = store / "training-windows.csv"
    windows = {}
    if windows_path.exists():
        with windows_path.open(newline="") as stream:
            windows = {
                (row["run"], int(row["iteration"])): int(row["games"])
                for row in csv.DictReader(stream)
            }
    archived = store / "ratings/pruned-models.json"
    sources = (
        {source["id"]: source for source in json.loads(archived.read_text()).values()}
        if archived.exists()
        else {}
    )
    for path in sorted(store.glob("models/*/r*/metadata.json")):
        sources[f"{path.parent.parent.name}-{path.parent.name}"] = json.loads(path.read_text())
    result = {}
    for name, source in sources.items():
        positions = source.get("progress", {}).get("data_positions")
        if positions is None:
            continue  # Match the old plots: omit unknown legacy counters.
        if type(positions) is not int or positions < 0:
            raise ValueError(f"invalid cumulative generated-position count: {store.name}/{name}")
        result[name] = {
            "family": source.get("family", name.rsplit("-r", 1)[0]),
            "data_positions": positions,
        }
        origin = source.get("source", {})
        games = generated.get((origin.get("run"), origin.get("iteration")))
        if games is not None:
            result[name]["generated_games"] = games
        window = windows.get((origin.get("run"), origin.get("iteration")))
        if window is not None:
            result[name]["training_window_games"] = window
    return result


def manifest(root=ROOT):
    """Small live catalog; charts fetch CSVs directly from the same HTTP server."""
    from .training_games import campaign_runs, loop_running, registered_game_runs

    root = Path(root)
    lineages = []
    for store in sorted((root / "artifacts").glob("*")):
        if not store.is_dir() or not any(store.glob("*.csv")):
            continue
        registry = store / "champions.json"
        champions = json.loads(registry.read_text()) if registry.exists() else {}
        campaigns = list(campaign_runs(root, store.name))
        registered_families = {family for _, family in registered_game_runs(root, store.name)}
        volume = volume_rows(store)
        families = (registered_families | {family for _, family in campaigns}
                    | {r["family"] for r in volume if r.get("family")})
        lineages.append(
            {
                "id": store.name,
                "champion": champions.get("champion"),
                "history": [r["model"] for r in champions.get("history", [])],
                "progress": rating_progress(store, volume=volume),
                "families": sorted(families),
                "registered_game_families": sorted(registered_families),
                "active_game_families": sorted({family for run, family in campaigns
                                                if loop_running(root / "runs" / run / "loop")}),
                "files": [p.name for p in store.glob("*.csv")],
            }
        )
    return {"lineages": lineages, "files": [p.name for p in (root / "artifacts").glob("*.csv")]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-store", type=Path, help="default: all lineage stores")
    args = parser.parse_args(argv)
    if args.model_store:
        export_store(args.model_store)
    else:
        refresh()


if __name__ == "__main__":
    main()
