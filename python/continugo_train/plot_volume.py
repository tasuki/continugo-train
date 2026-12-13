"""Lineage-local self-play volume and exact per-size training-window frontiers."""

import argparse
import csv
import fcntl
import json
import re
from collections import defaultdict
from pathlib import Path

from .paths import ROOT
from .plot_metrics import pyplot, save_figure

VERSION = 2
FIELDS = ("run", "family", "iteration", "global_iteration", "games", "eligible_games",
          "positions", "eligible_positions")


def natural_order(value):
    return tuple(int(part) if part.isdigit() else part for part in re.split(r"(\d+)", str(value)))


def loop_directory(run):
    run = Path(run).resolve()
    return run / "loop" if (run / "loop/loop.pt").is_file() else run


def run_name(directory):
    return directory.parent.name if directory.name == "loop" else directory.name


def family_name(directory):
    receipt = directory.parent / "launch.json"
    if receipt.is_file():
        family = json.loads(receipt.read_text()).get("family")
        if family:
            return family
    match = re.search(r"(?:^|-)(cg\d+)(?:-|$)", run_name(directory))
    return match[1] if match else run_name(directory)


def source_runs(store, extra=()):
    """Saved provenance supplies historical runs; include a live unsaved run too."""
    runs = {}
    repository = store.parent.parent
    for path in sorted((store / "models").glob("*/r*/metadata.json")):
        meta = json.loads(path.read_text())
        source = Path(meta["source"]["run"])
        directory = loop_directory(source if source.is_absolute() else repository / "runs" / source)
        if (directory / "loop.pt").is_file():
            runs[directory] = meta["family"]
    for run in extra:
        directory = loop_directory(run)
        if directory not in runs:
            runs[directory] = family_name(directory)
    return sorted(runs.items(), key=lambda row: (natural_order(row[1]), natural_order(run_name(row[0]))))


def completed_iterations(state):
    return sorted((item for item in state["iterations"] if item.get("completed")
                   and item.get("games") and all(g is not None for g in item["games"])),
                  key=lambda item: item["number"])


def volume(games):
    return {"games": len(games), "eligible_games": sum(bool(g["eligible"]) for g in games),
            "positions": sum(g["moves"] for g in games),
            "eligible_positions": sum(g["eligible_positions"] for g in games)}


def window_frontiers(iteration, origins):
    """Training split only. Unknown split/origin evidence is never guessed."""
    frontiers = {}
    splits = iteration.get("replay_splits", {})
    for game in iteration.get("replay") or []:
        split = splits.get(game["game_id"])
        if split == "validation":
            continue
        size = str(game["board_size"])
        entry = frontiers.setdefault(size, {"games": 0, "positions": 0, "unmapped_games": 0,
                                            "unknown_split_games": 0, "oldest": None})
        if split != "train":
            entry["unknown_split_games"] += 1
            continue
        entry["games"] += 1
        entry["positions"] += game["eligible_positions"]
        # Canonical game IDs deduplicate plays, but short identical plays can
        # recur in many rounds. Trace the actual retained SGF, not the first
        # historical occurrence of its move sequence.
        origin = origins.get(game["sha256"])
        if origin is None:
            entry["unmapped_games"] += 1
        elif entry["oldest"] is None or origin[0] < entry["oldest"][0]:
            # [chronological ordinal, run, source iteration]
            entry["oldest"] = origin
    return frontiers


def summarize(directory, family, state, origins):
    rows = []
    completed = completed_iterations(state)
    for item in completed:
        sizes = defaultdict(list)
        for game in item["games"]:
            sizes[game["board_size"]].append(game)
        rows.append({"run": run_name(directory), "family": family, "iteration": item["number"],
                     **volume(item["games"]),
                     "board_sizes": {str(size): volume(games) for size, games in sorted(sizes.items())},
                     "training_window": window_frontiers(item, origins) if item is completed[-1] else {}})
    return rows


def collect(runs, cached=None, current=None):
    """Only deserialize changed loop states; cache counts and exact SGF provenance."""
    import torch

    cached = cached or {}
    current = current or {}
    changed, entries = {}, {}
    for directory, family in runs:
        path = directory / "loop.pt"
        key = str(directory)
        previous = cached.get(key, {})
        if not path.exists() and previous:
            entries[key] = previous  # Keep already recorded history if a run was archived.
            continue
        stat = path.stat()
        # Loop checkpoints are atomically replaced. Size/timestamps alone can
        # coincide for rapid same-size saves, even with nanosecond stat fields.
        signature = [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
        if previous.get("signature") == signature and previous.get("family") == family:
            entries[key] = previous
            continue
        state = current.get(directory)
        if state is None:
            state = torch.load(path, map_location="cpu", weights_only=True)
        changed[key] = state
        games = {}
        for item in completed_iterations(state):
            for game in item["games"]:
                games.setdefault(game["sha256"], item["number"])
        entries[key] = {"signature": signature, "family": family, "games": games}

    origins, offset = {}, 0
    for directory, _ in runs:
        entry = entries[str(directory)]
        for checksum, number in entry["games"].items():
            origins.setdefault(checksum, [offset + number, run_name(directory), number])
        offset += max(entry["games"].values(), default=0)

    rows, offset = [], 0
    for directory, family in runs:
        key = str(directory)
        entry = entries[key]
        if key in changed:
            entry["rows"] = summarize(directory, family, changed[key], origins)
        for row in entry["rows"]:
            rows.append(dict(row, global_iteration=offset + row["iteration"]))
        offset += max((row["iteration"] for row in entry["rows"]), default=0)
    return rows, entries


def collect_rows(runs):
    """Explicit-run mode, retaining caller-supplied run order."""
    return collect([(loop_directory(run), family_name(loop_directory(run))) for run in runs])[0]


def append_csv(rows, path):
    """Append new iterations exactly once. Rebuild only for backfills/schema changes."""
    fields = list(FIELDS)
    encoded = [{key: str(row[key]) for key in fields} for row in rows]
    previous, header = [], None
    if path.exists():
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            header = reader.fieldnames
            previous = list(reader)
    append = header == fields and previous == encoded[:len(previous)]
    if append and len(previous) == len(encoded):
        return
    target = path if append else path.with_suffix(".csv.tmp")
    with target.open("a" if append else "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if not append:
            writer.writeheader()
        writer.writerows(encoded[len(previous):] if append else encoded)
    if not append:
        target.replace(path)


def plot(rows, output):
    from matplotlib.ticker import StrMethodFormatter

    plt = pyplot(output)
    figure, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    latest = rows[-1]
    lookup = {(row["run"], row["iteration"]): row for row in rows}
    stars = defaultdict(list)
    unknown = []
    for size, entry in sorted(latest["training_window"].items(), key=lambda pair: int(pair[0])):
        if entry["unmapped_games"] or entry["unknown_split_games"] or entry["oldest"] is None:
            unknown.append(size)
            continue
        _, run, number = entry["oldest"]
        if (run, number) in lookup:
            stars[(run, number)].append(size)
    runs = list(dict.fromkeys(row["run"] for row in rows))
    colors = plt.get_cmap("tab10")
    for index, run in enumerate(runs):
        group = [row for row in rows if row["run"] == run]
        x = [row["global_iteration"] for row in group]
        color = colors(index % 10)
        for axis, key, label in zip(axes, ("games", "positions"), ("Games", "Positions"), strict=True):
            axis.plot(x, [row[key] for row in group], color=color, linewidth=1.6)
            ordinary = [row for row in group if (run, row["iteration"]) not in stars]
            axis.plot([row["global_iteration"] for row in ordinary], [row[key] for row in ordinary],
                      color=color, marker="o", markersize=3, linestyle="none")
            axis.plot(x, [row[f"eligible_{key}"] for row in group], color=color,
                      linestyle="--", linewidth=1, alpha=0.7)
            axis.axvspan(x[0] - 0.5, x[-1] + 0.5, color=color, alpha=0.04)
            if index:
                axis.axvline(x[0] - 0.5, color="0.5", linestyle=":", linewidth=1)
            axis.set_ylabel(f"{label} / iteration")
            axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            axis.grid(axis="y", alpha=0.2)
        axes[0].text((x[0] + x[-1]) / 2, 1.02, group[0]["family"], color=color,
                     ha="center", transform=axes[0].get_xaxis_transform())
    for index, ((run, number), sizes) in enumerate(stars.items()):
        row = lookup[(run, number)]
        for axis, key in zip(axes, ("games", "positions"), strict=True):
            axis.plot([row["global_iteration"]], [row[key]], marker="*", markersize=14,
                      color="gold", markeredgecolor="black", linestyle="none", zorder=5)
            axis.annotate("SZ " + ", ".join(sizes), (row["global_iteration"], row[key]),
                          xytext=(5, 10 + 13 * (index % 2)), textcoords="offset points", fontsize=8)
    for axis, key in zip(axes, ("games", "positions"), strict=True):
        axis.set_ylim(0, max(1, max(row[key] for row in rows)) * 1.2)
    axes[-1].set_xlabel("Successive iteration (lineage order)")
    axes[-1].set_xlim(rows[0]["global_iteration"] - 1.5, rows[-1]["global_iteration"] + 0.5)
    axes[0].plot([], [], color="0.3", label="Generated")
    axes[0].plot([], [], color="0.3", linestyle="--", label="Training-eligible")
    axes[0].plot([], [], color="gold", marker="*", markeredgecolor="black", linestyle="none",
                 markersize=12, label="Oldest source iteration still in training window (SZ)")
    axes[0].legend(loc="upper right", fontsize=8)
    figure.suptitle("Self-play games and positions per iteration", fontsize=16)
    note = (f"Completed iterations only; volumes exclude replay/bootstrap. Stars: training split used by "
            f"{latest['family']} r{latest['iteration']} (not next iteration's window).")
    if unknown:
        note += "\nNo exact frontier for SZ " + ", ".join(unknown) + ": bootstrap/outside plotted history or missing split evidence."
    figure.text(0.5, 0.015, note, ha="center", fontsize=8, color="0.35")
    figure.tight_layout(rect=(0, 0.065, 1, 0.95))
    save_figure(plt, figure, output)


def update_store(store, *, extra=(), current=None):
    store = Path(store).resolve()
    store.mkdir(parents=True, exist_ok=True)
    with (store / ".volume.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cache_path = store / ".volume-cache.json"
        cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
        previous = cache.get("runs", {}) if cache.get("version") == VERSION else {}
        runs = dict(source_runs(store, extra))
        # Pruning a family's last saved model must not erase its volume history.
        for directory, entry in previous.items():
            runs.setdefault(Path(directory), entry["family"])
        ordered = sorted(runs.items(), key=lambda row: (natural_order(row[1]), natural_order(run_name(row[0]))))
        rows, entries = collect(ordered, previous, current)
        if not rows:
            return
        append_csv(rows, store / "volume.csv")
        plot(rows, store / "volume.png")
        temporary = cache_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps({"version": VERSION, "runs": entries}) + "\n")
        temporary.replace(cache_path)
        print(f"Volume: {store / 'volume.csv'} and volume.png ({len(rows)} iterations)", flush=True)


def update(run, *, state=None):
    import torch

    directory = loop_directory(run)
    if state is None:
        state = torch.load(directory / "loop.pt", map_location="cpu", weights_only=True)
    update_store(state["config"]["model_store"], extra=[directory], current={directory: state})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", type=Path, help="Additional runs, or explicit order with --output")
    parser.add_argument("--model-store", type=Path, help="Lineage artifact directory")
    parser.add_argument("--output", type=Path, help="Legacy explicit-run PNG path (CSV alongside)")
    args = parser.parse_args(argv)
    if args.output:
        if not args.runs or args.model_store:
            parser.error("--output requires explicit runs and cannot be combined with --model-store")
        rows = collect_rows(args.runs)
        if not rows:
            parser.error("no completed iterations")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        append_csv(rows, args.output.with_suffix(".csv"))
        plot(rows, args.output)
    elif args.model_store:
        update_store(args.model_store, extra=args.runs)
    elif args.runs:
        for run in args.runs:
            update(run)
    else:
        for store in sorted((ROOT / "artifacts").iterdir()):
            if (store / "models").is_dir():
                update_store(store)


if __name__ == "__main__":
    main()
