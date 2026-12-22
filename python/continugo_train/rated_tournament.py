"""Restartable board-specific round robin, without champion changes or HTML reports."""

import argparse
import csv
from dataclasses import asdict, replace
from itertools import combinations
from pathlib import Path

import torch

from . import gate, joint_ratings, ratings
from .evaluation import EvaluationConfig
from .paths import utc_now
from .rate_saved import ArtifactRunner, champion_lock, load_champions, save_champions
from .rating_store import COLUMNS, network_sort_key
from .train import atomic_checkpoint

VERSION = "board-rated-tournament-v1"
ANCHOR = joint_ratings.DISPLAY_ANCHOR


def refresh(runner):
    """Fit this board alone; the anchor's uncertainty is deliberately zero."""
    state = runner.state
    records = []
    for job in state["jobs"]:
        for record in (job.get("gate") or {}).get("games", []):
            if record is None:
                continue
            runner.check(record)
            black, white = job["candidate_name"], job["opponent_name"]
            if not record["candidate_black"]:
                black, white = white, black
            records.append({
                "black": ratings.REFERENCE_ID if black == ANCHOR else black,
                "white": ratings.REFERENCE_ID if white == ANCHOR else white,
                "result": record["result"],
            })
    estimates = joint_ratings.fit(records)
    rows = []
    # The frozen participant order controls scheduling, not CSV presentation.
    for name in sorted(state["participants"], key=network_sort_key):
        key = ratings.REFERENCE_ID if name == ANCHOR else name
        if key not in estimates:
            continue  # Do not invent ratings for unplayed networks.
        values = dict(estimates[key])
        values["rating"] += joint_ratings.DISPLAY_RATING - 100
        # Round only the exported view, not the fitted estimates or anchor.
        for key in ("rating", "deviation"):
            values[key] = round(values[key])
        rows.append({"network": name, **values})
    size = state["board_size"]
    ratings._atomic_csv(runner.root / f"networks{size:02d}.csv", COLUMNS, rows)
    ratings._atomic_csv(
        runner.root.parent / f"networks{size:02d}.csv", ["lineage", *COLUMNS],
        [{"lineage": runner.root.name, **row} for row in rows],
    )


class TournamentRunner(ArtifactRunner):
    def save(self):
        atomic_checkpoint(self.root / self.state["state_path"], self.state)

    def log(self, text):
        print(text, flush=True)
        with (self.root / self.state["log_path"]).open("a") as stream:
            stream.write(text + "\n")


def initialize(store, size, games, path, participants=None):
    if games <= 0 or games % 2:
        raise ValueError("games must be a positive even number")
    source = torch.load(store / "ratings/evaluator.pt", map_location="cpu", weights_only=True)
    with (store / "networks09.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if participants is None:
        participants = [ANCHOR, *sorted(row["network"] for row in rows
                                      if row["network"].startswith("cg13-") and int(row["games"]) > 0)]
        if len(participants) != 13:
            raise ValueError(f"Expected 13 participants, got {participants}")
    participants = list(participants)
    if len(participants) < 2 or len(set(participants)) != len(participants):
        raise ValueError("Need at least two unique participants")
    if ANCHOR not in participants:
        raise ValueError(f"Participants must include anchor {ANCHOR}")
    for name in participants:
        if name not in source["models"] or name not in source["checkpoints"]:
            raise ValueError(f"Unknown evaluator participant: {name}")
    anchor_rating = joint_ratings.DISPLAY_RATING
    config = replace(EvaluationConfig.from_config(source["config"]), sizes=(size,),
                     size_weights=f"{size}:1", gate_games=games)
    config.validate()
    registry = load_champions(store)
    if registry.get("pending"):
        raise ValueError("Finish pending champion evaluation first")
    seed = registry["next_seed"]
    pairs = list(combinations(participants, 2))
    registry["next_seed"] += len(pairs) * (games // 2)
    if registry["next_seed"] > 2**64:
        raise ValueError("seed overflow")
    # Persist reservation before the schedule: interrupted setup can waste, never reuse seeds.
    save_champions(store, registry)
    output = f"sgfs/{size:02d}/{utc_now().date().isoformat()}"
    state = {
        "version": VERSION, "root": str(store), "board_size": size,
        "anchor": ANCHOR, "anchor_rating": anchor_rating, "participants": participants,
        "config": asdict(config), "feature_spec": source["feature_spec"],
        "rating_protocol": ratings.protocol(config),
        "runtime_fingerprints": source["runtime_fingerprints"],
        "models": {name: source["models"][name] for name in participants},
        "checkpoints": {name: source["checkpoints"][name] for name in participants},
        "state_path": str(path.relative_to(store)),
        "log_path": str(path.with_suffix(".log").relative_to(store)),
        "jobs": [], "complete": False,
    }
    for number, (candidate, opponent) in enumerate(pairs, 1):
        state["jobs"].append({
            "number": 1, "candidate_name": candidate, "opponent_name": opponent,
            "model": state["models"][candidate], "checkpoint": state["checkpoints"][candidate],
            "parent_model": state["models"][opponent],
            "parent_actor_checkpoint": state["checkpoints"][opponent],
            "seed": seed + (number - 1) * (games // 2), "games": games,
            "komi": 7.0, "output_directory": output, "shared_output": True, "gate": None,
        })
    atomic_checkpoint(path, state)
    return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-store", type=Path, required=True)
    parser.add_argument("--size", type=int, choices=(13, 19), required=True)
    parser.add_argument("--games", type=int, default=40)
    parser.add_argument("--participants", nargs="+", help="Explicit model names, including the anchor")
    args = parser.parse_args(argv)
    store = args.model_store.resolve()
    path = store / f"ratings/tournament{args.size:02d}.pt"
    with champion_lock(store) as lock:
        state = (torch.load(path, map_location="cpu", weights_only=True) if path.exists()
                 else initialize(store, args.size, args.games, path, args.participants))
        if state["version"] != VERSION or state["root"] != str(store):
            raise ValueError("Incompatible tournament checkpoint")
        if state["board_size"] != args.size:
            raise ValueError("Resume must use the frozen board size")
        if args.participants is not None and state["participants"] != args.participants:
            raise ValueError("Resume must use the frozen participants")
        if state["config"]["gate_games"] != args.games:
            raise ValueError("Resume must use the frozen game count")
        runner = TournamentRunner(store, state, lock)
        runner.verify_runtime()
        for name in state["participants"]:
            runner.check(state["checkpoints"][name])
            runner.check_model(state["models"][name])
        refresh(runner)
        for number, job in enumerate(state["jobs"], 1):
            runner.config = replace(EvaluationConfig.from_config(state["config"]), seed=job["seed"])
            runner.log(f"TOURNAMENT {args.size} {number}/{len(state['jobs'])}: "
                       f"{job['candidate_name']} vs {job['opponent_name']}, {job['games']} games")
            try:
                gate.evaluate(runner, job)
            finally:
                refresh(runner)
            runner.save()
            from . import plot_ratings

            plot_ratings.update(store)
        state["complete"] = True
        runner.save()
        runner.log("TOURNAMENT COMPLETE; champion decisions and 9x9 ratings unchanged")


if __name__ == "__main__":
    main()
