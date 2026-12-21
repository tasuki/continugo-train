"""Adaptive 9x9 champion calibration with a fixed, restartable game budget.

Match selection maximizes expected reduction in the sum of the target champions'
marginal rating variances, using the full joint covariance (not independent RDs).
Historical evidence is preserved; this never makes promotion decisions.
"""

import argparse
import json
import math
import subprocess
from dataclasses import asdict, replace
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from . import gate, joint_ratings, rating_store, ratings
from .evaluation import EvaluationConfig
from .paths import utc_now
from .rate_saved import ArtifactRunner, champion_lock, load_champions, save_champions
from .rated_paths import game_paths
from .rated_sgf import outcome
from .runtime import inference_environment
from .selfplay import arguments
from .train import atomic_checkpoint

VERSION = "joint-champion-calibration-v1"


def records(root):
    directories = [p.parent for p in sorted(root.glob("*/champions.json"))]
    result = []
    for directory in [*directories, root]:
        for path in game_paths(directory, size=9):
            record = outcome(path)
            if record is None:
                continue
            for color in ("black", "white"):
                if record[color] == "random":
                    record[color] = ratings.REFERENCE_ID
            result.append(record)
    return result


def select_match(states, players, covariance, targets, games):
    """Local Fisher-information forecast; draws/truncations are not predicted.

    Sherman-Morrison evaluates the covariance after an expected batch. Random is
    fixed and has no covariance column. Forecasts are planning heuristics, not
    guarantees of achieved precision or a change to the actual rating fit.
    """
    index = {name: i for i, name in enumerate(players)}
    target_indices = [index[name] for name in targets]
    best = None
    scale = math.log(10) / 400
    for a, b in combinations([ratings.REFERENCE_ID, *targets], 2):
        contrast = np.zeros(len(players))
        if a in index:
            contrast[index[a]] += 1
        if b in index:
            contrast[index[b]] -= 1
        logit = scale * (states[a]["rating"] - states[b]["rating"])
        probability = math.exp(-float(np.logaddexp(0, -logit)))
        precision = games * scale**2 * probability * (1 - probability)
        influence = covariance @ contrast
        gain = float(precision * np.sum(influence[target_indices] ** 2)
                     / (1 + precision * (contrast @ influence)))
        if best is None or gain > best[0]:
            best = (gain, a, b, probability)
    gain, a, b, probability = best
    return {"players": [a, b], "expected_variance_reduction": gain,
            "expected_score_first": probability}


def target_estimates(states, targets):
    return {name: {"rating": states[name]["rating"],
                   "two_sigma": 2 * states[name]["deviation"],
                   "games": states[name]["games"]} for name in targets}


class CalibrationRunner(ArtifactRunner):
    def save(self):
        atomic_checkpoint(self.root / self.state["state_path"], self.state)

    def log(self, text):
        print(text, flush=True)
        with (self.root / self.state["log_path"]).open("a") as stream:
            stream.write(text + "\n")


def initialize(store, path, games, batch_games, lock):
    if games <= 0 or batch_games <= 0 or batch_games % 2 or games % batch_games:
        raise ValueError("positive game budget divisible by an even batch size required")
    source = torch.load(store / "ratings/evaluator.pt", map_location="cpu", weights_only=True)
    ArtifactRunner(store, source, lock).verify_runtime()
    registry = load_champions(store)
    if registry["pending"] is not None:
        raise ValueError("finish pending champion evaluation first")
    targets = list(dict.fromkeys(entry["model"] for entry in registry["history"]
                                if entry["model"] != "random"))
    if len(targets) < 2:
        raise ValueError("at least two neural champions required")
    config = replace(EvaluationConfig.from_config(source["config"]), sizes=(9,),
                     size_weights="9:1", gate_games=batch_games, reference_games=batch_games)
    config.validate()
    protocol = ratings.protocol(config)
    if protocol != source["rating_protocol"]:
        raise ValueError("source must already be a current 9x9 evaluator")
    library, environment = inference_environment(config.device, config.ort_library)
    checker = ArtifactRunner(store, source, lock)
    for name in targets:
        checker.check(source["checkpoints"][name])
        directory = checker.check_model(source["models"][name])
        command = [config.arena_binary, "--candidate", str(directory), "--reference-random",
                   "--check-models", "--output", str(store / "ratings/unused-calibration-check"),
                   "--sizes", "9", "--size-weights", "9:1", "--games", "2",
                   "--max-moves", str(config.gate_max_moves), "--device", config.device,
                   "--ort-library", str(library)]
        command += arguments(config.search() | config.inference())
        result = subprocess.run(command, env=environment, capture_output=True, text=True,
                                pass_fds=(lock,), check=False)
        if result.returncode:
            raise RuntimeError(f"model check failed for {name}: {result.stdout}\n{result.stderr}")
        print(f"CUDA model check passed: {name}", flush=True)
    states, _, _ = joint_ratings.fit_with_covariance(records(store.parent))
    if any(name not in states for name in targets):
        raise ValueError("every champion must already have rating evidence")
    seed = registry["next_seed"]
    end = seed + games // 2
    if end > 2**64:
        raise ValueError("seed overflow")
    # Reserve the entire budget before creating the state, so crashes cannot reuse seeds.
    registry["next_seed"] = end
    save_champions(store, registry)
    state = {
        "version": VERSION, "root": str(store), "created_at": utc_now().isoformat(),
        "state_path": str(path.relative_to(store)),
        "log_path": str(path.with_suffix(".log").relative_to(store)),
        "games": games, "batch_games": batch_games, "targets": targets,
        "seed_range": [seed, end], "config": asdict(config),
        "feature_spec": source["feature_spec"], "rating_protocol": protocol,
        "runtime_fingerprints": source["runtime_fingerprints"],
        "models": {name: source["models"][name] for name in targets},
        "checkpoints": {name: source["checkpoints"][name] for name in targets},
        "initial_estimates": target_estimates(states, targets),
        "registry": registry, "jobs": [], "complete": False,
    }
    atomic_checkpoint(path, state)
    return state


def add_job(runner):
    state = runner.state
    states, players, covariance = joint_ratings.fit_with_covariance(records(runner.root.parent))
    choice = select_match(states, players, covariance, state["targets"], state["batch_games"])
    a, b = choice["players"]
    reference = ratings.REFERENCE_ID in (a, b)
    candidate, opponent = (b, "random") if reference else (a, b)
    config = runner.config
    job = {
        "number": 1, "candidate_name": candidate, "opponent_name": opponent,
        "model": state["models"][candidate], "checkpoint": state["checkpoints"][candidate],
        "seed": state["seed_range"][0] + len(state["jobs"]) * state["batch_games"] // 2,
        "games": state["batch_games"], "komi": config.komi,
        "output_directory": f"sgfs/09/{utc_now().date().isoformat()}",
        "shared_output": True, "gate": None, "reference": None,
        "selection": choice, "estimates_before": target_estimates(states, state["targets"]),
        "started_at": utc_now().isoformat(), "ratings_refreshed": False,
    }
    if not reference:
        job.update(parent_model=state["models"][opponent],
                   parent_actor_checkpoint=state["checkpoints"][opponent])
    state["jobs"].append(job)
    runner.save()
    return job


def run(runner):
    state = runner.state
    planned = state["games"] // state["batch_games"]
    if state["complete"]:
        runner.log("Already complete; no games started")
        return
    registry_before = (runner.root / "champions.json").read_bytes()
    while True:
        pending = [job for job in state["jobs"] if not job["ratings_refreshed"]]
        if pending:
            job = pending[0]
        elif len(state["jobs"]) < planned:
            job = add_job(runner)
        else:
            break
        runner.config = replace(EvaluationConfig.from_config(state["config"]), seed=job["seed"])
        runner.log(f"CALIBRATION {state['jobs'].index(job) + 1}/{planned}: "
                   f"{job['candidate_name']} vs {job['opponent_name']}, {job['games']} games")
        try:
            gate.evaluate(runner, job, reference=job["opponent_name"] == "random")
        finally:
            estimates, _ = rating_store.refresh(runner.root, runner.config, visualize=False)
            state["latest_estimates"] = target_estimates(estimates["states"], state["targets"])
            runner.save()
        job["ratings_refreshed"] = True
        job["finished_at"] = utc_now().isoformat()
        runner.save()
        for name, estimate in state["latest_estimates"].items():
            runner.log(f"PRECISION {name}: {estimate['rating']:.1f} ± "
                       f"{estimate['two_sigma']:.1f} (2σ)")
        assert (runner.root / "champions.json").read_bytes() == registry_before
    state["complete"] = True
    state["finished_at"] = utc_now().isoformat()
    runner.save()
    runner.log(f"COMPLETE: {state['games']} new 9x9 rated games; champion decisions unchanged")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-store", type=Path, required=True)
    parser.add_argument("--games", type=int, default=4000)
    parser.add_argument("--batch-games", type=int, default=40)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)
    store = args.model_store.resolve()
    path = store / f"ratings/champion-precision09-{args.games}.pt"
    with champion_lock(store) as lock:
        state = (torch.load(path, map_location="cpu", weights_only=True) if path.exists()
                 else initialize(store, path, args.games, args.batch_games, lock))
        if (state["version"] != VERSION or state["root"] != str(store)
                or state["games"] != args.games or state["batch_games"] != args.batch_games):
            raise ValueError("incompatible frozen calibration schedule")
        runner = CalibrationRunner(store, state, lock)
        runner.verify_runtime()
        for name in state["targets"]:
            runner.check(state["checkpoints"][name])
            runner.check_model(state["models"][name])
        if args.prepare_only:
            states, players, covariance = joint_ratings.fit_with_covariance(records(store.parent))
            print(json.dumps({"state": str(path), "targets": state["targets"],
                              "games": state["games"], "seed_range": state["seed_range"],
                              "estimates": target_estimates(states, state["targets"]),
                              "next_match": select_match(states, players, covariance,
                                                         state["targets"], state["batch_games"])}, indent=2))
        else:
            run(runner)


if __name__ == "__main__":
    main()
