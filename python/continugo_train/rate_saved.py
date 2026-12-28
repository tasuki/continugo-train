"""One shared evaluator, one model copy, date-grouped SGFs as the game records."""

import argparse
import fcntl
import json
import os
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path

import torch

from . import archive, gate, plot_ratings, rating_store, ratings, timing
from .evaluation import EvaluationConfig, EvaluationRunner
from .loop import atomic_bytes
from .paths import utc_now
from .saved_models import saved_sources
from .train import atomic_checkpoint, feature_spec

INITIAL_SEED = 97000000

LEGACY_POLICY = {
    "evaluation_every": 5,
    "win_rate_required": 0.7,
    "screen_games": 10,
    "extension_games": 30,
    "history_opponents": 3,
    "history_games": 50,
}
POLICY = {
    "evaluation_every": 5,
    "win_rate_required": 0.7,
    "challenge_games": 100,
    "history_opponents": 3,
    "history_games": 100,
    "anchor_sizes": [13, 19],
}


def history_opponents(opponent, registry, models):
    """Return the defeated champion and its two immediate predecessors, if available."""
    history = [entry["model"] for entry in registry["history"]]
    for index in range(len(history) - 1, -1, -1):
        if history[index] == opponent:
            start = max(0, index - (POLICY["history_opponents"] - 1))
            return [opponent, *(
                name for name in reversed(history[start:index]) if name == "random" or name in models
            )]
    raise ValueError(f"defeated champion missing from history: {opponent}")


def challenge_decision(report):
    if report["games"] != POLICY["challenge_games"]:
        raise ValueError("challenge game count disagrees with policy")
    return (
        "promoted"
        if report["wins"] / report["games"] >= POLICY["win_rate_required"]
        else "challenge-failed"
    )


@contextmanager
def champion_lock(store):
    directory = store / "ratings"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".evaluator.lock").open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("another evaluator is running") from error
        yield stream.fileno()


def load_champions(store):
    path = store / "champions.json"
    if path.is_symlink():
        raise ValueError("champion registry cannot be a symlink")
    if path.exists():
        value = json.loads(path.read_text())
        for obsolete in ("challenge_every", "reference_games"):
            value.get("policy", {}).pop(obsolete, None)
        if value.get("policy") not in (POLICY, LEGACY_POLICY) or "champion" not in value:
            raise ValueError("incompatible champion policy")
        compact_champions(value)
        return value
    return {
        "policy": dict(POLICY),
        "champion": "random",
        "history": [{"model": "random"}],
        "evaluated": {},
        "pending": None,
        "next_seed": INITIAL_SEED,
    }


def compact_champions(registry):
    """Keep recovery/evidence metadata, not derived skips or duplicated audit payloads."""
    skipped = {
        name: receipt
        for name, receipt in registry.get("skipped", {}).items()
        if receipt.get("reason") != "off-cycle"
    }
    if skipped:
        registry["skipped"] = skipped
    else:
        registry.pop("skipped", None)
    for field in ("policy_changes", "runtime_changes", "family_evaluation_every"):
        registry.pop(field, None)


def save_champions(store, registry):
    compact_champions(registry)
    path = store / "champions.json"
    atomic_bytes(path, (json.dumps(registry, indent=2) + "\n").encode())
    with path.open("rb") as stream:
        os.fsync(stream.fileno())
    archive.sync_directory(path.parent)


class ArtifactRunner(EvaluationRunner):
    def verify_runtime(self):
        # Single-board jobs override the mix, not the evaluator's frozen runtime settings.
        original = self.config
        self.config = getattr(self, "_base_match_config", original)
        try:
            super().verify_runtime()
        finally:
            self.config = original

    def execute(self, command, logfile, environment=None):
        journal = os.environ.get(timing.ENVIRONMENT)
        if journal:
            with timing.measure(journal, "arena"):
                return super().execute(command, logfile, environment)
        return super().execute(command, logfile, environment)

    def save(self):
        atomic_checkpoint(self.root / "ratings/evaluator.pt", self.state)

    def log(self, text):
        print(text, flush=True)
        with (self.root / "ratings/evaluator.log").open("a") as stream:
            stream.write(text + "\n")


def model_references(store, sources):
    models, checkpoints = {}, {}
    for source in sources.values():
        name = source["id"]

        def record(key, source=source):
            path = Path(source[key]["path"])
            if path.is_symlink() or not path.resolve().is_relative_to(store):
                raise ValueError("saved models must live directly inside the artifact store")
            return {"path": str(path.relative_to(store)), "sha256": source[key]["sha256"]}

        checkpoints[name] = record("checkpoint")
        models[name] = {
            "directory": str(Path(source["checkpoint"]["path"]).parent.relative_to(store)),
            "checkpoint_sha256": source["checkpoint_sha256"],
            "network_name": source["network_name"],
            "encoder": record("encoder"),
            "policy": record("policy"),
        }
    return models, checkpoints


def initialize(store, args):
    sources = {
        key: value
        for key, value in saved_sources(store).items()
        if value["family"] == (args.family or "cg5")
    }
    if not sources:
        raise ValueError("no saved models for this family")
    pool = sorted(sources.values(), key=lambda value: value["round"])
    source = pool[-1]["source_context"]
    if source is None:
        raise ValueError(
            "training runtime not found; keep the source run when creating an evaluator"
        )
    base = EvaluationConfig.from_config(source["config"])
    native = Path(base.selfplay_binary).parent
    if args.sizes not in (None, (9,)):
        raise ValueError("champion challenges are fixed to 9×9")
    config = replace(
        base,
        model_store=str(store),
        sizes=(9,),
        size_weights="uniform",
        gate_games=POLICY["challenge_games"],
        reference_games=POLICY["history_games"],
        gate_simulations=(
            args.simulations if args.simulations is not None else EvaluationConfig.gate_simulations
        ),
        gate_max_moves=EvaluationConfig.gate_max_moves,
        reference_max_moves=EvaluationConfig.reference_max_moves,
        device=args.device or "cuda",
        seed=args.seed if args.seed is not None else INITIAL_SEED,
        arena_binary=source["config"].get("arena_binary", str(native / "arena")),
        rating_binary=source["config"].get("rating_binary", str(native / "rating")),
    )
    config.validate()
    models, checkpoints = model_references(store, sources)
    state = {
        "root": str(store),
        "family": args.family or "cg5",
        "policy": dict(POLICY),
        "config": asdict(config),
        "feature_spec": source["feature_spec"],
        "rating_protocol": ratings.protocol(config),
        "runtime_fingerprints": source["runtime_fingerprints"],
        "models": models,
        "checkpoints": checkpoints,
        "candidates": [value["id"] for value in pool],
        "matches": {},
        "trials": {},
        "rating_cache": {},
    }
    atomic_checkpoint(store / "ratings/evaluator.pt", state)
    return state


def play_match(runner, registry, candidate, opponent, kind, games, *, size=None):
    state = runner.state
    key = f"{candidate}:{kind}:{opponent}"
    if size is not None:
        key += f":{size:02d}"
    neural = opponent != "random"
    if key not in state["matches"]:
        seed = registry["next_seed"]
        if seed + games // 2 > 2**64:
            raise ValueError("evaluation seeds overflow u64")
        registry["next_seed"] += games // 2
        save_champions(runner.root, registry)
        state["matches"][key] = {
            "number": 1,
            "output_directory": f"sgfs/{utc_now().date().isoformat()}",
            "shared_output": True,
            "candidate_name": candidate,
            "opponent_name": opponent,
            "model": state["models"][candidate],
            "checkpoint": state["checkpoints"][candidate],
            "seed": seed,
            "games": games,
            "kind": kind,
            **({"board_size": size} if size is not None else {}),
            "opponent": opponent,
            "gate": None,
            "reference": None,
        }
        if neural:
            state["matches"][key].update(
                parent_model=state["models"][opponent],
                parent_actor_checkpoint=state["checkpoints"][opponent],
            )
        runner.save()
    job = state["matches"][key]
    match_key = "gate" if neural else "reference"
    runner.check(job["checkpoint"])
    runner.check_model(job["model"])
    if neural:
        runner.check(job["parent_actor_checkpoint"])
        runner.check_model(job["parent_model"])
    for record in (job[match_key] or {}).get("games", []):
        if record:
            runner.check(record)
    original = runner.config
    if job["games"] != games or job.get("board_size") != size:
        raise ValueError(f"saved match settings changed: {key}")
    runner.config = replace(
        original, seed=job["seed"], gate_games=games, reference_games=games,
        **({"sizes": (size,), "size_weights": "uniform"} if size is not None else {}),
    )
    runner._base_match_config = original
    try:
        gate.evaluate(runner, job, reference=not neural)
        match = job[match_key]
        if not match.get("rated"):
            if size in (13, 19):
                rating_store.refresh_board(runner.root, size)
            else:
                state["rating_cache"], _summary = rating_store.refresh(runner.root)
            match["rated"] = True
            runner.save()
        return match["report"]
    finally:
        runner.config = original
        del runner._base_match_config


def evaluate(runner, registry):
    state = runner.state
    if registry["champion"] != "random" and registry["champion"] not in state["models"]:
        raise ValueError("current champion model unavailable")
    skipped = registry.get("skipped", {})
    for number, candidate in enumerate(state["candidates"], 1):
        if registry["evaluated"].get(candidate, {}).get("complete") or candidate in skipped:
            continue
        family, round_text = candidate.rsplit("-r", 1)
        round_number = int(round_text)
        cadence = state.get("family_evaluation_every", {}).get(family)
        evaluation_every = cadence or state["policy"]["evaluation_every"]
        if round_number % evaluation_every != 0:
            if registry["pending"] == candidate:
                registry["pending"] = None
                save_champions(runner.root, registry)
            runner.log(
                f"Skipped {candidate}: all evaluation is restricted to multiples of {evaluation_every}"
            )
            continue
        if registry["pending"] not in {None, candidate}:
            raise ValueError("resume the pending candidate before changing the queue")
        registry["pending"] = candidate
        save_champions(runner.root, registry)
        if candidate not in state["trials"]:
            state["trials"][candidate] = {
                "opponent": registry["champion"],
                "decision": None,
                "history_opponents": None,
            }
            runner.save()
        trial = state["trials"][candidate]
        opponent = trial["opponent"]
        runner.log(
            f"Candidate {number}/{len(state['candidates'])}: {candidate} vs champion {opponent}"
        )
        if trial["decision"] is None:
            challenge = play_match(
                runner, registry, candidate, opponent, "champion-challenge",
                POLICY["challenge_games"], size=9,
            )
            trial["challenge"] = challenge
            trial["decision"] = challenge_decision(challenge)
            runner.save()
        if candidate not in registry["evaluated"]:
            if registry["champion"] != opponent:
                raise ValueError("champion changed during the frozen challenge")
            receipt = {
                "decision": trial["decision"],
                "opponent": opponent,
                "total_wins": trial["challenge"]["wins"],
                "challenge_games": trial["challenge"]["games"],
                "complete": False,
                "recorded_at": utc_now().isoformat(),
            }
            registry["evaluated"][candidate] = receipt
            if trial["decision"] == "promoted":
                registry["champion"] = candidate
                registry["history"].append(
                    {
                        "model": candidate,
                        "opponent": opponent,
                        "recorded_at": receipt["recorded_at"],
                    }
                )
            save_champions(runner.root, registry)
            plot_ratings.update(runner.root)
        # Promotion is committed before the bounded historical calibration matches.
        if trial["history_opponents"] is None:
            opponents = []
            if trial["decision"] == "promoted":
                opponents = history_opponents(opponent, registry, state["models"])
            trial["history_opponents"] = opponents
            runner.save()
        if trial["decision"] == "promoted":
            # Anchor against the frozen opponent, not the now-updated champion head.
            for size in POLICY["anchor_sizes"]:
                play_match(
                    runner, registry, candidate, opponent, "anchor", POLICY["history_games"],
                    size=size,
                )
        for historical in trial["history_opponents"]:
            play_match(
                runner, registry, candidate, historical, "history", POLICY["history_games"],
                size=9,
            )
        registry["evaluated"][candidate]["complete"] = True
        registry["pending"] = None
        save_champions(runner.root, registry)
        plot_ratings.update(runner.root)
        runner.log(f"Finished {candidate}: {trial['decision']}; champion={registry['champion']}")


def validate_evaluation_model(saved, reference_spec):
    """Check the evaluation interface, not the model's private architecture.

    Matches use exported encoder/policy graphs, not the current Python network
    class. Older checkpoints may have different heads and config fields.
    """
    spec = saved["feature_spec"]
    expected = feature_spec(spec["samples_per_diameter"], schema=spec["schema"])
    config = saved["config"]
    # Head/trunk contracts belong to the exported model, not the match interface.
    private = {"trunk", "value"}
    interface = lambda value: {k: v for k, v in value.items() if k not in private}
    if interface(spec) != interface(expected) or (
        config["input_planes"] != len(spec["coarse"])
        or config["move_features"] != len(spec["moves"])
        or config.get("global_inputs", 0) != len(spec.get("globals", []))
    ):
        raise ValueError("incompatible feature semantics/architecture")
    # Each evaluator validates its own policy partition above. A match shares
    # game coordinates and search settings, not the models' raster convention.
    if spec["samples_per_diameter"] != reference_spec["samples_per_diameter"]:
        raise ValueError("incompatible evaluation density")


def upgrade_runtime(runner, registry, directory):
    """Explicit, audited executable upgrade; never reset ratings or the champion."""
    directory = Path(directory).resolve()
    names = {
        key: directory / name
        for key, name in (
            ("selfplay_binary", "continugo-train"),
            ("feature_binary", "features"),
            ("arena_binary", "arena"),
            ("rating_binary", "rating"),
        )
    }
    for path in names.values():
        if not path.is_file():
            raise ValueError(f"missing evaluation runtime executable: {path}")
    previous_config = dict(runner.state["config"])
    config = EvaluationConfig.from_config(
        {**previous_config, **{k: str(v) for k, v in names.items()}}
    )
    config.validate()
    previous_protocol = runner.state["rating_protocol"]
    protocol = ratings.protocol(config, version=previous_protocol["version"])
    for key in previous_protocol:
        if key not in ("arena_sha256", "rating_sha256") and protocol[key] != previous_protocol[key]:
            raise ValueError(f"runtime upgrade would change evaluation setting {key}")
    fingerprints = {
        "selfplay": archive.digest(names["selfplay_binary"]),
        "features": archive.digest(names["feature_binary"]),
    }
    if (
        all(previous_config.get(k) == str(v) for k, v in names.items())
        and protocol == previous_protocol
        and fingerprints == runner.state["runtime_fingerprints"]
    ):
        return
    if registry.get("pending") is not None:
        raise ValueError("finish the pending champion evaluation before upgrading runtime")
    recorded = utc_now().strftime("%Y%m%d-%H%M%S-%f")
    backup = runner.root / "ratings" / "runtime-upgrades" / recorded
    backup.mkdir(parents=True)
    atomic_checkpoint(backup / "evaluator.pt", runner.state)
    atomic_bytes(backup / "champions.json", (json.dumps(registry, indent=2) + "\n").encode())
    change = {
        "recorded_at": utc_now().isoformat(),
        "previous_config": previous_config,
        "previous_protocol": previous_protocol,
        "protocol": protocol,
        "executables": {k: {"path": str(v), "sha256": archive.digest(v)} for k, v in names.items()},
        "backup": str(backup),
        "champion_preserved": registry["champion"],
    }
    runner.state["config"].update({k: str(v) for k, v in names.items()})
    runner.state["runtime_fingerprints"] = fingerprints
    runner.state["rating_protocol"] = protocol
    runner.state.setdefault("runtime_changes", []).append(change)
    runner.config = config
    runner.save()
    save_champions(runner.root, registry)
    runner.log(f"Evaluation runtime upgraded: {directory}; champion/history preserved")


def include_family(runner, registry, family, cadence=None):
    """Append compatible saved models without resetting the shared champion/history."""
    sources = {
        key: value for key, value in saved_sources(runner.root).items() if value["family"] == family
    }
    if not sources:
        raise ValueError(f"no saved models for family {family}")
    models, checkpoints = model_references(runner.root, sources)
    state = runner.state
    ordered = sorted(sources.values(), key=lambda source: source["round"])
    added = []
    for source in ordered:
        name = source["id"]
        if name in state["models"]:
            if (
                state["models"][name] != models[name]
                or state["checkpoints"][name] != checkpoints[name]
            ):
                raise ValueError(f"saved model identity changed: {name}")
        else:
            saved = torch.load(source["checkpoint"]["path"], map_location="cpu", weights_only=True)
            validate_evaluation_model(saved, state["feature_spec"])
            added.append(name)
    old_cadence = state.get("family_evaluation_every", {}).get(family)
    if cadence is not None and cadence <= 0:
        raise ValueError("family evaluation cadence must be positive")
    state["models"].update(models)
    state["checkpoints"].update(checkpoints)
    for source in ordered:
        if source["id"] not in state["candidates"]:
            state["candidates"].append(source["id"])
    if cadence is not None:
        state.setdefault("family_evaluation_every", {})[family] = cadence
        # A cadence change can make previously skipped models eligible. Never
        # discard completed evidence or alter another family's cadence.
        for source in ordered:
            name = source["id"]
            if source["round"] % cadence == 0:
                registry.get("skipped", {}).pop(name, None)
                if name in state.get("skipped", []):
                    state["skipped"].remove(name)
    if added or cadence is not None and cadence != old_cadence:
        change = {
            "family": family,
            "added_models": added,
            "evaluation_every": cadence if cadence is not None else old_cadence,
            "recorded_at": utc_now().isoformat(),
        }
        state.setdefault("policy_changes", []).append(change)
    runner.save()
    save_champions(runner.root, registry)


def upgrade_policy(runner, registry):
    """Switch at an idle boundary; checkpoint first so an interrupted upgrade is retryable."""
    state = runner.state
    if state["policy"] == registry["policy"] == POLICY:
        return
    if registry.get("pending") is not None or any(
        not receipt.get("complete") for receipt in registry["evaluated"].values()
    ):
        raise ValueError("finish the pending evaluation with the old evaluator before upgrading policy")
    if registry["policy"] != LEGACY_POLICY:
        raise ValueError("incompatible champion policy upgrade")
    if state["policy"] == LEGACY_POLICY:
        recorded = utc_now().strftime("%Y%m%d-%H%M%S-%f")
        backup = runner.root / "ratings" / "policy-upgrades" / recorded
        backup.mkdir(parents=True)
        atomic_checkpoint(backup / "evaluator.pt", state)
        atomic_bytes(backup / "champions.json", (runner.root / "champions.json").read_bytes())
        # Off-cycle abandoned trials cannot supply a decision or opponent to the new policy.
        for name in list(state["trials"]):
            if name not in registry["evaluated"]:
                state.setdefault("abandoned_legacy_trials", {})[name] = state["trials"].pop(name)
        state["policy"] = dict(POLICY)
        state.setdefault("policy_changes", []).append({
            "previous_policy": dict(LEGACY_POLICY), "policy": dict(POLICY),
            "recorded_at": utc_now().isoformat(), "backup": str(backup),
        })
        runner.save()
    elif state["policy"] != POLICY or not any(
        change.get("previous_policy") == LEGACY_POLICY and change.get("policy") == POLICY
        for change in state.get("policy_changes", [])
    ):
        raise ValueError("incompatible evaluator policy upgrade")
    registry["policy"] = dict(POLICY)
    save_champions(runner.root, registry)
    runner.log("Champion policy upgraded; champion/history preserved, no games launched")


def run(args):
    if args.model_store is None:
        raise ValueError("--model-store is required")
    store = args.model_store.resolve()
    archive.initialize_store(store)
    with champion_lock(store) as lock:
        path = store / "ratings/evaluator.pt"
        if args.resume:
            if any(
                getattr(args, name) is not None
                for name in ["family", "simulations", "seed", "device", "sizes"]
            ):
                raise ValueError("resume restores frozen settings")
            state = torch.load(path, map_location="cpu", weights_only=True)
            for obsolete in ("challenge_every", "reference_games"):
                state.get("policy", {}).pop(obsolete, None)
            if state.get("root") != str(store) or state.get("policy") not in (POLICY, LEGACY_POLICY):
                raise ValueError("incompatible or relocated evaluator checkpoint")
        else:
            if path.exists():
                raise ValueError("the shared evaluator exists; use --resume")
            state = initialize(store, args)
        # Ignore the removed generic report threshold in historical state.
        state["config"].pop("acceptance_rate", None)
        runner = ArtifactRunner(store, state, lock)
        runner.verify_runtime()
        registry = load_champions(store)
        if args.upgrade_policy:
            upgrade_policy(runner, registry)
            return {"status": "policy-ready"}
        if state["policy"] != POLICY or registry["policy"] != POLICY:
            raise ValueError("run --resume --upgrade-policy before evaluating with the new policy")
        if args.upgrade_runtime is not None:
            upgrade_runtime(runner, registry, args.upgrade_runtime)
            runner.verify_runtime()
        if args.include_family:
            include_family(runner, registry, args.include_family, args.family_evaluation_every)
        if not registry["evaluated"] and not state["matches"]:
            registry["next_seed"] = state["config"]["seed"]
        evaluate(runner, registry)
        runner.log("Evaluation complete; training and publication unchanged")
        return {"models": len(state["candidates"]), "status": "complete"}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-store", type=Path, required=True, help="lineage artifact root"
    )
    parser.add_argument("--family", help="model family to evaluate (default cg5)")
    parser.add_argument(
        "--simulations", type=int,
        help=f"fixed simulations per neural move (default {EvaluationConfig.gate_simulations})"
    )
    parser.add_argument(
        "--sizes", type=lambda text: tuple(int(size) for size in text.split(",")),
        help="compatibility option; champion challenges are always 9×9",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--upgrade-runtime",
        type=Path,
        help="explicitly upgrade evaluator executables from DIR, preserving champion/history",
    )
    parser.add_argument(
        "--include-family", help="append saved models to the existing shared evaluator"
    )
    parser.add_argument(
        "--family-evaluation-every",
        type=int,
        help="evaluation/challenge cadence for --include-family only (1 = every model)",
    )
    parser.add_argument(
        "--upgrade-policy", action="store_true",
        help="migrate an idle existing evaluator to the current champion policy without playing games",
    )
    args = parser.parse_args(argv)
    if args.upgrade_policy and (
        not args.resume or args.upgrade_runtime is not None or args.include_family
    ):
        parser.error("--upgrade-policy requires --resume and cannot be combined with other updates")
    if args.family_evaluation_every is not None and (
        not args.include_family or args.family_evaluation_every <= 0
    ):
        parser.error("positive --family-evaluation-every requires --include-family")
    return args


def main(argv=None):
    try:
        run(parse_args(argv))
    except KeyboardInterrupt:
        raise SystemExit("Interrupted; resume with --resume") from None
    except (ValueError, OSError, RuntimeError) as error:
        raise SystemExit(f"rate-saved error: {error}") from error


if __name__ == "__main__":
    main()
