"""Ratings from recorded SGF results, without replay validation or parse caches."""

import argparse
import json
import re
from pathlib import Path

from . import ratings, viewer_jobs
from .evaluation import EvaluationConfig
from .features import inspect_game
from .rated_paths import game_paths

COLUMNS = ["network", "rating", "deviation", "games", "wins", "losses", "draws", "truncated"]
GAME_NAME = re.compile(
    r"^(?P<black>[A-Za-z0-9_-]+)-vs-(?P<white>[A-Za-z0-9_-]+)-seed(?P<seed>\d+)\.sgf$"
)


def network_sort_key(name):
    """Sort network families and revisions numerically, not lexicographically."""
    parts = re.split(r"([0-9]+)", name)
    parts[1::2] = map(int, parts[1::2])
    return parts, name


def refresh(store, config, cache=None, *, visualize=True):
    """Fit header-recorded outcomes; native inspection is only for HTML rendering.

    The optional legacy cache argument is ignored. The returned state contains
    fitted ratings for champion opponent selection, not validated game records.
    """
    from . import lineage_ratings
    from .plot_ratings import update

    store = Path(store).resolve()
    states = lineage_ratings.refresh(store.parent)
    by_name = {name: source for name, source in lineage_ratings.sources(store.parent).items()
               if source["lineage"] == store.name}
    summary = {
        "random" if name == ratings.REFERENCE_ID else name: {
            key: state[key] for key in COLUMNS if key != "network"
        }
        for name, state in states.items()
        if name == ratings.REFERENCE_ID or name in by_name
    }
    update(store)
    pending_reports = [path for path in game_paths(store, size=9)
                       if GAME_NAME.fullmatch(path.name) and not path.with_suffix(".nn.html").is_file()]
    if visualize and pending_reports:
        import torch

        registry_path = store / "champions.json"
        registry = json.loads(registry_path.read_text()) if registry_path.exists() else {}
        evaluator_path = store / "ratings/evaluator.pt"
        evaluator = torch.load(evaluator_path, map_location="cpu", weights_only=True) if evaluator_path.exists() else {}
        skipped = set(registry.get("skipped", {}))

        def abandoned(name):
            if name in skipped:
                return True
            if name == "random" or registry.get("evaluated", {}).get(name, {}).get("complete"):
                return False
            family, round_text = name.rsplit("-r", 1)
            cadence = evaluator.get("family_evaluation_every", {}).get(
                family, registry.get("policy", {}).get("evaluation_every", 1)
            )
            return int(round_text) % cadence != 0

        jobs = []
        for path in pending_reports:
            game = GAME_NAME.fullmatch(path.name)
            if game is None:
                continue
            players = (game["black"], game["white"])
            output = path.with_suffix(".nn.html")
            if output.is_file() or any(abandoned(name) for name in players):
                continue
            if any(name != "random" and (name not in by_name or by_name[name].get("pruned"))
                   for name in players):
                continue
            # Rendering needs positions, unlike the rating fit. Never use this
            # information to approve, reject or rescore a rated game.
            info = inspect_game(path, binary=config.feature_binary)
            metadata = info["root_comment"]
            checkpoints = {metadata[key]: Path(by_name[name]["checkpoint"]["path"])
                           for key, name in zip(("model", "opponent"), players, strict=True)
                           if name != "random"}
            jobs.append((path, output, info, checkpoints, config.feature_binary))
        viewer_jobs.generate(jobs)
    return {"states": states}, summary


def refresh_board(store, size):
    from . import lineage_ratings

    return lineage_ratings.refresh_board(Path(store).resolve().parent, size)


def main(argv=None):
    import torch

    from . import lineage_ratings, plot_ratings
    from .rate_saved import champion_lock
    from .train import atomic_checkpoint

    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--model-store", type=Path)
    selection.add_argument("--artifacts-root", type=Path, help="rebuild joint cross-lineage ratings")
    args = parser.parse_args(argv)
    if args.artifacts_root is not None:
        root = args.artifacts_root.resolve()
        summary = lineage_ratings.refresh(root)
        for size in (13, 19):
            lineage_ratings.refresh_board(root, size)
        stores = sorted(root.glob("*/champions.json"))
        if stores:
            plot_ratings.update(stores[0].parent)
    else:
        store = args.model_store.resolve()
        state_path = store / "ratings/evaluator.pt"
        with champion_lock(store):
            if not state_path.is_file():
                parser.error("start rate-saved first to create the evaluator")
            state = torch.load(state_path, map_location="cpu", weights_only=True)
            for size in (13, 19):
                refresh_board(store, size)
            state["rating_cache"], summary = refresh(
                store, EvaluationConfig.from_config(state["config"])
            )
            atomic_checkpoint(state_path, state)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
