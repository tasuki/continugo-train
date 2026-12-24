"""Ratings from recorded SGF results, without replay validation or parse caches."""

import argparse
import json
import re
from pathlib import Path

from . import ratings

COLUMNS = ["network", "rating", "deviation", "games", "wins", "losses", "draws", "truncated"]
GAME_NAME = re.compile(
    r"^(?P<black>[A-Za-z0-9_-]+)-vs-(?P<white>[A-Za-z0-9_-]+)-seed(?P<seed>\d+)\.sgf$"
)


def network_sort_key(name):
    """Sort network families and revisions numerically, not lexicographically."""
    parts = re.split(r"([0-9]+)", name)
    parts[1::2] = map(int, parts[1::2])
    return parts, name


def refresh(store, config=None, cache=None):
    """Fit recorded outcomes without replaying games or generating viewers.

    Legacy config and cache arguments are ignored. The returned state contains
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
            state["rating_cache"], summary = refresh(store)
            atomic_checkpoint(state_path, state)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
