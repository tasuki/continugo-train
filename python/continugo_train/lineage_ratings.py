"""Joint ratings from recorded SGF players/results, without game validation.

The joint fit pools komi settings: it estimates one strength per checkpoint.
"""

import csv
import fcntl
import json
import re
from contextlib import contextmanager
from pathlib import Path

from . import joint_ratings, ratings
from .rated_paths import game_paths
from .rated_sgf import outcome, properties
from .rating_store import COLUMNS, GAME_NAME, network_sort_key


@contextmanager
def joint_lock(root):
    directory = Path(root) / "ratings"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".joint.lock").open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def sources(root):
    """Catalog saved models, plus archived players whose models were pruned."""
    result = {}
    for registry in sorted(Path(root).glob("*/champions.json")):
        store = registry.parent
        pruned = store / "ratings/pruned-models.json"
        if pruned.is_file():
            for source in json.loads(pruned.read_text()).values():
                result[source["id"]] = {**source, "lineage": store.name, "pruned": True}
        for path in sorted(store.glob("models/*/r*/metadata.json")):
            source = json.loads(path.read_text())
            name = f"{source['family']}-r{source['round']:04d}"
            result[name] = {**source, "id": name, "lineage": store.name,
                            "checkpoint": {"path": str(path.parent / "checkpoint.pt")}}
        for path in game_paths(store):
            match = GAME_NAME.fullmatch(path.name)
            if match is None:
                continue
            missing = [color for color in ("black", "white")
                       if match[color] != "random" and match[color] not in result]
            if not missing:
                continue
            root_properties = properties(path)
            metadata = json.loads(root_properties.get("C", ["{}"])[0])
            for color in missing:
                name = match[color]
                result[name] = {
                    "id": name,
                    "checkpoint_sha256": metadata.get("model" if color == "black" else "opponent", name),
                    "network_name": root_properties.get("PB" if color == "black" else "PW", [name])[0].removeprefix("neural-"),
                    "lineage": store.name,
                    "pruned": True,
                }
    return result


def network_order(catalog):
    """Reference first, then lineage and checkpoint in natural numeric order."""
    def natural(value):
        return tuple(int(part) if part.isdigit() else part for part in re.split(r"(\d+)", value))

    return [
        ratings.REFERENCE_ID,
        *sorted(catalog, key=lambda name: (natural(catalog[name]["lineage"]), natural(name), name)),
    ]


def refresh(root, feature_binary=None):
    """Read small SGF headers and fit; no validation cache or native inspector."""
    root = Path(root).resolve()
    with joint_lock(root):
        return _refresh(root)


def refresh_board(root, size):
    """Independently fit all archived evidence for a larger board."""
    if size not in (13, 19):
        raise ValueError("larger-board ratings require size 13 or 19")
    root = Path(root).resolve()
    with joint_lock(root):
        return _refresh(root, size)


def _refresh(root, size=9):
    catalog = sources(root)
    directories = [registry.parent for registry in sorted(root.glob("*/champions.json"))]
    records = [record for store in [*directories, root]
               for path in game_paths(store, size=size) if (record := outcome(path)) is not None]
    if size != 9 and not records:
        return {}
    # The fitter's reference ID differs from the public filename "random".
    for record in records:
        for color in ("black", "white"):
            if record[color] == "random":
                record[color] = ratings.REFERENCE_ID
    names = {record[color] for record in records for color in ("black", "white")}
    pin = ({"reference": joint_ratings.DISPLAY_ANCHOR, "rating": joint_ratings.DISPLAY_RATING}
           if joint_ratings.DISPLAY_ANCHOR in names else {})
    states = joint_ratings.fit(records, **pin)
    order = network_order(catalog)
    # Shared-root participants normally exist in a lineage catalog. Keep results
    # readable even if their model artifacts and registry have since been removed.
    order.extend(name for name in states if name not in order)
    if size != 9:
        order = sorted(names, key=network_sort_key)
    rows = [
        {
            "lineage": catalog.get(name, {}).get("lineage", ""),
            "network": "random" if name == ratings.REFERENCE_ID else name,
            **{key: round(states[name][key]) if key in ("rating", "deviation") else states[name][key]
               for key in COLUMNS if key != "network"},
        }
        for name in order if name in states
    ]
    filename = f"networks{size:02d}.csv"
    ratings._atomic_csv(root / filename, ["lineage", *COLUMNS], rows)
    reference = next((row for row in rows if row["network"] == "random"), None)
    for store in directories:
        path = store / filename
        local = {row["network"]: row for row in rows if row["lineage"] == store.name}
        if size != 9 and not local:
            continue
        if reference is not None:
            local["random"] = reference
        order = ["random"]
        if path.exists():
            with path.open(newline="") as stream:
                order.extend(row["network"] for row in csv.DictReader(stream))
        order.extend(local)
        ratings._atomic_csv(path, COLUMNS, [
            {key: local[name][key] for key in COLUMNS}
            for name in dict.fromkeys(order) if name in local
        ])
    return states


def overlay(root):
    """Read the canonical joint summary without fitting or modifying evidence."""
    path = Path(root) / "networks09.csv"
    if not path.exists():
        return {}
    with path.open(newline="") as stream:
        return {(row["lineage"], row["network"]): row for row in csv.DictReader(stream)}
