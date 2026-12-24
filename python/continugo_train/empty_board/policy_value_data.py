"""Read-only Policy & value dashboard data; no feature server or inference imports."""

import json
from pathlib import Path

from . import natural_order

BOARD_SIZES = (9, 11, 13, 15, 17, 19)
INDEX = "policy-value-index.json"


def rendered_path(directory, model, size):
    return directory / "policy-value-cache" / f"{model}-size{size}.rendered.json"


def read_index(directory):
    try:
        return json.loads((directory / INDEX).read_text())
    except FileNotFoundError:
        return {"models": []}


def catalog(root, *, lineage="", family="", scope=""):
    from ..training_games import identifier

    if lineage:
        identifier(lineage)
    if family:
        identifier(family)
    if scope not in ("", "recent") or (scope and (not lineage or family)):
        raise ValueError("Recent 100 requires a lineage and no family")
    artifacts = Path(root) / "artifacts"
    index = read_index(artifacts / "empty-board")
    models = [model for model in index["models"] if not lineage or model["lineage"] == lineage]
    families = sorted({model["family"] for model in models}, key=natural_order)
    if family:
        models = [model for model in models if model["family"] == family]
    if scope == "recent":
        from ..training_data import recent_iterations

        rounds = recent_iterations(artifacts / lineage)
        window = {(row["family"], row["iteration"]) for row in rounds}
        models = [model for model in models if (model["family"], model["round"]) in window]
        index["recent_count"] = len({row["global_iteration"] for row in rounds})
    return {**index, "models": models, "families": families if lineage else []}


def panels(root, model):
    from ..training_games import identifier

    parts = model.split("/")
    if len(parts) > 2:
        raise ValueError("Invalid checkpoint ID")
    for part in parts:
        identifier(part)
    directory = Path(root) / "artifacts/empty-board"
    index = read_index(directory)
    entry = next((entry for entry in index["models"] if entry["id"] == model), None)
    if entry is None:
        raise FileNotFoundError("Checkpoint is not in the Policy & value index")
    result = {}
    for size in entry["sizes"]:
        if size not in BOARD_SIZES:
            continue
        try:
            cached = json.loads(rendered_path(directory, model, size).read_text())
        except FileNotFoundError:
            continue
        signature = cached["signature"]
        if (signature["identity"]["sha256"] == entry["sha256"]
                and signature["version"] == index["render_version"]):
            result[size] = cached["panel"]
    return {"panels": result}
