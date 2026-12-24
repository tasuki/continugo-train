"""Empty-board policy history and one-ply value report generators.

Run the timeline or policy_value module with --output to reuse a report's caches.
"""

import json
import re
from pathlib import Path


def natural_order(value):
    """Keep cg9 before cg10 (and rounds in numeric order)."""
    return tuple(int(part) if part.isdigit() else part
                 for part in re.split(r"(\d+)", str(value)))


def lineage_stores(root):
    return sorted((path for path in (root / "artifacts").iterdir()
                   if (path / "models").is_dir()), key=lambda path: natural_order(path.name))


def model_metadata(store):
    models = [(path, json.loads(path.read_text()))
              for path in (store / "models").glob("*/r*/metadata.json")]
    return sorted(models, key=lambda row: (natural_order(row[1]["family"]), row[1]["round"]))


def dashboard_data(root, *, lineage="", family="", scope=""):
    """Project only matching snapshots; retain the shared image color scale."""
    from ..training_games import identifier

    if lineage:
        identifier(lineage)
    if family:
        identifier(family)
    if scope not in ("", "recent") or (scope == "recent" and not lineage):
        raise ValueError("Invalid empty-board scope; Recent 100 requires a lineage")
    artifacts = Path(root) / "artifacts"
    try:
        data = json.loads((artifacts / "empty-board/data.json").read_text())
    except FileNotFoundError:
        return {"lineages": {}}
    window = None
    result = {"global_max": data.get("global_max"), "lineages": {}}
    if scope == "recent" and not family:
        from ..training_data import recent_iterations

        rows = recent_iterations(artifacts / lineage)
        window = {(r["family"], r["iteration"]) for r in rows}
        result["recent_count"] = len({r["global_iteration"] for r in rows})
    for name, rows in data.get("lineages", {}).items():
        if lineage and name != lineage:
            continue
        families = set()
        for row in rows:
            match = re.fullmatch(r"(.+)-r(\d+)", row["id"])
            if match:
                families.add(match[1])
            if family and (not match or match[1] != family):
                continue
            if window is not None and (not match or (match[1], int(match[2])) not in window):
                continue
            result["lineages"].setdefault(name, []).append({
                key: row[key] for key in ("id", "board_size", "pass", "shared_src")
            })
        if lineage:
            # Keep the family picker populated even when the response is filtered.
            result["families"] = sorted(families, key=natural_order)
    return result
