"""Empty-board policy history and one-ply value report generators.

Run the timeline or policy_value module with --output to reuse a report's caches.
"""

import json
import re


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
