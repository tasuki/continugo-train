"""Cached empty-board coarse-policy history and static contact sheets."""
import argparse
import fcntl
import hashlib
import html
import json
import re
from contextlib import ExitStack
from functools import cache
from pathlib import Path

import numpy as np
import torch

from continugo_train.empty_board import lineage_stores, model_metadata
from continugo_train.features import FeatureClient
from continugo_train.nn_view import heatmap, load_checkpoint
from continugo_train.paths import ROOT

HERE = ROOT / "artifacts/empty-board"


@cache
def source_board_sizes(run):
    state = torch.load(ROOT / "runs" / run / "loop/loop.pt", map_location="cpu", weights_only=True)
    return {
        iteration["number"]: sorted({game["board_size"] for game in iteration["games"] if game})
        for iteration in state["iterations"]
    }


def records(lineage):
    store = ROOT / "artifacts" / lineage
    registry = store / "champions.json"
    history = json.loads(registry.read_text()).get("history", []) if registry.exists() else []
    promotions = {r["model"]: r.get("recorded_at") for r in history}
    result = []
    for path, meta in model_metadata(store):
        identity = f'{meta["family"]}-r{meta["round"]:04d}'
        sizes = source_board_sizes(meta["source"]["run"])[meta["source"]["iteration"]]
        if not sizes:
            raise ValueError(f"no recorded iteration board size for {identity}")
        for size in sizes:
            result.append((path, meta, identity, promotions.get(identity), size))
    return result


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    data = {store.name: [] for store in lineage_stores(ROOT)}
    samples = {}
    checksums = {}
    loaded_path = None
    loaded_bundle = None
    previous_path = HERE / "data.json"
    previous = json.loads(previous_path.read_text()) if previous_path.exists() else {}
    cached = {(r["checkpoint"], r.get("board_size"), r["sha256"]): r
              for rows in previous.get("lineages", {}).values() for r in rows}
    reused = evaluated = 0
    with ExitStack() as stack:
        client = None
        for lineage, lineage_rows in data.items():
            for path, meta, identity, promoted, board_size in records(lineage):
                checkpoint = path.parent / "checkpoint.pt"
                relative = str(checkpoint.relative_to(ROOT))
                if checkpoint not in checksums:
                    with checkpoint.open("rb") as stream:
                        checksums[checkpoint] = hashlib.file_digest(stream, "sha256").hexdigest()
                sha = checksums[checkpoint]
                old = cached.get((relative, board_size, sha))
                if old is not None and previous.get("komi") == 0 and previous.get("player") == "Black":
                    record = {**old, "network": meta["network_name"],
                              "source": meta["source"], "progress": meta["progress"],
                              "promoted_at": promoted}
                    lineage_rows.append(record)
                    reused += 1
                    print(lineage, identity, f"size={board_size} cached", flush=True)
                    continue
                if checkpoint != loaded_path:
                    loaded_bundle = load_checkpoint(checkpoint)
                    loaded_path = checkpoint
                model, density, sha = loaded_bundle
                evaluated += 1
                schema = model.feature_schema
                key = (schema, density, board_size)
                if key not in samples:
                    if client is None:
                        client = stack.enter_context(FeatureClient())
                    fixture = HERE / f"empty-size{board_size}.sgf"
                    fixture.write_text(f"(;FF[9071]GM[9071]SZ[{board_size}]KM[0];B[];W[])\n")
                    samples[key] = client.load(
                        fixture, 0, density=density, cells=[], feature_schema=schema
                    )
                sample = samples[key]
                assert sample.player == 0 and sample.ply == 0 and sample.komi == 0
                coarse = sample.coarse[None]
                _, _, spatial, pass_logit, _ = model._encode(
                    coarse, coarse.new_tensor([sample.komi])
                )
                probs = model.coarse_logits(spatial, pass_logit)[0].softmax(0).numpy()
                assert np.isfinite(probs).all() and abs(float(probs.sum()) - 1) < 1e-5
                cells = probs[:-1].reshape(sample.resolution, sample.resolution)
                record = {
                    "id": identity, "network": meta["network_name"],
                    "schema": schema, "density": density, "board_size": board_size,
                    "checkpoint": str((path.parent / "checkpoint.pt").relative_to(ROOT)),
                    "sha256": sha, "source": meta["source"], "progress": meta["progress"],
                    "promoted_at": promoted, "pass": float(probs[-1]),
                    "max": float(cells.max()), "min": float(cells.min()),
                    "entropy": float(-(probs * np.log(np.maximum(probs, 1e-30))).sum()),
                    "probabilities": cells.tolist(),
                }
                lineage_rows.append(record)
                print(lineage, identity, f'size={board_size}', f'max={record["max"]:.5g} pass={record["pass"]:.5g}', flush=True)
    print(f"Reused {reused} policy snapshots; evaluated {evaluated} new/changed snapshots", flush=True)
    high = max(r["max"] for rows in data.values() for r in rows)
    for rows in data.values():
        for r in rows:
            values = np.asarray(r["probabilities"])
            if previous.get("global_max") != high or "shared_src" not in r:
                r["shared_src"] = heatmap("Coarse P(cell)", values, limits=(0, high), log=True)["src"]
            if "local_src" not in r:
                r["local_src"] = heatmap("Coarse P(cell)", values, log=True)["src"]
    output = {"board_size": "per snapshot", "komi": 0, "player": "Black", "global_max": high, "lineages": data}
    (HERE / "data.json").write_text(json.dumps(output, indent=2) + "\n")
    build_html(data, high)


def build_html(data, high):
    sheets = "".join('<h2>' + lineage + ' · all retained snapshots</h2><div class="sheet">' + "".join(
        f'<figure><img class="thumb" src="{r["shared_src"]}" alt="{html.escape(r["id"])} size {r["board_size"]}"><figcaption>{html.escape(r["id"])}<br><small>Size {r["board_size"]} · P(pass) {r["pass"]:.3g}</small></figcaption></figure>'
        for r in data[lineage]) + '</div>' for lineage in data)
    # Legend uses the exact viewer transfer function, not a different plotting colormap.
    gradient = heatmap("legend", np.linspace(0, high, 512)[None, :], limits=(0, high), log=True)["src"]
    page = '''<!doctype html><meta charset="utf-8"><title>Empty-board Coarse P(cell) evolution</title>
<style>:root{color-scheme:dark;font:15px system-ui;background:#0d1420;color:#dbe4f3}body{max-width:1400px;margin:24px auto;padding:0 20px}h2{font-size:20px}.muted,small{color:#9fadc2}.sheet{display:grid;grid-template-columns:repeat(6,1fr);gap:10px}figure{margin:0;background:#172134;padding:8px}.thumb{width:100%;image-rendering:pixelated}figcaption{font-size:13px;margin-top:5px}footer{margin-top:24px}#legend{width:400px;max-width:100%;height:16px}@media(max-width:750px){.sheet{grid-template-columns:repeat(3,1fr)}}</style>
SHEETS
<footer><img id="legend" src="LEGEND"><div class="muted">P(cell): 0 → HIGH · log intensity, shared across all snapshots</div></footer>'''
    # Substitute once: placeholder-like text can also occur inside base64 PNGs.
    replacements = {"SHEETS": sheets, "LEGEND": gradient, "HIGH": f"{high:.5g}"}
    page = re.sub(r"\b(SHEETS|LEGEND|HIGH)\b", lambda match: replacements[match[0]], page)
    (HERE / "policy-timeline.html").write_text(page)


def cli():
    global HERE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE, help="Report/cache directory")
    HERE = parser.parse_args().output.resolve()
    HERE.mkdir(parents=True, exist_ok=True)
    with (HERE / ".timeline.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        main()


if __name__ == "__main__":
    cli()
