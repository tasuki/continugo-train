"""CPU-only empty-board policy/one-ply values on all six board sizes.

Run with PYTHONPATH=python. Completed checkpoint/size results are cached;
the training dashboard index is published incrementally.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import re
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from continugo_train.empty_board import lineage_stores, model_metadata
from continugo_train.empty_board.policy_value_data import BOARD_SIZES, INDEX, rendered_path
from continugo_train.features import FeatureClient
from continugo_train.nn_view import heatmap, load_checkpoint
from continugo_train.model import cell_ids
from continugo_train.paths import ROOT

HERE = ROOT / "artifacts/empty-board"

ALPHABET = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
VERSION = 1
RENDER_VERSION = 3
SCORE_MAX = 20
POLICY_MAX = 0.15


def coordinate(x, y):
    return "".join(ALPHABET[v // 52] + ALPHABET[v % 52] for v in (x, y))


def centers(resolution, board_size, schema=7):
    """Integer midpoints of exact Rust policy cells intersected with legality."""
    axes = [[] for _ in range(resolution)]
    radius = 1000 // (2 * board_size)
    xs = torch.arange(radius, min(999, 1000 - radius) + 1)
    for x, owner in zip(xs.tolist(), cell_ids(xs, resolution, schema).tolist(), strict=True):
        axes[owner].append(x)
    return [(values[0] + values[-1]) // 2 if values else None for values in axes]


def selected_models(include_models=()):
    models = []
    for store in lineage_stores(ROOT):
        ratings = {}
        rating_files = sorted(store.glob("networks[0-9][0-9].csv"))
        if (store / "networks.csv").exists():
            rating_files.insert(0, store / "networks.csv")
        for path in rating_files:
            with path.open(newline="") as stream:
                for row in csv.DictReader(stream):
                    old = ratings.get(row["network"])
                    if old is None or int(row["games"]) > int(old["games"]):
                        ratings[row["network"]] = row
        for path, meta in model_metadata(store):
            name = f'{meta["family"]}-r{meta["round"]:04d}'
            models.append((store.name, path, meta, name, ratings.get(name)))

    included = set()
    for requested in include_models:
        if not re.fullmatch(r"(?:[A-Za-z0-9_-]+/)?cg\d+-r\d+", requested):
            raise ValueError(f"invalid model identity: {requested}")
        matches = [(lineage, name) for lineage, _, _, name, _ in models
                   if requested in (name, f"{lineage}/{name}")]
        if not matches:
            raise FileNotFoundError(f"requested model is not saved: {requested}")
        if len(matches) > 1:
            raise ValueError(f"ambiguous model identity; include the lineage: {requested}")
        included.update(matches)

    counts = Counter(name for _, _, _, name, _ in models)
    for lineage, path, meta, name, rating in models:
        if meta["round"] % 5 and not int((rating or {}).get("games", 0)) and (lineage, name) not in included:
            continue
        # Preserve existing cache names unless different lineages reuse an ID.
        label = f"{lineage}/{name}" if counts[name] > 1 else name
        yield path.parent / "checkpoint.pt", meta, label, rating


def fixture(path, size, move=None):
    plays = ";B[];W[]" if move in (None, "") else f";B[{move}];W[];B[]"
    path.write_text(f"(;FF[9071]GM[9071]SZ[{size}]KM[0]{plays})\n")


def cache_path(name, size):
    return HERE / "policy-value-cache" / f"{name}-size{size}.json"


def identity(checksum, size):
    return {"version": VERSION, "sha256": checksum, "board_size": size, "komi": 0}


class FeaturePool:
    """Independent Rust clients: never share a client's IPC stream across threads."""

    def __init__(self, workers):
        if workers < 1:
            raise ValueError("feature workers must be positive")
        self.workers = workers

    def __enter__(self):
        self.stack = ExitStack()
        try:
            self.clients = [self.stack.enter_context(FeatureClient()) for _ in range(self.workers)]
            self.executor = self.stack.enter_context(ThreadPoolExecutor(max_workers=self.workers))
        except BaseException:
            self.stack.close()
            raise
        return self

    def __exit__(self, *exc):
        return self.stack.__exit__(*exc)

    def load(self, paths, ply, **kwargs):
        def group(client, indexed_paths):
            return [(i, client.load(path, ply, **kwargs)) for i, path in indexed_paths]

        indexed = list(enumerate(paths))
        # One task per client, not per position; each stream stays strictly serial.
        futures = [self.executor.submit(group, client, indexed[i::self.workers])
                   for i, client in enumerate(self.clients)]
        results = [item for future in futures for item in future.result()]
        return [sample for _, sample in sorted(results)]


@torch.inference_mode()
def evaluate(checkpoint, meta, name, size, *, model_bundle=None, feature_pool=None, batch_size=16):
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    model, density, checksum = model_bundle or load_checkpoint(checkpoint)
    model.eval()
    print(name, "size", size, "evaluating", flush=True)
    with ExitStack() as stack:
        temporary = stack.enter_context(tempfile.TemporaryDirectory(prefix="opening-values-"))
        pool = feature_pool or stack.enter_context(FeaturePool(2))
        client = pool.clients[0]
        directory = Path(temporary)
        empty = directory / "empty.sgf"
        fixture(empty, size)
        sample = client.load(empty, 0, density=density, cells=[], feature_schema=model.feature_schema)
        root_coarse = sample.coarse[None].contiguous(memory_format=torch.channels_last)
        _, _, spatial, pass_logit, root_value = model._encode(root_coarse, root_coarse.new_tensor([sample.komi]))
        probs = model.coarse_logits(spatial, pass_logit)[0].softmax(0).numpy()
        resolution = sample.resolution
        axis = centers(resolution, size, model.feature_schema)
        positions = [(i, coordinate(x, y), [x, y])
                     for i in range(resolution ** 2)
                     if (x := axis[i % resolution]) is not None
                     and (y := axis[i // resolution]) is not None]
        positions.append((resolution ** 2, "", None))
        children = [None] * (resolution ** 2 + 1)
        for start in range(0, len(positions), batch_size):
            batch = positions[start:start + batch_size]
            paths = []
            for j, (_, move, _) in enumerate(batch):
                path = directory / f"child-{start+j}.sgf"
                fixture(path, size, move)
                paths.append(path)
            samples = pool.load(paths, 1, density=density, cells=[], feature_schema=model.feature_schema)
            for child in samples:
                assert child.player == 1 and child.ply == 1 and child.resolution == resolution
            for path in paths:
                path.unlink()
            # oneDNN convolutions run faster in NHWC storage on CPU. This changes
            # strides only, not the model's NCHW tensor shape or feature semantics.
            coarse = torch.stack([s.coarse for s in samples]).contiguous(memory_format=torch.channels_last)
            _, pooled, _, _, values = model._encode(coarse, coarse.new_tensor([s.komi for s in samples]))
            scores = model.score_head(pooled).flatten()
            for (i, _, xy), value, score in zip(batch, values.tolist(), scores.tolist(), strict=True):
                children[i] = {"xy": xy, "black_value": -value,
                               "black_win_probability": (1 - value) / 2,
                               "black_score_points": -score * size ** 2}
            if start % 256 == 0 or start + len(batch) == len(positions):
                print(name, "size", size, f"{start+len(batch)}/{len(positions)} children", flush=True)
    assert np.isfinite(probs).all() and abs(float(probs.sum()) - 1) < 1e-5
    result = {"identity": identity(checksum, size), "id": name, "source": meta["source"],
              "checkpoint": str(checkpoint.relative_to(ROOT)), "density": density,
              "resolution": resolution, "root_black_value": float(root_value[0]),
              "policy": probs.tolist(), "children": children}
    path = cache_path(name, size)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_text(path, json.dumps(result) + "\n")
    return result


def atomic_text(path, text):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def rendered_panel(raw, memo):
    size = raw["identity"]["board_size"]
    key = (RENDER_VERSION, POLICY_MAX, raw["id"], size, json.dumps(raw["identity"], sort_keys=True), raw["checkpoint"])
    if key in memo:
        return memo[key]
    path = rendered_path(HERE, raw["id"], size)
    signature = {"version": RENDER_VERSION, "policy_max": POLICY_MAX, "identity": raw["identity"],
                 "checkpoint": raw["checkpoint"]}
    cached = json.loads(path.read_text()) if path.exists() else {}
    if cached.get("signature") == signature:
        panel = cached["panel"]
    else:
        n = raw["resolution"]
        policy = np.array(raw["policy"][:-1]).reshape(n, n)
        values = np.array([c["black_value"] if c else np.nan for c in raw["children"][:-1]]).reshape(n, n)
        scores = np.array([c["black_score_points"] if c else np.nan for c in raw["children"][:-1]]).reshape(n, n)
        # The dashboard only needs images and summaries, not the full cell arrays.
        panel = {
            "resolution": n, "checkpoint": raw["checkpoint"],
            "sha256": raw["identity"]["sha256"],
            "policy_max": float(policy.max()),
            "policy_pass": raw["policy"][-1],
            "root_black_value": raw["root_black_value"],
            "pass_child": raw["children"][-1],
            "policy_image": heatmap("Raw coarse policy", policy, limits=(0, POLICY_MAX), log=True)["src"],
            "value_image": heatmap("Black child value", values, signed=True, limits=(-1, 1))["src"],
            "score_image": heatmap("Black child score", scores, signed=True, limits=(-SCORE_MAX, SCORE_MAX))["src"],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_text(path, json.dumps({"signature": signature, "panel": panel}) + "\n")
    memo[key] = panel
    return panel


def dashboard_scales():
    return {
        "policy_max": POLICY_MAX,
        "score_max": SCORE_MAX,
        "score": heatmap("Score scale", np.linspace(-SCORE_MAX, SCORE_MAX, 512)[None, :], signed=True, limits=(-SCORE_MAX, SCORE_MAX))["src"],
        # Uniform display intensity; tick positions apply the forward log transform.
        "policy": heatmap("Policy scale", (np.expm1(np.linspace(0, np.log(1001), 512)) / 1000)[None, :], limits=(0, 1), log=True)["src"],
        "value": heatmap("Value scale", np.linspace(-1, 1, 512)[None, :], signed=True, limits=(-1, 1))["src"],
    }


def publish_dashboard(records, models, *, rendered, scales):
    entries = {
        name: {"id": name, "lineage": checkpoint.relative_to(ROOT).parts[1],
               "family": meta["family"], "round": meta["round"], "sizes": []}
        for checkpoint, meta, name, _ in models
    }
    for raw in records:
        panel = rendered_panel(raw, rendered)
        entry = entries[raw["id"]]
        entry["sizes"].append(raw["identity"]["board_size"])
        entry["sha256"] = panel["sha256"]
    index = {"models": list(entries.values()), "scales": scales, "render_version": RENDER_VERSION}
    atomic_text(HERE / INDEX, json.dumps(index, separators=(",", ":")) + "\n")


def cached_records(models):
    for checkpoint, _, name, rating in models:
        with checkpoint.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        for size in BOARD_SIZES:
            path = cache_path(name, size)
            if path.exists():
                result = json.loads(path.read_text())
                if result["identity"] == identity(checksum, size):
                    result["rating"] = rating
                    yield result


def main(*, batch_size=16, feature_workers=2, threads=4, include_models=(), publish_only=False):
    if min(batch_size, feature_workers, threads) < 1:
        raise ValueError("batch size, feature workers and threads must be positive")
    models = list(selected_models(include_models))
    rendered, scales = {}, dashboard_scales()
    if publish_only:
        publish_dashboard(cached_records(models), models, rendered=rendered, scales=scales)
        print(f"Published dashboard index for {len(models)} checkpoints from existing caches", flush=True)
        return

    torch.set_num_threads(threads)
    # Publish every valid existing result before starting any expensive work.
    records = list(cached_records(models))
    present = {(r["id"], r["identity"]["board_size"]) for r in records}
    order = {name: i for i, (_, _, name, _) in enumerate(models)}

    def publish(*, raw_json=False):
        records.sort(key=lambda r: (order[r["id"]], r["identity"]["board_size"]))
        if raw_json:
            atomic_text(HERE / "policy-value.json", json.dumps(records) + "\n")
        publish_dashboard(records, models, rendered=rendered, scales=scales)
        print(f"Published {len(records)}/{len(models)*len(BOARD_SIZES)} checkpoint/size combinations", flush=True)

    publish(raw_json=True)
    changed = False
    try:
        with ExitStack() as stack:
            pool = None
            for checkpoint, meta, name, rating in models:
                missing = [size for size in BOARD_SIZES if (name, size) not in present]
                if not missing:
                    continue
                if pool is None:
                    pool = stack.enter_context(FeaturePool(feature_workers))
                # Load once per checkpoint, not once per board size.
                bundle = load_checkpoint(checkpoint)
                for size in missing:
                    record = evaluate(checkpoint, meta, name, size, model_bundle=bundle,
                                      feature_pool=pool, batch_size=batch_size)
                    record["rating"] = rating
                    records.append(record)
                    changed = True
                    publish()
                del bundle
    finally:
        # Per-grid caches are durable immediately. Avoid rewriting the huge raw
        # aggregate after every grid, but keep it current even on interruption.
        if changed:
            atomic_text(HERE / "policy-value.json", json.dumps(records) + "\n")
    print("Complete:", len(records), "checkpoint/size combinations", flush=True)


def cli():
    global HERE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE, help="Report/cache directory")
    parser.add_argument("--publish-only", action="store_true", help="Refresh dashboard data from existing caches without inference")
    parser.add_argument("--include-model", action="append", default=[], help="Also include this saved checkpoint before it has ratings (repeatable)")
    parser.add_argument("--batch-size", type=int, default=16, help="Positions per neural forward (default: 16)")
    parser.add_argument("--feature-workers", type=int, default=2, help="Parallel Rust feature servers (default: 2)")
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads (default: 4)")
    args = parser.parse_args()
    if min(args.batch_size, args.feature_workers, args.threads) < 1:
        parser.error("batch size, feature workers and threads must be positive")
    HERE = args.output.resolve()
    HERE.mkdir(parents=True, exist_ok=True)
    with (HERE / ".policy-value.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        main(batch_size=args.batch_size, feature_workers=args.feature_workers,
             threads=args.threads, include_models=args.include_model, publish_only=args.publish_only)


if __name__ == "__main__":
    cli()
