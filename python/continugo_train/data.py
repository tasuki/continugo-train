"""SGF corpus metadata, game-level holdout, bounded concurrent real features.

Only Rust parses/replays games. Threads each own a persistent Rust process; no
CUDA fork or 40-MB tensor IPC between Python processes. One game is replayed once
per worker visit. Ordered queues make sampling independent of worker completion
speed. Selected-cell tensors are buffered in bounded memory, never cached as a corpus.
"""

import hashlib
import json
import os
import queue
import random
import sys
import threading
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, dataclass, field
from itertools import repeat
from pathlib import Path

import torch
from torch import Tensor

from .augmentation import augment_sample
from .feature_cache import SampleReader
from .features import SCHEMA_VERSION, inspect_game
from .sampling import available_position_quotas, position_quotas, weighted_sizes


@dataclass(frozen=True)
class GameEntry:
    path: str
    game_id: str
    file_sha256: str
    board_size: int
    diameter: int
    resolution: int
    plies: tuple[int, ...]
    # None preserves legacy all-policy manifests; cheap positions still train value.
    policy_plies: tuple[int, ...] | None = None
    # Indexed by ply; older feature binaries only expose policy_plies.
    policy_weights: tuple[float, ...] | None = None


@dataclass
class Corpus:
    train: list[GameEntry]
    validation: list[GameEntry]
    skipped: dict[str, int]
    fingerprint: str
    # Keep ancestral assignments even when a game leaves the current replay window.
    split_history: dict[str, str]
    # All imported positions, independent of training eligibility and holdouts.
    generated_positions: dict[str, int] = field(default_factory=dict)

    def manifest(self) -> list[dict]:
        return [
            dict(asdict(game), split=split)
            for split, games in [("train", self.train), ("validation", self.validation)]
            for game in games
        ]


def inspect_corpus(
    inputs: list[str], density: int, binary=None, *, generated_positions=None, workers=None,
    feature_schema=SCHEMA_VERSION,
):
    """Validate/deduplicate games with bounded, deterministically ordered Rust inspections."""
    if workers is None:
        workers = min(8, os.cpu_count() or 1)
    if workers < 1:
        raise ValueError("inspection workers must be positive")
    paths = set()
    for name in inputs:
        path = Path(name).resolve()
        if path.is_dir():
            paths.update(
                p.resolve() for p in path.rglob("*") if p.is_file() and p.suffix.lower() == ".sgf"
            )
        elif path.is_file() and path.suffix.lower() == ".sgf":
            paths.add(path)
        else:
            raise ValueError(f"SGF input does not exist or is not an SGF: {path}")
    if not paths:
        raise ValueError("no SGF files found")
    eligible = []
    skipped = {"unlabeled": 0, "no_policy": 0, "duplicate_game": 0}
    paths = sorted(paths)
    # Rust subprocesses do the CPU work, so threads avoid both the GIL and Python
    # process startup. Consume in path order regardless of completion order.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        if feature_schema == SCHEMA_VERSION:
            metadata = list(pool.map(inspect_game, paths, repeat(density), repeat(binary)))
        else:
            def inspect(path):
                return inspect_game(path, density, binary, feature_schema=feature_schema)
            metadata = list(pool.map(inspect, paths))
    for path, info in zip(paths, metadata):
        if not 9 <= info["board_size"] <= 19:
            raise ValueError(f"{path}: training board sizes must be in 9..19")
        if generated_positions is not None:
            generated_positions[info["game_id"]] = info["moves"]
        if info.get("result") == "0":
            print(f"WARNING DRAW SGF size={info['board_size']}: {path}", file=sys.stderr)
        if not info["labeled"]:
            print(
                f"WARNING UNLABELED/TRUNCATED SGF excluded (size={info['board_size']}, completed={info['completed']}): {path}",
                file=sys.stderr,
            )
            skipped["unlabeled"] += 1
        elif not info["eligible_plies"]:
            skipped["no_policy"] += 1
        else:
            eligible.append(
                GameEntry(
                    str(path),
                    info["game_id"],
                    info["file_sha256"],
                    info["board_size"],
                    info["diameter"],
                    info["resolution"],
                    tuple(info["eligible_plies"]),
                    tuple(info.get("policy_training_plies", info["eligible_plies"])),
                    tuple(info["policy_weights"]) if "policy_weights" in info else None,
                )
            )
    # Deduplicate decoded board+plays, even if copied games have different comments.
    unique = {}
    for game in sorted(eligible, key=lambda g: (g.game_id, g.file_sha256, g.path)):
        if game.game_id in unique:
            skipped["duplicate_game"] += 1
        else:
            unique[game.game_id] = game
    return list(unique.values()), skipped


def scan_corpus(
    inputs: list[str],
    density: int,
    seed: int,
    validation_fraction: float,
    binary=None,
    *,
    split_history: dict[str, str] | None = None,
    split_assignments: dict[str, str] | None = None,
    feature_schema=SCHEMA_VERSION,
) -> Corpus:
    if not 0 < validation_fraction < 1:
        raise ValueError("validation fraction must be between 0 and 1")
    history = dict(split_history or {})
    if any(split not in ("train", "validation") for split in history.values()):
        raise ValueError("invalid split history")
    generated_positions = {}
    eligible, skipped = inspect_corpus(
        inputs, density, binary, generated_positions=generated_positions, feature_schema=feature_schema
    )
    pinned = merge_split_assignments(history, split_assignments or {})
    train, validation, assigned = assign_splits(eligible, seed, validation_fraction, pinned)
    # Pool assignments are not evidence of use. Only selected games join the
    # checkpoint split ledger; generated-position accounting is separate.
    history.update({game.game_id: assigned[game.game_id] for game in eligible})
    if not train or not validation:
        raise ValueError(
            "need unique completed MCTS games, including at least two in one resolution bucket, for train/validation; inherited split assignments cannot be reassigned"
        )
    # Relocating an unchanged corpus is allowed; changing targets/content is not.
    identity = [
        {"game_id": g.game_id, "file_sha256": g.file_sha256, "plies": g.plies, "split": split}
        for split, games in [("train", train), ("validation", validation)]
        for g in games
    ]
    fingerprint = hashlib.sha256(
        json.dumps(sorted(identity, key=lambda g: g["game_id"]), sort_keys=True).encode()
    ).hexdigest()
    return Corpus(train, validation, skipped, fingerprint, history, generated_positions)


def merge_split_assignments(history, assignments):
    """Merge durable pool pins without allowing ancestral holdouts to change."""
    if not isinstance(assignments, dict):
        raise TypeError("invalid window split history")
    merged = dict(history)
    for identity, split in assignments.items():
        if (
            not isinstance(identity, str)
            or len(identity) != 64
            or any(c not in "0123456789abcdef" for c in identity)
            or split not in ("train", "validation")
        ):
            raise ValueError("invalid window split assignment")
        if identity in merged and merged[identity] != split:
            raise ValueError("window split conflicts with ancestral holdout")
        merged[identity] = split
    return merged


def assign_splits(eligible, seed, validation_fraction, history):
    """Assign unseen identities once, before selecting training/validation windows."""
    history = dict(history)
    buckets = defaultdict(list)
    for game in eligible:
        buckets[game.resolution].append(game)
    train, validation = [], []
    rng = random.Random(seed)
    for resolution in sorted(buckets):
        games = sorted(buckets[resolution], key=lambda g: g.game_id)
        rng.shuffle(games)
        count = (
            max(1, min(len(games) - 1, round(len(games) * validation_fraction)))
            if len(games) > 1
            else 0
        )
        new_games = [game for game in games if game.game_id not in history]
        held_out = sum(history.get(game.game_id) == "validation" for game in games)
        new_validation = max(0, min(len(new_games), count - held_out))
        for index, game in enumerate(new_games):
            history[game.game_id] = "validation" if index < new_validation else "train"
        # Preserve shuffled order on both the first scan and subsequent resumes.
        validation.extend(game for game in games if history[game.game_id] == "validation")
        train.extend(game for game in games if history[game.game_id] == "train")
    return train, validation, history


@dataclass
class TrainingSample:
    coarse: Tensor
    exact: Tensor
    legal: Tensor
    indices: Tensor
    visits: Tensor
    outcome: float
    game_id: str
    ply: int
    actions: Tensor
    board_size: int
    score: float
    ownership: Tensor
    policy_weight: float = 1.0
    komi: float = 0.0
    feature_schema: int = SCHEMA_VERSION


@dataclass
class Batch:
    coarse: Tensor
    exact: Tensor
    legal: Tensor
    actions: Tensor
    indices: Tensor
    visits: Tensor
    outcomes: Tensor
    board_sizes: Tensor
    scores: Tensor
    ownership: Tensor
    policy_weights: Tensor
    komi: Tensor

    def to(self, device) -> "Batch":
        return Batch(*(value.to(device) for value in vars(self).values()))

    def slice(self, start, stop) -> "Batch":
        """Slice rows without changing ragged padding or the pass column."""
        return Batch(*(value[start:stop] for value in vars(self).values()))


def collate(samples: list[TrainingSample]) -> Batch:
    if not samples:
        raise ValueError("empty batch")
    width = max(s.visits.numel() for s in samples)
    count = max(s.actions.numel() for s in samples)
    indices = torch.full((len(samples), width), count, dtype=torch.int64)
    visits = torch.zeros(len(samples), width)
    exact = samples[0].exact.new_zeros((len(samples), count, samples[0].exact.shape[-1]))
    legal = torch.zeros(len(samples), count, dtype=torch.bool)
    actions = torch.zeros(len(samples), count, dtype=torch.int64)
    for row, sample in enumerate(samples):
        if sample.coarse.shape != samples[0].coarse.shape:
            raise ValueError("batch mixes spatial resolutions")
        n = sample.actions.numel()
        exact[row, :n] = sample.exact
        legal[row, :n] = sample.legal
        actions[row, :n] = sample.actions
        indices[row, : sample.indices.numel()] = torch.where(
            sample.indices == n, count, sample.indices
        )
        visits[row, : sample.visits.numel()] = sample.visits
    return Batch(
        torch.stack([s.coarse for s in samples]),
        exact,
        legal,
        actions,
        indices,
        visits,
        torch.tensor([s.outcome for s in samples], dtype=torch.float32),
        torch.tensor([s.board_size for s in samples], dtype=torch.int64),
        torch.tensor([s.score for s in samples], dtype=torch.float32),
        torch.stack([s.ownership for s in samples]),
        torch.tensor([s.policy_weight for s in samples], dtype=torch.float32),
        torch.tensor([s.komi for s in samples], dtype=torch.float32),
    )


def _plans(
    games, seed, epoch, training, limit, size_weights="uniform", batch_size=1,
    size_sampling="downsample", position_budget=0, *, fresh_ids=(), fresh_pool=None,
):
    rng = random.Random(seed + (epoch * 1000003 if training else 0))
    games = list(games)
    if training:
        rng.shuffle(games)
    plans = []
    for game in games:
        plies = list(game.plies)
        if training:
            rng.shuffle(plies)
        elif limit and len(plies) > limit:
            plies = sorted(random.Random(seed ^ int(game.game_id[:16], 16)).sample(plies, limit))
        if limit:
            plies = plies[:limit]
        plans.append((game, plies))
        if fresh_pool is not None and game.game_id in fresh_ids:
            fresh_pool[game.board_size].extend((game, ply) for ply in plies)
    if size_weights == "uniform" and size_sampling == "downsample":
        return plans
    # Sample references before extracting cell features. No exact features
    # are computed for surplus long-board positions.
    references = defaultdict(list)
    for game, plies in plans:
        references[game.board_size].extend((game, ply) for ply in plies)
    available = {size: len(items) for size, items in references.items()}
    quotas = (
        available_position_quotas(available, size_weights, position_budget if training else 0)
        if size_sampling == "available"
        else position_quotas(available, size_weights)
    )
    pools = {}
    for size, count in sorted(quotas.items()):
        items = references[size]
        if training:
            rng.shuffle(items)
        elif len(items) > count:
            items = random.Random(seed + size * 100003).sample(items, count)
        pools[size] = deque(items[:count])
    cycle = weighted_sizes(sorted(pools), size_weights)
    index = (seed + epoch) % len(cycle) if training else 0
    ordered = []
    while pools:
        size = cycle[index % len(cycle)]
        index += 1
        if size not in pools:
            continue
        for _ in range(min(batch_size, len(pools[size]))):
            game, ply = pools[size].popleft()
            ordered.append((game, [ply]))
        if not pools[size]:
            del pools[size]
    return ordered


def _subsample_plans(plans, budget, seed, epoch, *, preserve_order=False):
    """Uniformly sample position references before feature loading, without replacement."""
    if type(budget) is not int or budget < 0:
        raise ValueError("position budget must be a nonnegative integer")
    if not budget:
        return plans
    references = [(game, ply) for game, plies in plans for ply in plies]
    if len(references) <= budget:
        return plans
    rng = random.Random(seed + epoch * 1000039 + 65537)
    indices = rng.sample(range(len(references)), budget)
    if preserve_order:
        # Weighted plans already provide shuffled, size-interleaved ordering.
        indices.sort()
    return [(references[i][0], [references[i][1]]) for i in indices]


def _fresh_floor(plans, fresh_ids, fresh_pool, percent, seed, epoch):
    """Top up fresh rows per size without changing totals or repeating a position."""
    references = [(game, ply) for game, plies in plans for ply in plies]
    old_slots, chosen_fresh = defaultdict(list), defaultdict(set)
    for index, (game, ply) in enumerate(references):
        if game.game_id in fresh_ids:
            chosen_fresh[game.board_size].add((game.game_id, ply))
        else:
            old_slots[game.board_size].append(index)
    sizes = old_slots.keys() | chosen_fresh.keys()
    mix = {}
    changed = False
    for size in sorted(sizes):
        slots, chosen = old_slots[size], chosen_fresh[size]
        total = len(slots) + len(chosen)
        missing = max(0, (total * percent + 99) // 100 - len(chosen))
        if missing:
            spare = [(g, p) for g, p in fresh_pool.get(size, ()) if (g.game_id, p) not in chosen]
            if len(spare) < missing:
                raise ValueError(
                    f"fresh replay floor {percent}% on {size}x{size} needs {len(chosen) + missing} "
                    f"unique training positions, but only {len(chosen) + len(spare)} are available"
                )
            rng = random.Random(seed + epoch * 1000081 + size * 100003 + 13577)
            # Nested choices for matched experiments with different floors.
            rng.shuffle(slots)
            rng.shuffle(spare)
            for index, replacement in zip(slots[:missing], spare[:missing]):
                references[index] = replacement
            changed = True
        mix[size] = {"fresh": len(chosen) + missing, "total": total}
    return ([(game, [ply]) for game, ply in references] if changed else plans), mix


def _serial_samples(plans, density, binary, feature_profile=None, feature_cache="require",
                    feature_schema=SCHEMA_VERSION):
    with SampleReader(binary, cache=feature_cache, profile=feature_profile is not None) as client:
        for game, plies in plans:
            for ply in plies:
                try:
                    sample = client.load(
                        game.path, ply, density=density, file_sha256=game.file_sha256,
                        feature_schema=feature_schema,
                    )
                    if feature_profile is not None and client.last_profile is not None:
                        feature_profile.add(client.process.pid, client.last_profile)
                    if (
                        sample.full_domain
                        or sample.outcome is None
                        or sample.score is None
                        or sample.ownership is None
                        or sample.resolution != game.resolution
                        or sample.board_size != game.board_size
                        or sample.diameter != game.diameter
                    ):
                        raise ValueError(
                            "training requires labeled target-cell samples in the inspected resolution"
                        )
                    indices, visits = sample.policy_targets(mask_illegal=True)
                    if visits.sum().item() == 0:
                        policy_weight = 0.0
                    elif game.policy_weights is not None:
                        policy_weight = game.policy_weights[ply]
                    else:
                        policy_weight = float(game.policy_plies is None or ply in game.policy_plies)
                    yield TrainingSample(
                        sample.coarse,
                        sample.exact,
                        sample.legal,
                        indices,
                        visits,
                        sample.outcome,
                        game.game_id,
                        ply,
                        sample.actions,
                        game.board_size,
                        sample.score,
                        sample.ownership,
                        policy_weight,
                        sample.komi,
                        sample.feature_schema,
                    )
                except Exception as error:
                    raise ValueError(f"{game.path} ply {ply}: {error}") from error


def _parallel_samples(
    plans, density, workers, binary, feature_profile=None, feature_cache="require",
    feature_schema=SCHEMA_VERSION,
):
    if not plans:
        return
    if not workers:
        yield from _serial_samples(plans, density, binary, feature_profile, feature_cache, feature_schema)
        return
    count = min(workers, len(plans))
    stop = threading.Event()
    queues = [queue.Queue(maxsize=1) for _ in range(count)]

    def put(channel, value):
        while not stop.is_set():
            try:
                channel.put(value, timeout=0.1)
                return
            except queue.Full:
                pass

    def produce(shard, channel):
        try:
            with closing(
                _serial_samples(shard, density, binary, feature_profile, feature_cache, feature_schema)
            ) as stream:
                for sample in stream:
                    if stop.is_set():
                        break
                    put(channel, sample)
        except Exception as error:  # noqa: BLE001 -- re-raised in the consumer thread.
            put(channel, error)
        finally:
            put(channel, None)

    with ThreadPoolExecutor(max_workers=count) as pool:
        for index, channel in enumerate(queues):
            pool.submit(produce, plans[index::count], channel)
        try:
            active = list(queues)
            while active:
                for channel in list(active):
                    value = channel.get()
                    if value is None:
                        active.remove(channel)
                    elif isinstance(value, Exception):
                        raise value
                    else:
                        yield value
        finally:
            stop.set()


def prefetch_batches(source, *, limit=0):
    """Prepare one queued CPU batch ahead, preserving order and bounded memory.

    Close this iterator on early exit. Only the producer owns/closes the source;
    cancellation also unwinds its nested sample workers and Rust readers.
    """
    channel = queue.Queue(maxsize=1)
    stop = threading.Event()
    done = object()

    def put(value):
        while not stop.is_set():
            try:
                channel.put(value, timeout=0.1)
                return
            except queue.Full:
                pass

    def produce():
        try:
            with closing(source), torch.no_grad():
                for index, batch in enumerate(source, 1):
                    put(batch)
                    if stop.is_set() or limit and index >= limit:
                        break
        except BaseException as error:  # noqa: BLE001 -- propagate all producer exits.
            put(error)
        finally:
            put(done)

    producer = threading.Thread(target=produce, name="training-batch-prefetch")
    producer.start()
    try:
        while True:
            value = channel.get()
            if value is done:
                return
            if isinstance(value, BaseException):
                raise value
            yield value
    finally:
        stop.set()
        producer.join()


def plan_batch_positions(
    games, *, seed, epoch, training, limit, size_weights, batch_size, size_sampling,
    position_budget, fresh_ids=None, fresh_min_percent=0,
):
    if size_sampling not in ("downsample", "available"):
        raise ValueError("size_sampling must be downsample or available")
    if type(fresh_min_percent) is not int or not 0 <= fresh_min_percent <= 100:
        raise ValueError("fresh replay floor must be an integer percent from 0 to 100")
    track_fresh = training and (fresh_ids is not None or fresh_min_percent)
    fresh_pool = defaultdict(list) if track_fresh and fresh_min_percent else None
    plans = _plans(
        games, seed, epoch, training, limit, size_weights, batch_size,
        size_sampling, position_budget, fresh_ids=fresh_ids or (), fresh_pool=fresh_pool,
    )
    if training and size_sampling == "downsample":
        plans = _subsample_plans(
            plans, position_budget, seed, epoch, preserve_order=size_weights != "uniform"
        )
    if track_fresh:
        return _fresh_floor(plans, fresh_ids or (), fresh_pool, fresh_min_percent, seed, epoch)
    return plans, {}


def batches(
    games,
    *,
    batch_size,
    seed,
    epoch,
    training,
    density,
    workers,
    shuffle_buffer,
    limit=0,
    binary=None,
    size_weights="uniform",
    feature_profile=None,
    feature_cache="require",
    augmentation="d4",
    position_budget=0,
    size_sampling="downsample",
    feature_schema=SCHEMA_VERSION,
    fresh_ids=None,
    fresh_min_percent=0,
    replay_mix=None,
):
    """Bounded, deterministic shuffling and homogeneous-resolution batches.

    Close the generator when stopping an epoch early, so Rust workers are reaped.
    """
    if augmentation not in ("none", "d4"):
        raise ValueError("augmentation must be none or d4")
    plans, mix = plan_batch_positions(
        games, seed=seed, epoch=epoch, training=training, limit=limit, size_weights=size_weights,
        batch_size=batch_size, size_sampling=size_sampling, position_budget=position_budget,
        fresh_ids=fresh_ids, fresh_min_percent=fresh_min_percent,
    )
    if replay_mix is not None:
        replay_mix.update(mix)
    # Weighted plans already shuffle references within each size. A global
    # shuffle would undo the early-step budget mix and waste extraction work.
    if size_weights != "uniform" or size_sampling == "available":
        shuffle_buffer = 0
    rng = random.Random(seed + epoch * 1000033)
    # Separate RNG: augmentation must not change sample ordering or model RNG.
    augmentation_rng = random.Random(seed + epoch * 1000037 + 17041)
    buffered = []
    buckets = defaultdict(list)

    def enqueue(sample):
        if training and augmentation == "d4":
            sample = augment_sample(sample, augmentation_rng.randrange(8))
        key = tuple(sample.coarse.shape)
        bucket = buckets[key]
        bucket.append(sample)
        if len(bucket) == batch_size:
            batch = collate(bucket)
            bucket.clear()
            return batch
        return None

    with closing(
        _parallel_samples(plans, density, workers, binary, feature_profile, feature_cache, feature_schema)
    ) as stream:
        for sample in stream:
            if training and shuffle_buffer:
                if len(buffered) < shuffle_buffer:
                    buffered.append(sample)
                    continue
                index = rng.randrange(len(buffered))
                sample, buffered[index] = buffered[index], sample
            batch = enqueue(sample)
            if batch is not None:
                yield batch
        rng.shuffle(buffered)
        for sample in buffered:
            batch = enqueue(sample)
            if batch is not None:
                yield batch
        buffered.clear()
        for key in sorted(buckets):
            if buckets[key]:
                yield collate(buckets[key])
