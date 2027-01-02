"""Restartable self-play -> training/validation windows -> warm-start -> ONNX loop.

SGFs remain the game records. loop.pt is an atomic orchestration checkpoint, not
an alternate game format. Training, experimental actors and accepted networks
are independent. Ratings run separately; publication needs explicit user approval.
"""

import argparse
import fcntl
import hashlib
import io
import math
import os
import signal
import subprocess
import sys
import tempfile
from collections import defaultdict, deque
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch

from . import archive, plot_metrics, plot_timing, plot_volume, promote, timing
from .data import inspect_corpus, merge_split_assignments, scan_corpus
from .features import feature_binary, inspect_game
from .model import NetworkConfig, PolicyValueNet
from .paths import new_run_directory
from .progress import checkpoint_progress, data_history, network_name
from .progress import initialize as initialize_progress
from .runtime import inference_environment
from .sampling import DEFAULT_SIZE_WEIGHTS, DEFAULT_SIZES, parse_weights, weighted_sizes
from .selfplay import SelfplayConfig
from .train import Options, atomic_checkpoint, checkpoint_splits, feature_spec

VERSION = 6
ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class LoopConfig(SelfplayConfig):
    sizes: tuple[int, ...] = DEFAULT_SIZES
    size_weights: str = DEFAULT_SIZE_WEIGHTS
    games_per_iteration: int | None = None
    games_by_size: str = ""
    size_sampling: str = "downsample"
    fresh_min_percent: int = 0
    microbatch_size_9: int = 0
    seed: int = 0
    train_epochs: int = 1
    steps_per_epoch: int = 0
    positions_per_game: int = 0
    positions_per_epoch: int = 65_536
    validation_positions_per_game: int = 0
    batch_size: int = Options().batch_size
    workers: int = Options().workers
    shuffle_buffer: int = 8
    feature_cache: str = Options().feature_cache
    validation_fraction: float = 0.02
    lr: float | None = None
    warm_start_optimizer: str = "keep"
    device: str = "cuda"
    threads: int = 4
    selfplay_binary: str = str(ROOT / "target/release/continugo-train")
    feature_binary: str = str(ROOT / "target/release/features")
    ort_library: str | None = None
    save_model_every: int = 1
    model_store: str | None = None

    def validate(self):
        from .feature_cache import MODES

        if self.feature_cache not in MODES:
            raise ValueError(f"feature_cache must be one of {MODES}")
        if (not math.isfinite(self.komi)
                or not math.isfinite(self.komi_stddev) or self.komi_stddev < 0):
            raise ValueError("komi must be finite; stddev must be finite and nonnegative")
        weighted_sizes(self.sizes, self.size_weights)
        if self.size_sampling not in ("downsample", "available"):
            raise ValueError("size_sampling must be downsample or available")
        Options(fresh_min_percent=self.fresh_min_percent, steps_per_epoch=self.steps_per_epoch).validate()
        if self.games_by_size:
            counts = parse_weights(self.games_by_size)
            if (counts is None or set(counts) != set(self.sizes)
                    or any(n <= 0 for n in counts.values())):
                raise ValueError("games_by_size needs a positive count for every iteration size")
        weights = parse_weights(self.size_weights)
        if len(set(self.sizes)) != len(self.sizes) or (
            weights is not None and any(weights.get(size, 1) <= 0 for size in self.sizes)
        ):
            raise ValueError("iteration sizes must be unique and have positive training weights")
        if not self.sizes or any(size not in range(9, 20) for size in self.sizes):
            raise ValueError("sizes must be nonempty and in 9..19")
        if (self.games_per_iteration is not None
                and not 1 <= self.games_per_iteration < 2**32
                or not 1 <= self.simulations < 2**32):
            raise ValueError("game count and simulations must fit positive native u32 limits")
        if (
            not 1 <= self.policy_simulations < 2**32
            or not math.isfinite(self.policy_search_probability)
            or not 0 <= self.policy_search_probability <= 1
            or self.policy_search_probability > 0
            and (self.simulations < 32 or self.policy_simulations < self.simulations)
        ):
            raise ValueError(
                "policy search needs probability in 0..1, positive u32 policy simulations, "
                "and when enabled: cheap simulations >= 32 and policy simulations >= cheap simulations"
            )
        if (
            not math.isfinite(self.chosen_move_temperature_early)
            or self.chosen_move_temperature_early < 0
            or not math.isfinite(self.chosen_move_temperature)
            or self.chosen_move_temperature < 0
            or not math.isfinite(self.chosen_move_temperature_halflife)
            or self.chosen_move_temperature_halflife <= 0
        ):
            raise ValueError("move temperatures must be finite and nonnegative, with positive finite half-life")
        for name in ("independent_exploration", "chosen_move_temperature_early",
                     "chosen_move_temperature", "chosen_move_temperature_halflife"):
            value = getattr(self, "policy_" + name)
            if value is not None and (
                not math.isfinite(value)
                or value < 0
                or name == "independent_exploration" and not 0 < value <= 1
                or name.endswith("halflife") and value <= 0
            ):
                raise ValueError(f"invalid policy_{name}")
        for name in ("top_cells", "exploration_cells", "policy_top_cells", "policy_exploration_cells"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, int) or value < (0 if "exploration" in name else 1)):
                raise ValueError(f"invalid {name}")
        positive = [
            "simulations",
            "max_moves",
            "proposal_attempts",
            "inference_threads",
            "feature_threads",
            "train_epochs",
            "batch_size",
            "threads",
        ]
        if any(getattr(self, name) <= 0 for name in positive):
            raise ValueError("positive game/search/training/thread limits required")
        nonnegative = [
            "seed",
            "steps_per_epoch",
            "positions_per_game",
            "positions_per_epoch",
            "validation_positions_per_game",
            "workers",
            "shuffle_buffer",
            "cache_bytes",
            "save_model_every",
            "microbatch_size_9",
        ]
        if any(getattr(self, name) < 0 for name in nonnegative):
            raise ValueError("seed, training caps, workers, buffer and cache must be nonnegative")
        if self.concurrent_games <= 0 or self.inference_batch_size <= 0:
            raise ValueError("concurrent-games and inference-batch-size must be positive")
        if not 0 <= self.inference_batch_wait_ms <= 1000:
            raise ValueError("inference-batch-wait-ms must be in 0..1000")
        if (
            not math.isfinite(self.cpuct)
            or self.cpuct <= 0
            or not math.isfinite(self.widening)
            or self.widening <= 0
            or not 0 < self.widening_exponent < 1
            or not 0 < self.independent_exploration <= 1
            or any(not math.isfinite(v) or not 0 <= v <= 1 for v in (
                self.win_loss_utility_factor, self.static_score_utility_factor,
                self.dynamic_score_utility_factor, self.dynamic_score_center_zero_weight))
            or self.win_loss_utility_factor + self.static_score_utility_factor + self.dynamic_score_utility_factor <= 0
            or not math.isfinite(self.dynamic_score_center_scale)
            or not 0.2 <= self.dynamic_score_center_scale <= 5
            or not math.isfinite(self.useless_move_penalty_points)
            or self.useless_move_penalty_points < 0
            or not 0 < self.validation_fraction < 1
            or self.lr is not None
            and (not math.isfinite(self.lr) or self.lr <= 0)
        ):
            raise ValueError("invalid search, validation fraction or learning rate")
        if self.device not in {"cpu", "cuda"} or self.warm_start_optimizer not in {"keep", "reset"}:
            raise ValueError("invalid device or warm-start optimizer policy")

    def valid_policy_visits(self, info):
        """Audit actual budgets against per-move policy eligibility, not just caps."""
        all_plies = list(range(info["moves"]))
        plies = info.get("policy_training_plies")
        if self.policy_search_probability:
            if plies is None or self.policy_search_probability == 1 and plies != all_plies:
                return False
        else:
            # Frozen older feature binaries do not expose the mask.
            if plies is not None and plies != all_plies:
                return False
            plies = all_plies
        if "reduce_visits" in (info.get("root_comment") or {}):
            # Native replay checks exact budgets and weights against the previous
            # three win estimates. Do not adopt a reduced game with an old inspector.
            return self.policy_search_probability > 0 and info.get("reduced_visit_schedule_valid") is True
        enabled = set(plies)
        expected = [
            self.policy_simulations
            if self.policy_search_probability and ply in enabled
            else self.simulations
            for ply in all_plies
        ]
        return info.get("policy_visit_totals") == expected

    def iteration_size(self, number):
        return self.sizes[(number - 1) % len(self.sizes)]

    def game_count(self, number):
        size = self.iteration_size(number)
        if self.games_by_size:
            return parse_weights(self.games_by_size)[size]
        if self.games_per_iteration is not None:
            return self.games_per_iteration
        return round(150 * 9 / size)

    def seed_offset(self, number):
        """Number of planned games before this round, including incomplete jobs."""
        cycles, remainder = divmod(number - 1, len(self.sizes))
        counts = [self.game_count(i + 1) for i in range(len(self.sizes))]
        return cycles * sum(counts) + sum(counts[:remainder])

    def training_options(self, parent, iteration):
        options = dict(parent["options"])
        for name in [
            "batch_size",
            "workers",
            "shuffle_buffer",
            "positions_per_game",
            "positions_per_epoch",
            "validation_positions_per_game",
            "steps_per_epoch",
            "validation_fraction",
            "size_weights",
            "size_sampling",
            "fresh_min_percent",
            "microbatch_size_9",
            "feature_cache",
        ]:
            options[name] = getattr(self, name)
        options["seed"] = self.seed + iteration - 1
        if self.lr is not None:
            options["lr"] = self.lr
        result = Options(**options)
        result.validate()
        return result


def training_config(config):
    """Read current campaign settings, dropping obsolete window/evaluation controls."""
    names = {field.name for field in fields(LoopConfig)}
    if any(name.startswith("replay_") for name in config):
        raise ValueError(
            "obsolete replay configuration; migrate to training/validation window settings"
        )
    return {name: value for name, value in config.items() if name in names}


def detach_evaluation(state):
    """Detach old rating jobs; their durable evidence belongs to models/ratings/."""
    state["config"] = training_config(state["config"])
    state.pop("rating_protocol", None)
    state.pop("initial_reference", None)
    for iteration in state["iterations"]:
        for key in ["gate", "reference", "adaptive_rating", "decision"]:
            iteration.pop(key, None)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_bytes(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=".snapshot-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


@contextmanager
def loop_lock(directory):
    # Never unlink this inode: a waiting/starting writer must lock the same file.
    descriptor = os.open(directory / ".loop.lock", os.O_RDWR | os.O_CREAT, 0o600)
    with os.fdopen(descriptor, "r+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("loop is locked by another runner or an in-flight child") from error
        stream.seek(0)
        stream.truncate()
        stream.write(str(os.getpid()))
        stream.flush()
        # Children inherit this lock; a killed supervisor cannot race a live child.
        yield stream.fileno()


def interrupt_process(process):
    # SIGINT lets the trainer close feature workers and release its lock.
    for sig, timeout in [(signal.SIGINT, 20), (signal.SIGTERM, 5), (signal.SIGKILL, None)]:
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=timeout)
            break
        except subprocess.TimeoutExpired:
            continue


def run_process(command, logfile, lock_fd, environment=None):
    # Native self-play checks this only between games. The supervisor must not
    # forward its first interrupt to the process group: that would kill games.
    stop_file = logfile.with_suffix(".stop").resolve() if "--engine" in command else None
    if stop_file is not None:
        if stop_file.exists():
            raise ValueError(f"stale self-play stop request: {stop_file}")
        command = [*command, "--stop-file", str(stop_file)]
    with logfile.open("a") as stream:
        stream.write(f"command={command!r}\n")
        stream.flush()
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            env=environment,
            start_new_session=True,
            pass_fds=(lock_fd,) if isinstance(lock_fd, int) else tuple(lock_fd),
        )
        try:
            code = process.wait()
        except BaseException as error:
            if stop_file is not None and isinstance(error, KeyboardInterrupt):
                try:
                    stop_file.touch()
                    message = "Stopping self-play: finishing active games and caches; interrupt again to force stop."
                    print(message, file=sys.stderr, flush=True)
                    stream.write(message + "\n")
                    stream.flush()
                    process.wait()  # No timeout: larger-board games can take hours.
                except BaseException:
                    interrupt_process(process)
            else:
                interrupt_process(process)
            raise
        finally:
            if stop_file is not None:
                stop_file.unlink(missing_ok=True)
    if code:
        raise RuntimeError(f"stage exited {code}; see {logfile}")


def load_training(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    required = {
        "options",
        "config",
        "model",
        "optimizer",
        "epoch",
        "global_step",
        "run_id",
        "feature_spec",
        "corpus_fingerprint",
        "best_validation",
        "rng_cpu",
        "rng_python",
        "rng_cuda",
    }
    if not isinstance(saved, dict) or not required.issubset(saved):
        raise ValueError(f"not a training checkpoint: {path}")
    data_history(saved, checkpoint_splits(saved))
    checkpoint_progress(saved)
    options = Options(**saved["options"])
    options.validate()
    config = NetworkConfig.from_checkpoint(saved["config"])
    if saved["feature_spec"] != feature_spec(options.samples_per_diameter):
        raise ValueError("checkpoint feature semantics are incompatible")
    if (
        config.input_planes != len(saved["feature_spec"]["coarse"])
        or config.move_features != len(saved["feature_spec"]["moves"])
        or config.global_inputs != len(saved["feature_spec"].get("globals", []))
    ):
        raise ValueError("checkpoint feature widths are incompatible")
    if saved["epoch"] <= 0 or saved["global_step"] < 0:
        raise ValueError("expected a completed training checkpoint")
    return saved


def verify_export(directory, checkpoint, saved):
    """Adopt only a fully published, compatible encoder/scorer pair."""
    import json

    import onnx

    from .export import METADATA_KEY, verify

    if {p.name for p in directory.iterdir()} != {"encoder.onnx", "policy.onnx"}:
        raise ValueError(f"incomplete/unexpected export artifacts: {directory}")
    expected = {
        "checkpoint_sha256": digest(checkpoint),
        "epoch": saved["epoch"],
        "network_name": network_name(saved),
        "progress": checkpoint_progress(saved),
        "config": {
            k: v
            for k, v in saved["config"].items()
            if k not in {"top_cells", "exploration_cells"}
        },
        "feature_spec": saved["feature_spec"],
        **(
            {"outcome_semantics": saved["outcome_semantics"]}
            if "outcome_semantics" in saved
            else {}
        ),
    }
    for name in ["encoder.onnx", "policy.onnx"]:
        graph = onnx.load(directory / name)
        onnx.checker.check_model(graph)
        metadata = {item.key: item.value for item in graph.metadata_props}
        if json.loads(metadata.get(METADATA_KEY, "null")) != expected:
            raise ValueError(f"export does not match its training checkpoint: {directory}")
    model = PolicyValueNet(NetworkConfig.from_checkpoint(saved["config"]),
                           feature_schema=saved["feature_spec"]["schema"]).eval()
    model.load_state_dict(saved["model"])
    verify(model, directory)


def select_replay(records, limit, size_weights=DEFAULT_SIZE_WEIGHTS):
    """Newest candidates first, balanced round-robin by board size, unique plays."""
    buckets = defaultdict(deque)
    seen = set()
    for record in records:
        if record["eligible"] and record["game_id"] not in seen:
            seen.add(record["game_id"])
            buckets[record["board_size"]].append(record)
    if not buckets:
        return []
    cycle = weighted_sizes(sorted(buckets), size_weights)
    buckets = {size: items for size, items in buckets.items() if size in cycle}
    selected = []
    index = 0
    while buckets and len(selected) < limit:
        size = cycle[index % len(cycle)]
        index += 1
        if size not in buckets:
            continue
        selected.append(buckets[size].popleft())
        if not buckets[size]:
            del buckets[size]
    return selected


def training_window_size(positions):
    """KataGo window W(N), rounded up to a position, with N = lineage d."""
    if type(positions) is not int or positions < 0:
        raise ValueError("position-based replay requires known cumulative data positions")
    threshold = 250_000
    if positions <= threshold:
        return positions
    window = threshold + (0.4 * threshold**0.35 / 0.65) * (positions**0.65 - threshold**0.65)
    return min(positions, math.ceil(window))


def select_position_replay(records, target, size_weights=DEFAULT_SIZE_WEIGHTS):
    """Newest whole games per size; position budgets scale with side length × weight."""
    if target == 0:
        return []
    ordered = select_replay(records, len(records), size_weights)
    available = defaultdict(int)
    for record in ordered:
        count = record["eligible_positions"]
        if type(count) is not int or count <= 0:
            raise ValueError("eligible replay games must have positive eligible_positions")
        available[record["board_size"]] += count
    configured = parse_weights(size_weights)
    weights = {
        size: size * (1 if configured is None else configured.get(size, 1))
        for size in available
    }
    remaining = min(target, sum(available.values()))
    budgets = {}
    while weights:
        total_weight = sum(weights.values())
        scarce = [
            size for size, weight in weights.items()
            if available[size] * total_weight < remaining * weight
        ]
        if not scarce:
            budgets.update({
                size: (remaining * weight + total_weight - 1) // total_weight
                for size, weight in weights.items()
            })
            break
        for size in scarce:
            budgets[size] = available[size]
            remaining -= available[size]
            del weights[size]
    selected, positions = [], defaultdict(int)
    for record in ordered:
        size = record["board_size"]
        if positions[size] < budgets[size]:
            selected.append(record)
            positions[size] += record["eligible_positions"]
    return selected


class LoopRunner:
    def __init__(self, root, state, lock_fd):
        self.root, self.state, self.lock_fd = root, state, lock_fd
        self.config = LoopConfig(**training_config(state["config"]))
        self._timing_iteration = None

    def save(self):
        atomic_checkpoint(self.root / "loop.pt", self.state)

    def verify_runtime(self):
        expected = self.state["runtime_fingerprints"]
        current = {
            "selfplay": digest(self.config.selfplay_binary),
            "features": digest(self.config.feature_binary),
        }
        if current != expected:
            raise ValueError(
                "generation/feature executable changed; fork a new loop instead of mixing protocols"
            )

    def execute(self, command, logfile, environment=None):
        self.verify_runtime()
        run_process(command, logfile, self.lock_fd, environment)
        self.verify_runtime()

    def log(self, text):
        print(text, flush=True)
        with (self.root / "loop.log").open("a") as stream:
            stream.write(text + "\n")

    def path(self, relative):
        path = self.root / relative
        if not path.resolve().is_relative_to(self.root) or path.is_symlink():
            raise ValueError(f"artifact path escapes loop or is a symlink: {relative}")
        return path

    def record(self, path):
        return {"path": str(path.relative_to(self.root)), "sha256": digest(path)}

    def check(self, record):
        path = self.path(record["path"])
        if not path.is_file() or digest(path) != record["sha256"]:
            raise ValueError(f"committed artifact missing or changed: {path}")
        return path

    def check_model(self, record):
        self.check(record["encoder"])
        self.check(record["policy"])
        return self.path(record["directory"])

    def snapshots(self):
        records = [
            self.state["initial_checkpoint"],
            self.state["initial_actor_checkpoint"],
            *self.state["bootstrap"],
        ]
        for record in records:
            destination = self.path(record["path"])
            if destination.exists() or self.state["snapshots_ready"]:
                self.check(record)
                continue
            content = Path(record["source"]).read_bytes()
            if hashlib.sha256(content).hexdigest() != record["sha256"]:
                raise ValueError(f"snapshot source changed: {record['source']}")
            atomic_bytes(destination, content)
        if not self.state["snapshots_ready"]:
            self.state["snapshots_ready"] = True
            self.save()

    def verify_committed(self):
        self.snapshots()
        if self.state["initial_model"]:
            self.check_model(self.state["initial_model"])
        for iteration in self.state["iterations"]:
            for record in iteration["games"]:
                if record:
                    self.check(record)
            for record in iteration["replay"] or []:
                self.check(record)
            if iteration.get("generated_data"):
                self.check(iteration["generated_data"])
            if iteration["checkpoint"]:
                self.check(iteration["checkpoint"])
            if iteration["model"]:
                self.check_model(iteration["model"])
        for role in ["training", "actor"]:
            if self.state[role]:
                self.check(self.state[role]["checkpoint"])
                if role == "actor":
                    self.check_model(self.state[role]["model"])

    def recovery(self, checkpoint, kind, *, model=None, iteration=None):
        """Explicit retention only; ordinary training never publishes recovery copies."""
        candidates = [str(self.check(record)) for record in self.state["bootstrap"]]
        # Recovery packs can be used even after their original corpus paths vanish.
        source = Path(checkpoint.get("source", self.check(checkpoint)))
        candidates += [str(path) for path in (source.parent / "replay").glob("*.sgf")]
        reference = archive.publish(
            self.config.model_store,
            kind,
            self.check(checkpoint),
            model=self.check_model(model) if model else None,
            game_candidates=candidates,
            context={
                "loop": str(self.root),
                "iteration": iteration["number"] if iteration else 0,
                "config": asdict(self.config),
                "next_seed": self.config.seed
                + self.config.seed_offset(iteration["number"] + 1 if iteration else 1),
            },
        )
        self.log(f"RECOVERY {kind}: {reference['directory']}")
        return reference

    def export(self, checkpoint, directory):
        saved = load_training(self.check(checkpoint))
        output = self.path(directory)
        if not output.exists():
            self.log(f"export {checkpoint['path']} -> {directory}")
            self.execute(
                [
                    sys.executable,
                    "-m",
                    "continugo_train.export",
                    "--checkpoint",
                    str(self.check(checkpoint)),
                    "--output",
                    str(output),
                    "--threads",
                    str(self.config.threads),
                ],
                output.parent / f"{output.name}-export.log",
            )
        # Covers interruption after atomic directory rename, before loop commit.
        verify_export(output, self.check(checkpoint), saved)
        return {
            "directory": directory,
            "checkpoint_sha256": checkpoint["sha256"],
            "network_name": network_name(saved),
            "encoder": self.record(output / "encoder.onnx"),
            "policy": self.record(output / "policy.onnx"),
        }

    def plan(self, iteration, index):
        size = self.config.iteration_size(iteration["number"])
        seed = self.config.seed + self.config.seed_offset(iteration["number"]) + index
        return size, seed

    def adopt_games(self, iteration):
        density = self.state["feature_spec"]["samples_per_diameter"]
        for attempt in iteration["selfplay_attempts"]:
            if attempt.get("adopted"):
                continue
            for local, index in enumerate(attempt["indices"], 1):
                if iteration["games"][index]:
                    continue
                size, seed = self.plan(iteration, index)
                path = self.path(attempt["path"]) / f"game-{local:06d}-size{size}-seed{seed}.sgf"
                if not path.exists():
                    if attempt["status"] == "succeeded":
                        raise ValueError(f"successful self-play omitted {path}")
                    continue
                try:
                    info = inspect_game(path, density, self.config.feature_binary)
                except ValueError as error:
                    if attempt["status"] == "succeeded":
                        raise
                    self.log(f"retain invalid partial record without adopting: {path}: {error}")
                    continue
                root = info.get("root_comment")
                # Old SGFs predate the schedule and used T=1 throughout.
                recorded_search = root.get("search") if isinstance(root, dict) else None
                if isinstance(recorded_search, dict):
                    recorded_search = {
                        "chosen_move_temperature_early": 1.0,
                        "chosen_move_temperature": 1.0,
                        "chosen_move_temperature_halflife": 19.0,
                        **recorded_search,
                    }
                if (
                    not isinstance(root, dict)
                    or info["board_size"] != size
                    or root.get("seed") != seed
                    or root.get("model") != iteration["parent_model"]["checkpoint_sha256"]
                    or root.get("opponent") is not None
                    or recorded_search != self.config.search()
                    or root.get("policy_search") != self.config.policy_search()
                    or not 0 < info["moves"] <= self.config.max_moves
                    or not self.config.valid_policy_visits(info)
                    or info["completed"] != info["labeled"]
                    or not info["completed"]
                    and info["moves"] != self.config.max_moves
                ):
                    raise ValueError(
                        f"self-play record does not match its planned job/model: {path}"
                    )
                iteration["games"][index] = {
                    **self.record(path),
                    "game_id": info["game_id"],
                    "board_size": size,
                    "seed": seed,
                    "moves": info["moves"],
                    "eligible": bool(info["eligible_plies"]),
                    "eligible_positions": len(info["eligible_plies"]),
                    "policy_positions": len(
                        info.get("policy_training_plies", info["eligible_plies"])
                    )
                    if info["labeled"]
                    else 0,
                    "result": info["result"],
                }
                if info["result"] == "0":
                    self.log(f"WARNING DRAW in self-play: {path}")
                if not info["labeled"]:
                    self.log(f"WARNING TRUNCATED self-play game: {path}")
                self.save()
            attempt["adopted"] = True
            self.save()

    def selfplay(self, iteration):
        self.adopt_games(iteration)
        missing = [index for index, record in enumerate(iteration["games"]) if record is None]
        # Contiguous jobs preserve native size cycling and seed/index assignment.
        groups = []
        for index in missing:
            if not groups or index != groups[-1][-1] + 1:
                groups.append([])
            groups[-1].append(index)
        for indices in groups:
            number = len(iteration["selfplay_attempts"]) + 1
            relative = f"iteration-{iteration['number']:04d}/selfplay/attempt-{number:04d}"
            directory = self.path(relative)
            directory.mkdir(parents=True, exist_ok=False)
            attempt = {"path": relative, "indices": indices, "status": "running", "adopted": False}
            iteration["selfplay_attempts"].append(attempt)
            self.save()
            sizes = [self.config.iteration_size(iteration["number"])]
            _, seed = self.plan(iteration, indices[0])
            library, environment = inference_environment(
                self.config.device, self.config.ort_library
            )
            command = [
                self.config.selfplay_binary,
                "--engine",
                "neural",
                "--device",
                self.config.device,
                "--ort-library",
                str(library),
                "--model",
                str(self.check_model(iteration["parent_model"])),
                "--games",
                str(len(indices)),
                "--sizes",
                ",".join(map(str, sizes)),
                "--size-weights",
                "uniform",
                "--seed",
                str(seed),
                "--max-moves",
                str(self.config.max_moves),
                "--output",
                str(directory),
            ]
            environment["CONTINUGO_PYTHON"] = sys.executable
            environment["CONTINUGO_FEATURE_BIN"] = self.config.feature_binary
            if self.config.feature_cache == "off":
                command += ["--no-feature-cache"]
            else:
                command += [
                    "--feature-cache-density",
                    str(self.state["feature_spec"]["samples_per_diameter"]),
                    "--feature-cache-workers",
                    str(min(4, max(1, self.config.workers))),
                ]
            settings = {
                **self.config.search(),
                "komi": self.config.komi,
                "komi_stddev": self.config.komi_stddev,
                **self.config.policy_settings(),
                **{
                    name: getattr(self.config, name)
                    for name in [
                        "concurrent_games",
                        "inference_batch_size",
                        "inference_batch_wait_ms",
                        "inference_threads",
                        "feature_threads",
                        "cache_bytes",
                    ]
                },
            }
            for name, value in settings.items():
                command += ["--" + name.replace("_", "-"), str(value)]
            self.log(
                f"iteration {iteration['number']}: self-play {len(indices)} missing games, seed={seed}"
            )
            try:
                self.execute(command, directory / "selfplay.log", environment)
            except BaseException:
                attempt["status"] = "interrupted"
                self.save()
                raise
            attempt["status"] = "succeeded"
            self.save()
            self.adopt_games(iteration)
        initial = self.state["initial_data_positions"]
        iteration["data_positions"] = (
            initial
            + sum(
                record["moves"]
                for previous in self.state["iterations"][: iteration["number"]]
                for record in previous["games"]
            )
            if initial is not None
            else None
        )
        self.save()
        if not any(record["eligible"] for record in iteration["games"]):
            raise ValueError(
                "iteration has no completed policy-labeled games; use a larger move budget in a new loop"
            )

    def replay(self, iteration, parent):
        options = self.config.training_options(parent, iteration["number"])
        history = checkpoint_splits(parent)
        corpus = None
        if iteration["replay"] is None:
            recent = self.state["iterations"][: iteration["number"]]
            candidates = [record for previous in reversed(recent) for record in previous["games"]]
            candidates.extend(self.state["bootstrap"])
            # Select the combined window WITHOUT consulting split labels.
            # Current generation is included in N, not just the parent.
            cumulative = iteration["data_positions"]
            target = training_window_size(cumulative)
            selected = select_position_replay(candidates, target, self.config.size_weights)
            splits = merge_split_assignments(history, parent.get("replay_pool_splits", {}))
            splits = merge_split_assignments(splits, self.state.get("replay_pool_splits", {}))
            if selected:
                # Inspect once: this corpus supplies both pool pins and the
                # fingerprint/hash validation below. Resume still rescans disk.
                corpus = scan_corpus(
                    [str(self.check(r)) for r in selected],
                    options.samples_per_diameter,
                    options.seed,
                    options.validation_fraction,
                    self.config.feature_binary,
                    split_history=history,
                    split_assignments=splits,
                )
                splits = merge_split_assignments(splits, corpus.split_history)
            self.state["replay_pool_splits"] = splits
            iteration["replay_pool_splits"] = splits
            iteration["replay_splits"] = {r["game_id"]: splits[r["game_id"]] for r in selected}
            iteration["replay_budget"] = {
                "unit": "positions",
                "policy": "katago",
                "cumulative_data_positions": cumulative,
                "window_target": target,
                "window_selected": sum(r["eligible_positions"] for r in selected),
                "training_selected": sum(
                    r["eligible_positions"] for r in selected if splits[r["game_id"]] == "train"
                ),
                "validation_selected": sum(
                    r["eligible_positions"] for r in selected if splits[r["game_id"]] == "validation"
                ),
            }
            self.log(
                f"iteration {iteration['number']}: training/validation window budget {iteration['replay_budget']}"
            )
        else:
            selected = iteration["replay"]
        history.update(iteration.get("replay_splits", {}))
        paths = [str(self.check(record)) for record in selected]
        if not paths:
            raise ValueError("no eligible training/validation window games")
        if corpus is None:
            corpus = scan_corpus(
                paths,
                options.samples_per_diameter,
                options.seed,
                options.validation_fraction,
                self.config.feature_binary,
                split_history=history,
            )
        expected_hashes = {str(self.check(r)): r["sha256"] for r in selected}
        if any(expected_hashes[g.path] != g.file_sha256 for g in corpus.train + corpus.validation):
            raise ValueError("training/validation window changed during selection")
        if (
            iteration["replay"] is not None
            and iteration["corpus_fingerprint"] != corpus.fingerprint
        ):
            raise ValueError("frozen training/validation window corpus/split changed")
        if iteration["replay"] is None:
            iteration["replay"] = selected
            iteration["corpus_fingerprint"] = corpus.fingerprint
            self.save()
            self.log(
                f"iteration {iteration['number']}: training window={len(corpus.train)} games; validation window={len(corpus.validation)} games; {len(selected)} unique total"
            )
        return options

    def generation_progress(self, iteration, parent=None):
        expected = {
            "version": 1,
            "data_positions": iteration["data_positions"],
            "game_ids": sorted(
                {record["game_id"] for record in [*self.state["bootstrap"], *iteration["games"]]}
                | set(self.state.get("initial_data_game_ids", []))
            ),
        }
        if self.config.fresh_min_percent:
            if parent is None:
                parent = load_training(self.check(iteration["parent_checkpoint"]))
            generated_here = {
                game["game_id"] for previous in self.state["iterations"][:iteration["number"]]
                for game in previous["games"]
            }
            expected["fresh_game_ids"] = sorted(set(parent.get("fresh_game_ids", ())) | generated_here)
        if iteration.get("replay_splits"):
            expected["split_history"] = iteration["replay_splits"]
            expected["replay_pool_splits"] = iteration["replay_pool_splits"]
        path = self.path(f"iteration-{iteration['number']:04d}/generation-progress.pt")
        if iteration.get("generated_data"):
            self.check(iteration["generated_data"])
        if path.exists():
            if torch.load(path, map_location="cpu", weights_only=True) != expected:
                raise ValueError("frozen generation progress changed")
        else:
            atomic_checkpoint(path, expected)
        if not iteration.get("generated_data"):
            iteration["generated_data"] = self.record(path)
            self.save()
        return path

    def epoch_snapshots(self, iteration, attempt, parent, options):
        directory = self.path(attempt["path"])
        snapshots = sorted(
            directory.glob("epoch-[0-9]*.pt"), key=lambda p: int(p.stem.split("-")[1])
        )
        run_id = None
        ancestral_splits = checkpoint_splits(parent)
        expected_progress = checkpoint_progress(parent)
        expected_progress["data_positions"] = iteration["data_positions"]
        generated = torch.load(self.generation_progress(iteration, parent), weights_only=True)
        expected_data_ids = data_history(parent, ancestral_splits) | set(generated["game_ids"])
        expected_pool = merge_split_assignments(
            parent.get("replay_pool_splits", {}), generated.get("replay_pool_splits", {})
        )
        for number, path in enumerate(snapshots, 1):
            saved = load_training(path)
            history = checkpoint_splits(saved)
            if expected_progress["samples_seen"] is not None:
                expected_progress["samples_seen"] += saved["metrics"]["train"]["samples"]
            if (
                checkpoint_progress(saved) != expected_progress
                or data_history(saved, history) != expected_data_ids
                or ("fresh_game_ids" in generated and saved.get("fresh_game_ids") != generated["fresh_game_ids"])
                or path.name != f"epoch-{number:04d}.pt"
                or saved["epoch"] != number
                or number > self.config.train_epochs
                or asdict(Options(**saved["options"])) != asdict(options)
                or NetworkConfig.from_checkpoint(saved["config"]) != NetworkConfig.from_checkpoint(parent["config"])
                or saved["feature_spec"] != parent["feature_spec"]
                or saved["corpus_fingerprint"] != iteration["corpus_fingerprint"]
                or saved.get("initialization", {}).get("source", {}).get("sha256")
                != iteration["parent_checkpoint"]["sha256"]
                or saved.get("initialization", {}).get("optimizer")
                != self.config.warm_start_optimizer
                or saved.get("initialization", {}).get("mode") != "warm_start"
                or saved["run_id"] == parent["run_id"]
                or any(
                    history.get(identity) != split for identity, split in ancestral_splits.items()
                )
                or any(
                    saved.get("replay_pool_splits", {}).get(identity) != split
                    for identity, split in expected_pool.items()
                )
                or any(
                    history.get(identity) != split
                    for identity, split in iteration.get("replay_splits", {}).items()
                )
                or run_id is not None
                and saved["run_id"] != run_id
            ):
                raise ValueError(f"training epoch does not match its frozen job: {path}")
            run_id = saved["run_id"]
        return snapshots

    def clear_stale_train_lock(self, directory):
        path = directory / ".train.lock"
        if path.exists():
            pid = int(path.read_text())
            if pid <= 0:
                raise ValueError(f"invalid training lock: {path}")
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                path.unlink()
            else:
                raise ValueError(f"trainer PID {pid} may still be alive; refusing to remove {path}")

    def training(self, iteration, parent, options):
        if iteration["checkpoint"]:
            self.check(iteration["checkpoint"])
            return
        attempt = iteration["train_attempts"][-1] if iteration["train_attempts"] else None
        snapshots = self.epoch_snapshots(iteration, attempt, parent, options) if attempt else []
        if len(snapshots) != self.config.train_epochs:
            if not snapshots:
                # A failed first epoch has no resumable state; preserve the attempt.
                relative = f"iteration-{iteration['number']:04d}/train-attempt-{len(iteration['train_attempts']) + 1:04d}"
                attempt = {"path": relative}
                iteration["train_attempts"].append(attempt)
                self.save()
            else:
                self.clear_stale_train_lock(self.path(attempt["path"]))
            directory = self.path(attempt["path"])
            command = [sys.executable, "-m", "continugo_train.train", "--data"]
            command += [str(self.check(record)) for record in iteration["replay"]]
            command += [
                "--output",
                str(directory),
                "--epochs",
                str(self.config.train_epochs),
                "--device",
                self.config.device,
                "--threads",
                str(self.config.threads),
                "--feature-binary",
                self.config.feature_binary,
            ]
            command += ["--generated-data", str(self.generation_progress(iteration, parent))]
            for name, value in asdict(options).items():
                command += ["--" + name.replace("_", "-"), str(value)]
            if snapshots:
                command += ["--resume", str(snapshots[-1])]
            else:
                command += [
                    "--warm-start",
                    str(self.check(iteration["parent_checkpoint"])),
                    "--warm-start-optimizer",
                    self.config.warm_start_optimizer,
                ]
            self.log(
                f"iteration {iteration['number']}: train from epoch {len(snapshots)} to {self.config.train_epochs}"
            )
            self.execute(command, directory.with_suffix(".log"))
            snapshots = self.epoch_snapshots(iteration, attempt, parent, options)
            if len(snapshots) != self.config.train_epochs:
                raise ValueError("trainer exited without the requested completed epoch snapshots")
        # Epoch snapshots, not possibly lagging latest.pt/best.pt aliases, are authoritative.
        iteration["checkpoint"] = self.record(snapshots[-1])
        self.save()

    def save_milestone(self, iteration):
        if self.config.save_model_every and iteration["number"] % self.config.save_model_every == 0:
            from .saved_models import save_round

            measurement = (
                timing.measure(timing.journal(self.root, iteration["number"]), "saving")
                if self._timing_iteration == iteration["number"]
                else nullcontext()
            )
            with measurement:
                destination = save_round(self.root, self.state, iteration)
                self.log(f"SAVED MODEL: {destination}")
        if iteration["number"] == self.state["iterations"][-1]["number"]:
            plot_volume.update(self.root, state=self.state)
            from .training_data import update as update_csv

            update_csv(self.root, state=self.state)
            from .training_behavior import update as update_behavior

            update_behavior(self.root, state=self.state)

    def finish_iteration(self, iteration):
        number = iteration["number"]
        journal = timing.journal(self.root, number)
        parent = load_training(self.check(iteration["parent_checkpoint"]))
        with timing.measure(journal, "selfplay"):
            self.selfplay(iteration)
        from .training_behavior import update as update_behavior

        update_behavior(self.root, state=self.state)
        plot_metrics.update(self.root)
        with timing.measure(journal, "window"):
            options = self.replay(iteration, parent)
        with timing.measure(journal, "training"):
            self.training(iteration, parent, options)
        plot_metrics.update(self.root)
        self.state["training"] = {"checkpoint": iteration["checkpoint"]}
        self.save()
        if iteration["model"] is None:
            with timing.measure(journal, "export"):
                iteration["model"] = self.export(
                    iteration["checkpoint"], f"iteration-{number:04d}/model"
                )
                self.save()
        self.state["actor"] = {
            "checkpoint": iteration["checkpoint"],
            "model": iteration["model"],
        }
        iteration["actor_updated"] = True
        iteration["completed"] = True
        self.state["accepted"] = promote.accepted_head(self.config.model_store)
        self.save()
        self.save_milestone(iteration)
        self.log(
            f"iteration {number} complete: experimental actor advanced; "
            f"training progress retained at {iteration['checkpoint']['path']}; no automatic promotion"
        )

    def run(self, stop_after_iteration=None):
        self.verify_committed()
        # Initial checkpoints are unaccepted experimental inputs, not implicit
        # permission to publish an accepted baseline.
        if self.state["initial_model"] is None:
            self.state["initial_model"] = self.export(
                self.state["initial_actor_checkpoint"], "initial-model"
            )
            self.save()
        archive.initialize_store(self.config.model_store)
        if self.state["training"] is None:
            self.state["training"] = {
                "checkpoint": self.state["initial_checkpoint"],
            }
        if self.state["actor"] is None:
            self.state["actor"] = {
                "checkpoint": self.state["initial_actor_checkpoint"],
                "model": self.state["initial_model"],
            }
        self.state["accepted"] = promote.accepted_head(self.config.model_store)
        self.save()
        stop = min(
            stop_after_iteration or self.state["target_iterations"], self.state["target_iterations"]
        )
        for number in range(1, stop + 1):
            if len(self.state["iterations"]) < number:
                self.state["iterations"].append(
                    {
                        "number": number,
                        "parent_checkpoint": self.state["training"]["checkpoint"],
                        "parent_actor_checkpoint": self.state["actor"]["checkpoint"],
                        "parent_model": self.state["actor"]["model"],
                        "games": [None] * self.config.game_count(number),
                        "selfplay_attempts": [],
                        "replay": None,
                        "corpus_fingerprint": None,
                        "train_attempts": [],
                        "checkpoint": None,
                        "model": None,
                        "actor_updated": None,
                        "completed": False,
                    }
                )
                self.save()
            iteration = self.state["iterations"][number - 1]
            if iteration["completed"]:
                # Training is committed before a campaign's arena evaluation.
                # Finish an interrupted evaluation's timing envelope on resume.
                journal = timing.journal(self.root, number)
                events = plot_timing.read_events(journal)
                unfinished_timing = events and not any(
                    e["phase"] == "iteration" and e["completed"] for e in events
                )
                if unfinished_timing:
                    try:
                        with timing.measure(journal, "iteration"):
                            self.save_milestone(iteration)
                    finally:
                        plot_timing.update(self.root)
                else:
                    self.save_milestone(iteration)
                continue
            self._timing_iteration = number
            try:
                with timing.measure(timing.journal(self.root, number), "iteration"):
                    self.finish_iteration(iteration)
            finally:
                self._timing_iteration = None
                plot_timing.update(self.root)
        if stop < self.state["target_iterations"]:
            self.log(
                f"loop paused after iteration {stop}; total target remains {self.state['target_iterations']}; "
                "resume without --stop-after-iteration to continue"
            )
        else:
            self.log(
                f"loop complete: {self.state['target_iterations']} iterations; accepted publication requires explicit user approval"
            )
        return self.state


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        help="new runs default to runs/YYYYMMDD-HHMMSS-loop; required with --resume",
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="initial offline-training checkpoint (new loop only)"
    )
    parser.add_argument(
        "--migrate-storage",
        action="store_true",
        help="with --resume: detach legacy recovery copies and index run-owned models, then exit without training",
    )
    parser.add_argument(
        "--actor-checkpoint",
        "--incumbent-checkpoint",
        dest="actor_checkpoint",
        type=Path,
        help="optional different initial experimental self-play checkpoint; never marks it accepted",
    )
    parser.add_argument(
        "--bootstrap-data", nargs="+", help="optional SGFs snapshotted into a new loop"
    )
    parser.add_argument(
        "--resume", action="store_true", help="resume the existing loop.pt with frozen settings"
    )
    parser.add_argument(
        "--iterations", type=int, help="total target; default 1, or saved target on resume"
    )
    parser.add_argument(
        "--stop-after-iteration",
        type=int,
        help="exit cleanly after this iteration; does not lower the saved total target",
    )
    for field in fields(LoopConfig):
        name = "--" + field.name.replace("_", "-")
        if field.name == "sizes":
            parser.add_argument(name, type=lambda s: tuple(int(size) for size in s.split(",")))
        else:
            kind = (
                float
                if field.name == "lr"
                else int
                if field.name == "games_per_iteration"
                else str
                if field.default is None
                else type(field.default)
            )
            parser.add_argument(
                name,
                dest=field.name,
                type=kind,
                metavar=field.name.upper(),
                help=(
                    "fixed games per iteration (default: round(150 * 9 / board size))"
                    if field.name == "games_per_iteration"
                    else f"default: {field.default}"
                ),
            )
    return parser.parse_args(argv)


def run_loop(args):
    if not args.resume and not args.model_store:
        raise ValueError("--model-store is required for a new loop")
    if args.migrate_storage and not args.resume:
        raise ValueError("--migrate-storage requires --resume")
    if args.output is None:
        if args.resume:
            raise ValueError("--resume requires --output naming the existing loop")
        if args.checkpoint is None:
            raise ValueError("a new loop requires --checkpoint")
        root = new_run_directory("loop")
        print(f"Loop output: {root}", flush=True)
    else:
        root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with loop_lock(root) as lock_fd:
        evaluation_backup = None
        if args.resume:
            if (
                args.checkpoint is not None
                or args.bootstrap_data is not None
                or args.actor_checkpoint is not None
            ):
                raise ValueError(
                    "--checkpoint/--bootstrap-data are new-loop inputs, not resume overrides"
                )
            state = torch.load(root / "loop.pt", map_location="cpu", weights_only=True)
            if (
                not isinstance(state, dict)
                or state.get("version") != VERSION
                or state.get("root") != str(root)
            ):
                raise ValueError(
                    "incompatible/relocated loop checkpoint; start a new v6 loop with a score/ownership checkpoint"
                )
            if training_config(state["config"]) != state["config"] or "rating_protocol" in state:
                evaluation_backup = (root / "loop.pt").read_bytes()
                detach_evaluation(state)
            for field in fields(LoopConfig):
                # Older binaries used one profile and the exported model's cell budgets.
                if field.name in {
                    "top_cells", "exploration_cells", "policy_independent_exploration",
                    "policy_top_cells", "policy_exploration_cells",
                    "policy_chosen_move_temperature_early", "policy_chosen_move_temperature",
                    "policy_chosen_move_temperature_halflife",
                }:
                    state["config"].setdefault(field.name, None)
                if field.name in {"games_by_size", "size_sampling", "microbatch_size_9"}:
                    state["config"].setdefault(field.name, field.default)
                # Preserve frozen generation settings of older campaigns.
                if field.name in {"chosen_move_temperature_early", "chosen_move_temperature"}:
                    state["config"].setdefault(field.name, 1.0)
                if field.name == "chosen_move_temperature_halflife":
                    state["config"].setdefault(field.name, 19.0)
                if field.name == "save_model_every":
                    state["config"].setdefault(field.name, 10)
                if field.name in {"policy_simulations", "policy_search_probability"}:
                    state["config"].setdefault(
                        field.name,
                        0.0 if field.name == "policy_search_probability" else field.default,
                    )
                value = getattr(args, field.name)
                if value is not None and value != state["config"][field.name]:
                    raise ValueError(
                        f"resume restores --{field.name.replace('_', '-')}; conflicting override"
                    )
            target = args.iterations if args.iterations is not None else state["target_iterations"]
            if target < state["target_iterations"]:
                raise ValueError("iteration target may only stay unchanged or increase")
            state["target_iterations"] = target
        else:
            if any(path.name != ".loop.lock" for path in root.iterdir()):
                raise ValueError("output is not empty; choose a new loop or --resume")
            if args.checkpoint is None:
                raise ValueError("a new loop requires --checkpoint")
            supplied = {
                field.name: getattr(args, field.name)
                for field in fields(LoopConfig)
                if getattr(args, field.name) is not None
            }
            for name in [
                "selfplay_binary",
                "feature_binary",
                "ort_library",
                "model_store",
            ]:
                if name in supplied:
                    supplied[name] = str(Path(supplied[name]).resolve())
            config = LoopConfig(**supplied)
            config.validate()
            source = args.checkpoint.resolve()
            content = source.read_bytes()
            saved = load_training(io.BytesIO(content))
            initial_hash = hashlib.sha256(content).hexdigest()
            del content
            actor_source = (args.actor_checkpoint or args.checkpoint).resolve()
            if actor_source == source:
                actor_record = {
                    "path": "initial.pt",
                    "sha256": initial_hash,
                    "source": str(source),
                }
            else:
                content = actor_source.read_bytes()
                actor_saved = load_training(io.BytesIO(content))
                if actor_saved["feature_spec"] != saved["feature_spec"]:
                    raise ValueError(
                        "actor and training checkpoints need identical feature semantics/density"
                    )
                actor_record = {
                    "path": "initial-actor.pt",
                    "sha256": hashlib.sha256(content).hexdigest(),
                    "source": str(actor_source),
                }
                del content
            bootstrap_positions = {}
            bootstrap, skipped = (
                inspect_corpus(
                    args.bootstrap_data,
                    saved["feature_spec"]["samples_per_diameter"],
                    config.feature_binary,
                    generated_positions=bootstrap_positions,
                )
                if args.bootstrap_data
                else ([], {})
            )
            state = {
                "version": VERSION,
                "root": str(root),
                "config": asdict(config),
                "target_iterations": args.iterations if args.iterations is not None else 1,
                "feature_spec": saved["feature_spec"],
                "snapshots_ready": False,
                "initial_checkpoint": {
                    "path": "initial.pt",
                    "sha256": initial_hash,
                    "source": str(source),
                },
                "initial_model": None,
                "initial_data_positions": initialize_progress(
                    saved,
                    bootstrap,
                    data_history(saved, checkpoint_splits(saved)),
                    generated_positions=bootstrap_positions,
                )["data_positions"],
                "initial_data_game_ids": sorted(bootstrap_positions),
                "initial_actor_checkpoint": actor_record,
                "storage_version": 2,
                "training": None,
                "actor": None,
                "accepted": None,
                "bootstrap": [],
                "bootstrap_skipped": skipped,
                "iterations": [],
            }
            for index, game in enumerate(bootstrap):
                state["bootstrap"].append(
                    {
                        "path": f"bootstrap/game-{index:06d}.sgf",
                        "sha256": game.file_sha256,
                        "source": game.path,
                        "game_id": game.game_id,
                        "board_size": game.board_size,
                        "eligible_positions": len(game.plies),
                        "eligible": True,
                    }
                )
        config = LoopConfig(**state["config"])
        config.validate()
        store = Path(config.model_store).resolve()
        shared = (ROOT / "artifacts").resolve()
        if store == shared:
            raise ValueError("select a lineage store: artifacts/<lineage>/")
        if (
            store.is_relative_to(root)
            or root.is_relative_to(store)
            or any(store.is_relative_to(ROOT / name) for name in ["runs", "scratch"])
        ):
            raise ValueError(
                "model-store must be separate from the loop output and outside disposable runs/ and scratch/"
            )
        target = state["target_iterations"]
        if target <= 0 or config.seed + config.seed_offset(target + 1) > 2**64:
            raise ValueError("positive iteration target and nonoverflowing u64 game seeds required")
        if args.stop_after_iteration is not None and (
            args.stop_after_iteration <= 0
            or args.stop_after_iteration > target
            or len(state["iterations"]) > args.stop_after_iteration
        ):
            raise ValueError(
                "stop-after-iteration must be positive, within the total target, and not precede recorded work"
            )
        if not Path(config.selfplay_binary).is_file():
            raise ValueError("self-play binary missing; build release binaries first")
        feature_binary(config.feature_binary)
        fingerprints = {
            "selfplay": digest(config.selfplay_binary),
            "features": digest(config.feature_binary),
        }
        if args.resume and state.get("runtime_fingerprints") != fingerprints:
            raise ValueError(
                "generation/feature executable changed; fork a new loop instead of mixing protocols"
            )
        state["runtime_fingerprints"] = fingerprints
        torch.set_num_threads(config.threads)
        runner = LoopRunner(root, state, lock_fd)
        if evaluation_backup is not None:
            backup = root / "before-standalone-ratings.pt"
            if not backup.exists():
                atomic_bytes(backup, evaluation_backup)
        if state.get("storage_version", 1) < 2:
            runner.verify_committed()
            # Storage-only migration: retain the old control file for provenance,
            # but do not require redundant global backups to resume a campaign.
            backup = root / "before-run-owned-storage.pt"
            if not backup.exists():
                atomic_bytes(backup, (root / "loop.pt").read_bytes())
            for key in [
                "initial_training_archive",
                "initial_actor_training_archive",
                "initial_experimental_archive",
            ]:
                state.pop(key, None)
            for iteration in state["iterations"]:
                iteration.pop("training_archive", None)
                iteration.pop("experimental_archive", None)
            for role in ["training", "actor"]:
                if state[role]:
                    state[role].pop("archive", None)
            state["storage_version"] = 2
        runner.save()
        if args.migrate_storage:
            runner.verify_committed()
            archive.initialize_store(config.model_store)
            return state
        return runner.run(args.stop_after_iteration)


def main(argv=None):
    def stop(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        run_loop(parse_args(argv))
    except KeyboardInterrupt:
        print("Loop interrupted; restart with --resume and the same --output.", file=sys.stderr)
        raise SystemExit(130) from None
    except (ValueError, OSError, RuntimeError) as error:
        print(f"loop error: {error}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
