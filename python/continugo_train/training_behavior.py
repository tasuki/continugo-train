"""Hash-verified eye-fill, length and final Benson diagnostics, cached per SGF."""

import argparse
import csv
import fcntl
import hashlib
import json
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

from . import plot_volume, training_data
from .paths import ROOT

VERSION = 2
EYE_FIELDS = (
    *training_data.IDENTITY,
    "board_sizes",
    "expected_games",
    "recorded_games",
    "available_games",
    "audited_games",
    "iteration_complete",
    "coverage_complete",
    "annotated_moves",
    *(
        f"{group}_{field}"
        for group in ("all", "losing", "winning")
        for field in ("moves", "eye_fills", "passes")
    ),
    "all_eye_rate",
    "losing_eye_rate",
    "winning_eye_rate",
    "mean_moves",
    "median_moves",
)
FIELDS = (*EYE_FIELDS, "benson_games", "benson_stones", "mean_benson_stones")
LEGACY_FIELDS = (*EYE_FIELDS, "analyzer_sha256", "selection_sha256")
DECIMAL_FIELDS = (
    "all_eye_rate", "losing_eye_rate", "winning_eye_rate",
    "mean_moves", "median_moves", "mean_benson_stones",
)


def stamp(path):
    if not path.is_file():
        return None
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate(result, record):
    if any(
        type(result.get(key)) is not int
        for key in ("version", "board_size", "moves", "annotated_moves")
    ):
        raise ValueError("invalid eye audit metadata")
    if result.get("version") != VERSION or result.get("file_sha256") != record["sha256"]:
        raise ValueError("eye audit version/SGF identity mismatch")
    if result.get("board_size") != record["board_size"] or result.get("moves") != record["moves"]:
        raise ValueError("eye audit board/move count disagrees with loop state")
    benson = result.get("final_benson_stones")
    if "final_benson_stones" not in result or (
        benson is not None and (type(benson) is not int or not 0 <= benson <= result["moves"])
    ):
        raise ValueError("invalid final Benson stone count")
    for group in ("all", "losing", "winning"):
        counts = result[group]
        if any(
            type(counts.get(k)) is not int or counts[k] < 0
            for k in ("moves", "eye_fills", "passes")
        ):
            raise ValueError("invalid eye audit counts")
        if counts["eye_fills"] + counts["passes"] > counts["moves"]:
            raise ValueError("eye audit counts exceed their denominator")
    if (
        result["all"]["moves"] != result["moves"]
        or not 0 <= result["annotated_moves"] <= result["moves"]
    ):
        raise ValueError("invalid eye audit move coverage")
    if result["losing"]["moves"] + result["winning"]["moves"] > result["annotated_moves"]:
        raise ValueError("eye audit strata exceed annotated moves")
    for key in ("eye_fills", "passes"):
        if result["losing"][key] + result["winning"][key] > result["all"][key]:
            raise ValueError("eye audit strata exceed total counts")


def audit_missing(binary, pending, workers, cache, cache_path):
    """Stream validated results, checkpointing the cache for interrupted backfills."""
    if not pending:
        return
    with (
        tempfile.TemporaryFile(mode="w+") as errors,
        subprocess.Popen(
            [str(binary), "--workers", str(workers)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errors,
            text=True,
        ) as process,
    ):
        try:
            for path, record in pending.items():
                process.stdin.write(
                    json.dumps({"sgf": path, "file_sha256": record["sha256"]}) + "\n"
                )
            process.stdin.close()
            seen = set()
            for line in process.stdout:
                result = json.loads(line)
                path = result.pop("sgf")
                if path not in pending or path in seen:
                    raise ValueError("unexpected/duplicate eye audit response")
                validate(result, pending[path])
                seen.add(path)
                cache["games"][cache["analyzer"] + ":" + result["file_sha256"]] = result
                if len(seen) % 500 == 0:
                    training_data.atomic_text(cache_path, json.dumps(cache) + "\n")
                    print(f"Eye audit: {len(seen)}/{len(pending)} new SGFs", flush=True)
            code = process.wait()
            if code:
                errors.seek(0)
                raise ValueError(f"eye audit failed ({code}): {errors.read().strip()}")
            if seen != set(pending):
                raise ValueError("incomplete eye audit output")
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()


def summarize(number, records, expected, completed, games, analyzer, available):
    results = []
    for record in records:
        result = games.get(analyzer + ":" + record["sha256"])
        if result is not None:
            validate(result, record)
            results.append(result)
    row = {
        "iteration": number,
        "board_sizes": ",".join(map(str, sorted({r["board_size"] for r in records}))),
        "expected_games": expected,
        "recorded_games": len(records),
        "available_games": available,
        "audited_games": len(results),
        "iteration_complete": int(completed),
        "coverage_complete": int(len(results) == len(records) == expected and expected > 0),
        "annotated_moves": sum(r["annotated_moves"] for r in results),
        "analyzer_sha256": analyzer,
        "selection_sha256": hashlib.sha256(
            json.dumps(
                {
                    "expected_games": expected,
                    "games": sorted((r["sha256"], r["board_size"], r["moves"]) for r in records),
                },
                sort_keys=True,
            ).encode()
        ).hexdigest(),
    }
    for group in ("all", "losing", "winning"):
        for field in ("moves", "eye_fills", "passes"):
            row[f"{group}_{field}"] = sum(r[group][field] for r in results)
        row[f"{group}_eye_rate"] = (
            row[f"{group}_eye_fills"] / row[f"{group}_moves"] if row[f"{group}_moves"] else ""
        )
    lengths = [r["moves"] for r in results]
    row["mean_moves"] = statistics.mean(lengths) if lengths else ""
    row["median_moves"] = statistics.median(lengths) if lengths else ""
    benson = [r["final_benson_stones"] for r in results if r["final_benson_stones"] is not None]
    row["benson_games"] = len(benson)
    row["benson_stones"] = sum(benson)
    row["mean_benson_stones"] = statistics.mean(benson) if benson else ""
    return row


def csv_row(row):
    """Format public decimal statistics; retain full precision in the audit cache."""
    result = {field: row.get(field, "") for field in FIELDS}
    for field in DECIMAL_FIELDS:
        if result[field] != "":
            result[field] = f"{float(result[field]):.3f}"
    return result


def retained_csv(store):
    path = store / "behavior.csv"
    if not path.exists():
        return {}
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames not in (
            list(FIELDS),
            list(EYE_FIELDS),
            list(LEGACY_FIELDS),
            list(LEGACY_FIELDS[:-1]),
        ):
            raise ValueError("unsupported behavior.csv schema")
        entries = {}
        for row in reader:
            entry = entries.setdefault(row["run"], {"family": row["family"], "rows": []})
            entry["rows"].append(row)
        return entries


def export_store(store, *, extra=(), current=None, binary=None, workers=2):
    import torch

    store = Path(store).resolve()
    current = current or {}
    candidates = [
        store.parent.parent / "target/release/behavior-audit",
        ROOT / "target/release/behavior-audit",
    ]
    binary = Path(binary or next((p for p in candidates if p.is_file()), candidates[0])).resolve()
    if not binary.is_file():
        raise ValueError("behavior auditor missing; run: mise run build-behavior")
    store.mkdir(parents=True, exist_ok=True)
    with (store / ".behavior.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = store / ".behavior-cache.json"
        cache = json.loads(path.read_text()) if path.exists() else {}
        if cache.get("version") not in (1, VERSION):
            cache = {"games": {}, "runs": {}, "receipts": {}}
        cache["version"] = VERSION
        binary_stamp = stamp(binary)
        analyzer = (
            cache.get("analyzer") if cache.get("binary_stamp") == binary_stamp else digest(binary)
        )
        cache.update(analyzer=analyzer, binary_stamp=binary_stamp)
        for name, entry in retained_csv(store).items():
            cache["runs"].setdefault(name, entry)
        discovered = training_data.discover_runs(store, extra)
        for directory, family in discovered.items():
            name = plot_volume.run_name(directory)
            previous = cache["runs"].get(name, {})
            files = previous.get("files", {})
            file_stamps = {p: stamp(Path(p)) for p in files}
            control_stamp = stamp(directory / "loop.pt")
            signature = [str(directory), control_stamp, analyzer, file_stamps]
            if (
                previous.get("signature") == signature
                and previous.get("family") == family
                and all(r.get("selection_sha256") for r in previous.get("rows", []))
            ):
                continue
            state = current.get(directory)
            if state is None:
                state = torch.load(directory / "loop.pt", map_location="cpu", weights_only=True)
            rounds, pending, selected_files = [], {}, {}
            for iteration in state["iterations"]:
                slots = iteration.get("games") or []
                if not slots:
                    continue
                records, available = [], 0
                for record in slots:
                    if record is None:
                        continue
                    records.append(record)
                    sgf = (directory / record["path"]).resolve()
                    key = str(sgf)
                    status = stamp(sgf)
                    receipt = cache["receipts"].get(key)
                    if key in selected_files and receipt[0] != record["sha256"]:
                        raise ValueError(f"conflicting SGF receipts: {sgf}")
                    selected_files[key] = status
                    available += status is not None
                    result = cache["games"].get(analyzer + ":" + record["sha256"])
                    if result is not None:
                        validate(result, record)
                        if (
                            status is not None
                            and receipt != [record["sha256"], status]
                            and digest(sgf) != record["sha256"]
                        ):
                            raise ValueError(f"SGF hash mismatch: {sgf}")
                    elif status is not None:
                        pending[key] = record
                    cache["receipts"][key] = [record["sha256"], status]
                rounds.append((iteration, records, len(slots), available))
            audit_missing(binary, pending, workers, cache, path)
            old = {int(r["iteration"]): r for r in previous.get("rows", [])}
            rows = []
            for iteration, records, expected, available in rounds:
                row = summarize(
                    iteration["number"],
                    records,
                    expected,
                    bool(iteration.get("completed")),
                    cache["games"],
                    analyzer,
                    available,
                )
                # Retain a prior full audit only if its exact selected SGF multiset
                # still matches. Never reuse old counts for changed retry selection.
                prior = old.get(iteration["number"], {})
                if (
                    prior.get("selection_sha256") == row["selection_sha256"]
                    and str(prior.get("coverage_complete")) == "1"
                    and row["audited_games"] < expected
                    and available < len(records)
                ):
                    row = {
                        **prior,
                        "available_games": available,
                        "iteration_complete": int(bool(iteration.get("completed"))),
                    }
                rows.append(row)
            cache["runs"][name] = {
                "family": family,
                "rows": rows,
                "files": selected_files,
                "signature": [str(directory), control_stamp, analyzer, selected_files],
            }
            training_data.atomic_text(path, json.dumps(cache) + "\n")
            print(
                f"Behavior: {family}, {len(rows)} iterations, {len(pending)} new SGFs", flush=True
            )
        offsets = {}
        volume = store / "volume.csv"
        if volume.exists():
            with volume.open(newline="") as stream:
                for row in csv.DictReader(stream):
                    offsets[row["run"]] = int(row["global_iteration"]) - int(row["iteration"])
        rows, offset = [], 0
        for name, entry in sorted(
            cache["runs"].items(),
            key=lambda pair: (
                plot_volume.natural_order(pair[1]["family"]),
                plot_volume.natural_order(pair[0]),
            ),
        ):
            start = offsets.get(name, offset)
            for row in entry["rows"]:
                rows.append(
                    {
                        **row,
                        "family": entry["family"],
                        "run": name,
                        "global_iteration": start + int(row["iteration"]),
                    }
                )
            offset = max(
                offset, start + max((int(r["iteration"]) for r in entry["rows"]), default=0)
            )
        # Audit identities belong in the private cache, not every public stats row.
        training_data.write_csv(
            store / "behavior.csv",
            FIELDS,
            [csv_row(row) for row in rows],
        )
        training_data.atomic_text(path, json.dumps(cache) + "\n")
    return rows


def update(run, *, state=None):
    try:
        import torch

        directory = plot_volume.loop_directory(run)
        if state is None:
            state = torch.load(directory / "loop.pt", map_location="cpu", weights_only=True)
        store = state["config"]["model_store"]
        sibling = Path(state["config"].get("selfplay_binary", "")).parent / "behavior-audit"
        export_store(
            store,
            extra=[directory],
            current={directory: state},
            binary=sibling if sibling.is_file() else None,
        )
    except Exception as error:  # noqa: BLE001 — reporting cannot abort learning
        print(f"WARNING: behavior CSV not updated: {error}", file=sys.stderr)


def refresh(root=ROOT, *, strict=False, **options):
    for store in sorted((Path(root) / "artifacts").glob("*")):
        if store.is_dir() and ((store / "models").is_dir() or (store / "volume.csv").is_file()):
            try:
                export_store(store, **options)
            except Exception as error:  # Browser diagnostics are best-effort.
                if strict:
                    raise
                print(f"WARNING: {store.name} behavior CSV not updated: {error}", file=sys.stderr)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-store", type=Path)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=2)
    args = parser.parse_args(argv)
    options = {"binary": args.binary, "workers": args.workers}
    if args.model_store:
        export_store(args.model_store, **options)
    else:
        refresh(strict=True, **options)


if __name__ == "__main__":
    main()
