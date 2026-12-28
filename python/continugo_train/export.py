"""Export a checkpoint as dynamic ONNX encoder + coordinate scorer (opset 17).

Splitting avoids recomputing the trunk for each coordinate chunk. Raw placement
logits are masked/normalized by native inference using authoritative Rust legality.
Feature/architecture/provenance metadata lives inside both graphs, not sidecars.
"""

import argparse
import hashlib
import importlib.util
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .model import NetworkConfig, PolicyValueNet, validate_feature_config
from .paths import new_run_directory
from .progress import checkpoint_progress, network_name
from .train import feature_spec

METADATA_KEY = "continugo"


class Encoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, coarse, komi=None):
        spatial, pass_logit, value, score, ownership, stdev = self.model.encode_training(coarse, komi)
        return spatial, pass_logit, value, self.model.cell_head(spatial).flatten(1), score, stdev, ownership


class Scorer(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, spatial, exact, actions):
        return self.model.score_chunk(spatial, exact, actions)


def runtime_path():
    spec = importlib.util.find_spec("onnxruntime")
    if spec is None:
        raise ValueError("install the inference extra: pip install -e '.[inference]'")
    capi = Path(spec.origin).parent / "capi"
    libraries = [
        *capi.glob("libonnxruntime.so*"),
        *capi.glob("libonnxruntime*.dylib"),
        *capi.glob("onnxruntime.dll"),
    ]
    if not libraries:
        raise ValueError(f"ONNX Runtime shared library not found in {capi}")
    return min(libraries).resolve()


def _assert_parity(output, reference, *, spatial=False, logits=False):
    # Fused FP32 convolutions accumulate roundoff in internal feature tensors.
    # Allow headroom there; downstream logits, probabilities and critics are
    # checked separately and retain their stricter tolerances.
    atol = 1e-4 if logits else (5e-4 if spatial else 1e-5)
    np.testing.assert_allclose(output, reference, rtol=1e-4, atol=atol, equal_nan=False)
    if logits:

        def probabilities(values):
            weights = np.exp(values - values.max(axis=-1, keepdims=True))
            return weights / weights.sum(axis=-1, keepdims=True)

        np.testing.assert_allclose(
            probabilities(output),
            probabilities(reference),
            rtol=1e-4,
            atol=1e-5,
            equal_nan=False,
        )


def verify(model, directory):
    """Check dynamic batch/spatial/action axes against eager FP32 PyTorch."""
    import onnxruntime as ort

    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 1
    settings.inter_op_num_threads = 1
    encoder = ort.InferenceSession(
        str(directory / "encoder.onnx"), settings, providers=["CPUExecutionProvider"]
    )
    scorer = ort.InferenceSession(
        str(directory / "policy.onnx"), settings, providers=["CPUExecutionProvider"]
    )
    rng = torch.Generator().manual_seed(0)
    maximum = 0.0
    with torch.inference_mode():
        first = 36 if model.feature_schema == 8 else 38
        cases = [(1, first, 7), (1, first + 16, 73), (2, first + 40, 19), (2, 128, 7)]
        if model.config.two_resolution:
            # Cover the remaining production sizes and ceil-mode pooling on an odd grid.
            cases.extend([(2, first + 8, 19), (1, first + 24, 19), (2, first + 32, 19), (2, 39, 19)])
        for batch, resolution, count in cases:
            coarse = torch.rand(
                batch, model.config.input_planes, resolution, resolution, generator=rng
            )
            exact = torch.rand(batch, count, model.config.move_features, generator=rng)
            actions = torch.randint(1000000, (batch, count), generator=rng)
            actions[:, :6] = torch.tensor([0, 999, 1000, 999999, 500500, 500501])
            komi = torch.linspace(-14 / 81, 14 / 81, batch)
            spatial, pass_logit, value, score, ownership, stdev = model.encode_training(coarse, komi)
            expected = [
                spatial,
                pass_logit,
                value,
                model.cell_head(spatial).flatten(1),
                score,
                stdev,
                ownership,
                model.score_chunk(spatial, exact, actions),
            ]
            inputs = {"coarse": coarse.numpy()}
            if model.config.global_inputs:
                inputs["komi"] = komi.numpy()
            actual = encoder.run(None, inputs)
            actual += scorer.run(
                None, {"spatial": actual[0], "exact": exact.numpy(), "actions": actions.numpy()}
            )
            for index, (reference, output) in enumerate(zip(expected, actual, strict=True)):
                _assert_parity(
                    output, reference.numpy(), spatial=index == 0, logits=index in (1, 3, 7)
                )
                maximum = max(maximum, float(np.max(np.abs(output - reference.numpy()))))
    return maximum


def export_checkpoint(checkpoint, output):
    import onnx

    checkpoint, output = Path(checkpoint), Path(output)
    if output.exists():
        raise ValueError("export output already exists; use a fresh model directory")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = NetworkConfig.from_checkpoint(saved["config"])
    spec = saved["feature_spec"]
    if spec != feature_spec(spec["samples_per_diameter"], schema=spec["schema"]):
        raise ValueError("checkpoint has incompatible features")
    validate_feature_config(config, spec)
    model = PolicyValueNet(config, feature_schema=spec["schema"]).eval()
    model.load_state_dict(saved["model"])
    metadata = json.dumps(
        {
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "epoch": saved["epoch"],
            "network_name": network_name(saved),
            "progress": checkpoint_progress(saved),
            "config": {
                k: v
                for k, v in saved["config"].items()
                if k not in {"top_cells", "exploration_cells"}
            },
            "feature_spec": spec,
            **(
                {"outcome_semantics": saved["outcome_semantics"]}
                if "outcome_semantics" in saved
                else {}
            ),
        },
        sort_keys=True,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".onnx-", dir=output.parent) as temporary:
        directory = Path(temporary)
        width = 36 if model.feature_schema == 8 else 38
        coarse = torch.zeros(1, config.input_planes, width, width)
        with torch.inference_mode():
            spatial, _, _ = model.encode(coarse)
            torch.onnx.export(
                Encoder(model).eval(),
                (coarse, torch.zeros(1)) if config.global_inputs else (coarse,),
                str(directory / "encoder.onnx"),
                input_names=["coarse", "komi"] if config.global_inputs else ["coarse"],
                output_names=["spatial", "pass_logit", "value", "cells", "score", "score_stdev", "ownership"],
                dynamic_axes={
                    "coarse": {0: "batch", 2: "height", 3: "width"},
                    **({"komi": {0: "batch"}} if config.global_inputs else {}),
                    "spatial": {0: "batch", 2: "height", 3: "width"},
                    "pass_logit": {0: "batch"},
                    "value": {0: "batch"},
                    "score": {0: "batch"},
                    "score_stdev": {0: "batch"},
                    "ownership": {0: "batch", 1: "height", 2: "width"},
                    "cells": {0: "batch", 1: "cells"},
                },
                opset_version=17,
                dynamo=False,
            )
            torch.onnx.export(
                Scorer(model).eval(),
                (spatial, torch.zeros(1, 7, config.move_features), torch.arange(7)[None]),
                str(directory / "policy.onnx"),
                input_names=["spatial", "exact", "actions"],
                output_names=["logits"],
                dynamic_axes={
                    "spatial": {0: "batch", 2: "height", 3: "width"},
                    "exact": {0: "batch", 1: "actions"},
                    "actions": {0: "batch", 1: "actions"},
                    "logits": {0: "batch", 1: "actions"},
                },
                opset_version=17,
                dynamo=False,
            )
        for name in ["encoder.onnx", "policy.onnx"]:
            graph = onnx.load(directory / name)
            onnx.helper.set_model_props(graph, {METADATA_KEY: metadata})
            onnx.checker.check_model(graph)
            onnx.save(graph, directory / name)
        error = verify(model, directory)
        directory.rename(output)
    return error


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--output", type=Path, help="default: a model bundle inside scratch/YYYYMMDD-HHMMSS-export"
    )
    parser.add_argument(
        "--runtime-path",
        action="store_true",
        help="print the installed native runtime library path",
    )
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    if args.runtime_path:
        print(runtime_path())
        return
    if args.checkpoint is None or args.threads <= 0:
        parser.error("export requires --checkpoint and positive --threads")
    if args.output is None:
        args.output = new_run_directory("export") / "model"
    torch.set_num_threads(args.threads)
    error = export_checkpoint(args.checkpoint, args.output)
    print(f"Exported {args.output}; dynamic ONNX/PyTorch parity max_abs_error={error:.8g}")


if __name__ == "__main__":
    main()
