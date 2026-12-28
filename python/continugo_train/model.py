"""Coarse cell policy, exact within-cell policy, and side-to-move value.

Each raster sample owns the integer coordinates nearest to it (ties round up).
Cells do not overlap. The policy factorizes as P(cell) * P(move | cell), with
pass as a separate coarse action. Complete cells, not individual sampled moves,
are required for exact local normalization. Training only needs target-bearing
cells; the coarse softmax still covers the whole board and pass.
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .feature_schemas import SCHEMA7_GLOBAL_FEATURES, SCHEMA8, SCHEMA_VERSION
from .features import COARSE_PLANES, MOVE_FEATURES

COORD_RANGE = 1000
COORDINATE_ACTIONS = COORD_RANGE**2
LEGACY_POLICY_VERSION = "cells-v1"
POLICY_VERSION = "centered-cells-v1"
VALUE_VERSION = "shared-gaussian-linear-v2"
LEGACY_VALUE_VERSION = "shared-gaussian-v1"
TRUNK_VERSION = "global-pooling-scalars-v1"
LEGACY_TRUNK_VERSION = "global-pooling-v1"
GLOBAL_FEATURES = SCHEMA7_GLOBAL_FEATURES
SCORE_STDEV_FLOOR = 0.001


def _axis_cells(coordinates: Tensor, resolution: int, schema: int) -> Tensor:
    if schema == SCHEMA8:
        return (coordinates * resolution).div(1000, rounding_mode="floor")
    return (coordinates * (resolution - 1) + 499).div(999, rounding_mode="floor")


def cell_ids(actions: Tensor, resolution: int, schema: int = SCHEMA_VERSION) -> Tensor:
    """Same integer partition as Rust; actions exclude pass."""
    x = _axis_cells(actions.remainder(1000), resolution, schema)
    y = _axis_cells(actions.div(1000, rounding_mode="floor"), resolution, schema)
    return x + resolution * y


def cell_actions(cells: list[int], resolution: int, schema: int = SCHEMA_VERSION) -> Tensor:
    """Enumerate complete cells for synthetic benchmarks/geometry checks, not rules."""
    axis = torch.arange(1000)
    owners = _axis_cells(axis, resolution, schema)
    result = []
    for cell in sorted(set(cells)):
        if not 0 <= cell < resolution**2:
            raise ValueError("cell outside coarse grid")
        xs, ys = axis[owners == cell % resolution], axis[owners == cell // resolution]
        result.append((xs[None] + 1000 * ys[:, None]).flatten())
    return torch.cat(result) if result else torch.empty(0, dtype=torch.int64)


def local_log_probs(scores: Tensor, actions: Tensor, legal: Tensor, resolution: int,
                    schema: int = SCHEMA_VERSION) -> Tensor:
    """Segmented legal softmax. Empty/all-illegal cells remain -inf, never NaN."""
    cells = cell_ids(actions, resolution, schema).expand(scores.shape[0], -1)
    masked = scores.masked_fill(~legal, -torch.inf)
    maxima = scores.new_full((scores.shape[0], resolution**2), -torch.inf)
    maxima.scatter_reduce_(1, cells, masked.detach(), reduce="amax", include_self=True)
    maxima = maxima.masked_fill(~torch.isfinite(maxima), 0)
    shifted = masked - maxima.gather(1, cells)
    sums = scores.new_zeros(maxima.shape).scatter_add(1, cells, shifted.exp())
    normalizers = sums.clamp_min(torch.finfo(scores.dtype).tiny).log()
    return shifted - normalizers.gather(1, cells)


@dataclass(frozen=True)
class NetworkConfig:
    input_planes: int = len(COARSE_PLANES)
    move_features: int = len(MOVE_FEATURES)
    global_inputs: int = len(GLOBAL_FEATURES)
    channels: int = 64
    blocks: int = 8
    gpool_every: int = 3
    gpool_channels: int = 16
    policy_hidden: int = 16
    value_hidden: int = 64
    value_channels: int = 32
    chunk_size: int = 65536
    value_activation: str = "leaky_relu"
    score_distribution: str = "linear-softplus"
    residual_activation: str = "pre"
    global_conditioning: str = "residual"
    coarse_activation: str = "relu"
    half_channels: int = 96

    @property
    def two_resolution(self) -> bool:
        return self.half_channels > 0 and self.blocks > 1

    def __post_init__(self) -> None:
        if not isinstance(self.value_activation, str) or self.value_activation not in {
            "relu",
            "leaky_relu",
        }:
            raise ValueError("value_activation must be relu or leaky_relu (slope 0.1)")
        if self.score_distribution not in {"linear-softplus", "tanh-sigmoid"}:
            raise ValueError("unsupported score distribution")
        if self.residual_activation not in {"pre", "post"}:
            raise ValueError("residual_activation must be pre or post")
        if self.global_conditioning not in {"residual", "head"}:
            raise ValueError("global_conditioning must be residual or head")
        if self.coarse_activation not in {"relu", "linear"}:
            raise ValueError("coarse_activation must be relu or linear")
        for name, value in vars(self).items():
            if name in {
                "value_activation", "score_distribution", "residual_activation",
                "global_conditioning", "coarse_activation",
            }:
                continue
            minimum = 0 if name in ("gpool_every", "global_inputs", "half_channels") else 1
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                requirement = "nonnegative" if minimum == 0 else "positive"
                raise ValueError(f"{name} must be a {requirement} integer")
        if self.global_inputs not in (0, len(GLOBAL_FEATURES)):
            raise ValueError("unsupported global input count")

    @classmethod
    def from_checkpoint(cls, settings):
        # Missing fields describe historical layouts, not fresh defaults.
        return cls(**{
            "half_channels": 0,
            "global_inputs": 0,
            "score_distribution": "tanh-sigmoid",
            "residual_activation": "post",
            "global_conditioning": "head",
            "coarse_activation": "linear",
            # Historical checkpoints bundled search budgets with architecture.
            **{k: v for k, v in settings.items() if k not in {"top_cells", "exploration_cells"}},
        })


def validate_feature_config(config, spec):
    if (
        config.input_planes != len(spec["coarse"])
        or config.move_features != len(spec["moves"])
        or config.global_inputs != len(spec.get("globals", []))
    ):
        raise ValueError("architecture does not match feature widths/global inputs")
    expected = {VALUE_VERSION: "linear-softplus", LEGACY_VALUE_VERSION: "tanh-sigmoid"}.get(
        spec["value"]
    )
    if config.score_distribution != expected:
        raise ValueError("architecture does not match score distribution")


def resolution_for_diameter(diameter: int, samples_per_diameter: int = 4) -> int:
    if not 1 <= diameter <= COORD_RANGE or samples_per_diameter <= 0:
        raise ValueError("expected a positive diameter <= 1000 and sample density")
    return math.ceil((COORD_RANGE - 1) * samples_per_diameter / diameter) + 1


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, activation: str = "pre") -> None:
        super().__init__()
        self.preactivation = activation == "pre"
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def branch_input(self, x: Tensor, context: Tensor | None = None) -> Tensor:
        normalized = self.bn1(x if self.preactivation else self.conv1(x))
        # Inject after normalization so same-resolution batches retain their
        # raster-size signal. Only the residual branch receives conditioning.
        if context is not None:
            normalized = normalized + context
        return F.relu(normalized)

    def forward(self, x: Tensor, context: Tensor | None = None) -> Tensor:
        residual = self.branch_input(x, context)
        if self.preactivation:
            residual = self.conv1(residual)
            return x + self.conv2(F.relu(self.bn2(residual)))
        return F.relu(x + self.bn2(self.conv2(residual)))


class GlobalPoolingBlock(ResidualBlock):
    """Residual block with learned whole-board context broadcast to each location.

    Uses mean/max pooling, like KataGo's global-context mechanism, but omits its
    board-size-scaled mean: our raster size also depends on feature density.
    """

    def __init__(self, channels: int, gpool_channels: int, activation: str = "pre") -> None:
        super().__init__(channels, activation)
        self.gpool_conv = nn.Conv2d(channels, gpool_channels, 3, padding=1, bias=False)
        self.gpool_bn = nn.BatchNorm2d(gpool_channels)
        self.gpool_linear = nn.Linear(2 * gpool_channels, channels, bias=False)

    def forward(self, x: Tensor, context: Tensor | None = None) -> Tensor:
        branch_input = self.branch_input(x, context) if self.preactivation else x
        global_features = F.relu(self.gpool_bn(self.gpool_conv(branch_input)))
        pooled = torch.cat((global_features.mean((-2, -1)), global_features.amax((-2, -1))), dim=1)
        pooled_context = self.gpool_linear(pooled)[:, :, None, None]
        # Add after local normalization so a per-position global signal isn't
        # immediately canceled by normalization of the local branch.
        if self.preactivation:
            residual = F.relu(self.bn2(self.conv1(branch_input)) + pooled_context)
            return x + self.conv2(residual)
        normalized = self.bn1(self.conv1(x)) + pooled_context
        if context is not None:
            normalized = normalized + context
        residual = F.relu(normalized)
        return F.relu(x + self.bn2(self.conv2(residual)))


def _residual_block(config: NetworkConfig, number: int, channels: int) -> ResidualBlock:
    if config.gpool_every and number % config.gpool_every == 0:
        return GlobalPoolingBlock(channels, config.gpool_channels, config.residual_activation)
    return ResidualBlock(channels, config.residual_activation)


class WideHalfResolution(nn.Module):
    """Prototype H: one full-resolution block, then a wider half-resolution tower."""

    def __init__(self, config: NetworkConfig) -> None:
        super().__init__()
        full, half = config.channels, config.half_channels
        self.widths = (full, half)
        self.r1 = _residual_block(config, 1, full)
        self.expand = nn.Conv2d(full, half, 1, bias=False)
        self.blocks = nn.ModuleList(
            _residual_block(config, number, half) for number in range(2, config.blocks + 1)
        )
        self.reduce = nn.Conv2d(half, full, 1, bias=False)

    def forward(self, detail: Tensor, context: Tensor | None = None) -> Tensor:
        full_context, half_context = (
            context.split(self.widths, dim=1) if context is not None else (None, None)
        )
        detail = self.r1(detail, full_context)
        deep = self.expand(F.avg_pool2d(detail, 2, ceil_mode=True, count_include_pad=False))
        for block in self.blocks:
            deep = block(deep, half_context)
        deep = F.interpolate(
            self.reduce(deep), size=detail.shape[-2:], mode="bilinear", align_corners=False
        )
        return detail + deep


class PolicyValueNet(nn.Module):
    def __init__(self, config: NetworkConfig | None = None, *, feature_schema=SCHEMA_VERSION) -> None:
        super().__init__()
        self.feature_schema = feature_schema
        self.config = config = config or NetworkConfig()
        stem = nn.Conv2d(config.input_planes, config.channels, 3, padding=1, bias=False)
        blocks = (
            (WideHalfResolution(config),)
            if config.two_resolution
            else tuple(
                _residual_block(config, number, config.channels)
                for number in range(1, config.blocks + 1)
            )
        )
        self.trunk = nn.Sequential(
            stem,
            # Full pre-activation: bare stem, identity shortcuts, final BN/ReLU.
            *(
                (nn.BatchNorm2d(config.channels), nn.ReLU())
                if config.residual_activation == "post" else ()
            ),
            *blocks,
            *(
                (nn.BatchNorm2d(config.channels), nn.ReLU())
                if config.residual_activation == "pre" else ()
            ),
        )
        context_channels = config.channels
        if config.two_resolution and config.global_conditioning == "residual":
            context_channels += config.half_channels
        self.global_projection = (
            nn.Linear(config.global_inputs, context_channels, bias=False)
            if config.global_inputs else None
        )
        self.policy_spatial = nn.Conv2d(config.channels, config.policy_hidden, 1)
        self.policy_global = nn.Linear(config.channels, config.policy_hidden, bias=False)
        # Nonlinearity lets broadcast global context change relative cell
        # preferences, rather than only adding a uniform placement-logit offset.
        cell_readout = nn.Conv2d(config.policy_hidden, 1, 1)
        self.cell_head = (
            nn.Sequential(nn.ReLU(), cell_readout)
            if config.coarse_activation == "relu" else cell_readout
        )
        self.policy_exact = nn.Linear(config.move_features, config.policy_hidden, bias=False)
        self.policy_score = nn.Linear(config.policy_hidden, 1)
        self.pass_head = nn.Linear(config.channels, 1)
        self.value_spatial = nn.Sequential(
            nn.Conv2d(config.channels, config.value_channels, 1),
            nn.LeakyReLU(0.1),
        )
        self.value_shared = nn.Sequential(
            nn.Linear(3 * config.value_channels, config.value_hidden),
            nn.LeakyReLU(negative_slope=0.1)
            if config.value_activation == "leaky_relu"
            else nn.ReLU(),
        )
        self.value_head = nn.Sequential(nn.Linear(config.value_hidden, 1), nn.Tanh())
        self.score_head = nn.Sequential(
            nn.Linear(config.value_hidden, 1),
            nn.Tanh() if config.score_distribution == "tanh-sigmoid" else nn.Identity(),
        )
        self.score_uncertainty = nn.Linear(config.value_hidden, 1)
        self.ownership_head = nn.Sequential(nn.Conv2d(config.value_channels, 1, 1), nn.Tanh())

    def global_features(self, coarse: Tensor, komi: Tensor | None = None) -> Tensor:
        """Named global vector; dynamic shape arithmetic also exports to ONNX.

        Width means samples/cells per side, not area, stone diameter or nominal
        board size. Do not clamp: larger rasters legitimately exceed 1.
        """
        width = coarse.new_ones((coarse.shape[0], 1)) * (coarse.shape[-1] / 100.0)
        if komi is None:
            komi = coarse.new_zeros(coarse.shape[0])
        return torch.cat((width, komi[:, None]), dim=1)

    def _encode(self, coarse: Tensor, komi: Tensor | None = None):
        context = None
        if self.global_projection is not None:
            context = self.global_projection(self.global_features(coarse, komi))[:, :, None, None]
        if self.config.global_conditioning == "residual":
            trunk = coarse
            for layer in self.trunk:
                if isinstance(layer, (ResidualBlock, WideHalfResolution)):
                    trunk = layer(trunk, context)
                else:
                    trunk = layer(trunk)
        else:
            # Preserve head-only conditioning for existing checkpoints.
            trunk = self.trunk(coarse)
            if context is not None:
                trunk = F.relu(trunk + context)
        pooled = trunk.mean(dim=(-2, -1))
        spatial = self.policy_spatial(trunk) + self.policy_global(pooled)[:, :, None, None]
        value_spatial = self.value_spatial(trunk)
        # Mean, mean-square and max retain both diffuse and localized evidence.
        value_pooled = torch.cat(
            (
                value_spatial.mean((-2, -1)),
                value_spatial.square().mean((-2, -1)),
                value_spatial.amax((-2, -1)),
            ),
            dim=1,
        )
        shared = self.value_shared(value_pooled)
        return (
            value_spatial,
            shared,
            spatial,
            self.pass_head(pooled),
            self.value_head(shared).squeeze(-1),
        )

    def score_stdev(self, shared: Tensor) -> Tensor:
        raw = self.score_uncertainty(shared).squeeze(-1)
        if self.config.score_distribution == "tanh-sigmoid":
            return SCORE_STDEV_FLOOR + (1 - SCORE_STDEV_FLOOR) * torch.sigmoid(raw)
        return SCORE_STDEV_FLOOR + F.softplus(raw)

    def encode(self, coarse: Tensor, komi: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
        _, _, spatial, pass_logit, value = self._encode(coarse, komi)
        return spatial, pass_logit, value

    def encode_search(self, coarse: Tensor, komi: Tensor | None = None):
        """Production inference omits the training-only ownership head."""
        _, pooled, spatial, pass_logit, value = self._encode(coarse, komi)
        return (
            spatial,
            pass_logit,
            value,
            self.score_head(pooled).squeeze(-1),
            self.score_stdev(pooled),
        )

    def encode_training(self, coarse: Tensor, komi: Tensor | None = None):
        trunk, pooled, spatial, pass_logit, value = self._encode(coarse, komi)
        return (
            spatial,
            pass_logit,
            value,
            self.score_head(pooled).squeeze(-1),
            self.ownership_head(trunk).squeeze(1),
            self.score_stdev(pooled),
        )

    def forward_search(
        self, coarse: Tensor, exact: Tensor, actions: Tensor, legal: Tensor,
        komi: Tensor | None = None,
    ):
        spatial, pass_logit, value, score, stdev = self.encode_search(coarse, komi)
        return self.policy(spatial, pass_logit, exact, actions, legal), value, score, stdev

    def forward_all(
        self, coarse: Tensor, exact: Tensor, actions: Tensor, legal: Tensor,
        komi: Tensor | None = None,
    ):
        spatial, pass_logit, value, score, ownership, stdev = self.encode_training(coarse, komi)
        return (
            self.policy(spatial, pass_logit, exact, actions, legal),
            value,
            score,
            ownership,
            stdev,
        )

    def coarse_logits(self, spatial: Tensor, pass_logit: Tensor) -> Tensor:
        return torch.cat((self.cell_head(spatial).flatten(1), pass_logit), dim=1)

    def score_chunk(self, spatial: Tensor, exact: Tensor, actions: Tensor) -> Tensor:
        # Shared IDs [N] or different cells per position [B,N]. Export uses [B,N].
        if actions.ndim == 1:
            actions = actions[None].expand(spatial.shape[0], -1)
        x = actions.remainder(COORD_RANGE).to(spatial.dtype)
        y = actions.div(COORD_RANGE, rounding_mode="floor").to(spatial.dtype)
        centered = self.feature_schema == SCHEMA8
        extent = COORD_RANGE if centered else COORD_RANGE - 1
        grid = torch.stack((x, y), dim=-1) * (2.0 / extent) - 1.0
        # All legal coordinates are inside the outermost v8 centers at the
        # default density. Replicate edge features for coarser grids/diagnostics.
        sampled = F.grid_sample(spatial, grid[:, None], mode="bilinear",
                                padding_mode="border" if centered else "zeros",
                                align_corners=not centered)
        hidden = sampled.squeeze(2).transpose(1, 2) + self.policy_exact(exact)
        return self.policy_score(F.relu(hidden)).squeeze(-1)

    def policy(
        self, spatial: Tensor, pass_logit: Tensor, exact: Tensor, actions: Tensor, legal: Tensor
    ) -> Tensor:
        """Full hierarchical log probabilities at supplied complete cells + pass.

        Omitted cells retain coarse probability mass. These training outputs need
        not sum to one. Native inference separately redistributes full placement
        mass over selected nonempty cells, preserving global coarse P(pass).
        Training uses hierarchical_policy_value_loss without a candidate-only softmax.
        """
        batch, count, features = exact.shape
        if (
            features != self.config.move_features
            or legal.shape != (batch, count)
            or spatial.shape[0] != batch
            or actions.shape not in ((count,), (batch, count))
            or actions.dtype != torch.int64
            or legal.dtype != torch.bool
        ):
            raise ValueError("incompatible coarse context, move features, actions or legality")
        if count and (actions.min() < 0 or actions.max() >= COORDINATE_ACTIONS):
            raise ValueError("coordinate IDs must exclude pass and be in [0,1000000)")
        coarse = self.coarse_logits(spatial, pass_logit).log_softmax(dim=1)
        if not count:
            return coarse[:, -1:]
        chunks = [
            self.score_chunk(
                spatial,
                exact[:, start : start + self.config.chunk_size],
                actions[..., start : start + self.config.chunk_size],
            )
            for start in range(0, count, self.config.chunk_size)
        ]
        scores = torch.cat(chunks, dim=1)
        cells = cell_ids(actions, spatial.shape[-1], self.feature_schema).expand(batch, -1)
        local = local_log_probs(scores, actions, legal, spatial.shape[-1], self.feature_schema)
        return torch.cat((local + coarse.gather(1, cells), coarse[:, -1:]), dim=1)

    def forward(
        self, coarse: Tensor, exact: Tensor, actions: Tensor, legal: Tensor, komi: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        spatial, pass_logit, value = self.encode(coarse, komi)
        return self.policy(spatial, pass_logit, exact, actions, legal), value
