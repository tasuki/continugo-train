"""D4 tensor augmentation: reflect horizontally, then rotate counterclockwise.

Candidate rows are never reordered, so sparse policy indices (including pass),
visits and legality retain their meaning. No game rules are implemented here.
"""
from dataclasses import replace

import torch

from .feature_schemas import SCHEMA8


def augment_sample(sample, symmetry: int):
    """Return a non-mutating view/copy under one of eight square symmetries."""
    if not 0 <= symmetry < 8:
        raise ValueError("symmetry must be in 0..7")
    if symmetry == 0:
        return sample
    rotations, reflection = symmetry % 4, symmetry // 4
    borders = [0, 1, 2, 3]  # left, right, top, bottom
    centered = sample.feature_schema == SCHEMA8
    extent = 1000 if centered else 999
    x = sample.actions.remainder(1000)
    y = sample.actions.div(1000, rounding_mode="floor")
    if reflection:
        x = extent - x
        borders = [borders[i] for i in (1, 0, 2, 3)]
    for _ in range(rotations):
        x, y = y, extent - x
        borders = [borders[i] for i in (2, 3, 1, 0)]

    def spatial(tensor):
        if reflection:
            tensor = tensor.flip(-1)
        return torch.rot90(tensor, rotations, (-2, -1))

    coarse = spatial(sample.coarse).clone()
    coarse[-4:] = coarse[-4:][borders]
    exact = sample.exact.clone()
    exact[:, -4:] = sample.exact[:, -4:][:, borders]
    legal = sample.legal
    if centered:
        # Reflection can send coordinate 0 to 1000. These rows were already
        # illegal: keep their slots for sparse policy indices, using a masked ID.
        inside = (x < 1000) & (y < 1000)
        legal = legal & inside
        x = x.masked_fill(~inside, 0)
        y = y.masked_fill(~inside, 0)
    return replace(sample, coarse=coarse, exact=exact, actions=x + 1000 * y,
                   legal=legal, ownership=spatial(sample.ownership))
