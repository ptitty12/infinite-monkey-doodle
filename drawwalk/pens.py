"""One interface for every pen.

A pen config is any dataclass with `name`, `canvas` and `master_seed` plus a
`kind`. Every pen produces drawings in the same multi-stroke format:
    pts       float32 [P, 2]   all points, in canvas coordinates
    newstroke bool    [P]      True where the pen is put down (a new stroke starts)
    offsets   int64   [D+1]    point offsets per drawing
and each drawing is a pure function of (config, index).
"""
from __future__ import annotations

from dataclasses import asdict

import numpy as np

from . import walks
from .pens_multi import CurlWalkConfig, LiftWalkConfig, PrimitivesConfig, StrokesConfig
from .render import single_stroke_flags

KINDS = {"walk": walks.WalkConfig, "liftwalk": LiftWalkConfig, "strokes": StrokesConfig, "primitives": PrimitivesConfig,
         "curlwalk": CurlWalkConfig}


def kind_of(cfg) -> str:
    return getattr(cfg, "kind", "walk")


def config_from_dict(d: dict):
    d = dict(d)
    kind = d.get("kind", "walk")
    if kind == "walk":
        d.pop("kind", None)
        return walks.WalkConfig(**d)
    return KINDS[kind](**d)


def config_to_dict(cfg) -> dict:
    d = asdict(cfg)
    d.setdefault("kind", kind_of(cfg))
    return d


def generate_indices(cfg, indices):
    """-> (pts, newstroke, offsets) for the drawings at `indices`."""
    indices = np.ascontiguousarray(indices, dtype=np.int64)
    if kind_of(cfg) == "walk":
        _, offs, pts = walks.generate_indices(cfg, indices)
        return pts, single_stroke_flags(offs, len(pts)), offs
    return KINDS[kind_of(cfg)].generate_indices(cfg, indices)


def generate(cfg, start, count):
    return generate_indices(cfg, np.arange(start, start + count, dtype=np.int64))


def generate_one(cfg, index):
    pts, ns, offs = generate_indices(cfg, [index])
    return pts, ns


def stroke_counts(newstroke, offsets):
    c = np.add.reduceat(newstroke.astype(np.int64), offsets[:-1]) if len(newstroke) else np.zeros(len(offsets) - 1, int)
    c[offsets[:-1] == offsets[1:]] = 0
    return c
