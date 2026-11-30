"""Random pen walks confined to a square.

Every walk is a pure function of (config, master_seed, walk_index): its private
64-bit seed is splitmix64(master_seed, index) and all of its random draws come
from a splitmix64 stream started at that seed. Any walk can therefore be
regenerated exactly from its index, in any order, on any machine.

The generator never sees a classifier. "AI is curator, not artist."

Geometry
  square      positions live in [0, canvas] x [0, canvas]
  start       uniform in the square
  steps       n ~ Uniform{min_steps .. max_steps}
  step        fixed length `step_len`
  mode=lattice  heading = 2*pi*k/n_dirs, k ~ Uniform{0..n_dirs-1} each step;
                with probability p_keep the previous heading is reused instead
  mode=smooth   heading_t = heading_{t-1} + turn_std * N(0,1)  (correlated walk)
  boundary    "resample": a step that would leave the square is rejected and
              the direction redrawn (uniform among valid directions for
              lattice; for smooth, the turn is redrawn up to 16 times and then
              the heading is drawn uniformly). The pen never touches outside.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
from numba import njit, prange

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_INV53 = 1.0 / 9007199254740992.0
MODES = {"lattice": 0, "smooth": 1}


@dataclass
class WalkConfig:
    name: str = "baseline"
    canvas: float = 128.0
    min_steps: int = 20
    max_steps: int = 500
    step_len: float = 4.0
    mode: str = "lattice"
    n_dirs: int = 8
    p_keep: float = 0.0
    turn_std_deg: float = 30.0
    boundary: str = "resample"
    master_seed: int = 20261129

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


@njit(inline="always")
def _mix(z):
    z = (z ^ (z >> np.uint64(30))) * _M1
    z = (z ^ (z >> np.uint64(27))) * _M2
    return z ^ (z >> np.uint64(31))


@njit
def walk_seed(master, idx):
    return _mix(_mix(np.uint64(master)) ^ (np.uint64(idx) * _GOLDEN))


@njit(inline="always")
def _next(state):
    state = state + _GOLDEN
    return state, _mix(state)


@njit(inline="always")
def _unif(state):
    state, z = _next(state)
    return state, (z >> np.uint64(11)) * _INV53


@njit(parallel=True, cache=True, nogil=True)
def _step_counts(indices, master, min_steps, max_steps):
    count = indices.shape[0]
    out = np.empty(count, np.int32)
    span = max_steps - min_steps + 1
    for j in prange(count):
        s = walk_seed(master, indices[j])
        s, u = _unif(s)
        out[j] = min_steps + min(span - 1, int(u * span))
    return out


@njit(inline="always")
def _inside(x, y, C):
    return x >= 0.0 and x <= C and y >= 0.0 and y <= C


@njit(parallel=True, cache=True, nogil=True)
def _fill(indices, master, offsets, pts, C, min_steps, max_steps, L, mode, n_dirs, p_keep, turn_std):
    count = indices.shape[0]
    span = max_steps - min_steps + 1
    two_pi = 2.0 * np.pi
    for j in prange(count):
        s = walk_seed(master, indices[j])
        s, u = _unif(s)
        n = min_steps + min(span - 1, int(u * span))
        s, u = _unif(s)
        x = u * C
        s, u = _unif(s)
        y = u * C
        o = offsets[j]
        pts[o, 0] = x
        pts[o, 1] = y
        s, u = _unif(s)
        k = min(n_dirs - 1, int(u * n_dirs))
        theta = u * two_pi  # smooth mode initial heading
        for t in range(n):
            if mode == 0:
                if t > 0:
                    s, u = _unif(s)
                    if u >= p_keep:
                        s, u = _unif(s)
                        k = min(n_dirs - 1, int(u * n_dirs))
                ang = two_pi * k / n_dirs
                nx = x + L * np.cos(ang)
                ny = y + L * np.sin(ang)
                tries = 0
                while not _inside(nx, ny, C) and tries < 1000:
                    s, u = _unif(s)
                    k = min(n_dirs - 1, int(u * n_dirs))
                    ang = two_pi * k / n_dirs
                    nx = x + L * np.cos(ang)
                    ny = y + L * np.sin(ang)
                    tries += 1
            else:
                if t > 0:
                    s, u1 = _unif(s)
                    s, u2 = _unif(s)
                    theta += turn_std * np.sqrt(-2.0 * np.log(1.0 - u1)) * np.cos(two_pi * u2)
                nx = x + L * np.cos(theta)
                ny = y + L * np.sin(theta)
                tries = 0
                while not _inside(nx, ny, C) and tries < 1000:
                    s, u1 = _unif(s)
                    s, u2 = _unif(s)
                    if tries < 16:
                        th = theta + turn_std * np.sqrt(-2.0 * np.log(1.0 - u1)) * np.cos(two_pi * u2)
                    else:
                        th = u1 * two_pi
                    nx = x + L * np.cos(th)
                    ny = y + L * np.sin(th)
                    if _inside(nx, ny, C):
                        theta = th
                    tries += 1
            # numerical safety: the loops above always find a valid step for L < C/2
            x = min(max(nx, 0.0), C)
            y = min(max(ny, 0.0), C)
            pts[o + t + 1, 0] = x
            pts[o + t + 1, 1] = y


def generate(cfg: WalkConfig, start: int, count: int):
    """Return (steps int32[count], offsets int64[count+1], pts float32[P,2])."""
    return generate_indices(cfg, np.arange(start, start + count, dtype=np.int64))


def generate_indices(cfg: WalkConfig, indices):
    """Same as generate() for an arbitrary array of walk indices."""
    if cfg.step_len >= cfg.canvas / 2:
        raise ValueError("step_len must be < canvas/2 so a valid step always exists")
    indices = np.ascontiguousarray(indices, dtype=np.int64)
    count = len(indices)
    steps = _step_counts(indices, cfg.master_seed, cfg.min_steps, cfg.max_steps)
    offsets = np.zeros(count + 1, np.int64)
    np.cumsum(steps.astype(np.int64) + 1, out=offsets[1:])
    pts = np.empty((offsets[-1], 2), np.float32)
    _fill(
        indices, cfg.master_seed, offsets, pts, float(cfg.canvas), cfg.min_steps, cfg.max_steps,
        float(cfg.step_len), MODES[cfg.mode], cfg.n_dirs, float(cfg.p_keep), np.deg2rad(cfg.turn_std_deg),
    )
    return steps, offsets, pts


def generate_one(cfg: WalkConfig, index: int) -> np.ndarray:
    _, _, pts = generate(cfg, index, 1)
    return pts


def seed_of(cfg: WalkConfig, index: int) -> int:
    return int(walk_seed(cfg.master_seed, index))
