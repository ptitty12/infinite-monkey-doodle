"""Multi-stroke pens (the pen can lift). Specification: PENS.md.

Each drawing uses two splitmix64 streams derived from (master_seed, index):
stream A decides the plan (stroke count, shapes, lengths) and therefore the
number of points; stream B drives positions and motion. Generation is two
passes: plan -> point counts -> offsets, then fill.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from .walks import _unif, walk_seed

MAXK = 16
_B = 0x5DEECE66D  # offset for stream B's master


@njit(inline="always")
def _rint(s, lo, hi):
    s, u = _unif(s)
    return s, lo + min(hi - lo, int(u * (hi - lo + 1)))


@njit(inline="always")
def _normal(s):
    s, u1 = _unif(s)
    s, u2 = _unif(s)
    return s, np.sqrt(-2.0 * np.log(1.0 - u1)) * np.cos(2.0 * np.pi * u2)


@njit(inline="always")
def _inside(x, y, C):
    return x >= 0.0 and x <= C and y >= 0.0 and y <= C


# ---------------------------------------------------------------- lift walk
@dataclass
class LiftWalkConfig:
    name: str = "lift"
    kind: str = "liftwalk"
    canvas: float = 128.0
    min_steps: int = 20
    max_steps: int = 300
    step_len: float = 4.0
    n_dirs: int = 8
    p_lift: float = 0.03
    master_seed: int = 20261129

    @staticmethod
    def generate_indices(cfg, idx):
        n = _lift_counts(idx, cfg.master_seed, cfg.min_steps, cfg.max_steps)
        offs = np.zeros(len(idx) + 1, np.int64)
        np.cumsum(n.astype(np.int64) + 1, out=offs[1:])
        pts = np.empty((offs[-1], 2), np.float32)
        ns = np.zeros(offs[-1], np.bool_)
        _lift_fill(idx, cfg.master_seed, offs, pts, ns, float(cfg.canvas), float(cfg.step_len), cfg.n_dirs,
                   float(cfg.p_lift))
        return pts, ns, offs


@njit(parallel=True, cache=True, nogil=True)
def _lift_counts(idx, master, lo, hi):
    out = np.empty(idx.shape[0], np.int32)
    for j in prange(idx.shape[0]):
        s = walk_seed(master, idx[j])
        s, n = _rint(s, lo, hi)
        out[j] = n
    return out


@njit(parallel=True, cache=True, nogil=True)
def _lift_fill(idx, master, offs, pts, ns, C, L, n_dirs, p_lift):
    two_pi = 2.0 * np.pi
    for j in prange(idx.shape[0]):
        s = walk_seed(master + _B, idx[j])
        o = offs[j]
        n = offs[j + 1] - o - 1
        s, u = _unif(s)
        x = u * C
        s, u = _unif(s)
        y = u * C
        pts[o, 0] = x
        pts[o, 1] = y
        ns[o] = True
        for t in range(n):
            s, u = _unif(s)
            if u < p_lift:
                s, u = _unif(s)
                x = u * C
                s, u = _unif(s)
                y = u * C
                ns[o + t + 1] = True
            else:
                tries = 0
                while True:
                    s, u = _unif(s)
                    k = min(n_dirs - 1, int(u * n_dirs))
                    nx = x + L * np.cos(two_pi * k / n_dirs)
                    ny = y + L * np.sin(two_pi * k / n_dirs)
                    tries += 1
                    if _inside(nx, ny, C) or tries > 1000:
                        break
                x = min(max(nx, 0.0), C)
                y = min(max(ny, 0.0), C)
            pts[o + t + 1, 0] = x
            pts[o + t + 1, 1] = y


# ---------------------------------------------------------------- strokes
@dataclass
class StrokesConfig:
    name: str = "strokes_smooth"
    kind: str = "strokes"
    canvas: float = 128.0
    style: str = "smooth"  # smooth | straight
    min_strokes: int = 1
    max_strokes: int = 6
    min_len: int = 8  # smooth: steps per stroke; straight: vertices per stroke
    max_len: int = 60
    step_len: float = 3.0
    turn_std_deg: float = 25.0
    master_seed: int = 20261129

    @staticmethod
    def generate_indices(cfg, idx):
        straight = cfg.style == "straight"
        counts = _strokes_plan(idx, cfg.master_seed, cfg.min_strokes, cfg.max_strokes, cfg.min_len, cfg.max_len,
                               straight)
        offs = np.zeros(len(idx) + 1, np.int64)
        np.cumsum(counts.sum(1), out=offs[1:])
        pts = np.empty((offs[-1], 2), np.float32)
        ns = np.zeros(offs[-1], np.bool_)
        _strokes_fill(idx, cfg.master_seed, counts, offs, pts, ns, float(cfg.canvas), float(cfg.step_len),
                      np.deg2rad(cfg.turn_std_deg), straight)
        return pts, ns, offs


@njit(parallel=True, cache=True, nogil=True)
def _strokes_plan(idx, master, kmin, kmax, lmin, lmax, straight):
    out = np.zeros((idx.shape[0], MAXK), np.int64)
    for j in prange(idx.shape[0]):
        s = walk_seed(master, idx[j])
        s, K = _rint(s, kmin, kmax)
        for k in range(K):
            s, n = _rint(s, lmin, lmax)
            out[j, k] = n if straight else n + 1  # straight: vertices; smooth: steps + 1 points
    return out


@njit(parallel=True, cache=True, nogil=True)
def _strokes_fill(idx, master, counts, offs, pts, ns, C, L, turn_std, straight):
    two_pi = 2.0 * np.pi
    for j in prange(idx.shape[0]):
        s = walk_seed(master + _B, idx[j])
        p = offs[j]
        for k in range(MAXK):
            m = counts[j, k]
            if m == 0:
                break
            ns[p] = True
            if straight:
                for v in range(m):
                    s, u = _unif(s)
                    pts[p + v, 0] = u * C
                    s, u = _unif(s)
                    pts[p + v, 1] = u * C
            else:
                s, u = _unif(s)
                x = u * C
                s, u = _unif(s)
                y = u * C
                s, u = _unif(s)
                th = u * two_pi
                pts[p, 0] = x
                pts[p, 1] = y
                for t in range(1, m):
                    s, g = _normal(s)
                    cand = th + turn_std * g
                    nx = x + L * np.cos(cand)
                    ny = y + L * np.sin(cand)
                    tries = 0
                    while not _inside(nx, ny, C) and tries < 1000:
                        if tries < 16:
                            s, g = _normal(s)
                            cand = th + turn_std * g
                        else:
                            s, u = _unif(s)
                            cand = u * two_pi
                        nx = x + L * np.cos(cand)
                        ny = y + L * np.sin(cand)
                        tries += 1
                    th = cand
                    x = min(max(nx, 0.0), C)
                    y = min(max(ny, 0.0), C)
                    pts[p + t, 0] = x
                    pts[p + t, 1] = y
            p += m


# ---------------------------------------------------------------- primitives
@dataclass
class PrimitivesConfig:
    name: str = "primitives"
    kind: str = "primitives"
    canvas: float = 128.0
    min_strokes: int = 2
    max_strokes: int = 8
    min_size: float = 6.0
    max_size: float = 48.0
    mirror: bool = False
    spacing: float = 2.0
    master_seed: int = 20261129

    @staticmethod
    def generate_indices(cfg, idx):
        params, counts = _prim_plan(idx, cfg.master_seed, cfg.min_strokes, cfg.max_strokes, float(cfg.canvas),
                                    np.log(cfg.min_size), np.log(cfg.max_size), float(cfg.spacing), cfg.mirror)
        offs = np.zeros(len(idx) + 1, np.int64)
        np.cumsum(counts.sum(1), out=offs[1:])
        pts = np.empty((offs[-1], 2), np.float32)
        ns = np.zeros(offs[-1], np.bool_)
        _prim_fill(params, counts, offs, pts, ns, float(cfg.canvas), cfg.mirror)
        return pts, ns, offs


# params per primitive: type, cx, cy, rx, ry, rot, a0, extent
@njit(parallel=True, cache=True, nogil=True)
def _prim_plan(idx, master, kmin, kmax, C, lsmin, lsmax, spacing, mirror):
    D = idx.shape[0]
    params = np.zeros((D, MAXK, 8))
    counts = np.zeros((D, MAXK), np.int64)
    two_pi = 2.0 * np.pi
    for j in prange(D):
        s = walk_seed(master, idx[j])
        s, K = _rint(s, kmin, kmax)
        for k in range(K):
            s, typ = _rint(s, 0, 3)
            s, u = _unif(s)
            r = np.exp(lsmin + u * (lsmax - lsmin))
            s, u = _unif(s)
            asp = 0.3 + 0.7 * u if typ == 2 else 1.0
            s, u = _unif(s)
            rot = u * two_pi
            s, u = _unif(s)
            a0 = u * two_pi
            s, u = _unif(s)
            ext = np.deg2rad(60.0 + 240.0 * u) if typ == 3 else two_pi
            s, u = _unif(s)
            cx = r + u * (C - 2 * r)
            s, u = _unif(s)
            cy = r + u * (C - 2 * r)
            params[j, k, 0] = typ
            params[j, k, 1] = cx
            params[j, k, 2] = cy
            params[j, k, 3] = r
            params[j, k, 4] = r * asp
            params[j, k, 5] = rot
            params[j, k, 6] = a0
            params[j, k, 7] = ext
            if typ == 0:
                m = 2
            else:
                arc = ext * r * (1.0 + asp) / 2.0
                m = max(9, int(np.ceil(arc / spacing)) + 1)
            counts[j, k] = m
        if mirror:
            for k in range(K):
                params[j, K + k] = params[j, k]
                params[j, K + k, 1] = C - params[j, k, 1]
                params[j, K + k, 5] = np.pi - params[j, k, 5]
                params[j, K + k, 6] = -params[j, k, 6]
                params[j, K + k, 7] = -params[j, k, 7]
                counts[j, K + k] = counts[j, k]
    return params, counts


@njit(parallel=True, cache=True, nogil=True)
def _prim_fill(params, counts, offs, pts, ns, C, mirror):
    for j in prange(params.shape[0]):
        p = offs[j]
        for k in range(MAXK):
            m = counts[j, k]
            if m == 0:
                break
            typ, cx, cy, rx, ry, rot, a0, ext = params[j, k]
            ns[p] = True
            cr = np.cos(rot)
            sr = np.sin(rot)
            if typ == 0:
                pts[p, 0] = cx - rx * cr
                pts[p, 1] = cy - rx * sr
                pts[p + 1, 0] = cx + rx * cr
                pts[p + 1, 1] = cy + rx * sr
            else:
                for i in range(m):
                    a = a0 + ext * i / (m - 1)
                    ex = rx * np.cos(a)
                    ey = ry * np.sin(a)
                    pts[p + i, 0] = min(max(cx + ex * cr - ey * sr, 0.0), C)
                    pts[p + i, 1] = min(max(cy + ex * sr + ey * cr, 0.0), C)
            p += m


# ---------------------------------------------------------------- curl walk
@dataclass
class CurlWalkConfig:
    """Smooth pen whose turning rate itself drifts at random:
    w_t = decay * w_{t-1} + curl_std * N(0,1);  heading_t = heading_{t-1} + w_t.
    Optional pen lifts (jump to a uniform random point, new stroke) and an optional
    left-right mirror of the whole drawing (a Rorschach blot). With `sprout`, a lift
    instead restarts from a uniformly chosen point the pen has already drawn, so every
    new stroke grows out of the drawing (like a branch) rather than floating free."""
    name: str = "curl"
    kind: str = "curlwalk"
    canvas: float = 128.0
    min_steps: int = 50
    max_steps: int = 400
    step_len: float = 3.0
    curl_std_deg: float = 4.0
    curl_decay: float = 0.97
    p_lift: float = 0.0
    mirror: bool = False
    sprout: bool = False
    master_seed: int = 20261129

    @staticmethod
    def generate_indices(cfg, idx):
        n = _lift_counts(idx, cfg.master_seed, cfg.min_steps, cfg.max_steps)  # same plan draw as `lift`
        per = (n.astype(np.int64) + 1) * (2 if cfg.mirror else 1)
        offs = np.zeros(len(idx) + 1, np.int64)
        np.cumsum(per, out=offs[1:])
        pts = np.empty((offs[-1], 2), np.float32)
        ns = np.zeros(offs[-1], np.bool_)
        _curl_fill(idx, cfg.master_seed, offs, pts, ns, float(cfg.canvas), float(cfg.step_len),
                   np.deg2rad(cfg.curl_std_deg), float(cfg.curl_decay), float(cfg.p_lift), cfg.mirror, cfg.sprout)
        return pts, ns, offs


@njit(parallel=True, cache=True, nogil=True)
def _curl_fill(idx, master, offs, pts, ns, C, L, curl_std, decay, p_lift, mirror, sprout):
    two_pi = 2.0 * np.pi
    for j in prange(idx.shape[0]):
        s = walk_seed(master + _B, idx[j])
        o = offs[j]
        total = offs[j + 1] - o
        m = total // 2 if mirror else total  # points in the base drawing
        n = m - 1
        s, u = _unif(s)
        x = u * C
        s, u = _unif(s)
        y = u * C
        s, u = _unif(s)
        th = u * two_pi
        w = 0.0
        pts[o, 0] = x
        pts[o, 1] = y
        ns[o] = True
        for t in range(n):
            lifted = False
            if p_lift > 0.0:
                s, u = _unif(s)
                if u < p_lift:
                    if sprout:  # restart on a point already drawn (0..t are written)
                        s, u = _unif(s)
                        r = min(t, int(u * (t + 1)))
                        x = pts[o + r, 0]
                        y = pts[o + r, 1]
                    else:
                        s, u = _unif(s)
                        x = u * C
                        s, u = _unif(s)
                        y = u * C
                    s, u = _unif(s)
                    th = u * two_pi
                    w = 0.0
                    ns[o + t + 1] = True
                    lifted = True
            if not lifted:
                s, g = _normal(s)
                w_new = decay * w + curl_std * g
                cand = th + w_new
                nx = x + L * np.cos(cand)
                ny = y + L * np.sin(cand)
                tries = 0
                while not _inside(nx, ny, C) and tries < 1000:
                    if tries < 16:
                        s, g = _normal(s)
                        w_new = decay * w + curl_std * g
                        cand = th + w_new
                    else:
                        s, u = _unif(s)
                        cand = u * two_pi
                        w_new = 0.0
                    nx = x + L * np.cos(cand)
                    ny = y + L * np.sin(cand)
                    tries += 1
                th = cand
                w = w_new
                x = min(max(nx, 0.0), C)
                y = min(max(ny, 0.0), C)
            pts[o + t + 1, 0] = x
            pts[o + t + 1, 1] = y
        if mirror:
            for i in range(m):
                pts[o + m + i, 0] = C - pts[o + i, 0]
                pts[o + m + i, 1] = pts[o + i, 1]
                ns[o + m + i] = ns[o + i]
