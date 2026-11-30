"""One rasterizer for both real Quick, Draw! sketches and random walks.

Using the same code for training data and walks removes renderer mismatch as a
confound when comparing classifier scores between the two populations.

Classifier view ("normalized"): the drawing is cropped to its bounding box,
scaled uniformly so its longer side spans (size - 2*pad) pixels, centred, drawn
with round-capped lines of `line_width` output pixels using `ss`x supersampling,
then box-filtered. Ink is 255 on a 0 background (the Quick, Draw! convention).

Canvas view: same drawing code but in a fixed frame (the walk's square), used
only for human-facing images.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(inline="always")
def _seg(buf, x1, y1, x2, y2, r):
    R = buf.shape[0]
    ix0 = max(0, int(np.floor(min(x1, x2) - r)))
    ix1 = min(R - 1, int(np.ceil(max(x1, x2) + r)))
    iy0 = max(0, int(np.floor(min(y1, y2) - r)))
    iy1 = min(R - 1, int(np.ceil(max(y1, y2) + r)))
    dx = x2 - x1
    dy = y2 - y1
    L2 = dx * dx + dy * dy
    r2 = r * r
    for py in range(iy0, iy1 + 1):
        cy = py + 0.5
        for px in range(ix0, ix1 + 1):
            cx = px + 0.5
            if L2 > 0.0:
                t = ((cx - x1) * dx + (cy - y1) * dy) / L2
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
            else:
                t = 0.0
            ex = x1 + t * dx - cx
            ey = y1 + t * dy - cy
            if ex * ex + ey * ey <= r2:
                buf[py, px] = 1


@njit(parallel=True, cache=True, nogil=True)
def render_batch(pts, newstroke, offsets, size, pad, line_width, ss, normalize, frame):
    """pts float32 [P,2]; newstroke bool [P]; offsets int64 [D+1] -> uint8 [D,size,size]."""
    D = offsets.shape[0] - 1
    out = np.zeros((D, size, size), np.uint8)
    R = size * ss
    r = line_width * ss / 2.0
    for d in prange(D):
        a = offsets[d]
        b = offsets[d + 1]
        if b <= a:
            continue
        if normalize:
            minx = pts[a, 0]
            maxx = minx
            miny = pts[a, 1]
            maxy = miny
            for i in range(a, b):
                x = pts[i, 0]
                y = pts[i, 1]
                minx = min(minx, x)
                maxx = max(maxx, x)
                miny = min(miny, y)
                maxy = max(maxy, y)
            w = maxx - minx
            h = maxy - miny
            m = max(w, h, 1e-6)
            scale = (size - 2.0 * pad) * ss / m
            ox = (R - w * scale) / 2.0 - minx * scale
            oy = (R - h * scale) / 2.0 - miny * scale
        else:
            scale = R / frame
            ox = 0.0
            oy = 0.0
        buf = np.zeros((R, R), np.uint8)
        for i in range(a, b):
            x1 = pts[i, 0] * scale + ox
            y1 = pts[i, 1] * scale + oy
            if i + 1 < b and not newstroke[i + 1]:
                _seg(buf, x1, y1, pts[i + 1, 0] * scale + ox, pts[i + 1, 1] * scale + oy, r)
            elif newstroke[i]:  # single-point stroke -> dot
                _seg(buf, x1, y1, x1, y1, r)
        inv = 255.0 / (ss * ss)
        for oy_ in range(size):
            for ox_ in range(size):
                s = 0
                for yy in range(oy_ * ss, oy_ * ss + ss):
                    for xx in range(ox_ * ss, ox_ * ss + ss):
                        s += buf[yy, xx]
                out[d, oy_, ox_] = np.uint8(min(255.0, s * inv + 0.5))
    return out


# Classifier input settings, shared everywhere (do not change between training and scoring).
SIZE = 32
PAD = 2.0
LINE_WIDTH = 1.5
SS = 4


def render_for_model(pts, newstroke, offsets):
    return render_batch(
        np.ascontiguousarray(pts, np.float32), newstroke, offsets, SIZE, PAD, LINE_WIDTH, SS, True, 1.0
    )


def render_normalized(pts, newstroke, offsets, size=224, line_width=None, pad=None):
    """Higher-resolution bbox-normalized view (for CLIP and review grids)."""
    lw = LINE_WIDTH * size / SIZE if line_width is None else line_width
    pd = PAD * size / SIZE if pad is None else pad
    return render_batch(np.ascontiguousarray(pts, np.float32), newstroke, offsets, size, pd, lw, 2, True, 1.0)


def render_canvas(pts, offsets, canvas, size=256, line_width=2.0):
    """The walk exactly as drawn in its square (no cropping)."""
    newstroke = np.zeros(len(pts), np.bool_)
    newstroke[offsets[:-1][offsets[:-1] < len(pts)]] = True
    return render_batch(
        np.ascontiguousarray(pts, np.float32), newstroke, offsets, size, 0.0, line_width, 2, False, float(canvas)
    )


def single_stroke_flags(offsets, n_points):
    ns = np.zeros(n_points, np.bool_)
    starts = offsets[:-1]
    ns[starts[starts < n_points]] = True
    return ns
