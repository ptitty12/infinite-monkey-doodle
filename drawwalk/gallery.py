"""Regenerate drawings by index and render human-facing images / contact sheets."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import pens, render


def tiles(cfg, indices, size=160):
    """Bounding-box-normalised view (what the classifier sees, at higher resolution). Black ink on white."""
    pts, ns, offs = pens.generate_indices(cfg, indices)
    return 255 - render.render_normalized(pts, ns, offs, size=size)


def canvas_tiles(cfg, indices, size=512, line_width=2.0):
    """The drawing exactly as made in its square."""
    pts, ns, offs = pens.generate_indices(cfg, indices)
    return 255 - render.render_batch(np.ascontiguousarray(pts, np.float32), ns, offs, size, 0.0, line_width, 2, False,
                                     float(cfg.canvas))


def strokes_tiles(pts, newstroke, offsets, size=160):
    return 255 - render.render_normalized(pts.astype(np.float32), newstroke, offsets, size=size)


def strokes_of(cfg, index):
    """List of strokes (each a list of [x, y]) for one drawing, rounded to 0.01 px."""
    pts, ns = pens.generate_one(cfg, index)
    starts = list(np.flatnonzero(ns)) + [len(pts)]
    return [np.round(pts[a:b].astype(float), 2).tolist() for a, b in zip(starts[:-1], starts[1:])]


def font(size=14):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # old Pillow
        return ImageFont.load_default()


def contact_sheet(tiles, captions, cols, cap_h=36, pad=6, fsize=13, border=True):
    n = len(tiles)
    s = tiles[0].shape[0]
    rows = (n + cols - 1) // cols
    W = cols * (s + pad) + pad
    H = rows * (s + cap_h + pad) + pad
    img = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(img)
    f = font(fsize)
    for i, (t, c) in enumerate(zip(tiles, captions)):
        r, k = divmod(i, cols)
        x = pad + k * (s + pad)
        y = pad + r * (s + cap_h + pad)
        img.paste(Image.fromarray(t), (x, y))
        if border:
            d.rectangle([x - 1, y - 1, x + s, y + s], outline=200)
        for j, line in enumerate(str(c).split("\n")[:2]):
            d.text((x + 2, y + s + 2 + j * (fsize + 2)), line, fill=0, font=f)
    return img
