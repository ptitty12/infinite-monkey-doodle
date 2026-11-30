"""Landing-page images of one drawing, straight from its (pen, index).

Writes to --out (default site/landing/):
  <name>.svg           static line drawing, transparent background, stroke = currentColor
  <name>_animated.svg  the same drawing being drawn at the pen's own constant speed, in the order
                       the pen made it (a mirrored pen draws both halves at once); drawn once, then
                       held; shown finished for viewers who prefer reduced motion
  <name>.png           2048 x 2048, black on white
  <name>.json          pen, index, seed and how it was found

Display only: lines are drawn as a smooth Catmull-Rom curve through the pen's exact points
(every point the pen made is on the curve; nothing is moved, added or removed).

Usage: python scripts/landing.py                         # first pick in results/monkey/finalists.json
       python scripts/landing.py --pen rorschach_lift --index 58657339 --name monkey
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drawwalk import pens, render  # noqa: E402
from drawwalk.configs import CONFIGS  # noqa: E402
from drawwalk.walks import walk_seed  # noqa: E402

VB = 1000.0  # SVG viewBox size
PAD = 0.07  # fraction of the box left empty on each side
WIDTH = 0.010  # stroke width as a fraction of the box (matches the shortlist sheets)


def strokes(pts, ns):
    cut = np.flatnonzero(ns)
    return [pts[a:b] for a, b in zip(cut, list(cut[1:]) + [len(pts)]) if b - a >= 2]


def fit(pts):
    lo, hi = pts.min(0), pts.max(0)
    s = VB * (1 - 2 * PAD) / max(hi - lo)
    off = (VB - s * (hi - lo)) / 2 - s * lo
    return lambda p: p * s + off


def bezier(p):
    """Catmull-Rom through every point of p -> list of cubic segments (p0, c1, c2, p1)."""
    q = np.vstack([p[:1], p, p[-1:]])
    return [(q[i], q[i] + (q[i + 1] - q[i - 1]) / 6, q[i + 1] - (q[i + 2] - q[i]) / 6, q[i + 1])
            for i in range(1, len(q) - 2)]


def path_d(p):
    f = lambda v: f"{v[0]:.1f},{v[1]:.1f}"  # noqa: E731
    return "M" + f(p[0]) + "".join(f"C{f(c1)} {f(c2)} {f(b)}" for _, c1, c2, b in bezier(p))


def densify(pts, ns, k=8):
    """The same curves as point lists, for the raster renderer."""
    out, flags = [], []
    for s in strokes(pts, ns):
        t = np.linspace(0, 1, k, endpoint=False)[:, None]
        seg = [((1 - t) ** 3) * a + 3 * ((1 - t) ** 2) * t * c1 + 3 * (1 - t) * t * t * c2 + t ** 3 * b
               for a, c1, c2, b in bezier(s)]
        d = np.vstack(seg + [s[-1:]])
        out.append(d)
        flags.append(np.r_[True, np.zeros(len(d) - 1, bool)])
    return np.vstack(out), np.concatenate(flags)


def svg(paths, animated, secs, title):
    sw = WIDTH * VB
    head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {VB:.0f} {VB:.0f}" role="img" aria-label="{title}">'
            f'<title>{title}</title>')
    style = (f'<style>path{{fill:none;stroke:currentColor;stroke-width:{sw:.1f};stroke-linecap:round;'
             f'stroke-linejoin:round}}')
    body = []
    if animated:
        style += ('@keyframes d{from{stroke-dashoffset:1}to{stroke-dashoffset:0}}'
                  '.a{stroke-dasharray:1;stroke-dashoffset:1;animation:d linear both}'
                  '@media (prefers-reduced-motion:reduce){.a{animation:none;stroke-dashoffset:0}}')
    style += "</style>"
    for d, t0, dt in paths:
        if animated:
            body.append(f'<path class="a" pathLength="1" style="animation-delay:{t0 * secs:.3f}s;'
                        f'animation-duration:{max(dt * secs, 0.001):.3f}s" d="{d}"/>')
        else:
            body.append(f'<path d="{d}"/>')
    return head + style + "".join(body) + "</svg>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pen")
    ap.add_argument("--index", type=int)
    ap.add_argument("--name", default="monkey")
    ap.add_argument("--seconds", type=float, default=7.0, help="how long the animated drawing takes")
    ap.add_argument("--out", default=str(ROOT / "site" / "landing"))
    args = ap.parse_args()
    meta = {}
    if args.pen is None:
        f = json.loads((ROOT / "results" / "monkey" / "finalists.json").read_text())
        meta = f["items"][0]
        args.pen, args.index = meta["pen"], meta["index"]
    cfg = CONFIGS[args.pen]
    pts, ns = pens.generate_one(cfg, args.index)
    pts = pts.astype(np.float64)
    tf = fit(pts)
    base = len(pts) // 2 if getattr(cfg, "mirror", False) else len(pts)
    # timing follows the pen: the base drawing's strokes in order, each mirrored stroke alongside its original
    sb = strokes(pts[:base], ns[:base])
    sm = strokes(pts[base:], ns[base:]) if base < len(pts) else []
    lens = [float(np.linalg.norm(np.diff(s, axis=0), axis=1).sum()) for s in sb]
    total = sum(lens)
    paths, t = [], 0.0
    for k, s in enumerate(sb):
        dt = lens[k] / total
        paths.append((path_d(tf(s)), t, dt))
        if k < len(sm):
            paths.append((path_d(tf(sm[k])), t, dt))
        t += dt
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    title = f"A {args.pen} random-pen drawing, number {args.index:,}"
    (out / f"{args.name}.svg").write_text(svg(paths, False, args.seconds, title))
    (out / f"{args.name}_animated.svg").write_text(svg(paths, True, args.seconds, title))
    size = 2048
    dp, dn = densify(pts, ns)
    img = 255 - render.render_batch(np.ascontiguousarray(dp, np.float32), dn, np.array([0, len(dp)], np.int64), size,
                                    size * PAD, size * WIDTH, 2, True, float(cfg.canvas))[0]
    Image.fromarray(img).save(out / f"{args.name}.png", optimize=True)
    info = {"pen": args.pen, "index": args.index, "seed": int(walk_seed(cfg.master_seed, args.index)),
            "config": pens.config_to_dict(cfg), "regenerate": f"drawwalk.pens.generate_one(PENS['{args.pen}'], {args.index})",
            "display": "smooth Catmull-Rom curve through the pen's exact points"}
    info.update({k: v for k, v in meta.items() if k not in info and k != "img"})
    (out / f"{args.name}.json").write_text(json.dumps(info, indent=1))
    print(f"{args.pen} #{args.index:,}: {len(sb)} strokes{' (+ mirror)' if sm else ''} -> {out}")


if __name__ == "__main__":
    main()
