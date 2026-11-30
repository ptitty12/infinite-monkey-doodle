"""Summarise a finished run: rates, winners, top-K lists with exact paths, galleries.

Usage: python scripts/analyze.py --run baseline [--topk 100]
Reads runs/<run>/scores.npz + run_meta.json and models/calibration_real.npz.
Writes results/<run>/{summary.json, top100.json, top100_concrete.json,
best_per_class.json, winner.png, top100.png, top100_concrete.png, best_per_class.png}
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drawwalk import gallery, pens, walks  # noqa: E402
from drawwalk.configs import ABSTRACT  # noqa: E402


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, c - h), min(1.0, c + h)]


def rate(k, n):
    lo, hi = wilson(int(k), n)
    return {"count": int(k), "per_million": k / n * 1e6, "ci95_per_million": [lo * 1e6, hi * 1e6]}


def real_percentile(true_p, cls, p):
    q = np.zeros(len(p))
    for c in np.unique(cls):
        m = cls == c
        arr = true_p[c][~np.isnan(true_p[c])]
        q[m] = np.searchsorted(arr, p[m], side="right") / len(arr)
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="baseline")
    ap.add_argument("--topk", type=int, default=100)
    args = ap.parse_args()
    run = ROOT / "runs" / args.run
    out = ROOT / "results" / args.run
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((run / "run_meta.json").read_text())
    cfg = pens.config_from_dict(meta["config"])
    classes = [c.strip() for c in (ROOT / "data" / "categories.txt").read_text().splitlines() if c.strip()]
    concrete_mask_cls = np.array([c not in ABSTRACT for c in classes])
    S = np.load(run / "scores.npz")
    steps, top5, lp5, ent = S["steps"].astype(int), S["top5"].astype(int), S["lp5"], S["entropy"].astype(float)
    N = len(steps)
    c1 = top5[:, 0]
    p1 = np.exp(lp5[:, 0].astype(np.float64))
    true_p = np.load(ROOT / "models" / "calibration_real.npz")["true_p"]
    q = real_percentile(true_p, c1, p1)
    concrete = concrete_mask_cls[c1]

    summ = {"run": args.run, "config": meta["config"], "n_walks": N, "counts": meta.get("counts"),
            "timing_s": meta.get("timing_s"), "hardware": meta.get("hardware"), "versions": meta.get("versions")}
    summ["p1_quantiles"] = {str(k): float(np.quantile(p1, k)) for k in (0.5, 0.9, 0.99, 0.999, 0.9999)}
    summ["p1_max"] = float(p1.max())
    th = {}
    for t in (0.5, 0.9, 0.99, 0.999):
        th[str(t)] = {"any_class": rate((p1 >= t).sum(), N), "concrete_only": rate(((p1 >= t) & concrete).sum(), N)}
    th["real_pctl>=0.5 & concrete"] = rate(((q >= 0.5) & concrete).sum(), N)
    th["p>=0.9 & real_pctl>=0.5 & concrete"] = rate(((p1 >= 0.9) & (q >= 0.5) & concrete).sum(), N)
    summ["thresholds"] = th
    cnt = np.bincount(c1, minlength=len(classes))
    summ["n_classes_ever_top1"] = int((cnt > 0).sum())
    summ["top_predicted_classes"] = [[classes[c], int(cnt[c])] for c in np.argsort(-cnt)[:20]]
    hi = p1 >= 0.9
    cnt_hi = np.bincount(c1[hi], minlength=len(classes))
    summ["top_classes_at_p>=0.9"] = [[classes[c], int(cnt_hi[c])] for c in np.argsort(-cnt_hi)[:20] if cnt_hi[c]]
    if pens.kind_of(cfg) == "walk":
        edges = [20, 50, 100, 200, 300, 400, 501] if cfg.min_steps >= 20 else [cfg.min_steps, 10, 20, 30, 40, 50, cfg.max_steps + 1]
        by, key = steps, "steps"
    else:  # multi-stroke pens: bin by number of strokes
        by, key = S["strokes"].astype(int), "strokes"
        edges = list(range(int(by.min()), int(by.max()) + 2))
    sb = []
    for lo, hi_ in zip(edges[:-1], edges[1:]):
        m = (by >= lo) & (by < hi_)
        if m.any():
            sb.append({"steps": [lo, hi_ - 1], "bin_by": key, "n": int(m.sum()), "mean_p1": float(p1[m].mean()),
                       "rate_p>=0.9_per_million": float((p1[m] >= 0.9).mean() * 1e6),
                       "rate_concrete_p>=0.9_per_million": float(((p1[m] >= 0.9) & concrete[m]).mean() * 1e6),
                       "mean_ink": float(S["ink"][m].astype(float).mean())})
    summ["by_steps"] = sb

    order = np.lexsort((np.arange(N), -lp5[:, 0]))  # descending prob, ties by index

    def rec(i):
        return {"index": int(i), "seed64": str(walks.seed_of(cfg, int(i))), "steps": int(steps[i]),
                "label": classes[c1[i]], "prob": float(p1[i]), "log_prob": float(lp5[i, 0]),
                "real_sketch_percentile": float(q[i]), "entropy_nats": float(ent[i]),
                "top5": [[classes[top5[i, j]], float(np.exp(lp5[i, j]))] for j in range(5)],
                "strokes": gallery.strokes_of(cfg, int(i))}

    top = order[: args.topk]
    top_c = order[concrete[order]][: args.topk]
    best_pc = []
    for c in range(len(classes)):
        m = np.flatnonzero(c1 == c)
        if len(m):
            best_pc.append(m[np.argmax(lp5[m, 0])])
    best_pc = np.array(sorted(best_pc, key=lambda i: -lp5[i, 0]))
    best_q = order[concrete[order]]
    best_q = best_q[np.argsort(-q[best_q], kind="stable")][:args.topk]

    lists = {"top100": top, "top100_concrete": top_c, "best_per_class": best_pc, "top100_concrete_by_real_pctl": best_q}
    for name, idx in lists.items():
        (out / f"{name}.json").write_text(json.dumps([rec(i) for i in idx]))

    def win(i):
        return {"index": int(i), "label": classes[c1[i]], "prob": float(p1[i]), "real_sketch_percentile": float(q[i]),
                "steps": int(steps[i]), "seed64": str(walks.seed_of(cfg, int(i)))}

    # target classes (e.g. monkey): scored for every drawing, whatever its top label
    summ["targets"] = {}
    if "lp_target" in S.files:
        for t_i, tname in enumerate(meta.get("targets", [])):
            lt = S["lp_target"][:, t_i].astype(np.float64)
            pt = np.exp(lt)
            ti = classes.index(tname)
            tord = np.lexsort((np.arange(N), -lt))[: args.topk]
            qt = real_percentile(true_p, np.full(N, ti), pt)
            summ["targets"][tname] = {
                "max": float(pt.max()), "argmax": int(tord[0]),
                "rate_per_million": {str(x): float((pt >= x).mean() * 1e6) for x in (0.5, 0.9, 0.99, 0.999)},
                "top1_rate_per_million": float((c1 == ti).mean() * 1e6),
                "real_pctl_of_best": float(qt[tord[0]])}
            recs = [rec(i) | {"target": tname, "target_prob": float(pt[i]), "target_real_pctl": float(qt[i])} for i in tord]
            (out / f"top100_{tname}.json").write_text(json.dumps(recs))
            tl = gallery.tiles(cfg, tord, size=150)
            caps = [f"{tname} {pt[i]:.4f}\ntop: {classes[c1[i]][:12]}" for i in tord]
            gallery.contact_sheet(list(tl), caps, 10).save(out / f"top100_{tname}.png")

    summ["winner_overall"] = win(top[0])
    summ["winner_concrete"] = win(top_c[0])
    summ["winner_concrete_by_real_pctl"] = win(best_q[0])
    (out / "summary.json").write_text(json.dumps(summ, indent=1))

    # images
    for name, idx in lists.items():
        cols = 20 if name == "best_per_class" else 10
        size = 112 if name == "best_per_class" else 150
        tiles = gallery.tiles(cfg, idx, size=size)
        caps = [f"{classes[c1[i]][:16]}\n{p1[i]:.4f} n={steps[i]}" for i in idx]
        gallery.contact_sheet(list(tiles), caps, cols, fsize=11 if size < 130 else 13).save(out / f"{name}.png")
    for tag, i in (("winner", top[0]), ("winner_concrete", top_c[0])):
        a = gallery.canvas_tiles(cfg, [int(i)], size=512, line_width=2.0)[0]
        b = gallery.tiles(cfg, [int(i)], size=512)[0]
        img = Image.new("L", (1064, 560), 255)
        img.paste(Image.fromarray(a), (16, 16))
        img.paste(Image.fromarray(b), (536, 16))
        d = ImageDraw.Draw(img)
        d.rectangle([15, 15, 528, 528], outline=120)
        d.text((16, 534), f"as drawn in its {cfg.canvas:g}x{cfg.canvas:g} square (walk #{i}, {steps[i]} steps)", fill=0, font=gallery.font(15))
        d.text((536, 534), f"classifier view: '{classes[c1[i]]}' p={p1[i]:.5f}, real-sketch pctl {q[i]:.2f}", fill=0, font=gallery.font(15))
        img.save(out / f"{tag}.png")
    print(json.dumps({k: summ[k] for k in ("p1_max", "p1_quantiles", "winner_overall", "winner_concrete",
                                            "winner_concrete_by_real_pctl", "n_classes_ever_top1")}, indent=1))
    print(json.dumps(summ["thresholds"], indent=1))
    print("targets:", json.dumps(summ["targets"]))
    print("top predicted:", summ["top_predicted_classes"][:10])
    print("top at p>=0.9:", summ["top_classes_at_p>=0.9"][:10])
    for r in sb:
        print(r)


if __name__ == "__main__":
    main()
