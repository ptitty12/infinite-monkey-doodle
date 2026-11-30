"""Second opinion on the per-category leaderboards of the long hunts.

hunt.py keeps, for each pen and each of the 345 categories, the drawings the sketch
classifier was most sure of. This script shows every drawing that has ever been on
one of those leaderboards to zero-shot OpenCLIP (same 345 labels) and keeps the
answer in a cache, so each drawing is scored once however long the hunt runs and
drawings later pushed off a leaderboard stay candidates.

A drawing is a two-model agreement when CLIP's top choice is the classifier's
label. `lift` is CLIP's probability for the label divided by its mean over every
cached drawing of that pen with the same label (CLIP likes some labels for any
scribble; lift asks for more than usual).

Usage: python scripts/mine.py --pens curl rorschach_lift
Writes runs/hunt/<pen>/clip_cache.npz, results/deep/<pen>.json, results/deep/sheet_<pen>.png,
results/deep/summary.json and results/deep/sheet_all.png (best per category across pens).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from clip_check import Clip, ranks_of  # noqa: E402
from drawwalk import gallery  # noqa: E402
from drawwalk.configs import ABSTRACT, CONFIGS  # noqa: E402
from hunt import replace_retry  # noqa: E402

FIELDS = {"index": np.int64, "label": np.int16, "rank": np.int16, "p": np.float32, "top1": np.int16,
          "p_top1": np.float32, "margin": np.float32, "seen_at": np.int64}


def load_cache(path):
    if path.exists():
        with np.load(path) as C:
            return {k: C[k] for k in C.files}
    return {k: np.zeros(0, t) for k, t in FIELDS.items()}


def best_per_label(rows, classes, n, key):
    best = {}
    for r in rows:
        if classes[r["label_i"]] in ABSTRACT:
            continue
        b = best.get(r["label_i"])
        if b is None or key(r) > key(b):
            best[r["label_i"]] = r
    return sorted(best.values(), key=key, reverse=True)[:n]


def sheet(rows, path, title_of):
    if not rows:
        return
    tl = [gallery.tiles(CONFIGS[r["pen"]], [r["index"]], size=150)[0] for r in rows]
    gallery.contact_sheet(tl, [title_of(k, r) for k, r in enumerate(rows)], 10, cap_h=32, fsize=12).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pens", nargs="+", default=None, help="default: every pen with category leaderboards")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--sheet", type=int, default=100)
    args = ap.parse_args()
    classes = [c.strip() for c in (ROOT / "data" / "categories.txt").read_text().splitlines() if c.strip()]
    hunts = ROOT / "runs" / "hunt"
    pens_ = args.pens or sorted(p.parent.name for p in hunts.glob("*/topk.npz"))
    out = ROOT / "results" / "deep"
    out.mkdir(parents=True, exist_ok=True)
    clip = None
    summary = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {}
    for pen in pens_:
        hd = hunts / pen
        with np.load(hd / "topk.npz") as K:
            if "c_index" not in K.files:
                print(f"[{pen}] no category leaderboards yet; skipped", flush=True)
                continue
            ci, cm, st = K["c_index"], K["c_m"], json.loads(str(K["state"]))
        lab, slot = np.nonzero(ci >= 0)
        idx, mar = ci[lab, slot], cm[lab, slot]
        cp = hd / "clip_cache.npz"
        C = load_cache(cp)
        new = ~np.isin(idx, C["index"])
        t0 = time.time()
        if new.any():
            clip = clip or Clip(classes)
            ni, nl, nm = idx[new], lab[new], mar[new]
            order = np.argsort(ni)
            ni, nl, nm = ni[order], nl[order], nm[order]
            parts = {k: [] for k in FIELDS}
            for s in range(0, len(ni), args.batch):
                bi, bl = ni[s:s + args.batch], nl[s:s + args.batch]
                P = clip.probs(gallery.tiles(CONFIGS[pen], bi, size=224))
                parts["index"].append(bi)
                parts["label"].append(bl)
                parts["rank"].append(ranks_of(P, bl))
                parts["p"].append(P[np.arange(len(bi)), bl])
                parts["top1"].append(P.argmax(1))
                parts["p_top1"].append(P.max(1))
                parts["margin"].append(nm[s:s + args.batch])
                parts["seen_at"].append(np.full(len(bi), st["done"]))
            C = {k: np.concatenate([C[k]] + [np.asarray(a) for a in parts[k]]).astype(FIELDS[k]) for k in FIELDS}
            tmp = cp.with_suffix(".tmp.npz")
            np.savez(tmp, **C)
            replace_retry(tmp, cp)
        # candidates over everything CLIP has seen for this pen
        sums = np.bincount(C["label"], weights=C["p"], minlength=len(classes))
        cnts = np.bincount(C["label"], minlength=len(classes))
        lift = C["p"] / np.maximum(sums / np.maximum(cnts, 1), 1e-6)[C["label"]]
        on_board = np.isin(C["index"], idx)
        agree = np.flatnonzero(C["rank"] == 1)
        rows = [{"pen": pen, "index": int(C["index"][j]), "label": classes[C["label"][j]], "label_i": int(C["label"][j]),
                 "cnn_p": float(1 / (1 + np.exp(-float(C["margin"][j])))), "margin": float(C["margin"][j]),
                 "clip_rank": 1, "clip_p": float(C["p"][j]), "lift": float(lift[j]), "on_board": bool(on_board[j])}
                for j in agree]
        rows.sort(key=lambda r: -r["clip_p"])
        (out / f"{pen}.json").write_text(json.dumps({"pen": pen, "searched": st["done"], "coverage": st.get("coverage"),
                                                       "scored_by_clip": int(len(C["index"])), "items": rows}))
        labels = sorted({r["label"] for r in rows if r["label"] not in ABSTRACT})
        summary[pen] = {"searched": st["done"], "coverage": st.get("coverage"), "scored_by_clip": int(len(C["index"])),
                        "agree": len(rows), "agree_concrete": sum(r["label"] not in ABSTRACT for r in rows),
                        "categories_with_agreement": len(labels), "new_this_pass": int(new.sum())}
        best = best_per_label(rows, classes, args.sheet, key=lambda r: r["clip_p"])
        sheet(best, out / f"sheet_{pen}.png", lambda k, r: f"{k + 1} {r['label'][:14]}\nclip {r['clip_p']:.2f} x{r['lift']:.1f}")
        print(f"[{pen}] searched {st['done']:,}; CLIP scored {int(new.sum()):,} new ({time.time() - t0:.0f}s), "
              f"{len(C['index']):,} total; agreements {len(rows):,} across {len(labels)} concrete categories", flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    # best drawing per category across every pen
    allrows = []
    for f in out.glob("*.json"):
        if f.name != "summary.json":
            allrows += json.loads(f.read_text())["items"]
    best = best_per_label(allrows, classes, 150, key=lambda r: r["clip_p"])
    sheet(best, out / "sheet_all.png", lambda k, r: f"{k + 1} {r['label'][:13]}\n{r['pen'][:10]} {r['clip_p']:.2f}")
    print(f"{len(allrows):,} agreements over {len(summary)} pens; best-per-category sheet -> results/deep/sheet_all.png")


if __name__ == "__main__":
    main()
