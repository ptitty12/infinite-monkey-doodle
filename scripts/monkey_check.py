"""Second and third opinions on hunt candidates for a target class (default: monkey).

For each pen's hunt top-K: CLIP's rank and probability for the target among the
same 345 labels, plus perturbation stability of the sketch classifier's target
probability. Candidates are then ordered by the product of the two models'
probabilities (both must agree for a drawing to rise).

Usage: python scripts/monkey_check.py --pens primitives_mirror primitives short
Writes results/<target>/candidates.json.gz (pens not listed keep their earlier entries unless --replace)
and results/<target>/shortlist.png
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from clip_check import Clip, ranks_of  # noqa: E402
from drawwalk import gallery, pens  # noqa: E402
from drawwalk.configs import CONFIGS  # noqa: E402
from drawwalk.model import load  # noqa: E402
from robustness import perturbations, stability  # noqa: E402


def read_candidates(out):
    """Candidates in results/<target>/: candidates.json.gz (gzip, since 300k candidates are ~77 MB as plain JSON),
    or candidates.json as older runs wrote it."""
    for f, opener in ((out / "candidates.json.gz", gzip.open), (out / "candidates.json", open)):
        if f.exists():
            with opener(f, "rt", encoding="utf-8") as fh:
                return json.load(fh)
    return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pens", nargs="+", required=True)
    ap.add_argument("--target", default="monkey")
    ap.add_argument("--top", type=int, default=2000)
    ap.add_argument("--sheet", type=int, default=80)
    ap.add_argument("--replace", action="store_true", help="drop candidates from pens not listed")
    args = ap.parse_args()
    classes = [c.strip() for c in (ROOT / "data" / "categories.txt").read_text().splitlines() if c.strip()]
    ti = classes.index(args.target)
    clip = Clip(classes)
    model, ck = load(ROOT / "models" / "sketchnet32.pt")
    perts = perturbations()
    out = ROOT / "results" / args.target
    out.mkdir(parents=True, exist_ok=True)
    allc = []
    for pen in args.pens:
        hd = ROOT / "runs" / "hunt" / pen
        st = json.loads((hd / "state.json").read_text())
        with np.load(hd / "topk.npz") as Kf:
            K = {k: Kf[k] for k in Kf.files}
        idx, lp = K["index"][: args.top], K["lp"][: args.top]
        cfg = CONFIGS[pen]
        P = np.concatenate([clip.probs(gallery.tiles(cfg, idx[s:s + 512], size=224)) for s in range(0, len(idx), 512)])
        r = ranks_of(P, np.full(len(idx), ti))
        dr = [pens.generate_one(cfg, int(i)) for i in idx]
        smean, smin, _ = stability(model, ck["temperature"], dr, np.full(len(idx), ti), perts)
        for j in range(len(idx)):
            allc.append({"pen": pen, "index": int(idx[j]), "cnn_p": float(np.exp(lp[j])), "clip_rank": int(r[j]),
                         "clip_p": float(P[j, ti]), "clip_top1": classes[int(P[j].argmax())],
                         "stability": float(smean[j]), "cnn_top1": classes[int(K["top1"][j])],
                         "searched": st["done"]})
        print(f"[{pen}] searched {st['done']:,}; top {len(idx)} candidates: CLIP ranks {args.target} #1 for "
              f"{int((r == 1).sum())}, top-5 for {int((r <= 5).sum())}; best CNN p {np.exp(lp[0]):.4f}", flush=True)
    for c in allc:
        c["joint"] = c["cnn_p"] * c["clip_p"]
    if not args.replace:  # keep other pens' candidates
        allc += [c for c in read_candidates(out) if c["pen"] not in args.pens]
    allc.sort(key=lambda c: -c["joint"])
    with gzip.open(out / "candidates.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(allc, fh)
    (out / "candidates.json").unlink(missing_ok=True)
    sel = allc[: args.sheet]
    tiles = [gallery.tiles(CONFIGS[c["pen"]], [c["index"]], size=150)[0] for c in sel]
    caps = [f"{k + 1} {c['pen'][:12]}\ncnn {c['cnn_p']:.2f} clip #{c['clip_rank']}" for k, c in enumerate(sel)]
    gallery.contact_sheet(tiles, caps, 10, cap_h=32, fsize=12).save(out / "shortlist.png")
    print(f"{len(allc)} candidates; shortlist sheet of {len(sel)} -> results/{args.target}/shortlist.png")


if __name__ == "__main__":
    main()
