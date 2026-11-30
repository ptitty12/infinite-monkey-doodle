"""Two-model agreement over every high-scoring walk.

For each run, every walk the sketch classifier scored >= --min-p for a concrete
class is rendered at 224 px and shown to zero-shot OpenCLIP over the same 345
labels. A walk is a "two-model agreement" candidate when CLIP ranks the CNN's
label in its top --max-rank. Because CLIP (like the CNN) favours a few labels
for any scribble, candidates are ranked by *lift*: CLIP's probability for the
label on this walk divided by its mean probability for that label over all
scored walks of the same run.

Usage: python scripts/coherence.py --runs baseline short persistent smooth
Writes results/coherence/<run>.npz (per scored walk) and results/coherence/candidates.json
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
from drawwalk import pens, render  # noqa: E402
from drawwalk.configs import ABSTRACT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["baseline", "short", "persistent", "smooth"])
    ap.add_argument("--min-p", type=float, default=0.9)
    ap.add_argument("--max-rank", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=4096)
    args = ap.parse_args()
    classes = [c.strip() for c in (ROOT / "data" / "categories.txt").read_text().splitlines() if c.strip()]
    concrete_cls = np.array([c not in ABSTRACT for c in classes])
    clip = Clip(classes)
    out = ROOT / "results" / "coherence"
    out.mkdir(parents=True, exist_ok=True)
    cands = []
    for run in args.runs:
        meta = json.loads((ROOT / "runs" / run / "run_meta.json").read_text())
        cfg = pens.config_from_dict(meta["config"])
        S = np.load(ROOT / "runs" / run / "scores.npz")
        c1 = S["top5"][:, 0].astype(int)
        p1 = np.exp(S["lp5"][:, 0].astype(np.float64))
        idx = np.flatnonzero((p1 >= args.min_p) & concrete_cls[c1])
        t0 = time.time()
        rank = np.zeros(len(idx), np.int16)
        cp = np.zeros(len(idx), np.float32)
        ctop = np.zeros(len(idx), np.int16)
        for s in range(0, len(idx), args.chunk):
            sel = idx[s:s + args.chunk]
            pts, ns, offs = pens.generate_indices(cfg, sel)
            tiles = 255 - render.render_normalized(pts, ns, offs, size=224)
            P = clip.probs(tiles)
            rank[s:s + len(sel)] = ranks_of(P, c1[sel])
            cp[s:s + len(sel)] = P[np.arange(len(sel)), c1[sel]]
            ctop[s:s + len(sel)] = P.argmax(1)
        # lift: CLIP prob of label on this walk vs mean CLIP prob of that label across this run's pool
        mean_by_label = np.zeros(len(classes))
        np.add.at(mean_by_label, ctop, 0)  # keep shape
        sums = np.bincount(c1[idx], weights=cp, minlength=len(classes))
        cnts = np.bincount(c1[idx], minlength=len(classes))
        pool_mean = cp.mean()
        label_mean = np.where(cnts > 0, sums / np.maximum(cnts, 1), pool_mean)
        lift = cp / np.maximum(label_mean[c1[idx]], 1e-6)
        np.savez(out / f"{run}.npz", index=idx, clip_rank=rank, clip_p=cp, clip_top1=ctop, lift=lift.astype(np.float32),
                 cnn_p=p1[idx].astype(np.float32), label=c1[idx].astype(np.int16), steps=S["steps"][idx])
        agree = rank <= args.max_rank
        print(f"[{run}] scored {len(idx):,} walks in {time.time() - t0:.0f}s; CLIP top-1 agrees {np.mean(rank == 1):.3%}, "
              f"top-{args.max_rank} {agree.mean():.3%}", flush=True)
        for j in np.flatnonzero(agree):
            cands.append({"run": run, "index": int(idx[j]), "label": classes[c1[idx[j]]], "cnn_p": float(p1[idx[j]]),
                          "clip_rank": int(rank[j]), "clip_p": float(cp[j]), "lift": float(lift[j]),
                          "steps": int(S["steps"][idx[j]])})
    old = out / "candidates.json"
    if old.exists():  # keep candidates from runs not recomputed this time
        cands += [c for c in json.loads(old.read_text()) if c["run"] not in args.runs]
    cands.sort(key=lambda c: (c["clip_rank"], -c["lift"]))
    (out / "candidates.json").write_text(json.dumps(cands))
    print(f"{len(cands):,} two-model agreement candidates")


if __name__ == "__main__":
    main()
