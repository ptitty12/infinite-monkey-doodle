"""Parse downloaded Quick, Draw! strokes, split, and render with drawwalk.render.

Only drawings the original game recognised (recognized == 1) are used, which keeps
labels clean and makes the classifier conservative. Per class, after a seeded
shuffle: up to N_TRAIN for training, N_VAL for validation / temperature scaling,
N_CAL held out for calibration (never seen by training or temperature fitting).

Outputs (data/):
  qd32_{train,val,cal}.npy   uint8 [N,32,32]
  qd32_{train,val,cal}_y.npy int16 [N]
  qd_cal_strokes.npz         strokes of the calibration split (for CLIP / review)
  qd_split_counts.json       per-class counts actually used
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drawwalk import quickdraw, render  # noqa: E402

N_TRAIN, N_VAL, N_CAL = 10_000, 1_000, 2_000
SEED = 12345


def subset(parsed, idx):
    offs = parsed["offsets"]
    lens = offs[idx + 1] - offs[idx]
    new_offs = np.zeros(len(idx) + 1, np.int64)
    np.cumsum(lens, out=new_offs[1:])
    sel = np.concatenate([np.arange(offs[i], offs[i + 1]) for i in idx]) if len(idx) else np.zeros(0, int)
    return parsed["pts"][sel].astype(np.float32), parsed["newstroke"][sel], new_offs


def main():
    data = ROOT / "data"
    cats = quickdraw.fetch_categories(data / "categories.txt")
    rng = np.random.default_rng(SEED)
    out = {k: ([], []) for k in ("train", "val", "cal")}
    cal_strokes = {"pts": [], "newstroke": [], "lens": [], "y": [], "key_id": []}
    counts = {}
    t = time.time()
    for ci, c in enumerate(cats):
        parsed = quickdraw.parse_bin((data / "quickdraw_bin" / f"{c}.bin").read_bytes())
        rec = np.flatnonzero(parsed["recognized"])
        rec = rec[rng.permutation(len(rec))]
        n_cal = min(N_CAL, len(rec) // 5)
        n_val = min(N_VAL, len(rec) // 10)
        n_tr = min(N_TRAIN, len(rec) - n_cal - n_val)
        splits = {"cal": rec[:n_cal], "val": rec[n_cal:n_cal + n_val], "train": rec[n_cal + n_val:n_cal + n_val + n_tr]}
        counts[c] = {"parsed": int(len(parsed["recognized"])), "recognized": int(len(rec)),
                     **{k: int(len(v)) for k, v in splits.items()}}
        for k, idx in splits.items():
            pts, ns, offs = subset(parsed, np.sort(idx))
            imgs = render.render_for_model(pts, ns, offs)
            out[k][0].append(imgs)
            out[k][1].append(np.full(len(imgs), ci, np.int16))
            if k == "cal":
                cal_strokes["pts"].append(pts.astype(np.uint8))
                cal_strokes["newstroke"].append(ns)
                cal_strokes["lens"].append(np.diff(offs))
                cal_strokes["y"].append(np.full(len(idx), ci, np.int16))
                cal_strokes["key_id"].append(parsed["key_id"][np.sort(idx)])
        if ci % 25 == 0:
            print(f"{ci + 1}/{len(cats)} {c}: {counts[c]}  ({time.time() - t:.0f}s)", flush=True)
    for k, (xs, ys) in out.items():
        np.save(data / f"qd32_{k}.npy", np.concatenate(xs))
        np.save(data / f"qd32_{k}_y.npy", np.concatenate(ys))
        print(k, sum(len(x) for x in xs))
    lens = np.concatenate(cal_strokes["lens"])
    offs = np.zeros(len(lens) + 1, np.int64)
    np.cumsum(lens, out=offs[1:])
    np.savez_compressed(
        data / "qd_cal_strokes.npz", pts=np.concatenate(cal_strokes["pts"]),
        newstroke=np.concatenate(cal_strokes["newstroke"]), offsets=offs,
        y=np.concatenate(cal_strokes["y"]), key_id=np.concatenate(cal_strokes["key_id"]),
    )
    (data / "qd_split_counts.json").write_text(json.dumps(counts, indent=1))
    short = {c: v["train"] for c, v in counts.items() if v["train"] < N_TRAIN}
    print(f"classes with < {N_TRAIN} train: {len(short)} {dict(list(short.items())[:20])}")
    print(f"done in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
