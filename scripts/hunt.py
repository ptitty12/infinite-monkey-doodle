"""Brute-force hunt: stream drawings from one pen and keep only the best candidates.

The pen never sees the classifier; the classifier only ranks what the pen made
(AI as curator, not artist). Nothing per drawing is stored except two running
leaderboards, so a billion drawings cost megabytes:

  target   the --keep drawings with the highest classifier log-probability for
           the target class (default monkey), whatever their top label;
  classes  for each of the 345 categories, the --keep-class drawings whose top
           label is that category with the largest margin (top logit minus the
           log-sum-exp of all the others, from a float32 head so it does not tie).

Checkpointed to topk.npz (which also carries the state, so the pair can never
disagree) at most every --save-every seconds and on exit. Re-running the same
command resumes; raising --n extends the hunt. Create runs/STOP to make every
running hunt checkpoint and exit.

Hunts started before the category leaderboards existed record `classes_from`;
the first run of the new code scans [0, classes_from) once to backfill them.

Usage:
  python scripts/hunt.py --pen rorschach_lift --n 1000000000
  python scripts/hunt.py --pen baseline --n 1000000            # pilot

Writes runs/hunt/<pen>/topk.npz and a readable mirror runs/hunt/<pen>/state.json.
"""
import argparse
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drawwalk import pens, render  # noqa: E402
from drawwalk.configs import CONFIGS  # noqa: E402
from drawwalk.model import load, to_input  # noqa: E402

THRESH = (0.5, 0.9, 0.99, 0.999)
STOP = ROOT / "runs" / "STOP"


def replace_retry(src, dst, tries=50):
    """os.replace, retrying while another process (e.g. a reader on Windows) briefly holds dst open."""
    for k in range(tries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if k == tries - 1:
                raise
            time.sleep(0.2)


def atomic_write(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    replace_retry(tmp, path)


@torch.inference_mode()
def score_chunk(model, T, imgs, ti, bs=8192):
    """-> top1 label, top1 log-prob, target log-prob, top1 margin.
    The log-probs use exactly the bf16 path of run_experiment.score (so they match earlier hunts);
    the margin uses a float32 head on the same features."""
    outs = []
    for i in range(0, len(imgs), bs):
        x = to_input(torch.from_numpy(imgs[i:i + bs]).cuda(non_blocking=True)).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", torch.bfloat16):
            f = model.features(x)
            lg = model.fc(f).float()
        lp = torch.log_softmax(lg / T, 1)
        v, ix = lp.max(1)
        z = model.fc(f.float()) / T
        z1 = z.gather(1, ix[:, None])[:, 0]
        z.scatter_(1, ix[:, None], float("-inf"))
        m = z1 - torch.logsumexp(z, 1)
        outs.append(torch.stack([ix.float(), v, lp[:, ti], m], 1).cpu())
    o = torch.cat(outs).numpy()
    return o[:, 0].astype(np.int16), o[:, 1].copy(), o[:, 2].copy(), o[:, 3].copy()


def merge_classes(top, start, t1, m, kc):
    """Fold one chunk into the per-category leaderboards (each row kept sorted, best first)."""
    thr = top["c_m"][:, -1]
    cand = np.flatnonzero(m > thr[t1])
    if not len(cand):
        return
    c_of = t1[cand]
    order = np.argsort(c_of, kind="stable")
    cand, c_of = cand[order], c_of[order]
    cuts = np.flatnonzero(np.diff(c_of)) + 1
    for lo, hi in zip(np.r_[0, cuts], np.r_[cuts, len(cand)]):
        c = int(c_of[lo])
        ii = np.concatenate([top["c_index"][c], start + cand[lo:hi].astype(np.int64)])
        mm = np.concatenate([top["c_m"][c], m[cand[lo:hi]]])
        keep = np.lexsort((ii, -mm))[:kc]
        top["c_index"][c] = ii[keep]
        top["c_m"][c] = mm[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pen", required=True, choices=sorted(CONFIGS))
    ap.add_argument("--target", default="monkey")
    ap.add_argument("--n", type=int, required=True, help="total drawings to have scored (indices 0..n-1)")
    ap.add_argument("--chunk", type=int, default=100_000)
    ap.add_argument("--keep", type=int, default=20000)
    ap.add_argument("--keep-class", type=int, default=500)
    ap.add_argument("--save-every", type=float, default=30.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = CONFIGS[args.pen]
    out = Path(args.out) if args.out else ROOT / "runs" / "hunt" / args.pen
    out.mkdir(parents=True, exist_ok=True)
    model, ck = load(ROOT / "models" / "sketchnet32.pt")
    T = ck["temperature"]
    NC = len(ck["classes"])
    ti = ck["classes"].index(args.target)
    sp, tp = out / "state.json", out / "topk.npz"
    top = {}
    if tp.exists():
        with np.load(tp) as K:
            top = {k: K[k] for k in K.files}
        st = json.loads(str(top.pop("state"))) if "state" in top else json.loads(sp.read_text())
        assert pens.config_from_dict(st["config"]) == cfg and st["target"] == args.target, "state is for another hunt"
    else:
        st = {"pen": args.pen, "config": pens.config_to_dict(cfg), "target": args.target, "done": 0,
              "counts": {str(t): 0 for t in THRESH}, "top1_is_target": 0, "top1_is_target_p>=0.9": 0,
              "max_p": 0.0, "seconds": 0.0, "log": []}
        top = {"index": np.zeros(0, np.int64), "lp": np.zeros(0, np.float32), "top1": np.zeros(0, np.int16),
               "top1_lp": np.zeros(0, np.float32)}
    if "c_index" not in top:  # category leaderboards start now; earlier drawings are backfilled below
        st["classes_from"], st["bf_done"] = st["done"], 0
        st["keep_class"] = args.keep_class
        top["c_index"] = np.full((NC, args.keep_class), -1, np.int64)
        top["c_m"] = np.full((NC, args.keep_class), -np.inf, np.float32)
        top["c_top1"] = np.zeros(NC, np.int64)
        top["c_top1_p90"] = np.zeros(NC, np.int64)
    kc = top["c_index"].shape[1]
    bf_end = st["classes_from"]
    torch.backends.cudnn.benchmark = True
    p, ns, o = pens.generate(cfg, 0, 64)
    score_chunk(model, T, render.render_for_model(p, ns, o), ti)

    def save():
        st["coverage"] = {"target": [0, st["done"]],
                          "classes": [0 if st["bf_done"] >= bf_end else st["classes_from"], st["done"]]}
        tmp = tp.with_suffix(".tmp.npz")
        np.savez(tmp, state=np.array(json.dumps(st)), **top)
        replace_retry(tmp, tp)
        atomic_write(sp, json.dumps(st, indent=1))

    # producer thread: draw + rasterise the next chunks on the CPU while the GPU scores
    q = queue.Queue(maxsize=3)

    def produce():
        segs = [(st["bf_done"], bf_end, True), (st["done"], args.n, False)]
        for s, e, bf in segs:
            while s < e:
                c = min(args.chunk, e - s)
                pts, ns_, offs = pens.generate(cfg, s, c)
                q.put((s, c, bf, render.render_for_model(pts, ns_, offs)))
                s += c
        q.put(None)

    threading.Thread(target=produce, daemon=True).start()
    t_report = t_save = time.time()
    t0 = time.time()
    stopped = False
    while True:
        item = q.get()
        if item is None:
            break
        start, count, bf, imgs = item
        t1, t1lp, lpt, mar = score_chunk(model, T, imgs, ti)
        # category leaderboards and counts (both for backfill and new drawings)
        merge_classes(top, start, t1.astype(np.int64), mar, kc)
        top["c_top1"] += np.bincount(t1, minlength=NC)
        top["c_top1_p90"] += np.bincount(t1[t1lp >= np.log(0.9)], minlength=NC)
        if bf:
            assert start == st["bf_done"]
            st["bf_done"] = start + count
        else:
            assert start == st["done"]
            pt = np.exp(lpt.astype(np.float64))
            for t in THRESH:
                st["counts"][str(t)] += int((pt >= t).sum())
            is_t = t1 == ti
            st["top1_is_target"] += int(is_t.sum())
            st["top1_is_target_p>=0.9"] += int((is_t & (np.exp(t1lp) >= 0.9)).sum())
            st["max_p"] = max(st["max_p"], float(pt.max()))
            k = min(args.keep, count)
            sel = np.argpartition(-lpt, k - 1)[:k]
            idx = np.concatenate([top["index"], start + sel.astype(np.int64)])
            lp = np.concatenate([top["lp"], lpt[sel]])
            t1c = np.concatenate([top["top1"], t1[sel]])
            t1l = np.concatenate([top["top1_lp"], t1lp[sel]])
            keep = np.lexsort((idx, -lp))[: args.keep]
            top.update(index=idx[keep], lp=lp[keep], top1=t1c[keep], top1_lp=t1l[keep])
            st["done"] = start + count
        st["seconds"] += time.time() - t0
        t0 = time.time()
        stopped = STOP.exists()
        finished = st["done"] >= args.n and st["bf_done"] >= bf_end
        if time.time() - t_save > args.save_every or finished or stopped:
            save()
            t_save = time.time()
        if time.time() - t_report > 60 or finished or stopped:
            t_report = time.time()
            rate = (st["done"] + st["bf_done"]) / max(st["seconds"], 1e-9)
            filled = int((top["c_index"][:, -1] >= 0).sum())
            if bf:
                line = f"[{args.pen}] backfill {st['bf_done']:>13,}/{bf_end:,}  categories full: {filled}/{NC}"
            else:
                line = (f"[{args.pen}] {st['done']:>13,} drawings  {rate:,.0f}/s  best {args.target} p={st['max_p']:.6f}  "
                        f">=0.9: {st['counts']['0.9']:,}  >=0.99: {st['counts']['0.99']:,}  "
                        f"top-1 {args.target}: {st['top1_is_target']:,}  categories full: {filled}/{NC}")
            st["log"] = (st["log"] + [line])[-500:]
            print(line, flush=True)
        if stopped:
            save()
            print(f"[{args.pen}] stopped by {STOP.relative_to(ROOT)} at {st['done']:,}", flush=True)
            sys.exit(3)
    save()


if __name__ == "__main__":
    main()
