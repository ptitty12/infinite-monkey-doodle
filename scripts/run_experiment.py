"""Generate N drawings with one pen, score every one with the sketch classifier, keep summaries.

Usage:
  python scripts/run_experiment.py --pen baseline --n 1000000
  python scripts/run_experiment.py --pen primitives_mirror --n 1000000 --targets monkey
  python scripts/run_experiment.py --list
(`--config` is accepted as an older name for `--pen`.)

Resumable: each chunk's per-drawing summary is written to runs/<pen>/chunks/ and
skipped on restart. No images are stored; every drawing regenerates exactly
from (pen, index) with drawwalk.pens.generate_indices.

Per-drawing summary (scores.npz after merge):
  steps int16 (points - 1), strokes int16, top5 int16 [N,5], lp5 float32 [N,5]
  (log of temperature-scaled softmax), entropy float16 (nats), ink float16
  (mean pixel of the 32x32 input), lp_target float32 [N,T] (log prob of each --targets class)
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drawwalk import pens, render  # noqa: E402
from drawwalk.configs import CONFIGS  # noqa: E402
from drawwalk.model import load, to_input  # noqa: E402


@torch.no_grad()
def score(model, T, imgs, bs=8192, targets=()):
    top5, p5, ent, tg = [], [], [], []
    tix = torch.as_tensor(list(targets), dtype=torch.long, device="cuda")
    for i in range(0, len(imgs), bs):
        x = to_input(torch.from_numpy(imgs[i:i + bs]).cuda(non_blocking=True)).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", torch.bfloat16):
            lg = model(x).float()
        lp = torch.log_softmax(lg / T, 1)
        p = lp.exp()
        v, ix = lp.topk(5, 1)
        top5.append(ix.short().cpu())
        p5.append(v.cpu())
        ent.append((-(p * lp).sum(1)).half().cpu())
        tg.append(lp[:, tix].cpu())
    out = torch.cat(top5).numpy(), torch.cat(p5).numpy(), torch.cat(ent).numpy()
    return (*out, torch.cat(tg).numpy()) if len(targets) else out


def same_config(a, b):
    return pens.config_from_dict(a) == pens.config_from_dict(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pen", "--config", dest="pen", default="baseline")
    ap.add_argument("--list", action="store_true", help="list the available pens and exit")
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--chunk", type=int, default=50_000)
    ap.add_argument("--targets", nargs="*", default=["monkey"], help="classes whose probability is kept for every drawing")
    ap.add_argument("--model", default=str(ROOT / "models" / "sketchnet32.pt"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.list:
        for name, cfg in CONFIGS.items():
            print(f"{name:20s} {pens.config_to_dict(cfg)}")
        return
    if args.pen not in CONFIGS:
        raise SystemExit(f"unknown pen {args.pen!r}; choose from: {', '.join(CONFIGS)}")
    cfg = CONFIGS[args.pen]
    out = Path(args.out) if args.out else ROOT / "runs" / cfg.name
    (out / "chunks").mkdir(parents=True, exist_ok=True)
    model, ck = load(args.model)
    T = ck["temperature"]
    tix = [ck["classes"].index(t) for t in args.targets]
    meta_path = out / "run_meta.json"
    meta = {
        "config": pens.config_to_dict(cfg), "n_requested": args.n, "chunk": args.chunk, "model": Path(args.model).name,
        "model_temperature": T, "render": ck["render"], "targets": args.targets,
        "hardware": {"gpu": torch.cuda.get_device_name(0), "cpu": platform.processor(), "os": platform.platform()},
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
                     "numba": __import__("numba").__version__},
        "filtering": "none: every generated drawing is scored (rejected = 0)",
        "chunks": {},
    }
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        if not same_config(old["config"], meta["config"]):
            raise SystemExit("existing run has a different config; use --out")
        meta["chunks"] = old.get("chunks", {})
        if old.get("targets", []) != args.targets and meta["chunks"]:
            raise SystemExit(f"existing chunks were scored with targets {old.get('targets', [])}; use --out")
    p, ns, o = pens.generate(cfg, 0, 64)  # warm up numba / cuDNN
    score(model, T, render.render_for_model(p, ns, o), targets=tix)
    torch.cuda.synchronize()

    t_all = time.time()
    for start in range(0, args.n, args.chunk):
        count = min(args.chunk, args.n - start)
        f = out / "chunks" / f"{start:09d}.npz"
        if f.exists():
            continue
        t0 = time.time()
        pts, ns, offs = pens.generate(cfg, start, count)
        t1 = time.time()
        imgs = render.render_for_model(pts, ns, offs)
        t2 = time.time()
        res = score(model, T, imgs, targets=tix)
        top5, p5, ent = res[:3]
        torch.cuda.synchronize()
        t3 = time.time()
        extra = {"lp_target": res[3]} if tix else {}
        np.savez(f, steps=(np.diff(offs) - 1).astype(np.int16), strokes=pens.stroke_counts(ns, offs).astype(np.int16),
                 top5=top5, lp5=p5, entropy=ent, ink=(imgs.reshape(count, -1).mean(1) / 255).astype(np.float16), **extra)
        meta["chunks"][str(start)] = {"count": count, "gen_s": t1 - t0, "render_s": t2 - t1, "score_s": t3 - t2,
                                      "points": int(len(pts))}
        meta_path.write_text(json.dumps(meta, indent=1))
        done = sum(c["count"] for c in meta["chunks"].values())
        best_t = f" best {args.targets[0]} p={float(np.exp(res[3][:, 0].max())):.6f}" if tix else ""
        print(f"[{cfg.name}] {done:>9,}/{args.n:,}  gen {t1 - t0:.2f}s render {t2 - t1:.2f}s "
              f"score {t3 - t2:.2f}s  best p={float(np.exp(p5[:, 0].max())):.6f}{best_t}", flush=True)

    files = sorted((out / "chunks").glob("*.npz"))
    parts = [np.load(f) for f in files]
    keys = set(parts[0].files).intersection(*[set(p.files) for p in parts])
    merged = {k: np.concatenate([p[k] for p in parts]) for k in sorted(keys)}
    n = len(merged["steps"])
    assert n == args.n, f"have {n} drawings, expected {args.n}"
    np.savez(out / "scores.npz", **merged)
    ch = meta["chunks"].values()
    meta["counts"] = {"generated": n, "scored": n, "rejected": 0}
    meta["timing_s"] = {k: float(sum(c[k] for c in ch)) for k in ("gen_s", "render_s", "score_s")}
    meta["timing_s"]["total_pipeline"] = float(sum(meta["timing_s"].values()))
    meta["timing_s"]["walks_per_s"] = n / meta["timing_s"]["total_pipeline"]
    meta["wall_clock_this_invocation_s"] = time.time() - t_all
    meta_path.write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta["timing_s"]))


if __name__ == "__main__":
    main()
