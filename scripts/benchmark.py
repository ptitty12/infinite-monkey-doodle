"""Benchmark each pipeline stage (generate / render / score) per configuration.

Usage: python scripts/benchmark.py [--n 200000] [--chunk 50000]
Writes results/benchmark.json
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
from drawwalk.model import load  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from run_experiment import score  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200_000)
    ap.add_argument("--chunk", type=int, default=50_000)
    args = ap.parse_args()
    model, ck = load(ROOT / "models" / "sketchnet32.pt")
    res = {"gpu": torch.cuda.get_device_name(0), "cpu": platform.processor(),
           "numba_threads": __import__("numba").get_num_threads(), "n": args.n, "chunk": args.chunk, "configs": {}}
    for name, cfg in CONFIGS.items():
        p, ns, o = pens.generate(cfg, 0, 64)  # warm-up / JIT
        score(model, ck["temperature"], render.render_for_model(p, ns, o))
        tg = tr = ts = 0.0
        pts_total = 0
        for start in range(10_000_000, 10_000_000 + args.n, args.chunk):
            t0 = time.perf_counter()
            p, ns, o = pens.generate(cfg, start, args.chunk)
            t1 = time.perf_counter()
            imgs = render.render_for_model(p, ns, o)
            t2 = time.perf_counter()
            score(model, ck["temperature"], imgs)
            torch.cuda.synchronize()
            t3 = time.perf_counter()
            tg, tr, ts = tg + t1 - t0, tr + t2 - t1, ts + t3 - t2
            pts_total += len(p)
        res["configs"][name] = {"generate_walks_per_s": args.n / tg, "render_walks_per_s": args.n / tr,
                                "score_walks_per_s": args.n / ts, "end_to_end_walks_per_s": args.n / (tg + tr + ts),
                                "mean_points_per_walk": pts_total / args.n}
        print(name, json.dumps({k: round(v) for k, v in res["configs"][name].items()}), flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "benchmark.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
