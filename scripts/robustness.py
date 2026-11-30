"""Perturbation stability of finalists vs. real sketches.

A drawing that genuinely looks like an X keeps looking like an X when it is
rotated a few degrees, squashed slightly, mirrored, or drawn with a slightly
different pen width. A classifier artefact (a 'fooling' input) often does not.
For each drawing we re-render 24 perturbed copies and record the mean
probability the classifier assigns to the drawing's original label.

Usage: python scripts/robustness.py --run baseline
Writes results/<run>/robustness.json (+ results/robustness_real_reference.json)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drawwalk import pens, render  # noqa: E402
from drawwalk.model import load, to_input  # noqa: E402

N_PERT = 24


def perturbations(seed=0):
    rng = np.random.default_rng(seed)
    return [{"rot": rng.uniform(-12, 12), "sx": rng.uniform(0.85, 1.15), "sy": rng.uniform(0.85, 1.15),
             "flip": bool(rng.random() < 0.5), "lw": rng.uniform(1.1, 1.9)} for _ in range(N_PERT)]


def apply(pts, p):
    c = pts.mean(0)
    x = (pts - c) * np.array([p["sx"] * (-1 if p["flip"] else 1), p["sy"]])
    a = np.deg2rad(p["rot"])
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (x @ R.T).astype(np.float32)


@torch.no_grad()
def stability(model, T, drawings, labels, perts):
    """drawings: list of (pts float32 [n,2], newstroke bool [n]). Returns mean/min prob of label."""
    probs = np.zeros((len(drawings), len(perts)))
    for j, p in enumerate(perts):
        allp, alln, lens = [], [], []
        for pts, ns in drawings:
            allp.append(apply(pts, p))
            alln.append(ns)
            lens.append(len(pts))
        offs = np.zeros(len(lens) + 1, np.int64)
        np.cumsum(lens, out=offs[1:])
        imgs = render.render_batch(np.concatenate(allp), np.concatenate(alln), offs, render.SIZE, render.PAD,
                                   p["lw"], render.SS, True, 1.0)
        for i in range(0, len(imgs), 4096):
            x = to_input(torch.from_numpy(imgs[i:i + 4096]).cuda()).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", torch.bfloat16):
                pr = torch.softmax(model(x).float() / T, 1)
            lab = torch.as_tensor(labels[i:i + 4096], device="cuda")
            probs[i:i + 4096, j] = pr.gather(1, lab[:, None])[:, 0].cpu().numpy()
    return probs.mean(1), probs.min(1), (probs >= 0.5).mean(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="baseline")
    args = ap.parse_args()
    model, ck = load(ROOT / "models" / "sketchnet32.pt")
    T = ck["temperature"]
    classes = ck["classes"]
    cidx = {c: i for i, c in enumerate(classes)}
    perts = perturbations()

    ref_path = ROOT / "results" / "robustness_real_reference.json"
    if not ref_path.exists():
        z = dict(np.load(ROOT / "data" / "qd_cal_strokes.npz"))  # load once (npz access is lazy)
        rng = np.random.default_rng(3)
        pick = rng.choice(len(z["y"]), 20000, replace=False)
        dr = [(z["pts"][z["offsets"][i]:z["offsets"][i + 1]].astype(np.float32),
               z["newstroke"][z["offsets"][i]:z["offsets"][i + 1]]) for i in pick]
        lab = z["y"][pick].astype(np.int64)
        identity = [{"rot": 0.0, "sx": 1.0, "sy": 1.0, "flip": False, "lw": render.LINE_WIDTH}]
        base, _, _ = stability(model, T, dr, lab, identity)
        m, mn, frac = stability(model, T, dr, lab, perts)

        def stats(mask, note):
            return {"n": int(mask.sum()), "mean_stability": float(m[mask].mean()),
                    "median_stability": float(np.median(m[mask])),
                    "quantiles_stability": {str(q): float(np.quantile(m[mask], q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
                    "frac_perturbations_still_>=0.5_mean": float(frac[mask].mean()), "note": note}

        ref = {"all": stats(np.ones(len(m), bool), "random held-out real sketches, stability of their TRUE label"),
               "confident": stats(base >= 0.9, "held-out real sketches whose unperturbed true-label prob >= 0.9 "
                                               "(selection-matched reference for high-scoring walks)")}
        ref_path.write_text(json.dumps(ref, indent=1))
    ref = json.loads(ref_path.read_text())
    print("real sketches:", json.dumps({k: {kk: v[kk] for kk in ("n", "median_stability")} for k, v in ref.items()}))

    meta = json.loads((ROOT / "runs" / args.run / "run_meta.json").read_text())
    cfg = pens.config_from_dict(meta["config"])
    out = {"perturbations": perts, "real_reference": ref}
    res_dir = ROOT / "results" / args.run
    for name in ("top100", "top100_concrete", "top100_concrete_by_real_pctl", "best_per_class"):
        recs = json.loads((res_dir / f"{name}.json").read_text())
        dr = []
        for r in recs:
            dr.append(pens.generate_one(cfg, r["index"]))
        labels = np.array([cidx[r["label"]] for r in recs], np.int64)
        m, mn, frac = stability(model, T, dr, labels, perts)
        out[name] = [{"index": r["index"], "label": r["label"], "prob": r["prob"], "stability_mean": float(a),
                      "stability_min": float(b), "frac_still_>=0.5": float(c)} for r, a, b, c in zip(recs, m, mn, frac)]
        rc = ref["confident"]["median_stability"]
        print(name, f"median stability {np.median(m):.3f} (confident real sketches {rc:.3f}, all real "
                    f"{ref['all']['median_stability']:.3f}); share >= confident-real median: {(m >= rc).mean():.2f}")
    (res_dir / "robustness.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
