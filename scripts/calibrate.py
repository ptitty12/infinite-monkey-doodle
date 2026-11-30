"""Score the held-out calibration split of real Quick, Draw! sketches.

These 690k drawings (2,000 per class) were never used for training or for fitting
the temperature. Outputs:
  models/calibration_real.npz   true_p [345, 2000] sorted true-class probabilities per class
                                (used to express a walk's score as a real-sketch percentile)
  results/classifier_report.json  accuracy, per-class accuracy, reliability table, ECE
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drawwalk.model import load, to_input  # noqa: E402


@torch.no_grad()
def main():
    model, ck = load(ROOT / "models" / "sketchnet32.pt")
    T = ck["temperature"]
    classes = ck["classes"]
    X = np.load(ROOT / "data" / "qd32_cal.npy")
    y = torch.from_numpy(np.load(ROOT / "data" / "qd32_cal_y.npy").astype(np.int64)).cuda()
    tp, p1, c1, in3 = [], [], [], []
    for i in range(0, len(X), 8192):
        x = to_input(torch.from_numpy(X[i:i + 8192]).cuda()).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", torch.bfloat16):
            p = torch.softmax(model(x).float() / T, 1)
        yb = y[i:i + 8192]
        tp.append(p.gather(1, yb[:, None])[:, 0])
        v, ix = p.max(1)
        p1.append(v)
        c1.append(ix)
        in3.append((p.topk(3, 1).indices == yb[:, None]).any(1))
    tp, p1, c1, in3 = (torch.cat(a).cpu().numpy() for a in (tp, p1, c1, in3))
    y = y.cpu().numpy()
    correct = c1 == y
    K = len(classes)
    n_per = np.bincount(y, minlength=K)
    true_p = np.full((K, n_per.max()), np.nan, np.float32)
    for c in range(K):
        v = np.sort(tp[y == c])
        true_p[c, : len(v)] = v
    np.savez(ROOT / "models" / "calibration_real.npz", true_p=true_p, n_per=n_per)

    bins = np.array([0, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .99, 1.0001])
    rel = []
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p1 >= lo) & (p1 < hi)
        if m.any():
            rel.append({"bin": [float(lo), float(min(hi, 1))], "n": int(m.sum()), "mean_conf": float(p1[m].mean()),
                        "accuracy": float(correct[m].mean())})
            ece += m.mean() * abs(p1[m].mean() - correct[m].mean())
    per_class = {classes[c]: float(correct[y == c].mean()) for c in range(K)}
    med_true = {classes[c]: float(np.nanmedian(true_p[c])) for c in range(K)}
    rep = {
        "n_real_sketches": int(len(y)), "top1": float(correct.mean()), "top3": float(in3.mean()), "ece": float(ece),
        "temperature": T, "reliability": rel,
        "precision_at": {str(t): {"coverage": float((p1 >= t).mean()), "precision": float(correct[p1 >= t].mean())}
                         for t in (0.5, 0.9, 0.99)},
        "per_class_top1": per_class, "per_class_median_true_prob": med_true,
        "training_history": ck["history"],
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "classifier_report.json").write_text(json.dumps(rep, indent=1))
    worst = sorted(per_class.items(), key=lambda kv: kv[1])[:8]
    print(f"real-sketch top1 {rep['top1']:.4f} top3 {rep['top3']:.4f} ECE {ece:.4f}")
    print("precision_at", json.dumps(rep["precision_at"]))
    print("worst classes", worst)


if __name__ == "__main__":
    main()
