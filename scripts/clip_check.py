"""Independent second opinion with zero-shot OpenCLIP (never trained on Quick, Draw!).

For each pool of walks we ask: does CLIP, choosing among the same 345 labels,
rank the sketch-CNN's label highly? Pools:
  top_all       highest CNN-probability walks (any class)
  top_concrete  highest CNN-probability walks excluding abstract shape classes
  random        uniformly random walks (control: how often do they 'agree' anyway?)
plus a reference measurement of CLIP's own accuracy on held-out real sketches.

Usage: python scripts/clip_check.py --run baseline [--pool 2000]
Writes results/<run>/clip_check.json and results/<run>/clip_pools.npz
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drawwalk import gallery, pens  # noqa: E402
from drawwalk.configs import ABSTRACT  # noqa: E402

MODEL, PRETRAINED = "ViT-B-16", "laion2b_s34b_b88k"
TEMPLATES = ["a doodle of a {}.", "a simple line drawing of a {}.", "a black and white sketch of a {}.",
             "a quick pen sketch of a {}.", "a child's drawing of a {}."]
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


class Clip:
    def __init__(self, classes):
        import open_clip
        self.model, _, _ = open_clip.create_model_and_transforms(MODEL, pretrained=PRETRAINED, device="cuda")
        self.model.eval()
        tok = open_clip.get_tokenizer(MODEL)
        with torch.no_grad(), torch.autocast("cuda", torch.float16):
            embs = []
            for c in classes:
                e = self.model.encode_text(tok([t.format(c) for t in TEMPLATES]).cuda()).float()
                e = e / e.norm(dim=-1, keepdim=True)
                e = e.mean(0)
                embs.append(e / e.norm())
        self.text = torch.stack(embs)  # [K, D]

    @torch.no_grad()
    def probs(self, tiles_u8, bs=256):
        """tiles_u8: [N,224,224] black ink on white -> softmax over classes [N,K] (cpu float32)."""
        out = []
        for i in range(0, len(tiles_u8), bs):
            x = torch.from_numpy(tiles_u8[i:i + bs]).float().div(255).unsqueeze(1).repeat(1, 3, 1, 1)
            x = ((x - MEAN) / STD).cuda()
            with torch.autocast("cuda", torch.float16):
                f = self.model.encode_image(x).float()
            f = f / f.norm(dim=-1, keepdim=True)
            out.append(torch.softmax(100.0 * f @ self.text.T, 1).cpu())
        return torch.cat(out).numpy()


def ranks_of(P, labels):
    """1-based rank of labels[i] in P[i]."""
    pl = P[np.arange(len(P)), labels]
    return (P > pl[:, None]).sum(1) + 1


def pool_stats(r, r_perm):
    return {"n": int(len(r)), "clip_top1_agrees": float((r == 1).mean()), "clip_top5_agrees": float((r <= 5).mean()),
            "median_rank": float(np.median(r)), "chance_top5_label_shuffle": float((r_perm <= 5).mean()),
            "chance_top5_uniform": 5 / 345}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="baseline")
    ap.add_argument("--pool", type=int, default=2000)
    ap.add_argument("--real-per-class", type=int, default=20)
    args = ap.parse_args()
    rng = np.random.default_rng(7)
    classes = [c.strip() for c in (ROOT / "data" / "categories.txt").read_text().splitlines() if c.strip()]
    K = len(classes)
    clip = Clip(classes)
    out = ROOT / "results" / args.run
    out.mkdir(parents=True, exist_ok=True)
    res = {"clip_model": f"{MODEL}/{PRETRAINED}", "templates": TEMPLATES}

    # reference: CLIP on held-out real sketches
    cal_cache = ROOT / "results" / "clip_real_reference.json"
    if cal_cache.exists():
        res["real_sketches"] = json.loads(cal_cache.read_text())
    else:
        z = dict(np.load(ROOT / "data" / "qd_cal_strokes.npz"))
        y, offs = z["y"].astype(int), z["offsets"]
        pick = np.concatenate([rng.choice(np.flatnonzero(y == c), args.real_per_class, replace=False) for c in range(K)])
        lens = offs[pick + 1] - offs[pick]
        new_offs = np.zeros(len(pick) + 1, np.int64)
        np.cumsum(lens, out=new_offs[1:])
        sel = np.concatenate([np.arange(offs[i], offs[i + 1]) for i in pick])
        tiles = gallery.strokes_tiles(z["pts"][sel], z["newstroke"][sel], new_offs, size=224)
        P = clip.probs(tiles)
        r = ranks_of(P, y[pick])
        ref = {"n": int(len(pick)), "top1": float((r == 1).mean()), "top5": float((r <= 5).mean()),
               "median_rank_true": float(np.median(r))}
        cal_cache.write_text(json.dumps(ref, indent=1))
        res["real_sketches"] = ref
    print("CLIP on real sketches:", res["real_sketches"], flush=True)

    meta = json.loads((ROOT / "runs" / args.run / "run_meta.json").read_text())
    cfg = pens.config_from_dict(meta["config"])
    S = np.load(ROOT / "runs" / args.run / "scores.npz")
    lp1, c1 = S["lp5"][:, 0], S["top5"][:, 0].astype(int)
    N = len(lp1)
    order = np.lexsort((np.arange(N), -lp1))
    concrete = np.array([c not in ABSTRACT for c in classes])[c1]
    pools = {"top_all": order[: args.pool], "top_concrete": order[concrete[order]][: args.pool],
             "random": rng.choice(N, args.pool, replace=False)}
    saved = {}
    for name, idx in pools.items():
        tiles = gallery.tiles(cfg, idx, size=224)
        P = clip.probs(tiles)
        r = ranks_of(P, c1[idx])
        r_perm = ranks_of(P, rng.permutation(c1[idx]))
        res[name] = pool_stats(r, r_perm)
        res[name]["cnn_prob_range"] = [float(np.exp(lp1[idx]).min()), float(np.exp(lp1[idx]).max())]
        ctop = P.argmax(1)
        cc = np.bincount(ctop, minlength=K)
        res[name]["clip_favourite_labels"] = [[classes[c], int(cc[c])] for c in np.argsort(-cc)[:8]]
        saved[f"{name}_idx"], saved[f"{name}_rank"] = idx, r
        saved[f"{name}_clip_top1"], saved[f"{name}_clip_p_cnnlabel"] = ctop, P[np.arange(len(idx)), c1[idx]]
        print(name, json.dumps(res[name]), flush=True)
    np.savez(out / "clip_pools.npz", **saved)
    (out / "clip_check.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
