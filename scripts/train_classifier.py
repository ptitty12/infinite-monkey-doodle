"""Train the 345-class sketch classifier on our own renders of Quick, Draw! strokes.

Usage: python scripts/train_classifier.py [--epochs 8] [--batch 1024]
Writes models/sketchnet32.pt (weights + class list + temperature + metrics).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drawwalk import render  # noqa: E402
from drawwalk.model import SketchNet, to_input  # noqa: E402


def augment(x):
    """x float [B,1,32,32]: random hflip, rotation +-10deg, scale 0.9-1.1, shift +-2px."""
    B = x.shape[0]
    dev = x.device
    ang = (torch.rand(B, device=dev) * 2 - 1) * np.deg2rad(10)
    sc = 1 + (torch.rand(B, device=dev) * 2 - 1) * 0.1
    flip = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
    tx, ty = [(torch.rand(B, device=dev) * 2 - 1) * (2 / 16) for _ in range(2)]
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos * flip, -sin, tx], 1), torch.stack([sin * flip, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, align_corners=False, padding_mode="zeros")


@torch.no_grad()
def predict_logits(model, X, bs=4096):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = to_input(X[i:i + bs].cuda(non_blocking=True)).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", torch.bfloat16):
            out.append(model(xb).float())
    return torch.cat(out)


def fit_temperature(logits, y):
    logT = torch.zeros(1, device=logits.device, requires_grad=True)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / logT.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(logT.detach().exp())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--limit", type=int, default=0, help="debug: use only N training images")
    args = ap.parse_args()
    torch.manual_seed(0)
    data = ROOT / "data"
    classes = [c.strip() for c in (data / "categories.txt").read_text().splitlines() if c.strip()]
    Xtr = torch.from_numpy(np.load(data / "qd32_train.npy"))
    ytr = torch.from_numpy(np.load(data / "qd32_train_y.npy").astype(np.int64))
    Xva = torch.from_numpy(np.load(data / "qd32_val.npy"))
    yva = torch.from_numpy(np.load(data / "qd32_val_y.npy").astype(np.int64)).cuda()
    if args.limit:
        p = torch.randperm(len(Xtr))[: args.limit]
        Xtr, ytr = Xtr[p], ytr[p]
    Xtr_g, ytr_g = Xtr.cuda(), ytr.cuda()  # whole training set fits in VRAM as uint8
    print(f"train {tuple(Xtr.shape)} val {tuple(Xva.shape)}", flush=True)

    model = SketchNet(len(classes)).cuda().to(memory_format=torch.channels_last)
    steps_per_epoch = len(Xtr) // args.batch
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * steps_per_epoch, pct_start=0.15)
    t0 = time.time()
    hist = []
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xtr_g), device="cuda")
        tl, tn = 0.0, 0
        for s in range(steps_per_epoch):
            idx = perm[s * args.batch:(s + 1) * args.batch]
            xb = augment(to_input(Xtr_g[idx])).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", torch.bfloat16):
                loss = F.cross_entropy(model(xb), ytr_g[idx], label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item() if s % 50 == 0 else 0
            tn += 1 if s % 50 == 0 else 0
        lg = predict_logits(model, Xva)
        acc1 = (lg.argmax(1) == yva).float().mean().item()
        acc3 = (lg.topk(3, 1).indices == yva[:, None]).any(1).float().mean().item()
        hist.append({"epoch": ep + 1, "loss": tl / max(tn, 1), "val_top1": acc1, "val_top3": acc3, "elapsed_s": time.time() - t0})
        print(json.dumps(hist[-1]), flush=True)

    lg = predict_logits(model, Xva)
    T = fit_temperature(lg, yva)
    nll_raw = F.cross_entropy(lg, yva).item()
    nll_T = F.cross_entropy(lg / T, yva).item()
    print(f"temperature {T:.3f}  val NLL {nll_raw:.4f} -> {nll_T:.4f}")
    (ROOT / "models").mkdir(exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(), "classes": classes, "temperature": T,
        "render": {"size": render.SIZE, "pad": render.PAD, "line_width": render.LINE_WIDTH, "ss": render.SS},
        "history": hist, "val_nll_raw": nll_raw, "val_nll_T": nll_T, "args": vars(args),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
    }, ROOT / "models" / "sketchnet32.pt")
    print(f"saved models/sketchnet32.pt in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
