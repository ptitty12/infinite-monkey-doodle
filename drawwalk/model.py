"""Sketch classifier: a CIFAR-style ResNet-18 on 32x32 single-channel doodles."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.sc = None
        if stride != 1 or cin != cout:
            self.sc = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)), inplace=True)
        y = self.b2(self.c2(y))
        return F.relu(y + (x if self.sc is None else self.sc(x)), inplace=True)


class SketchNet(nn.Module):
    def __init__(self, n_classes=345, widths=(64, 128, 256, 512), drop=0.2):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, widths[0], 3, 1, 1, bias=False), nn.BatchNorm2d(widths[0]), nn.ReLU(True))
        layers, cin = [], widths[0]
        for i, w in enumerate(widths):
            layers += [Block(cin, w, 1 if i == 0 else 2), Block(w, w, 1)]
            cin = w
        self.layers = nn.Sequential(*layers)
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(cin, n_classes)

    def features(self, x):
        return F.adaptive_avg_pool2d(self.layers(self.stem(x)), 1).flatten(1)

    def forward(self, x):
        return self.fc(self.drop(self.features(x)))


def to_input(u8: torch.Tensor) -> torch.Tensor:
    """uint8 [B,32,32] (ink=255) -> float [B,1,32,32] in [0,1]."""
    return (u8.float() / 255.0).unsqueeze(1)


def load(path, device="cuda"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = SketchNet(len(ck["classes"]))
    m.load_state_dict(ck["state_dict"])
    m.eval().to(device).to(memory_format=torch.channels_last)
    return m, ck
