"""A small U-Net that segments physical damage (cracks, scratches, flakes, dust, stains).

About 1.4 M parameters, trained in minutes on a laptop with train_detector.py on
synthetic damage (restore/damage.py). The dilated bottleneck gives a receptive
field of about 200 px, so the network sees enough context to tell a crack
network from, say, a busy dress pattern, which a pixel-local filter cannot.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def _block(cin: int, cout: int, dilation: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=dilation, dilation=dilation, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True),
        nn.Conv2d(cout, cout, 3, padding=dilation * 2 if dilation > 1 else 1, dilation=dilation * 2 if dilation > 1 else 1,
                  bias=False), nn.BatchNorm2d(cout), nn.ReLU(True),
    )


class DamageUNet(nn.Module):
    def __init__(self, channels: tuple[int, ...] = (16, 32, 64, 128), in_ch: int = 3):
        super().__init__()
        self.channels = tuple(channels)
        self.enc = nn.ModuleList()
        c_prev = in_ch
        for c in channels:
            self.enc.append(_block(c_prev, c))
            c_prev = c
        self.bottleneck = _block(c_prev, c_prev, dilation=2)  # at 1/16 resolution, dilations 2 and 4
        self.dec = nn.ModuleList()
        for c in reversed(channels):
            self.dec.append(_block(c_prev + c, c))
            c_prev = c
        self.head = nn.Conv2d(c_prev, 1, 1)

    @property
    def multiple(self) -> int:
        return 2 ** len(self.channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for block in self.enc:
            x = block(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.bottleneck(x)
        for block, skip in zip(self.dec, reversed(skips)):
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = block(torch.cat([x, skip], 1))
        return self.head(x)  # logits


def to_input(img_bgr: np.ndarray) -> torch.Tensor:
    """BGR uint8 -> normalized RGB tensor [1,3,H,W] (same as in training)."""
    rgb = img_bgr[..., ::-1].astype(np.float32) / 255.0 - 0.5
    return torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)[None]


@torch.inference_mode()
def predict_damage(net: DamageUNet, img_bgr: np.ndarray, device: str, max_side: int = 1024) -> np.ndarray:
    """Damage probability map (float32, same size as the input)."""
    import cv2

    h, w = img_bgr.shape[:2]
    s = min(1.0, max_side / max(h, w))
    work = cv2.resize(img_bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img_bgr
    x = to_input(work).to(device)
    hh, ww = x.shape[2:]
    m, b = net.multiple, 32  # pad every side (a border on one side only shows up as a false line)
    ph, pw = b + (m - (hh + 2 * b) % m) % m, b + (m - (ww + 2 * b) % m) % m
    x = F.pad(x, (b, pw, b, ph), mode="reflect")
    prob = torch.sigmoid(net(x))[0, 0, b:b + hh, b:b + ww].float().cpu().numpy()
    if s < 1:
        prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
    return prob
