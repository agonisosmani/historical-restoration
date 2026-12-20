"""Stage 7: automatic colorization (Zhang et al., ECCV 2016).

The network predicts the ab colour channels at 256x256 from the L channel; the
prediction is upsampled and combined with the full-resolution L, so detail is kept.
Colours of historical photos are a plausible guess, not a recovery: say so in the report.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..models import load_colorizer


def colorize(img: np.ndarray, device: str, render_size: int = 256) -> tuple[np.ndarray, int]:
    import torch

    net, n_params = load_colorizer(device)
    h, w = img.shape[:2]
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)  # float input: L in 0..100, ab in about -127..127
    small = cv2.resize(rgb, (render_size, render_size), interpolation=cv2.INTER_AREA)
    l_small = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)[..., 0]

    with torch.inference_mode():
        ab = net(torch.from_numpy(l_small)[None, None].to(device))
    ab = ab[0].permute(1, 2, 0).float().cpu().numpy()
    ab = cv2.resize(ab, (w, h), interpolation=cv2.INTER_LINEAR)

    out = np.concatenate([lab[..., :1], ab], axis=2).astype(np.float32)
    out = np.clip(cv2.cvtColor(out, cv2.COLOR_LAB2RGB), 0, 1)
    return cv2.cvtColor((out * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR), n_params
