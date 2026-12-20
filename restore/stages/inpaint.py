"""Stage 2: inpainting of the detected damage.

Telea (fast marching, classical) is near-free and good for thin scratches and dust.
LaMa (Fourier convolutions, learned) handles wide tears and large missing areas.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..models import load_lama
from ..utils import bgr_to_tensor, tensor_to_bgr


def inpaint_telea(img: np.ndarray, mask: np.ndarray, radius: int = 3) -> np.ndarray:
    return cv2.inpaint(img, mask, radius, cv2.INPAINT_TELEA)


def inpaint_lama(img: np.ndarray, mask: np.ndarray, device: str = "cpu", max_side: int = 1024) -> tuple[np.ndarray, int]:
    import torch

    net, n_params = load_lama(device)
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    work, work_mask = img, mask
    if s < 1.0:
        size = (round(w * s), round(h * s))
        work = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        # area-resize then threshold low so thin scratches survive the downscale
        work_mask = (cv2.resize(mask, size, interpolation=cv2.INTER_AREA) > 32).astype(np.uint8) * 255

    x = bgr_to_tensor(work, device)
    m = torch.from_numpy((work_mask > 0).astype(np.float32))[None, None].to(device)
    filled = tensor_to_bgr(net(x, m))  # spandrel pads to a multiple of 8 and crops back
    if s < 1.0:
        filled = cv2.resize(filled, (w, h), interpolation=cv2.INTER_CUBIC)

    # only replace damaged pixels; feather the edge slightly
    alpha = cv2.GaussianBlur((mask > 0).astype(np.float32), (5, 5), 0)
    alpha = np.maximum(alpha, (mask > 0).astype(np.float32))[..., None]
    return (img * (1 - alpha) + filled * alpha).round().astype(np.uint8), n_params
