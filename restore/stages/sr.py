"""Stage 5: super-resolution.

Learned: Real-ESRGAN general-x4v3, a compact SRVGG network (~1.2M parameters)
trained on synthetic real-world degradations, so it also removes residual noise
and JPEG artifacts. Fallback: Lanczos interpolation.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..models import load_realesrgan
from ..utils import bgr_to_tensor, tensor_to_bgr, tiled_forward


def upscale_lanczos(img: np.ndarray, scale: int) -> np.ndarray:
    h, w = img.shape[:2]
    return cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_LANCZOS4)


def upscale_realesrgan(img: np.ndarray, scale: int, denoise_strength: float, device: str,
                       tile: int = 384) -> tuple[np.ndarray, int]:
    import torch

    net, net_scale, n_params = load_realesrgan(denoise_strength, device)
    x = bgr_to_tensor(img, device)
    with torch.inference_mode():
        out = tiled_forward(net, x, net_scale, tile=tile)
    out = tensor_to_bgr(out)
    if scale != net_scale:
        h, w = img.shape[:2]
        out = cv2.resize(out, (w * scale, h * scale), interpolation=cv2.INTER_AREA)
    return out, n_params
