"""Stage 4: tone correction for fading and yellowing (classical).

1. colour cast: monochrome photos are neutralised (sepia / yellowing removed);
   colour photos get a partial gray-world white balance in LAB.
2. contrast: fading compresses the tonal range towards a mid level, roughly
   x' = a*x + (1-a)*m. We undo it by expanding L around its mean with a gain
   capped at `max_gain`. Stretching every photo to full black-to-white instead
   wrecks low-key images (night, moon, dark interiors) that never spanned the range.
3. optional gentle CLAHE (off by default; it amplifies grain and texture).
"""
from __future__ import annotations

import cv2
import numpy as np


def correct_tone(img: np.ndarray, cfg: dict, is_monochrome: bool) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]

    if is_monochrome and cfg["desaturate_mono"]:
        A[:] = 128.0
        B[:] = 128.0
    elif cfg["white_balance"] > 0:
        # Estimate the cast from the least saturated pixels only (walls, sky, whites should be
        # neutral). Plain gray-world uses all pixels and wrongly removes a dominant real colour.
        chroma = np.hypot(A - 128.0, B - 128.0)
        neutral = chroma <= np.percentile(chroma, cfg.get("neutral_percentile", 30))
        A -= cfg["white_balance"] * (A[neutral].mean() - 128.0)
        B -= cfg["white_balance"] * (B[neutral].mean() - 128.0)

    lo, hi = np.percentile(L, cfg["stretch_percentiles"])
    if hi - lo > 10:
        gain = min(255.0 / (hi - lo), float(cfg["max_gain"]))
        mean = float(L.mean())
        new_lo, new_hi = mean + (lo - mean) * gain, mean + (hi - mean) * gain
        shift = max(0.0, -new_lo) - max(0.0, new_hi - 255.0)  # slide back inside 0..255
        L[:] = np.clip(mean + (L - mean) * gain + shift, 0, 255)
        if not is_monochrome and cfg.get("chroma_gain", True):
            # fading pulls colours towards gray by the same factor: restore saturation too
            A[:] = 128.0 + (A - 128.0) * gain
            B[:] = 128.0 + (B - 128.0) * gain

    lab = np.clip(lab, 0, 255).astype(np.uint8)
    if cfg["clahe_clip"] > 0:
        t = int(cfg["clahe_tiles"])
        clahe = cv2.createCLAHE(clipLimit=float(cfg["clahe_clip"]), tileGridSize=(t, t))
        lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
