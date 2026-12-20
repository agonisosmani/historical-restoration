"""Stage 3: grain / noise removal with non-local means, strength set by the analyzer."""
from __future__ import annotations

import cv2
import numpy as np


def nlm_strength(noise_sigma: float, cfg: dict) -> float:
    return float(np.clip(cfg["h_factor"] * noise_sigma, cfg["h_min"], cfg["h_max"]))


def denoise_nlm(img: np.ndarray, h: float) -> np.ndarray:
    # Works in LAB internally: h for luminance, h for colour.
    return cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21)
