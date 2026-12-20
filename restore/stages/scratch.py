"""Stage 1: damage detection. Two detectors:

  detect_learned     a 1.2 M-parameter U-Net trained on synthetic damage (train_detector.py);
                     sees ~200 px of context, so it handles crack networks and ignores busy
                     textures. Used automatically once weights/damage_unet.pth exists.
  detect_scratches   classical morphology, below (no training, no weights).

Morphological detector (no training).

Scratches on old prints are thin structures that are much brighter (missing
emulsion) or darker (dirt, cracks) than their surroundings. Top-hat / black-hat
filtering with a kernel wider than a scratch isolates exactly such thin structures.
Connected components are then kept only if they look like scratches (long and
thin) or dust (small, compact, high contrast).

Known limitation: real thin details (hair, wires, window frames) can look like
scratches, and a crack network that connects into one big component is rejected
by the shape filter. The learned detector addresses both.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage


def detect_scratches(img: np.ndarray, cfg: dict, noise_sigma: float = 0.0) -> tuple[np.ndarray, dict]:
    """Returns (raw detection mask uint8 0/255, stats). The pipeline dilates it before inpainting."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    short = min(gray.shape)
    k = max(7, int(round(short * cfg["kernel_frac"])) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    g = cv2.GaussianBlur(gray, (3, 3), 0)  # suppress single-pixel grain, keep 1-3 px scratches
    tophat = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, se)
    blackhat = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, se)
    resp = np.maximum(tophat, blackhat).astype(np.float32)

    thr = max(cfg["min_response"], float(resp.mean() + cfg["k_sigma"] * resp.std()), 3.0 * noise_sigma)
    cand = (resp > thr).astype(np.uint8)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    empty = {"n_scratches": 0, "n_dust": 0, "coverage": 0.0, "max_width": 0.0, "threshold": thr, "kernel": k}
    if n <= 1:
        return np.zeros_like(gray), empty

    peaks = np.asarray(ndimage.maximum(resp, labels, index=np.arange(n)))
    w, h, area = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT], stats[:, cv2.CC_STAT_AREA]
    length = np.hypot(w, h)
    elongation = length ** 2 / np.maximum(area, 1)
    not_huge = area <= cfg["max_area_frac"] * gray.size

    is_scratch = (length >= cfg["min_length_frac"] * short) & (elongation >= cfg["min_elongation"]) & not_huge
    is_dust = (area <= cfg["dust_max_area"]) & (peaks >= cfg["dust_min_response"]) & ~is_scratch
    is_scratch[0] = is_dust[0] = False  # background label

    keep = is_scratch | is_dust
    mask = keep[labels].astype(np.uint8) * 255

    max_width = 0.0
    if mask.any():
        max_width = float(2.0 * cv2.distanceTransform(mask, cv2.DIST_L2, 3).max())
    return mask, {
        "n_scratches": int(is_scratch.sum()),
        "n_dust": int(is_dust.sum()),
        "coverage": float((mask > 0).mean()),
        "max_width": max_width,
        "threshold": round(thr, 2),
        "kernel": k,
    }


def detect_learned(img: np.ndarray, cfg: dict, device: str) -> tuple[np.ndarray, dict, int]:
    """Learned detector. Returns (raw detection mask uint8 0/255, stats, n_params)."""
    from ..damage_net import predict_damage
    from ..models import load_damage_net

    net, n_params, tuned_thr = load_damage_net(device)
    thr = cfg.get("learned_threshold") or tuned_thr
    prob = predict_damage(net, img, device, cfg.get("learned_max_side", 1024))
    mask = (prob > thr).astype(np.uint8)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    small = stats[:, cv2.CC_STAT_AREA] < cfg.get("learned_min_area", 6)
    small[0] = False
    mask[small[labels]] = 0
    mask *= 255

    max_width = float(2.0 * cv2.distanceTransform(mask, cv2.DIST_L2, 3).max()) if mask.any() else 0.0
    return mask, {
        "n_regions": int(n - 1 - small[1:].sum()),
        "coverage": float((mask > 0).mean()),
        "max_width": max_width,
        "threshold": round(float(thr), 3),
    }, n_params
