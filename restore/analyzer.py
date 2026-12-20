"""Stage 0: degradation analysis.

Cheap, training-free image statistics that decide which stages run. This is what
makes the framework adaptive: a clean, sharp, large colour photo skips almost
everything, while a small scratched sepia print gets the full treatment.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from .stages.face import detect_faces
from .utils import resize_max_side


@dataclass
class Analysis:
    height: int
    width: int
    is_monochrome: bool
    chroma_std: float       # spread of colour (LAB a/b); ~0 for B/W
    color_cast: float       # distance of mean a/b from neutral (sepia, yellowing)
    contrast: float         # 1..99 percentile range of L (0-255); low = faded
    noise_sigma: float      # estimated Gaussian noise / grain level (0-255)
    sharpness: float        # variance of the Laplacian at 512 px; low = blurry
    n_faces: int
    face_boxes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def estimate_noise(gray: np.ndarray, scale: float = 1.5) -> float:
    """Grain / noise level: robust std (MAD) of the band-pass residual in flat regions.

    Pixel-level white-noise estimators (e.g. Immerkaer 1996) badly underestimate
    film grain, which is spatially correlated, and noise that went through JPEG.
    Subtracting a Gaussian-blurred copy keeps structure finer than `scale` px,
    and restricting to the flattest half of the image keeps edges and texture out.
    On our synthetic set this separates degraded inputs (~4-9) from clean images (~0.5-2).
    """
    g = gray.astype(np.float32)
    smooth = cv2.GaussianBlur(g, (0, 0), scale)
    resid = g - smooth
    mag = np.hypot(cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1))
    flat = resid[mag < np.percentile(mag, 50)]
    if flat.size < 100:
        flat = resid.ravel()
    return float(1.4826 * np.median(np.abs(flat - np.median(flat))))


def analyze(img: np.ndarray, cfg: dict) -> Analysis:
    a_cfg = cfg["analyzer"]
    h, w = img.shape[:2]
    small, scale = resize_max_side(img, a_cfg["max_side"])

    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A, B = lab[..., 0], lab[..., 1] - 128.0, lab[..., 2] - 128.0
    chroma_std = float(np.sqrt(A.std() ** 2 + B.std() ** 2))
    color_cast = float(np.hypot(A.mean(), B.mean()))
    lo, hi = np.percentile(L, [1, 99])

    gray_full = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    noise = estimate_noise(gray_full)

    g512, _ = resize_max_side(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), 512)
    sharpness = float(cv2.Laplacian(g512, cv2.CV_64F).var())

    faces = detect_faces(small, a_cfg["face_score"])
    boxes = [[round(v / scale) for v in f["box"]] for f in faces]

    return Analysis(
        height=h, width=w,
        is_monochrome=chroma_std < a_cfg["mono_chroma_std"],
        chroma_std=chroma_std, color_cast=color_cast, contrast=float(hi - lo),
        noise_sigma=noise, sharpness=sharpness, n_faces=len(faces), face_boxes=boxes,
    )
