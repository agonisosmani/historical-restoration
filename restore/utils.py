"""Image I/O, device selection and tensor helpers."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

# Some PyTorch ops are not implemented on Apple's MPS backend yet; fall back to CPU for those.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np

try:  # silence OpenCV's informational DNN warnings (YuNet)
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except AttributeError:
    pass

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


# ----------------------------------------------------------------------------- I/O
def imread(path: str | Path) -> np.ndarray:
    """Read any image as 8-bit BGR (handles gray, alpha, 16-bit and non-ASCII paths)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"could not read image: {path}")
    return to_bgr8(img)


def imwrite(path: str | Path, img: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if not ok:
        raise ValueError(f"could not encode image for {path}")
    buf.tofile(str(path))


def to_bgr8(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint16:
        img = (img / 257.0).round().astype(np.uint8)
    elif img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:  # composite alpha on white
        alpha = img[..., 3:4].astype(np.float32) / 255.0
        rgb = img[..., :3].astype(np.float32)
        return (rgb * alpha + 255.0 * (1 - alpha)).round().astype(np.uint8)
    return img


def list_images(path: str | Path) -> list[Path]:
    path = Path(path)
    if path.is_file():
        return [path]
    return sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def resize_max_side(img: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return img, 1.0
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA), s


# ----------------------------------------------------------------------------- torch
def torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None


def get_device(pref: str = "auto") -> str:
    if not torch_available():
        return "cpu"
    import torch

    if pref == "auto":
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    return pref


def bgr_to_tensor(img: np.ndarray, device: str):
    import torch

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).contiguous().to(device)


def tensor_to_bgr(t) -> np.ndarray:
    arr = t.detach().clamp(0, 1)[0].permute(1, 2, 0).float().cpu().numpy()
    return cv2.cvtColor((arr * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)


def tiled_forward(fn, x, scale: int, tile: int = 384, pad: int = 16):
    """Run fn on overlapping tiles so large images fit in memory. x: [1,C,H,W]."""
    _, _, h, w = x.shape
    if tile <= 0 or (h <= tile and w <= tile):
        return fn(x)
    out = None
    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
            py0, px0 = max(y0 - pad, 0), max(x0 - pad, 0)
            py1, px1 = min(y1 + pad, h), min(x1 + pad, w)
            res = fn(x[:, :, py0:py1, px0:px1])
            if out is None:
                out = x.new_zeros(1, res.shape[1], h * scale, w * scale)
            oy, ox = (y0 - py0) * scale, (x0 - px0) * scale
            out[:, :, y0 * scale:y1 * scale, x0 * scale:x1 * scale] = \
                res[:, :, oy:oy + (y1 - y0) * scale, ox:ox + (x1 - x0) * scale]
    return out


def count_params(module) -> int:
    return int(sum(p.numel() for p in module.parameters()))
