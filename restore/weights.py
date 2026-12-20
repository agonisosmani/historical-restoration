"""Registry of pretrained weights used by the learned stages.

Every learned stage is optional: if its file is missing, the pipeline falls back
to a classical method and says so in the run report.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = ROOT / "weights"

# name -> (filename, url, approx size, what it is used for)
WEIGHTS: dict[str, tuple[str, str, str, str]] = {
    "realesr_general": (
        "realesr-general-x4v3.pth",
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
        "5 MB",
        "Super-resolution, compact SRVGG net (strong denoise end)",
    ),
    "realesr_general_wdn": (
        "realesr-general-wdn-x4v3.pth",
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth",
        "5 MB",
        "Super-resolution, compact SRVGG net (weak denoise end)",
    ),
    "lama": (
        "big-lama.pt",
        "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt",
        "200 MB",
        "Inpainting of large damaged regions (LaMa, TorchScript export)",
    ),
    "gfpgan": (
        "GFPGANv1.4.pth",
        "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
        "350 MB",
        "Face enhancement",
    ),
    "yunet": (
        "face_detection_yunet_2023mar.onnx",
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "0.2 MB",
        "Face detection with 5 landmarks (used for face alignment)",
    ),
    "colorizer": (
        "colorization_release_v2-9b330a0b.pth",
        "https://colorizers.s3.us-east-2.amazonaws.com/colorization_release_v2-9b330a0b.pth",
        "130 MB",
        "Automatic colorization (Zhang et al., ECCV 2016)",
    ),
}


def weight_path(name: str) -> Path:
    return WEIGHTS_DIR / WEIGHTS[name][0]


def has_weight(name: str) -> bool:
    p = weight_path(name)
    return p.is_file() and p.stat().st_size > 0
