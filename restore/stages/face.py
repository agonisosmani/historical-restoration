"""Stage 6: face detection (YuNet) and enhancement (GFPGAN v1.4).

Faces are aligned to the FFHQ 512x512 template using 5 landmarks, restored, blended
with the original crop (`strength`, to limit identity drift), and pasted back with
a soft mask. For monochrome photos only the luminance of the restored face is used,
so GFPGAN cannot sneak colour into a B/W picture.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..models import load_gfpgan, load_yunet
from ..weights import has_weight

# 5-point FFHQ template for 512x512 crops (from facexlib): eyes, nose, mouth corners.
TEMPLATE_512 = np.array([[192.98138, 239.94708], [318.90277, 240.1936], [256.63416, 314.01935],
                         [201.26117, 371.41043], [313.08905, 371.15118]], np.float32)


def detect_faces(img: np.ndarray, score: float = 0.6, max_side: int = 1280) -> list[dict]:
    """Returns [{"box": [x, y, w, h], "landmarks": (5,2) array or None, "score": s}]."""
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    work = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img

    faces = []
    if has_weight("yunet"):
        det = load_yunet(score)
        det.setInputSize((work.shape[1], work.shape[0]))
        _, res = det.detect(work)
        for row in (res if res is not None else []):
            faces.append({"box": [float(v) / s for v in row[:4]],
                          "landmarks": row[4:14].reshape(5, 2) / s,
                          "score": float(row[14])})
    else:  # Haar cascade ships with OpenCV: detection only, no landmarks
        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        for (x, y, bw, bh) in cascade.detectMultiScale(gray, 1.1, 5, minSize=(24, 24)):
            faces.append({"box": [x / s, y / s, bw / s, bh / s], "landmarks": None, "score": 1.0})
    return faces


def _order_landmarks(lm: np.ndarray) -> np.ndarray:
    """Make the order match the template whatever the detector's convention:
    eyes left->right in the image, nose, mouth corners left->right."""
    eyes = lm[:2][np.argsort(lm[:2, 0])]
    mouth = lm[3:5][np.argsort(lm[3:5, 0])]
    return np.vstack([eyes, lm[2:3], mouth]).astype(np.float32)


def _restore_crop(net, crop: np.ndarray, device: str) -> np.ndarray:
    import torch

    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(device)
    x = (x - 0.5) / 0.5  # GFPGAN works in [-1, 1]
    with torch.inference_mode():
        out = net(x, return_rgb=False, randomize_noise=False)
        out = out[0] if isinstance(out, (tuple, list)) else out
    out = ((out.clamp(-1, 1) + 1) / 2)[0].permute(1, 2, 0).float().cpu().numpy()
    return cv2.cvtColor((out * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)


def enhance_faces(img: np.ndarray, cfg: dict, device: str, is_monochrome: bool,
                  score: float = 0.6) -> tuple[np.ndarray, int, int]:
    """Returns (image, n_faces_restored, n_params). n_params is 0 when no face was big enough."""
    faces = [f for f in detect_faces(img, score) if f["landmarks"] is not None
             and min(f["box"][2], f["box"][3]) >= cfg["min_face"]]
    faces = sorted(faces, key=lambda f: -f["box"][2] * f["box"][3])[: cfg["max_faces"]]
    if not faces:
        return img, 0, 0
    net, n_params = load_gfpgan(device)
    h, w = img.shape[:2]
    out = img.astype(np.float32)

    for f in faces:
        M, _ = cv2.estimateAffinePartial2D(_order_landmarks(f["landmarks"]), TEMPLATE_512, method=cv2.LMEDS)
        if M is None:
            continue
        crop = cv2.warpAffine(img, M, (512, 512), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(135, 133, 132))
        restored = _restore_crop(net, crop, device)
        a = float(cfg["strength"])
        restored = cv2.addWeighted(restored, a, crop, 1 - a, 0)
        if is_monochrome:  # keep only the restored luminance
            lab_r = cv2.cvtColor(restored, cv2.COLOR_BGR2LAB)
            lab_c = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
            lab_r[..., 1:] = lab_c[..., 1:]
            restored = cv2.cvtColor(lab_r, cv2.COLOR_LAB2BGR)

        # paste back with a soft, eroded mask (same recipe as facexlib)
        M_inv = cv2.invertAffineTransform(M)
        back = cv2.warpAffine(restored, M_inv, (w, h), flags=cv2.INTER_LINEAR)
        mask = cv2.warpAffine(np.ones((512, 512), np.float32), M_inv, (w, h), flags=cv2.INTER_LINEAR)
        mask = cv2.erode(mask, np.ones((2, 2), np.uint8))
        edge = max(int(np.sqrt(mask.sum())) // 20, 1)
        mask = cv2.erode(mask, np.ones((2 * edge, 2 * edge), np.uint8))
        mask = cv2.GaussianBlur(mask, (2 * edge + 1, 2 * edge + 1), 0)[..., None]
        out = mask * back + (1 - mask) * out

    return np.clip(out, 0, 255).round().astype(np.uint8), len(faces), n_params
