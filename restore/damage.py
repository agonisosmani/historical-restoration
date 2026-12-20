"""Synthetic damage for old photographs, used to train and to evaluate the damage detector.

Real damaged photos have no pixel labels, but synthetic damage comes with an exact
mask for free. The closer the simulation is to real damage, the better a detector
trained on it transfers. Damage types (all of them end up in the mask):

  crack networks   branching, jagged cracks with flaked-off emulsion (bright paper
                   showing through) and a thin shadow along one edge
  flakes           isolated patches of lost emulsion
  scratches        long thin film scratches and curved print scratches
  dust, hairs      specks and short dark curly fibres from scanning
  stains           small opaque brown / orange spots

Negatives (NOT in the mask), so the detector learns to ignore them: textured
photo-paper patterns, film grain, JPEG artifacts, fading, sepia, blur.
The scan step blurs and resamples the damage too: real cracks have soft edges.

    old = old_photo_look(img, rng)                  # fading, sepia, blur (whole image)
    damaged, mask = add_damage(old, rng)            # physical damage + its mask
    final = scan_artifacts(damaged, rng)            # scan blur, exposure, paper texture, grain, JPEG
"""
from __future__ import annotations

import cv2
import numpy as np


# ----------------------------------------------------------------------------- helpers
def _paper_bgr(rng: np.random.Generator) -> np.ndarray:
    """Colour of exposed paper: white to cream."""
    v = rng.uniform(205, 252)
    return np.array([v * rng.uniform(0.86, 0.97), v * rng.uniform(0.94, 1.0), v], np.float32)


def _blob(cx: float, cy: float, r: float, rng: np.random.Generator, n: int = 9) -> np.ndarray:
    """Irregular polygon around (cx, cy) with mean radius r."""
    ang = np.sort(rng.uniform(0, 2 * np.pi, n))
    rad = r * rng.uniform(0.45, 1.25, n)
    return np.stack([cx + rad * np.cos(ang), cy + rad * np.sin(ang)], 1).round().astype(np.int32)


def _composite(img: np.ndarray, alpha: np.ndarray, color) -> np.ndarray:
    a = alpha[..., None]
    return img * (1 - a) + np.asarray(color, np.float32) * a


# ----------------------------------------------------------------------------- damage layers
def crack_network(h: int, w: int, rng: np.random.Generator, width_scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Branching crack network. Returns (hairline layer, chip layer), uint8 coverage (255 = full).

    Matches what cracked prints look like: mostly 1-3 px hairlines whose visibility
    varies along their length (faint in places), with small chips of emulsion
    flaked off along them (elongated along the crack), sometimes widening into
    bigger flakes. Smooth creases (folds) and jagged craquelure are both sampled.
    """
    lines = np.zeros((h, w), np.uint8)
    chips = np.zeros((h, w), np.uint8)
    jag = rng.choice([0.06, 0.15, 0.3])                    # crease ... craquelure
    chip_rate = rng.uniform(0.03, 0.35)                     # how flaky this network is
    stack = []
    for _ in range(int(rng.integers(1, 4))):
        if rng.random() < 0.6:  # start on the border, heading inwards
            side = rng.integers(4)
            x, y = [(rng.uniform(0, w), 0), (w - 1, rng.uniform(0, h)), (rng.uniform(0, w), h - 1),
                    (0, rng.uniform(0, h))][side]
            theta = [np.pi / 2, np.pi, -np.pi / 2, 0][side] + rng.normal(0, 0.5)
        else:
            x, y, theta = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(0, 2 * np.pi)
        width = float(np.clip(rng.lognormal(np.log(1.4), 0.45), 1.0, 5.0)) * width_scale
        stack.append((x, y, theta, width, rng.uniform(0.4, 1.5) * max(h, w), 0))

    n_segments = 0
    while stack and n_segments < 60:
        x, y, theta, width, length, depth = stack.pop()
        n_segments += 1
        heading = theta
        vis = rng.uniform(0.35, 1.0)                          # visibility of the hairline, drifts along it
        while length > 0:
            step = rng.uniform(3, 7)
            theta += rng.normal(0, jag)
            theta += 0.12 * (heading - theta)
            nx, ny = x + step * np.cos(theta), y + step * np.sin(theta)
            vis = float(np.clip(vis + rng.normal(0, 0.08), 0.25, 1.0))
            t = max(1, int(round(width * rng.uniform(0.6, 1.3))))
            cv2.line(lines, (int(x), int(y)), (int(nx), int(ny)), int(255 * vis), t, cv2.LINE_AA)
            if rng.random() < chip_rate:  # a chip of emulsion lost along the crack
                cl, cw = rng.uniform(2, 9) * width_scale, rng.uniform(1, 3.5) * width_scale
                ang = np.degrees(theta) + rng.normal(0, 12)
                cv2.ellipse(chips, (int(nx), int(ny)), (max(1, int(cl)), max(1, int(cw))), ang, 0, 360, 255, -1,
                            cv2.LINE_AA)
            if rng.random() < 0.012 * chip_rate / 0.2:      # occasionally a bigger flake
                cv2.fillPoly(chips, [_blob(nx, ny, width * rng.uniform(2, 6), rng)], 255, cv2.LINE_AA)
            if depth < 3 and rng.random() < 0.04:            # branch
                side = rng.choice([-1, 1])
                stack.append((nx, ny, theta + side * rng.uniform(0.4, 1.4), max(1.0, width * rng.uniform(0.4, 0.9)),
                               length * rng.uniform(0.15, 0.6), depth + 1))
            x, y, length = nx, ny, length - step
            if not (-10 <= x <= w + 10 and -10 <= y <= h + 10):
                break
    return lines, chips


def scratch_lines(h: int, w: int, rng: np.random.Generator, n: int, width_scale: float = 1.0) -> np.ndarray:
    layer = np.zeros((h, w), np.uint8)
    for _ in range(n):
        t = max(1, int(round(rng.choice([1, 1, 2, 2, 3]) * width_scale * 0.7)))
        if rng.random() < 0.5:  # film scratch: long, near vertical, slight drift
            x = rng.uniform(0, w)
            ys = np.linspace(rng.uniform(-0.1, 0.3) * h, rng.uniform(0.6, 1.1) * h, 14)
            xs = x + np.cumsum(rng.normal(0, w * 0.003, ys.size))
        else:  # print scratch: curved stroke
            L = rng.uniform(0.1, 0.6) * np.hypot(h, w)
            ang, cx, cy, bend = rng.uniform(0, np.pi), rng.uniform(0, w), rng.uniform(0, h), rng.normal(0, 0.15)
            s = np.linspace(-L / 2, L / 2, 14)
            xs = cx + s * np.cos(ang) - bend * s ** 2 / L * np.sin(ang)
            ys = cy + s * np.sin(ang) + bend * s ** 2 / L * np.cos(ang)
        cv2.polylines(layer, [np.stack([xs, ys], 1).round().astype(np.int32)], False, 255, t, cv2.LINE_AA)
    return layer


def specks(h: int, w: int, rng: np.random.Generator, n: int, max_r: float) -> np.ndarray:
    layer = np.zeros((h, w), np.uint8)
    for _ in range(n):
        r = rng.uniform(0.8, max_r)
        if r < 2.2:
            cv2.circle(layer, (int(rng.uniform(0, w)), int(rng.uniform(0, h))), max(1, int(round(r))), 255, -1,
                       cv2.LINE_AA)
        else:
            cv2.fillPoly(layer, [_blob(rng.uniform(0, w), rng.uniform(0, h), r, rng)], 255, cv2.LINE_AA)
    return layer


def hairs(h: int, w: int, rng: np.random.Generator, n: int) -> np.ndarray:
    layer = np.zeros((h, w), np.uint8)
    for _ in range(n):
        x, y, th = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(0, 2 * np.pi)
        pts = []
        for _ in range(int(rng.integers(8, 30))):
            th += rng.normal(0, 0.35)
            x, y = x + 3 * np.cos(th), y + 3 * np.sin(th)
            pts.append((x, y))
        cv2.polylines(layer, [np.array(pts).round().astype(np.int32)], False, 255, 1, cv2.LINE_AA)
    return layer


# ----------------------------------------------------------------------------- whole-image effects
def old_photo_look(img: np.ndarray, rng: np.random.Generator, gray: bool | None = None,
                   gray_prob: float = 0.6) -> tuple[np.ndarray, dict]:
    """Fading, sepia / yellowing and softness. Returns float32 image and parameters."""
    p = {"gray": bool(rng.random() < gray_prob) if gray is None else gray}
    x = img.astype(np.float32)
    if p["gray"]:
        x = np.repeat(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[..., None], 3, 2).astype(np.float32)
    p["blur_sigma"] = float(rng.uniform(0.3, 1.2))
    x = cv2.GaussianBlur(x, (0, 0), p["blur_sigma"])
    p["fade_alpha"], p["fade_level"] = float(rng.uniform(0.55, 0.9)), float(rng.uniform(110, 170))
    x = x * p["fade_alpha"] + (1 - p["fade_alpha"]) * p["fade_level"]
    p["tint"] = float(rng.uniform(0.4, 0.9) if p["gray"] else rng.uniform(0.15, 0.45))
    y = cv2.cvtColor(np.clip(x, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)[..., None]
    x = (1 - p["tint"]) * x + p["tint"] * np.clip(y * np.array([0.78, 0.93, 1.08], np.float32), 0, 255)
    return x, p


def add_damage(x: np.ndarray, rng: np.random.Generator, level: float | None = None,
               width_scale: float | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """Paint physical damage onto a float32 BGR image. Returns (image, mask uint8 0/255, parameters).

    level 0..1 scales how much damage there is (0 = none); width_scale scales crack widths.
    """
    h, w = x.shape[:2]
    level = float(rng.uniform(0, 1) if level is None else level)
    ws = float(np.clip(rng.lognormal(0.0, 0.35), 0.7, 2.5) if width_scale is None else width_scale)
    p = {"level": round(level, 3), "width_scale": round(ws, 3)}
    mask = np.zeros((h, w), np.float32)
    area = h * w / (512 * 512)  # counts are per 512x512 area

    def paint(layer: np.ndarray, color, opacity=(0.8, 1.0), shadow: bool = False):
        nonlocal x, mask
        a = layer.astype(np.float32) / 255.0 * rng.uniform(*opacity)
        if shadow:  # thin dark edge on one side of a bright crack (relief of the broken emulsion)
            d = int(rng.choice([-1, 1])), int(rng.choice([-1, 1]))
            sh = np.roll(layer, d, axis=(0, 1)).astype(np.float32) / 255.0
            sh = np.clip(sh - layer / 255.0, 0, 1) * rng.uniform(0.3, 0.6)
            x = x * (1 - sh[..., None])
            mask = np.maximum(mask, sh)
        if color is None:  # textured paper inside the damage
            tex = cv2.GaussianBlur(rng.normal(0, 7, (h, w)).astype(np.float32), (0, 0), 1.0)
            color = (_paper_bgr(rng)[None, None, :] + tex[..., None])
        x = x * (1 - a[..., None]) + np.asarray(color, np.float32) * a[..., None]
        mask = np.maximum(mask, a)

    if level > 0.05:
        n_cracks = int(rng.poisson(1.5 * level * max(area, 0.5)))
        p["crack_networks"] = n_cracks
        for _ in range(n_cracks):
            lines, chips = crack_network(h, w, rng, ws)
            bright = rng.random() < 0.75  # paper showing through; else dirt filled the crack
            paint(lines, None if bright else rng.uniform(15, 60), opacity=(0.85, 1.0),
                  shadow=bright and rng.random() < 0.5)
            paint(chips, None, opacity=(0.9, 1.0), shadow=rng.random() < 0.4)
        p["scratches"] = int(rng.poisson(4 * level * area))
        if p["scratches"]:
            bright = rng.random() < 0.7
            paint(scratch_lines(h, w, rng, p["scratches"], ws), rng.uniform(215, 255) if bright else rng.uniform(10, 50),
                  opacity=(0.6, 1.0))
        p["flakes"] = int(rng.poisson(6 * level * area))
        if p["flakes"]:
            paint(specks(h, w, rng, p["flakes"], max_r=6 * ws), None, shadow=rng.random() < 0.5)
        p["dust"] = int(rng.poisson(60 * level * area))
        if p["dust"]:
            paint(specks(h, w, rng, p["dust"], max_r=2.5), rng.uniform(200, 255), opacity=(0.6, 1.0))
            paint(specks(h, w, rng, p["dust"] // 3, max_r=2.0), rng.uniform(10, 50), opacity=(0.6, 1.0))
        p["hairs"] = int(rng.poisson(1.5 * level * area))
        if p["hairs"]:
            paint(hairs(h, w, rng, p["hairs"]), rng.uniform(10, 60), opacity=(0.6, 1.0))
        p["stains"] = int(rng.poisson(0.6 * level * area))
        if p["stains"]:
            stain = np.array([rng.uniform(20, 70), rng.uniform(80, 130), rng.uniform(150, 210)], np.float32)
            paint(specks(h, w, rng, p["stains"], max_r=8 * ws), stain, opacity=(0.7, 1.0))

    return np.clip(x, 0, 255), (mask > 0.22).astype(np.uint8) * 255, p


def paper_texture(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Woven / silk-finish photo paper: a fine periodic pattern (not damage)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    period, ang = rng.uniform(3, 7), rng.uniform(0, np.pi)
    u = xx * np.cos(ang) + yy * np.sin(ang)
    v = -xx * np.sin(ang) + yy * np.cos(ang)
    pattern = np.sin(2 * np.pi * u / period) * np.sin(2 * np.pi * v / (period * rng.uniform(0.8, 1.6)))
    return pattern * rng.uniform(2, 7)


def scan_artifacts(x: np.ndarray, rng: np.random.Generator, texture_prob: float = 0.35,
                   noise: tuple[float, float] = (2.0, 12.0),
                   jpeg: tuple[int, int] = (45, 90)) -> tuple[np.ndarray, dict]:
    """The scan / copy of the damaged print: optics blur, low resolution, exposure, paper
    texture, grain and JPEG. Applies to the damage too, so cracks get soft edges like in
    real scans (a detector trained on sharp synthetic cracks misses every real one).
    Returns uint8 image and parameters."""
    h, w = x.shape[:2]
    p = {"scan_blur": float(rng.uniform(0.0, 1.5))}
    if p["scan_blur"] > 0.2:
        x = cv2.GaussianBlur(x, (0, 0), p["scan_blur"])
    p["resample"] = float(rng.uniform(1.3, 2.5)) if rng.random() < 0.3 else 1.0
    if p["resample"] > 1:  # scanned / photographed at low resolution, viewed larger
        small = cv2.resize(x, (max(8, round(w / p["resample"])), max(8, round(h / p["resample"]))),
                           interpolation=cv2.INTER_AREA)
        x = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    p["paper_texture"] = bool(rng.random() < texture_prob)
    if p["paper_texture"]:
        x = x + paper_texture(h, w, rng)[..., None]
    p["exposure"], p["gamma"] = float(rng.uniform(0.78, 1.08)), float(rng.uniform(0.8, 1.25))
    x = 255.0 * (np.clip(x, 0, 255) / 255.0) ** p["gamma"] * p["exposure"]
    p["noise_sigma"] = float(rng.uniform(*noise))
    n = rng.normal(0, p["noise_sigma"], (h, w)).astype(np.float32)
    grain = cv2.GaussianBlur(rng.normal(0, p["noise_sigma"], (h, w)).astype(np.float32), (0, 0), 0.8)
    lum = x.mean(axis=2, keepdims=True) / 255.0
    x = x + (0.6 * n + 1.2 * grain)[..., None] * (0.5 + lum)
    p["jpeg_quality"] = int(rng.integers(*jpeg))
    _, buf = cv2.imencode(".jpg", np.clip(x, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, p["jpeg_quality"]])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR), p
