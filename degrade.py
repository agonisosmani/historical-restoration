"""Synthetic "old photo" degradation, to get (degraded, clean) pairs for evaluation.

Real historical photos have no clean ground truth, so full-reference metrics
(PSNR / SSIM / LPIPS) need simulated damage. Uses the same damage model the
learned detector is trained on (restore/damage.py), in physical order:

    clean -> [optional B/W] -> blur -> fading + sepia tint                  (old_photo_look)
          -> cracks, flakes, scratches, dust, hairs, stains                 (add_damage)
          -> downscale (small print / low-DPI scan)
          -> paper texture, grain, JPEG                                     (scan_artifacts)

Writes  <out>/input/*.png   degraded images (pipeline input)
        <out>/gt/*.png      clean targets (B/W if the sample was made B/W)
        <out>/mask/*.png    true damage masks (to score the detectors)
        <out>/meta.json     the random parameters used for every image

    python degrade.py --export-samples data/clean                   # 9 bundled test photos
    python degrade.py data/clean -o data/synthetic --seed 0
    python degrade.py data/div2k/DIV2K_valid_HR --last 20 -o data/synthetic_div2k   # photos held out from training
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from restore.damage import add_damage, old_photo_look, scan_artifacts
from restore.utils import imread, imwrite, list_images, resize_max_side

SKIMAGE_SAMPLES = ["astronaut", "camera", "chelsea", "coffee", "rocket", "coins", "page", "moon",
                   "hubble_deep_field"]


def export_samples(out: Path) -> None:
    """Write the photos that ship with scikit-image (no download needed)."""
    from skimage import data

    out.mkdir(parents=True, exist_ok=True)
    for name in SKIMAGE_SAMPLES:
        try:
            im = getattr(data, name)()
        except Exception as exc:  # some samples need an extra download; skip them
            print(f"skip {name}: {exc}")
            continue
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR) if im.ndim == 2 else cv2.cvtColor(im[..., :3], cv2.COLOR_RGB2BGR)
        imwrite(out / f"{name}.png", im)
        print(f"wrote {out / name}.png {im.shape[1]}x{im.shape[0]}")


def degrade(img: np.ndarray, rng: np.random.Generator, args) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    gt, _ = resize_max_side(img, args.max_side)
    x, p = old_photo_look(gt, rng, gray_prob=args.gray_prob)
    if p["gray"]:
        gt = cv2.cvtColor(cv2.cvtColor(gt, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)

    x, mask, pd = add_damage(x, rng, level=rng.uniform(*args.damage))
    p.update(pd)

    p["downscale"] = args.downscale
    if args.downscale > 1:
        h, w = gt.shape[:2]
        size = (w // args.downscale, h // args.downscale)
        x = cv2.resize(x, size, interpolation=cv2.INTER_AREA)
        mask = (cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.25 * 255)
        mask = mask.astype(np.uint8) * 255
        gt = gt[: size[1] * args.downscale, : size[0] * args.downscale]  # keep sizes exact multiples

    degraded, ps = scan_artifacts(x, rng, noise=tuple(args.noise))
    p.update(ps)
    return degraded, gt, mask, p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clean", nargs="?", help="folder of clean images")
    ap.add_argument("-o", "--out", default="data/synthetic")
    ap.add_argument("--export-samples", metavar="DIR", help="write scikit-image's bundled photos to DIR and exit")
    ap.add_argument("--last", type=int, default=0, help="only the last N images (sorted), e.g. the held-out ones")
    ap.add_argument("--max-side", type=int, default=768, help="resize clean images to this long side first")
    ap.add_argument("--downscale", type=int, default=2, choices=[1, 2, 4], help="simulate a small print")
    ap.add_argument("--gray-prob", type=float, default=0.6, help="fraction of samples turned B/W")
    ap.add_argument("--damage", type=float, nargs=2, default=[0.3, 1.0], help="range of damage level (0-1)")
    ap.add_argument("--noise", type=float, nargs=2, default=[3.0, 12.0])
    ap.add_argument("--copies", type=int, default=1, help="degraded versions per clean image")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.export_samples:
        export_samples(Path(args.export_samples))
        return
    if not args.clean:
        ap.error("give a folder of clean images (or --export-samples DIR)")

    out = Path(args.out)
    rng = np.random.default_rng(args.seed)
    paths = list_images(args.clean)
    if args.last:
        paths = paths[-args.last:]
    meta = {}
    for path in tqdm(paths, desc="degrading"):
        img = imread(path)
        for c in range(args.copies):
            name = path.stem if args.copies == 1 else f"{path.stem}_{c}"
            deg, gt, mask, p = degrade(img, rng, args)
            imwrite(out / "input" / f"{name}.png", deg)
            imwrite(out / "gt" / f"{name}.png", gt)
            imwrite(out / "mask" / f"{name}.png", mask)
            meta[name] = p
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {len(meta)} samples to {out}")


if __name__ == "__main__":
    main()
