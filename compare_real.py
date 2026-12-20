"""Side-by-side detector comparison on real old photos (no ground truth needed).

    python compare_real.py data/real -o results/real

For every photo, runs the pipeline once with each damage detector and writes
compare_<name>.jpg:   input | morphology mask | learned mask | restored (morphology) | restored (learned)
plus the restored images and run reports, so you can show real-world results in the report.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from restore import Pipeline, load_config
from restore.utils import imread, imwrite, list_images


def overlay(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = img.copy()
    m = mask > 0
    out[m] = (0.35 * out[m] + 0.65 * np.array([40, 40, 255])).astype(np.uint8)
    return out


def label(img: np.ndarray, text: str) -> np.ndarray:
    bar = np.full((max(28, img.shape[0] // 22), img.shape[1], 3), 255, np.uint8)
    scale = bar.shape[0] / 40
    cv2.putText(bar, text, (8, int(bar.shape[0] * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, scale, (25, 25, 25),
                max(1, int(scale * 2)), cv2.LINE_AA)
    return np.vstack([bar, img])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", nargs="?", default="data/real")
    ap.add_argument("-o", "--out", default="results/real")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="extra config overrides")
    ap.add_argument("--width", type=int, default=2400, help="width of the comparison figure (px)")
    args = ap.parse_args()

    out_dir = Path(args.out)
    cfg = load_config(overrides=args.set)
    pipes = {m: Pipeline(cfg, {"stages.scratch.method": m}) for m in ("morphology", "learned")}

    for path in list_images(args.input):
        img = imread(path)
        res = {}
        for m, pipe in pipes.items():
            restored, report, inter = pipe.run(img)
            res[m] = (restored, inter["mask"], report)
            imwrite(out_dir / f"{path.stem}_{m}.png", restored)
            (out_dir / f"{path.stem}_{m}_report.json").write_text(json.dumps(report.to_dict(), indent=2, default=str))
            det = report.stages[0]
            print(f"{path.name:30s} {m:10s} detector={det.method:26s} coverage={det.details.get('coverage', 0):.2%} "
                  f"total={report.total_ms / 1000:.1f}s")
        h, w = img.shape[:2]
        tiles = [label(img, "input"),
                 label(overlay(img, res["morphology"][1]), "morphology mask"),
                 label(overlay(img, res["learned"][1]), "learned mask"),
                 label(cv2.resize(res["morphology"][0], (w, h), interpolation=cv2.INTER_AREA), "restored: morphology"),
                 label(cv2.resize(res["learned"][0], (w, h), interpolation=cv2.INTER_AREA), "restored: learned")]
        sheet = np.hstack(tiles)
        s = args.width / sheet.shape[1]
        imwrite(out_dir / f"compare_{path.stem}.jpg", cv2.resize(sheet, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
