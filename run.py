"""Restore one image or a folder of images.

    python run.py old_photo.jpg
    python run.py data/real -o results/real --set stages.colorize.mode=on
    python run.py photo.jpg --mask damage.png          # use your own damage mask
    python run.py photo.jpg --save-intermediates       # image after every stage

For every image writes <name>_restored.png, <name>_mask.png and <name>_report.json,
and prints which stages ran, why, how long they took and how many parameters they used.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from restore import Pipeline, load_config
from restore.utils import imread, imwrite, list_images


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="image file or folder")
    ap.add_argument("-o", "--out", default="results/run")
    ap.add_argument("-c", "--config", default=None, help="YAML config (default: configs/default.yaml)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override config values, e.g. stages.sr.scale=4 'stages.*.mode=on'")
    ap.add_argument("--mask", help="damage mask image (white = damaged); skips scratch detection")
    ap.add_argument("--save-intermediates", action="store_true")
    ap.add_argument("-q", "--quiet", action="store_true")
    args = ap.parse_args()

    pipe = Pipeline(load_config(args.config, args.set))
    mask = imread(args.mask)[..., 0] if args.mask else None
    out_dir = Path(args.out)

    for path in list_images(args.input):
        img = imread(path)
        restored, report, inter = pipe.run(img, mask=mask, keep_intermediates=args.save_intermediates)
        imwrite(out_dir / f"{path.stem}_restored.png", restored)
        imwrite(out_dir / f"{path.stem}_mask.png", inter["mask"])
        (out_dir / f"{path.stem}_report.json").write_text(json.dumps(report.to_dict(), indent=2, default=str))
        if args.save_intermediates:
            for i, (stage, im) in enumerate(inter.items()):
                if stage != "mask":
                    imwrite(out_dir / "stages" / path.stem / f"{i}_{stage}.png", im)
        if not args.quiet:
            print(f"\n## {path.name}  {img.shape[1]}x{img.shape[0]} -> {restored.shape[1]}x{restored.shape[0]}  "
                  f"(device {report.device})")
            print(report.table())
    print(f"\nwrote results to {out_dir}")


if __name__ == "__main__":
    main()
