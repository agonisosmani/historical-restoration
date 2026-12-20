"""Quantitative evaluation: quality, speed and size for every variant in configs/ablations.yaml.

Synthetic set (has ground truth):
    python evaluate.py --data data/synthetic -o results/eval
    python evaluate.py --data data/synthetic --variants adaptive classical_only --iqa lpips

Real old photos (no ground truth, no-reference metrics only; needs pyiqa):
    python evaluate.py --real data/real -o results/eval_real --iqa niqe musiq

Always computed: PSNR, SSIM (synthetic), runtime per stage, active parameters, and
scratch-detector precision / recall / F1 against the true damage masks.
--iqa adds pyiqa metrics (lpips, dists = full-reference; niqe, brisque, musiq = no-reference).
pyiqa downloads each metric's weights the first time it is used.

Writes per_image.csv, summary.csv and the restored images (for make_figures.py).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from tqdm import tqdm

from restore import Pipeline, load_config
from restore.config import ROOT, STAGE_ORDER
from restore.utils import imread, imwrite, list_images

FULL_REF = {"lpips", "dists"}


def load_variants(path: Path, names: list[str] | None) -> dict:
    variants = yaml.safe_load(path.read_text())["variants"]
    if names:
        missing = [n for n in names if n not in variants]
        if missing:
            raise SystemExit(f"unknown variants {missing}; available: {list(variants)}")
        variants = {n: variants[n] for n in names}
    return variants


def scratch_scores(pred: np.ndarray, gt: np.ndarray) -> dict:
    """Pixel precision / recall / F1 with 1 px tolerance (thin structures)."""
    k = np.ones((3, 3), np.uint8)
    pred, gt = pred > 0, gt > 0
    if not gt.any() and not pred.any():
        return {}
    p = (pred & cv2.dilate(gt.astype(np.uint8), k).astype(bool)).sum() / max(pred.sum(), 1)
    r = (gt & cv2.dilate(pred.astype(np.uint8), k).astype(bool)).sum() / max(gt.sum(), 1)
    return {"det_precision": p, "det_recall": r, "det_f1": 2 * p * r / max(p + r, 1e-9)}


class IQA:
    def __init__(self, names: list[str], device: str = "cpu"):
        self.metrics = {}
        if not names:
            return
        try:
            import pyiqa
        except ImportError:
            print("pyiqa is not installed: skipping", names)
            return
        for n in names:
            self.metrics[n] = pyiqa.create_metric(n, device=device)

    def __call__(self, out: np.ndarray, gt: np.ndarray | None) -> dict:
        import torch

        res = {}
        to_t = lambda im: torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None].float() / 255
        for n, m in self.metrics.items():
            with torch.no_grad():
                if n in FULL_REF:
                    if gt is not None:
                        res[n] = float(m(to_t(out), to_t(gt)))
                else:
                    res[n] = float(m(to_t(out)))
        return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="synthetic set made by degrade.py (input/, gt/, mask/)")
    ap.add_argument("--real", help="folder of real old photos (no ground truth)")
    ap.add_argument("-o", "--out", default="results/eval")
    ap.add_argument("--ablations", default=str(ROOT / "configs" / "ablations.yaml"))
    ap.add_argument("--variants", nargs="*", help="subset of variants to run (default: all)")
    ap.add_argument("--iqa", nargs="*", default=[], help="pyiqa metrics, e.g. lpips niqe musiq")
    ap.add_argument("--iqa-device", default="cpu")
    ap.add_argument("--limit", type=int, default=0, help="only the first N images")
    ap.add_argument("--no-save", action="store_true", help="do not save restored images")
    args = ap.parse_args()
    if not (args.data or args.real):
        ap.error("give --data (synthetic, with ground truth) or --real")

    src = Path(args.data or args.real)
    inputs = list_images(src / "input" if args.data else src)
    if args.limit:
        inputs = inputs[: args.limit]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    variants = load_variants(Path(args.ablations), args.variants)
    iqa = IQA(args.iqa, args.iqa_device)
    base_cfg = load_config()

    rows = []
    for vname, overrides in variants.items():
        identity = overrides == "identity"
        pipe = None if identity else Pipeline(base_cfg, overrides or None)
        if pipe is not None:  # warm-up: load the networks so timings exclude loading
            pipe.run(imread(inputs[0]))

        for path in tqdm(inputs, desc=vname):
            img = imread(path)
            gt = imread(src / "gt" / path.name) if args.data else None
            row = {"variant": vname, "image": path.stem}

            if identity:
                out = img
                row.update(total_ms=0.0, active_params=0)
            else:
                out, report, inter = pipe.run(img)
                row.update(total_ms=report.total_ms, analysis_ms=report.analysis_ms,
                           active_params=report.active_params)
                for s in report.stages:
                    row[f"ran_{s.name}"] = int(s.ran)
                    row[f"ms_{s.name}"] = s.time_ms
                    if s.method:
                        row[f"method_{s.name}"] = s.method
                mask_path = src / "mask" / path.name
                if args.data and mask_path.exists() and report.stages[0].ran:
                    row.update(scratch_scores(inter.get("detection", inter["mask"]), imread(mask_path)[..., 0]))

            if gt is not None:
                if out.shape[:2] != gt.shape[:2]:
                    out = cv2.resize(out, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_CUBIC)
                row["psnr"] = peak_signal_noise_ratio(gt, out, data_range=255)
                row["ssim"] = structural_similarity(gt, out, data_range=255, channel_axis=2)
            row.update(iqa(out, gt))
            rows.append(row)
            if not args.no_save:
                imwrite(out_dir / vname / f"{path.stem}.png", out)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "per_image.csv", index=False)
    metric_cols = [c for c in ["psnr", "ssim", *args.iqa, "det_f1", "total_ms", "active_params"] if c in df]
    ran_cols = [f"ran_{s}" for s in STAGE_ORDER if f"ran_{s}" in df]
    ms_cols = [c for c in ["analysis_ms", *[f"ms_{s}" for s in STAGE_ORDER]] if c in df]
    summary = df.groupby("variant", sort=False)[metric_cols + ran_cols + ms_cols].mean()
    summary.to_csv(out_dir / "summary.csv")
    (out_dir / "run_info.json").write_text(json.dumps(
        {"source": str(src), "n_images": len(inputs), "variants": variants, "iqa": args.iqa}, indent=2, default=str))

    show = summary[metric_cols].copy()
    if "total_ms" in show:
        show["total_ms"] = show["total_ms"].round(0)
    if "active_params" in show:
        show["active_params"] = (show["active_params"] / 1e6).round(2)
        show = show.rename(columns={"active_params": "active_params_M"})
    print("\n" + show.round(4).to_markdown())
    print(f"\nwrote {out_dir / 'per_image.csv'} and {out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
