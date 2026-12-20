"""Train the learned damage detector on synthetic damage (minutes on an M-series Mac).

    python train_detector.py --images data/div2k/DIV2K_valid_HR --minutes 15
    python train_detector.py --images data/clean --minutes 5          # quick test with few photos

Every training sample is made on the fly: a random crop of a clean photo, aged
(fading, sepia, blur), damaged (cracks, scratches, flakes, dust, hairs, stains)
and scanned (paper texture, grain, JPEG). The mask comes for free, so there is
unlimited labelled data. The last --val-images photos (sorted by name) are held
out for validation and never used for training.

Writes weights/damage_unet.pth (best validation F1) and results/train_detector/log.csv.
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from restore.damage import add_damage, old_photo_look, scan_artifacts
from restore.damage_net import DamageUNet
from restore.utils import get_device, imread, list_images
from restore.weights import WEIGHTS_DIR

CACHE_SIDE = 1024  # photos are first reduced to this long side (typical working resolution)


def make_sample(img: np.ndarray, rng: np.random.Generator, crop: int) -> tuple[np.ndarray, np.ndarray]:
    """One synthetic (damaged image, mask) training pair from a clean photo."""
    h, w = img.shape[:2]
    s_min = max(crop / min(h, w), 0.35)
    s = s_min if s_min >= 1.0 else rng.uniform(s_min, 1.0)  # vary the content scale
    im = cv2.resize(img, (max(crop, math.ceil(w * s)), max(crop, math.ceil(h * s))),
                    interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    y0, x0 = rng.integers(0, im.shape[0] - crop + 1), rng.integers(0, im.shape[1] - crop + 1)
    im = im[y0:y0 + crop, x0:x0 + crop]
    if rng.random() < 0.5:
        im = im[:, ::-1]
    im = np.ascontiguousarray(np.rot90(im, rng.integers(4)))

    x = old_photo_look(im, rng)[0] if rng.random() < 0.9 else im.astype(np.float32)
    level = 0.0 if rng.random() < 0.1 else rng.uniform(0.15, 1.0)
    x, mask, _ = add_damage(x, rng, level=level)
    clean_scan = rng.random() < 0.3  # good modern scans of a print: almost no grain, mild compression
    x, _ = scan_artifacts(x, rng, noise=(0.0, 1.5) if clean_scan else (1.5, 12.0),
                          jpeg=(80, 98) if clean_scan else (45, 95))
    return x, mask


class SyntheticDamage(IterableDataset):
    def __init__(self, paths: list[Path], crop: int, seed: int):
        self.paths, self.crop, self.seed = [str(p) for p in paths], crop, seed
        self._cache: dict[int, np.ndarray] = {}

    def _image(self, i: int) -> np.ndarray:
        if i not in self._cache:
            img = imread(self.paths[i])
            s = min(1.0, CACHE_SIDE / max(img.shape[:2]))
            self._cache[i] = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
        return self._cache[i]

    def __iter__(self):
        info = get_worker_info()
        rng = np.random.default_rng(self.seed + (info.id if info else 0) * 9973 + int(time.time()))
        while True:
            x, m = make_sample(self._image(int(rng.integers(len(self.paths)))), rng, self.crop)
            rgb = x[..., ::-1].astype(np.float32) / 255.0 - 0.5
            yield (torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1),
                   torch.from_numpy((m > 0).astype(np.float32))[None])


def dice_bce(logits: torch.Tensor, target: torch.Tensor, pos_weight: float) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=torch.tensor(pos_weight, device=logits.device))
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)
    return bce + dice.mean()


def f1_tolerant(prob: np.ndarray, gt: np.ndarray, thr: float) -> tuple[float, float, float]:
    """Pixel precision / recall / F1 with 1 px tolerance, pooled over the batch."""
    k = np.ones((3, 3), np.uint8)
    tp_p = tp_r = n_p = n_g = 0
    for pr, g in zip(prob > thr, gt > 0.5):
        n_p += pr.sum()
        n_g += g.sum()
        tp_p += (pr & cv2.dilate(g.astype(np.uint8), k).astype(bool)).sum()
        tp_r += (g & cv2.dilate(pr.astype(np.uint8), k).astype(bool)).sum()
    p, r = tp_p / max(n_p, 1), tp_r / max(n_g, 1)
    return p, r, 2 * p * r / max(p + r, 1e-9)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", default="data/div2k/DIV2K_valid_HR", help="folder of clean photos")
    ap.add_argument("--val-images", type=int, default=20, help="last N photos are held out")
    ap.add_argument("--minutes", type=float, default=15, help="training time budget")
    ap.add_argument("--iters", type=int, default=20000, help="upper bound on iterations")
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--pos-weight", type=float, default=2.0)
    ap.add_argument("--channels", type=int, nargs="+", default=[16, 32, 64, 128])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-every", type=int, default=400)
    ap.add_argument("--out", default=str(WEIGHTS_DIR / "damage_unet.pth"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    paths = list_images(args.images)
    if len(paths) <= args.val_images:
        raise SystemExit(f"need more than {args.val_images} images in {args.images}, found {len(paths)}")
    train_paths, val_paths = paths[:-args.val_images], paths[-args.val_images:]
    print(f"{len(train_paths)} training photos, {len(val_paths)} held out")

    # fixed validation set from held-out photos
    rng = np.random.default_rng(1234)
    val_imgs = [cv2.resize(imread(p), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for p in val_paths]
    vx, vy = [], []
    for i in range(64):
        x, m = make_sample(val_imgs[i % len(val_imgs)], rng, 320)
        vx.append(torch.from_numpy(np.ascontiguousarray(x[..., ::-1].astype(np.float32) / 255 - 0.5)).permute(2, 0, 1))
        vy.append((m > 0).astype(np.float32))
    vx = torch.stack(vx)
    vy = np.stack(vy)

    device = get_device()
    torch.manual_seed(args.seed)
    net = DamageUNet(tuple(args.channels)).to(device)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"DamageUNet {tuple(args.channels)}: {n_params / 1e6:.2f} M parameters, device {device}")
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)

    loader = DataLoader(SyntheticDamage(train_paths, args.crop, args.seed), batch_size=args.batch,
                        num_workers=args.workers, persistent_workers=args.workers > 0,
                        prefetch_factor=4 if args.workers > 0 else None)
    log_dir = Path("results/train_detector")
    log_dir.mkdir(parents=True, exist_ok=True)
    log = csv.writer(open(log_dir / "log.csv", "w", newline=""))
    log.writerow(["iter", "minutes", "loss", "val_precision", "val_recall", "val_f1", "threshold"])

    budget = args.minutes * 60
    t0 = time.time()
    best_f1, running = -1.0, []
    it = 0
    for x, y in loader:
        elapsed = time.time() - t0
        progress = min(1.0, max(elapsed / budget, it / args.iters))
        if progress >= 1.0:
            break
        for g in opt.param_groups:  # warm-up, then cosine decay over the time budget
            g["lr"] = args.lr * min(1.0, (it + 1) / 200) * 0.5 * (1 + math.cos(math.pi * progress))
        net.train()
        loss = dice_bce(net(x.to(device)), y.to(device), args.pos_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        running.append(loss.item())
        it += 1
        if it % 100 == 0:
            print(f"iter {it:5d}  {elapsed / 60:5.1f} min  loss {np.mean(running[-100:]):.4f}  "
                  f"{it / elapsed:.1f} it/s", flush=True)
        if it % args.val_every == 0:
            net.eval()
            with torch.inference_mode():
                prob = torch.cat([torch.sigmoid(net(vx[i:i + 16].to(device))).cpu()
                                  for i in range(0, len(vx), 16)])[:, 0].numpy()
            scores = {thr: f1_tolerant(prob, vy, thr) for thr in (0.3, 0.4, 0.5, 0.6, 0.7)}
            thr, (p, r, f1) = max(scores.items(), key=lambda kv: kv[1][2])
            log.writerow([it, round(elapsed / 60, 2), round(float(np.mean(running[-100:])), 4),
                          round(p, 4), round(r, 4), round(f1, 4), thr])
            tag = ""
            if f1 > best_f1:
                best_f1 = f1
                torch.save({"state_dict": net.state_dict(), "channels": list(args.channels), "threshold": float(thr),
                            "val_f1": round(float(f1), 4), "val_precision": round(float(p), 4),
                            "val_recall": round(float(r), 4),
                            "iters": it, "train_photos": len(train_paths)}, args.out)
                tag = "  (saved)"
            print(f"  val  P {p:.3f}  R {r:.3f}  F1 {f1:.3f}  @thr {thr}{tag}", flush=True)
    print(f"done: {it} iterations in {(time.time() - t0) / 60:.1f} min, best val F1 {best_f1:.3f} -> {args.out}")


if __name__ == "__main__":
    main()
