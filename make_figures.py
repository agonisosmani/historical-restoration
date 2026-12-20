"""Report figures from an evaluate.py run.

    python make_figures.py results/eval                 # -> results/eval/figures/
    python make_figures.py results/eval --images astronaut camera --variants input classical_only adaptive

Produces
    quality_vs_runtime.png   PSNR and SSIM against mean runtime, one dot per variant
    stage_runtime.png        where the time goes: mean ms per stage, stacked
    ablation.png             what each stage contributes (full pipeline minus "no_<stage>")
    grid_<image>.png         visual comparison: input | variants | ground truth
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from restore.config import STAGE_ORDER
from restore.utils import imread

# Validated reference palette (light mode). Categorical slots are used in fixed order.
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NEUTRAL = "#9c9c9c"
POS, NEG = "#257de0", "#ec4647"  # diverging poles (blue / red)

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2,
    "ytick.color": TEXT_2, "text.color": TEXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "axes.axisbelow": True, "savefig.dpi": 200, "savefig.bbox": "tight",
})


# label positions tried in order (offset in points, horizontal alignment, vertical alignment)
_SPOTS = [((7, 3), "left", "bottom"), ((7, -3), "left", "top"), ((-7, 3), "right", "bottom"),
          ((-7, -3), "right", "top"), ((0, 8), "center", "bottom"), ((0, -8), "center", "top"),
          # farther spots, used for crowded dots; these get a thin leader line to their dot
          ((26, 16), "left", "bottom"), ((26, -16), "left", "top"), ((-26, 16), "right", "bottom"),
          ((-26, -16), "right", "top"), ((0, 26), "center", "bottom"), ((0, -26), "center", "top"),
          ((40, 30), "left", "bottom"), ((40, -30), "left", "top"), ((-40, 30), "right", "bottom"),
          ((-40, -30), "right", "top")]


def _place_labels(fig, ax, points, labels, styles) -> None:
    """Put each label beside its own dot, at the first spot that is clear of every other label
    and dot. Labels pushed away from a crowded dot get a thin leader line, so the pairing stays clear."""
    from matplotlib.transforms import Bbox

    fig.canvas.draw()
    to_px = ax.transData.transform
    dots = [to_px(p) for p in points]
    placed = []
    pad = 5 * fig.dpi / 72  # keep labels this far (5 pt) from other dots
    for (x, y), label, style in zip(points, labels, styles):
        me = to_px((x, y))
        others = [d for d in dots if not np.allclose(d, me)]
        for off, ha, va in _SPOTS:
            far = abs(off[0]) > 10 or abs(off[1]) > 10
            line = dict(arrowstyle="-", color=NEUTRAL, lw=0.6, shrinkA=1, shrinkB=4) if far else None
            t = ax.annotate(label, (x, y), xytext=off, textcoords="offset points", ha=ha, va=va,
                            arrowprops=line, **style)
            fig.canvas.draw()
            bb = t.get_window_extent()
            bb_pad = Bbox.from_extents(bb.x0 - pad, bb.y0 - pad, bb.x1 + pad, bb.y1 + pad)
            if not any(bb.overlaps(q) for q in placed) and not any(bb_pad.contains(*d) for d in others):
                break
            t.remove()
        else:  # nothing free: keep the first spot
            off, ha, va = _SPOTS[0]
            t = ax.annotate(label, (x, y), xytext=off, textcoords="offset points", ha=ha, va=va, **style)
        placed.append(t.get_window_extent())


def quality_vs_runtime(summary: pd.DataFrame, out: Path, highlight: str = "adaptive") -> None:
    """Headline variants only; the no_<stage> ablations get their own chart.
    Variants with identical scores (e.g. auto mode picked LaMa everywhere) share one dot."""
    metrics = [m for m in ("psnr", "ssim") if m in summary]
    fig, axes = plt.subplots(1, len(metrics), figsize=(5.2 * len(metrics), 4.2), squeeze=False)
    s = summary[[not v.startswith("no_") for v in summary.index]].copy()
    s["time"] = s["total_ms"].clip(lower=1)  # identity runs in 0 ms; draw it at 1 ms on the log axis
    s["key"] = s[metrics].round(4).astype(str).agg("|".join, axis=1)
    groups = []
    for _, g in s.groupby("key", sort=False):
        names = sorted(g.index, key=lambda n: n != highlight)  # highlight first in the label
        groups.append((" = ".join(names), names[0] == highlight, g.loc[names[0]]))
    for ax, m in zip(axes[0], metrics):
        for _, hot, row in groups:
            ax.scatter(row["time"], row[m], s=90 if hot else 55, color=SERIES[0] if hot else NEUTRAL,
                       edgecolor=SURFACE, linewidth=1.5, zorder=4 if hot else 3)
        ax.set_xscale("log")
        ax.set_xlim(0.6, s["time"].max() * 8)
        _place_labels(fig, ax, [(r["time"], r[m]) for _, _, r in groups], [g[0] for g in groups],
                      [dict(fontsize=8.5, color=TEXT if hot else TEXT_2, fontweight="bold" if hot else "normal")
                       for _, hot, _ in groups])
        ax.set_xlabel("mean runtime per image (ms, log scale; input drawn at 1 ms)")
        ax.set_ylabel(m.upper() + ("  (dB)" if m == "psnr" else ""))
        ax.set_title(f"{m.upper()} vs runtime", loc="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(out / "quality_vs_runtime.png")
    plt.close(fig)


def stage_runtime(per_image: pd.DataFrame, out: Path) -> None:
    cols = [c for c in ["analysis_ms"] + [f"ms_{s}" for s in STAGE_ORDER] if c in per_image]
    if "analysis_ms" not in cols:
        return
    s = per_image.dropna(subset=["analysis_ms"]).groupby("variant", sort=False)[cols].mean()
    s = s.loc[:, s.sum() > 0]
    if s.empty:
        return
    labels = {"analysis_ms": "analyze", **{f"ms_{k}": k for k in STAGE_ORDER}}
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(s) + 1.4))
    left = np.zeros(len(s))
    y = np.arange(len(s))[::-1]
    for i, c in enumerate(s.columns):  # colour follows the stage, in pipeline order
        color = SERIES[(["analysis_ms"] + [f"ms_{k}" for k in STAGE_ORDER]).index(c) % len(SERIES)]
        ax.barh(y, s[c].values, left=left, height=0.62, color=color, edgecolor=SURFACE,
                linewidth=1.5, label=labels[c])
        left += s[c].values
    for yi, total in zip(y, left):
        ax.text(total, yi, f"  {total:.0f} ms", va="center", fontsize=8.5, color=TEXT_2)
    ax.set_yticks(y, s.index)
    ax.set_xlabel("mean time per image (ms)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, left.max() * 1.15)
    ax.set_title("Where the time goes", loc="left", fontsize=11, color=TEXT)
    ax.legend(ncol=min(4, len(s.columns)), frameon=False, fontsize=8.5, loc="upper center",
              bbox_to_anchor=(0.5, -0.18 if len(s) < 6 else -0.1))
    fig.savefig(out / "stage_runtime.png")
    plt.close(fig)


def ablation(summary: pd.DataFrame, out: Path, full: str = "adaptive") -> None:
    abl = [v for v in summary.index if v.startswith("no_")]
    if full not in summary.index or not abl:
        return
    metrics = [m for m in ("psnr", "ssim") if m in summary]
    fig, axes = plt.subplots(1, len(metrics), figsize=(5.2 * len(metrics), 0.45 * len(abl) + 1.6), squeeze=False)
    for ax, m in zip(axes[0], metrics):
        contrib = summary.loc[full, m] - summary.loc[abl, m]  # > 0: the stage helps
        y = np.arange(len(abl))[::-1]
        ax.barh(y, contrib.values, height=0.6, color=[POS if v >= 0 else NEG for v in contrib.values])
        ax.axvline(0, color=TEXT_2, linewidth=1)
        pad = 0.02 * np.abs(contrib.values).max()
        for yi, v in zip(y, contrib.values):
            label = f"{v:+.3f}" if m == "ssim" else f"{v:+.2f}"
            label = "0" if float(label) == 0 else label
            ax.text(v + (pad if v >= 0 else -pad), yi, label,
                    va="center", ha="left" if v >= 0 else "right", fontsize=8.5, color=TEXT_2)
        ax.set_yticks(y, [a.replace("no_", "") for a in abl])
        ax.grid(axis="y", visible=False)
        lim = np.abs(contrib.values).max() * 1.35
        ax.set_xlim(-lim, lim)
        ax.set_xlabel(f"{m.upper()} gained by the stage" + (" (dB)" if m == "psnr" else ""))
        ax.set_title(f"Stage contribution, {m.upper()}", loc="left", fontsize=11, color=TEXT)
    fig.text(0.01, -0.02, f"Each bar: {full} minus the variant without that stage. Blue = the stage helps, "
             "red = it hurts.", fontsize=8.5, color=TEXT_2)
    fig.tight_layout()
    fig.savefig(out / "ablation.png")
    plt.close(fig)


def grids(eval_dir: Path, data_dir: Path | None, images: list[str], variants: list[str], out: Path) -> None:
    for name in images:
        tiles, titles = [], []
        for v in variants:
            p = eval_dir / v / f"{name}.png"
            if p.exists():
                tiles.append(imread(p))
                titles.append(v)
        if data_dir and (data_dir / "gt" / f"{name}.png").exists():
            tiles.append(imread(data_dir / "gt" / f"{name}.png"))
            titles.append("ground truth")
        if not tiles:
            continue
        h, w = tiles[-1].shape[:2]
        tiles = [cv2.resize(t, (w, h), interpolation=cv2.INTER_CUBIC) for t in tiles]
        fig, axes = plt.subplots(1, len(tiles), figsize=(2.6 * len(tiles), 2.6 * h / w + 0.4))
        for ax, t, title in zip(np.atleast_1d(axes), tiles, titles):
            ax.imshow(cv2.cvtColor(t, cv2.COLOR_BGR2RGB))
            ax.set_title(title, fontsize=9, color=TEXT)
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(out / f"grid_{name}.png")
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("eval_dir", nargs="?", default="results/eval")
    ap.add_argument("--images", nargs="*", help="images for comparison grids (default: first 4)")
    ap.add_argument("--variants", nargs="*", default=["input", "classical_only", "adaptive"],
                    help="columns of the comparison grids")
    args = ap.parse_args()

    eval_dir = Path(args.eval_dir)
    out = eval_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(eval_dir / "summary.csv", index_col=0)
    per_image = pd.read_csv(eval_dir / "per_image.csv", dtype={"image": str})

    import json
    info = json.loads((eval_dir / "run_info.json").read_text())
    src = Path(info["source"])
    data_dir = src if (src / "gt").exists() else None

    quality_vs_runtime(summary, out)
    stage_runtime(per_image, out)
    ablation(summary, out)
    images = args.images or list(per_image["image"].drop_duplicates()[:4])
    grids(eval_dir, data_dir, images, args.variants, out)
    print(f"figures written to {out}")


if __name__ == "__main__":
    main()
