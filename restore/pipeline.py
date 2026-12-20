"""The adaptive multi-stage restoration pipeline.

    Stage 0  analyze      image statistics -> which stages are needed
    Stage 1  scratch      damage detection (learned U-Net, or morphology) -> mask
    Stage 2  inpaint      Telea (thin damage) or LaMa (large damage)
    Stage 3  denoise      non-local means, strength from the noise estimate
    Stage 4  tone         fading / colour-cast correction
    Stage 5  sr           Real-ESRGAN compact (or Lanczos) for small images
    Stage 6  face         GFPGAN, only when faces are detected
    Stage 7  colorize     optional, for monochrome photos

Each stage has mode auto | on | off. In auto mode the analyzer's measurements
decide; the run report records every decision with its reason and timing.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from . import models
from .analyzer import Analysis, analyze
from .config import STAGE_ORDER, apply_overrides, load_config
from .stages.colorize import colorize
from .stages.denoise import denoise_nlm, nlm_strength
from .stages.face import enhance_faces
from .stages.inpaint import inpaint_lama, inpaint_telea
from .stages.scratch import detect_learned, detect_scratches
from .stages.sr import upscale_lanczos, upscale_realesrgan
from .stages.tone import correct_tone
from .utils import get_device


@dataclass
class StageRecord:
    name: str
    ran: bool
    reason: str
    method: str = ""
    time_ms: float = 0.0
    params: int = 0
    details: dict = field(default_factory=dict)


@dataclass
class RunReport:
    device: str
    input_size: tuple
    output_size: tuple = ()
    analysis: dict = field(default_factory=dict)
    analysis_ms: float = 0.0
    stages: list = field(default_factory=list)
    total_ms: float = 0.0

    @property
    def active_params(self) -> int:
        """Parameters of the networks that actually ran on this image."""
        return sum(s.params for s in self.stages if s.ran)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["active_params"] = self.active_params
        return d

    def table(self) -> str:
        rows = ["| stage | ran | method | time (ms) | params | reason |", "|---|---|---|---:|---:|---|",
                f"| analyze | yes | statistics | {self.analysis_ms:.0f} | 0 | always |"]
        for s in self.stages:
            rows.append(f"| {s.name} | {'yes' if s.ran else 'no'} | {s.method or '-'} | "
                        f"{s.time_ms:.0f} | {s.params:,} | {s.reason} |")
        rows.append(f"| **total** | | | **{self.total_ms:.0f}** | **{self.active_params:,}** | |")
        return "\n".join(rows)


class Pipeline:
    def __init__(self, cfg: dict | None = None, overrides: dict | list | None = None):
        cfg = cfg or load_config()
        self.cfg = apply_overrides(cfg, overrides) if overrides else cfg
        self.device = get_device(self.cfg.get("device", "auto"))

    # ------------------------------------------------------------------ routing
    @staticmethod
    def _decide(mode: str, auto_ok: bool, auto_reason: str) -> tuple[bool, str]:
        mode = str(mode).lower()
        if mode in ("off", "false"):
            return False, "disabled in config"
        if mode in ("on", "true"):
            return True, "forced on"
        return auto_ok, auto_reason

    # ------------------------------------------------------------------ run
    def run(self, img: np.ndarray, mask: np.ndarray | None = None, keep_intermediates: bool = False):
        """Restore one BGR uint8 image.

        mask: optional user-provided damage mask (uint8, >0 = damaged); skips detection.
        Returns (output, report, intermediates). intermediates holds the damage mask
        and, if keep_intermediates, the image after every stage that ran.
        """
        cfg, st, an_cfg = self.cfg, self.cfg["stages"], self.cfg["analyzer"]
        t_start = time.perf_counter()
        report = RunReport(device=self.device, input_size=tuple(img.shape[:2]))
        inter: dict = {"input": img} if keep_intermediates else {}

        t = time.perf_counter()
        an: Analysis = analyze(img, cfg)
        report.analysis_ms = (time.perf_counter() - t) * 1000
        report.analysis = an.to_dict()

        out = img
        damage = np.zeros(img.shape[:2], np.uint8)
        dmg_stats: dict = {"coverage": 0.0, "max_width": 0.0}

        for name in STAGE_ORDER:
            c = st[name]
            t = time.perf_counter()
            rec = StageRecord(name=name, ran=False, reason="")

            if name == "scratch":
                if mask is not None:
                    damage = (mask > 0).astype(np.uint8) * 255
                    dmg_stats = {"coverage": float((damage > 0).mean()), "max_width": 0.0}
                    rec.reason, rec.method = "user-provided mask", "given"
                else:
                    rec.ran, rec.reason = self._decide(c["mode"], True, "cheap, always checks for damage")
                    if rec.ran:
                        method = c.get("method", "auto")
                        if method == "auto":
                            method = "learned" if models.can_damage_net() else "morphology"
                        if method == "learned" and not models.can_damage_net():
                            method, rec.details["fallback"] = "morphology", "no weights/damage_unet.pth (run train_detector.py)"
                        if method == "learned":
                            damage, dmg_stats, rec.params = detect_learned(out, c, self.device)
                            rec.method = "learned U-Net"
                        else:
                            damage, dmg_stats = detect_scratches(out, c, an.noise_sigma)
                            rec.method = "top/black-hat morphology"
                        grow = c.get("learned_dilate" if method == "learned" else "dilate", 0)
                        inter["detection"] = damage  # raw detection, scored by evaluate.py
                        if grow > 0:
                            damage = cv2.dilate(damage, np.ones((3, 3), np.uint8), iterations=int(grow))
                        dmg_stats["coverage"] = float((damage > 0).mean())
                        rec.details.update(dmg_stats)
                inter["mask"] = damage

            elif name == "inpaint":
                cov = dmg_stats["coverage"]
                min_cov = st["scratch"]["min_coverage"]
                rec.ran, rec.reason = self._decide(
                    c["mode"], cov > min_cov, f"damage covers {cov:.2%} (threshold {min_cov:.2%})")
                if rec.ran and damage.any():
                    method = c["method"]
                    if method == "auto":
                        big = cov >= c["lama_min_coverage"] or dmg_stats.get("max_width", 0) >= c["lama_min_width"]
                        method = "lama" if big and models.can_lama() else "telea"
                    if method == "lama" and not models.can_lama():
                        method, rec.details["fallback"] = "telea", "LaMa weights or torch missing"
                    if method == "lama":
                        out, rec.params = inpaint_lama(out, damage, c["lama_device"], c["lama_max_side"])
                    else:
                        out = inpaint_telea(out, damage, c["telea_radius"])
                    rec.method = method
                elif rec.ran:
                    rec.ran, rec.reason = False, "nothing to inpaint (empty mask)"

            elif name == "denoise":
                rec.ran, rec.reason = self._decide(
                    c["mode"], an.noise_sigma >= an_cfg["noise_sigma_min"],
                    f"noise sigma {an.noise_sigma:.1f} (threshold {an_cfg['noise_sigma_min']})")
                if rec.ran:
                    h = nlm_strength(an.noise_sigma, c)
                    out = denoise_nlm(out, h)
                    rec.method, rec.details = "non-local means", {"h": round(h, 2)}

            elif name == "tone":
                faded = an.contrast < an_cfg["contrast_min"]
                cast = an.color_cast >= an_cfg["color_cast_min"]
                rec.ran, rec.reason = self._decide(
                    c["mode"], faded or cast,
                    f"contrast {an.contrast:.0f} (min {an_cfg['contrast_min']:.0f}), "
                    f"colour cast {an.color_cast:.1f} (threshold {an_cfg['color_cast_min']})")
                if rec.ran:
                    out = correct_tone(out, c, an.is_monochrome)
                    parts = ["desaturate"] if an.is_monochrome and c["desaturate_mono"] else []
                    if not an.is_monochrome and c["white_balance"] > 0:
                        parts.append("white balance")
                    parts.append("contrast" if an.is_monochrome or not c.get("chroma_gain", True)
                                 else "contrast + saturation")
                    if c["clahe_clip"] > 0:
                        parts.append("CLAHE")
                    rec.method = " + ".join(parts)

            elif name == "sr":
                short = min(out.shape[:2])
                rec.ran, rec.reason = self._decide(
                    c["mode"], short < c["min_side"], f"short side {short}px (upscale below {c['min_side']})")
                if rec.ran:
                    method = c["method"]
                    if method == "auto":
                        method = "realesrgan" if models.can_realesrgan() else "lanczos"
                    if method == "realesrgan" and not models.can_realesrgan():
                        method, rec.details["fallback"] = "lanczos", "Real-ESRGAN weights or torch missing"
                    scale = int(c["scale"])
                    if method == "realesrgan":
                        out, rec.params = upscale_realesrgan(out, scale, c["denoise_strength"], self.device, c["tile"])
                    else:
                        out = upscale_lanczos(out, scale)
                    rec.method, rec.details["scale"] = method, scale

            elif name == "face":
                rec.ran, rec.reason = self._decide(c["mode"], an.n_faces > 0, f"{an.n_faces} face(s) detected")
                if rec.ran and not models.can_gfpgan():
                    rec.ran, rec.reason = False, "GFPGAN / YuNet weights or torch missing"
                if rec.ran:
                    out, n, rec.params = enhance_faces(out, c, self.device, an.is_monochrome, an_cfg["face_score"])
                    rec.method, rec.details = "GFPGAN v1.4", {"faces_restored": n}

            elif name == "colorize":
                rec.ran, rec.reason = self._decide(
                    c["mode"], an.is_monochrome, "monochrome photo" if an.is_monochrome else "already in colour")
                if rec.ran and not models.can_colorize():
                    rec.ran, rec.reason = False, "colorizer weights or torch missing"
                if rec.ran:
                    out, rec.params = colorize(out, self.device, c["render_size"])
                    rec.method = "Zhang et al. ECCV16"

            if self.device == "mps" and rec.ran and rec.params:
                import torch
                torch.mps.synchronize()
            rec.time_ms = (time.perf_counter() - t) * 1000 if rec.ran else 0.0
            report.stages.append(rec)
            if keep_intermediates and rec.ran:
                inter[name] = out

        report.total_ms = (time.perf_counter() - t_start) * 1000
        report.output_size = tuple(out.shape[:2])
        return out, report, inter
