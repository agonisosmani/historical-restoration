"""Loading the YAML config and applying dotted-key overrides."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"
STAGE_ORDER = ["scratch", "inpaint", "denoise", "tone", "sr", "face", "colorize"]


def load_config(path: str | Path | None = None, overrides: dict | Iterable[str] | None = None) -> dict:
    with open(path or DEFAULT_CONFIG, "r") as f:
        cfg = yaml.safe_load(f)
    if overrides:
        cfg = apply_overrides(cfg, overrides)
    return cfg


def parse_set_args(items: Iterable[str]) -> dict[str, Any]:
    """["stages.sr.scale=4", "device=cpu"] -> {"stages.sr.scale": 4, "device": "cpu"}"""
    out = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"override must look like key.path=value, got {item!r}")
        key, value = item.split("=", 1)
        out[key.strip()] = yaml.safe_load(value)
    return out


def apply_overrides(cfg: dict, overrides: dict | Iterable[str]) -> dict:
    """Return a copy of cfg with dotted keys set. "stages.*.mode=off" hits every stage."""
    if not isinstance(overrides, dict):
        overrides = parse_set_args(overrides)
    cfg = copy.deepcopy(cfg)
    for key, value in overrides.items():
        _set(cfg, key.split("."), value)
    return cfg


def _set(node: dict, parts: list[str], value: Any) -> None:
    head, rest = parts[0], parts[1:]
    if head == "*":
        for child in node.values():
            if isinstance(child, dict):
                _set(child, rest, value) if rest else None
        return
    if not rest:
        node[head] = value
        return
    node = node.setdefault(head, {})
    _set(node, rest, value)
