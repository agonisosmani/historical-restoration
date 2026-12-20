"""Lazy, cached loaders for the pretrained networks.

Models are loaded the first time a stage needs them and kept in memory, so the
Gradio demo and batch evaluation do not reload weights for every image.
"""
from __future__ import annotations

from pathlib import Path

from .utils import count_params, torch_available
from .weights import has_weight, weight_path

_CACHE: dict[tuple, tuple] = {}


def _unwrap(sd: dict) -> dict:
    for key in ("params_ema", "params", "state_dict"):
        if key in sd and isinstance(sd[key], dict):
            return sd[key]
    return sd


# ----------------------------------------------------------------------------- checkpoint conversion
# Two of the published checkpoints are in formats recent PyTorch no longer reads safely:
#   big-lama.pt  is a TorchScript archive (torch.jit.load was removed), and
#   the colorizer is a pre-1.6 legacy checkpoint (unreadable with weights_only=True).
# Each is converted once into a plain state dict next to the original
# (*.state.pth) and loaded with weights_only=True from then on.

def _converted_state_dict(path: Path, convert) -> dict:
    import torch

    cached = path.with_name(path.stem + ".state.pth")
    if not cached.is_file():
        torch.save(convert(path), cached)
    return torch.load(cached, map_location="cpu", weights_only=True)


def _read_torchscript_tensors(path: Path) -> dict:
    """Extract parameters and buffers from a TorchScript archive without torch.jit.

    Script-module classes are replaced by inert stubs, and only the handful of
    globals needed to rebuild tensors is allowed, so the archive's code never runs.
    """
    import pickle
    import types

    import torch

    class _Stub:
        def __setstate__(self, state):
            self.__dict__["_state"] = state

    allowed = {("collections", "OrderedDict"), ("torch._utils", "_rebuild_tensor_v2"),
               ("torch._utils", "_rebuild_parameter"), ("builtins", "set")}

    class _Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module.startswith("__torch__"):
                return type(name, (_Stub,), {})
            if (module, name) in allowed:
                return super().find_class(module, name)
            raise pickle.UnpicklingError(f"refusing to load {module}.{name} from {path.name}")

    pickle_module = types.SimpleNamespace(Unpickler=_Unpickler, load=pickle.load, __name__="pickle")
    with torch.serialization._open_zipfile_reader(str(path)) as zf:
        root = torch.serialization._load(zf, "cpu", pickle_module)

    sd: dict = {}

    def walk(obj, prefix):
        state = obj.__dict__.get("_state")
        if not isinstance(state, dict):
            return
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                sd[prefix + k] = v.clone()
            elif isinstance(v, _Stub):
                walk(v, prefix + k + ".")

    walk(root, "")
    return sd


def _read_legacy_checkpoint(path: Path) -> dict:
    import torch

    # Legacy (pre-1.6) format cannot be opened with weights_only=True. This runs once,
    # only for the official colorizer file listed in weights.py.
    return _unwrap(torch.load(path, map_location="cpu", weights_only=False))


# ----------------------------------------------------------------------------- availability
def can_realesrgan() -> bool:
    return torch_available() and has_weight("realesr_general")


def can_lama() -> bool:
    return torch_available() and has_weight("lama")


def can_gfpgan() -> bool:
    return torch_available() and has_weight("gfpgan") and has_weight("yunet")


def can_colorize() -> bool:
    return torch_available() and has_weight("colorizer")


DAMAGE_NET_PATH = weight_path("realesr_general").parent / "damage_unet.pth"  # made by train_detector.py


def can_damage_net() -> bool:
    return torch_available() and DAMAGE_NET_PATH.is_file()


def load_damage_net(device: str):
    """The learned damage detector. Returns (net, n_params, tuned threshold)."""
    key = ("damage_net", device)
    if key not in _CACHE:
        import torch

        from .damage_net import DamageUNet

        ckpt = torch.load(DAMAGE_NET_PATH, map_location="cpu", weights_only=True)
        net = DamageUNet(tuple(ckpt["channels"]))
        net.load_state_dict(ckpt["state_dict"])
        net = net.eval().to(device)
        _CACHE[key] = (net, count_params(net), float(ckpt.get("threshold", 0.5)))
    return _CACHE[key]


# ----------------------------------------------------------------------------- loaders
def load_realesrgan(denoise_strength: float, device: str):
    """Real-ESRGAN general-x4v3 (SRVGGNetCompact, ~1.2M params).

    Like the official inference script, the denoise strength linearly interpolates
    the weights of the strong-denoise net and the weak-denoise (wdn) net.
    Returns (net, scale, n_params).
    """
    s = float(min(max(denoise_strength, 0.0), 1.0))
    key = ("realesrgan", round(s, 3), device)
    if key not in _CACHE:
        import torch
        from spandrel import ModelLoader

        strong = _unwrap(torch.load(weight_path("realesr_general"), map_location="cpu", weights_only=True))
        if has_weight("realesr_general_wdn") and s < 1.0:
            weak = _unwrap(torch.load(weight_path("realesr_general_wdn"), map_location="cpu", weights_only=True))
            sd = {k: s * strong[k] + (1.0 - s) * weak[k] for k in strong}
        else:
            sd = strong
        desc = ModelLoader().load_from_state_dict(sd)
        net = desc.model.eval().to(device)
        _CACHE[key] = (net, desc.scale, count_params(net))
    return _CACHE[key]


def load_lama(device: str):
    """LaMa (big-lama) via spandrel. Returns (descriptor, n_params);
    descriptor(image[1,3,H,W] 0..1, mask[1,1,H,W] 0/1) -> image, padding handled."""
    key = ("lama", device)
    if key not in _CACHE:
        from spandrel import ModelLoader

        sd = _converted_state_dict(weight_path("lama"), _read_torchscript_tensors)
        desc = ModelLoader().load_from_state_dict(sd).to(device).eval()
        _CACHE[key] = (desc, count_params(desc.model))
    return _CACHE[key]


def load_gfpgan(device: str):
    """GFPGAN v1.4. Note: the network expects input in [-1, 1] (the face stage normalizes)."""
    key = ("gfpgan", device)
    if key not in _CACHE:
        from spandrel import ModelLoader

        desc = ModelLoader().load_from_file(str(weight_path("gfpgan")))
        net = desc.model.eval().to(device)
        _CACHE[key] = (net, count_params(net))
    return _CACHE[key]


def load_colorizer(device: str):
    key = ("colorizer", device)
    if key not in _CACHE:
        from .colorize_net import ECCVGenerator

        net = ECCVGenerator()
        sd = _converted_state_dict(weight_path("colorizer"), _read_legacy_checkpoint)
        missing, unexpected = net.load_state_dict(sd, strict=False)
        missing = [k for k in missing if not k.endswith("num_batches_tracked")]
        if missing or unexpected:
            raise RuntimeError(f"colorizer weights do not match: missing={missing} unexpected={unexpected}")
        net = net.eval().to(device)
        _CACHE[key] = (net, count_params(net))
    return _CACHE[key]


_YUNET = {}


def load_yunet(score: float):
    import cv2

    if score not in _YUNET:
        _YUNET[score] = cv2.FaceDetectorYN.create(str(weight_path("yunet")), "", (320, 320), score, 0.3, 5000)
    return _YUNET[score]
