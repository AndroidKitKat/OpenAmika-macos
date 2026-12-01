"""Where her ears run: the one device choice of the speech process (resolve_device), made once at start."""
from __future__ import annotations

KINDS = ("cuda", "mlx", "mps", "cpu")       # the order "auto" tries them in


def mlx_ready() -> bool:
    """Can MLX run SenseVoice here (speech/sensevoice_mlx.py): an Apple Silicon Mac with mlx-audio installed?"""
    import importlib.util
    import platform
    import sys
    return sys.platform == "darwin" and platform.machine() == "arm64" and importlib.util.find_spec("mlx_audio") is not None


def available(torch, native: bool = False) -> dict:
    """Which of KINDS can run here: PyTorch's devices, and mlx when `native`."""
    mps = getattr(torch.backends, "mps", None)
    return {"cuda": torch.cuda.is_available(), "mlx": native, "mps": bool(mps is not None and mps.is_available()),
            "cpu": True}


def resolve_device(requested: str, torch, native: bool = False) -> str:
    """The device for `requested` (cuda, cuda:N, mlx, mps, cpu or auto): itself when it can run here, else the first of
    cuda, mlx (when `native`: MLX can run SenseVoice), mps, cpu that can ("auto" always asks for that one). Anything
    else is a ValueError."""
    want = (requested or "auto").strip().lower()
    kind = want.split(":")[0]
    if kind not in (*KINDS, "auto") or (kind != "cuda" and ":" in want):
        raise ValueError(f"unknown device {requested!r}: use cuda, cuda:N, mlx, mps, cpu or auto")
    have = available(torch, native)
    if kind != "auto" and have[kind]:
        return want
    return next(k for k in KINDS if have[k])


def describe(device: str, torch) -> dict:
    """The /health fields: the device in use, whether it is a GPU, and that GPU's name."""
    kind = device.split(":")[0]
    if kind == "cuda":
        name = torch.cuda.get_device_name(torch.device(device).index or 0)
    elif kind in ("mps", "mlx"):
        name = "Apple GPU (MLX)" if kind == "mlx" else "Apple GPU (Metal)"
    else:
        name = None
    return {"device": device, "accelerated": kind != "cpu", "gpu_name": name,
            "cuda_available": torch.cuda.is_available()}
