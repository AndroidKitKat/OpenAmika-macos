"""Where her ears run: the one device choice of the speech process (resolve_device), made once at start."""
from __future__ import annotations

KINDS = ("cuda", "mps", "cpu")       # the order "auto" tries them in


def available(torch) -> dict:
    """Which of KINDS this torch can run on."""
    mps = getattr(torch.backends, "mps", None)
    return {"cuda": torch.cuda.is_available(), "mps": bool(mps is not None and mps.is_available()), "cpu": True}


def resolve_device(requested: str, torch) -> str:
    """The device for `requested` (cuda, cuda:N, mps, cpu or auto): itself when this torch can run on it, else the
    first of cuda, mps, cpu that it can ("auto" always asks for that one). Anything else is a ValueError."""
    want = (requested or "auto").strip().lower()
    kind = want.split(":")[0]
    if kind not in (*KINDS, "auto") or (kind != "cuda" and ":" in want):
        raise ValueError(f"unknown device {requested!r}: use cuda, cuda:N, mps, cpu or auto")
    have = available(torch)
    if kind != "auto" and have[kind]:
        return want
    return next(k for k in KINDS if have[k])


def describe(device: str, torch) -> dict:
    """The /health fields: the device in use, whether it is a GPU, and that GPU's name."""
    kind = device.split(":")[0]
    if kind == "cuda":
        name = torch.cuda.get_device_name(torch.device(device).index or 0)
    elif kind == "mps":
        name = "Apple GPU (Metal)"
    else:
        name = None
    return {"device": device, "accelerated": kind != "cpu", "gpu_name": name,
            "cuda_available": torch.cuda.is_available()}
