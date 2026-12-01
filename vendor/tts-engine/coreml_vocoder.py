# OpenAmika voice server: GPT-SoVITS's waveform generator on Apple's Core ML.
#
# Copyright (c) 2026 MekaHime Inc.
# SPDX-License-Identifier: MIT  (full text in LICENSE next to this file)
"""The SoVITS stage's waveform generator (the HiFi-GAN decoder, vits_model.dec: about 80 % of that stage) on Core ML,
for Apple Silicon.

The generator is a stack of 1-D convolutions, bound by arithmetic. On an M1, Core ML on the GPU ran it 19-25 % faster
than PyTorch's MPS backend (488 against 605 ms for 5.2 s of audio, 255 against 342 ms for half of it) with an
output 48.8 dB above the difference to PyTorch's fp32 result (Core ML computes in fp16). MLX's convolutions were slower
than PyTorch's MPS at every one of its shapes, and Core ML on the Neural Engine was as fast but less exact (34.5 dB),
so this uses the GPU (ComputeUnit.CPU_AND_GPU).

install() converts the loaded voice's generator once (a few seconds) into cache_dir, keyed by the voice's weights
file, and puts a forward in its place that calls the Core ML model. An input of more than MAX_FRAMES frames (a turn
of over 30 s) runs in overlapping windows (windowed: 128-134 dB above the difference to one pass, in fp32), so it
stays on the GPU: on the CPU, where upstream's torch modules run on Apple Silicon, the generator is 2.5 times slower.
Upstream's generator itself is needed only for inputs TTS.run never makes for these voices (a batch of more than one,
no speaker conditioning, under MIN_FRAMES frames), so its weights (258 MB with weight norm's computed copies) are let
go and read back from the voice's file the first time such an input comes.
"""
from __future__ import annotations

import copy
import hashlib
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np

import coremltools as ct

MIN_FRAMES, MAX_FRAMES = 16, 1500    # 50 frames per second: up to 30 s of audio in one call
CONTEXT = 64                         # frames of context on each side of a window over longer inputs (windowed)


def install(vits_model: Any, cache_dir: Path, weights: Path) -> str:
    """Put the Core ML generator in place of ``vits_model.dec``'s forward; ``weights`` is the SoVITS file it was
    loaded from (a new or changed file is converted again). Returns a note for /api/health."""
    import torch
    dec = vits_model.dec
    if getattr(dec, "cond", None) is None:
        return "torch (this generator has no speaker conditioning)"
    channels, gin = int(dec.conv_pre.in_channels), int(dec.cond.in_channels)
    st = weights.stat()
    key = hashlib.sha1(f"{weights.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:12]
    path = cache_dir / f"generator-{key}.mlpackage"
    if path.is_dir():
        how = "cached"
    else:
        # weight norm keeps the weight it computed as a plain attribute, recomputed before every forward; one
        # computed with gradients on cannot be deep-copied, so the copy is taken without them
        computed = {m: m.weight for m in dec.modules()
                    if hasattr(m, "weight_g") and isinstance(getattr(m, "weight", None), torch.Tensor)}
        for m in computed:
            del m.weight
        try:
            cpu = copy.deepcopy(dec).cpu().float().eval()
        finally:
            for m, w in computed.items():
                m.weight = w

        class Generator(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.dec = cpu

            def forward(self, x, g):
                return self.dec(x, g=g)

        with torch.no_grad():
            traced = torch.jit.trace(Generator(), (torch.zeros(1, channels, 200), torch.zeros(1, gin, 1)))
        model = ct.convert(traced, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS14,
                           compute_units=ct.ComputeUnit.CPU_AND_GPU,
                           inputs=[ct.TensorType(name="x", shape=(1, channels, ct.RangeDim(MIN_FRAMES, MAX_FRAMES,
                                                                                          default=200))),
                                   ct.TensorType(name="g", shape=(1, gin, 1))])
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name("partial-" + path.name)        # Core ML insists on the .mlpackage extension
        shutil.rmtree(tmp, ignore_errors=True)
        model.save(str(tmp))
        os.replace(tmp, path)
        del cpu, traced, model
        how = "converted"
    model = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_GPU)
    out = model.get_spec().description.output[0].name
    torch_forward = dec.forward

    def run(x: np.ndarray, g: np.ndarray) -> np.ndarray:
        return np.asarray(model.predict({"x": x, "g": g})[out], dtype=np.float32)

    # upstream's generator weights (129 MB in fp32) are needed only for inputs the Core ML model does not take, which
    # TTS.run never makes for a voice with speaker conditioning: they are let go and read back from the file if asked
    device = next(dec.parameters()).device
    dec.to("meta")
    for m in dec.modules():      # weight norm's computed weights (plain attributes, another 129 MB): its hook redoes them
        if hasattr(m, "weight_g") and isinstance(m.__dict__.get("weight"), torch.Tensor):
            del m.weight

    def torch_generator(x, g):
        if next(dec.parameters()).is_meta:
            from process_ckpt import load_sovits_new           # upstream's reader (it knows the version marker)
            state = {k[4:]: v for k, v in load_sovits_new(str(weights))["weight"].items() if k.startswith("dec.")}
            dec.to_empty(device=device)
            dec.load_state_dict(state)
            dec.to(x.dtype)
        return torch_forward(x, g=g)

    def forward(x, g=None):
        if g is None or x.shape[0] != 1 or x.shape[2] < MIN_FRAMES:
            return torch_generator(x, g)
        xs, gs = x.detach().float().cpu().numpy(), g.detach().float().cpu().numpy()
        y = run(xs, gs) if xs.shape[2] <= MAX_FRAMES else windowed(run, xs, gs)
        return torch.from_numpy(y).to(device=x.device, dtype=x.dtype)

    dec.forward = forward                      # nn.Module.__call__ looks forward up on the instance
    return f"coreml {ct.__version__} ({how})"


def windowed(run: Any, x: np.ndarray, g: np.ndarray, size: int = MAX_FRAMES, context: int = CONTEXT) -> np.ndarray:
    """The generator over more than ``size`` frames: windows of at most ``size`` frames, each with ``context`` frames of
    its neighbours on both sides, of which only the middle part is kept. The generator is convolutional, so with
    enough context a window's middle is what one pass over the whole input gives there."""
    n = x.shape[2]
    step = size - 2 * context
    parts, hop = [], None
    for start in range(0, n, step):
        stop = min(n, start + step)
        lo, hi = max(0, start - context), min(n, stop + context)
        if hi - lo < MIN_FRAMES:
            lo = max(0, hi - MIN_FRAMES)
        y = run(np.ascontiguousarray(x[:, :, lo:hi]), g)
        hop = hop or y.shape[-1] // (hi - lo)       # output samples per frame
        parts.append(y[..., (start - lo) * hop:(stop - lo) * hop])
    return np.concatenate(parts, axis=-1)

