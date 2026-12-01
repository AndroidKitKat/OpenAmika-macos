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
file, and puts a forward in its place that calls the Core ML model. Inputs it was not built for (a batch of more
than one, no speaker conditioning, more than MAX_FRAMES frames) go to upstream's generator as before.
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

    def forward(x, g=None):
        if g is None or x.shape[0] != 1 or not (MIN_FRAMES <= x.shape[2] <= MAX_FRAMES):
            return torch_forward(x, g=g)
        y = model.predict({"x": x.detach().float().cpu().numpy(), "g": g.detach().float().cpu().numpy()})[out]
        return torch.from_numpy(np.asarray(y, dtype=np.float32)).to(device=x.device, dtype=x.dtype)

    dec.forward = forward                      # nn.Module.__call__ looks forward up on the instance
    return f"coreml {ct.__version__} ({how})"
