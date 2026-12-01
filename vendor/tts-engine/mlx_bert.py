# OpenAmika voice server: GPT-SoVITS's BERT (Chinese text features) on Apple's MLX.
#
# Copyright (c) 2026 MekaHime Inc.
# SPDX-License-Identifier: MIT  (full text in LICENSE next to this file)
"""The BERT that gives GPT-SoVITS its Chinese text features (chinese-roberta-wwm-ext-large), on MLX for Apple Silicon.

Upstream runs the whole masked-LM model and keeps one hidden state: ``hidden_states[-3]``, the output of layer 22 of
24 (TextPreprocessor.get_bert_feature). MLXBert holds those 22 layers only, on the GPU, with the weights in fp16 as
the model file stores them (torch widens them to fp32, 1.24 GB, for no added precision) and the arithmetic in fp32:
~600 MB, the same features as upstream's fp32 model (to 1e-4), about twice as fast as torch on an M1's CPU, and the two
layers and the masked-LM head whose results were thrown away are no longer computed. (Arithmetic in fp16 as well,
as upstream runs BERT on CUDA, changed a greedy take of the GPT stage in 1 of 12 lines, so it is not used.)

Its call answers like the torch model's for that one use: ``model(**tokenizer_output,
output_hidden_states=True)["hidden_states"][-3]`` is that hidden state (float32, on the CPU).
"""
from __future__ import annotations

import math
from typing import Any

import mlx.core as mx

LAYER = 22               # hidden_states[-3] of a 24-layer model: the output of its 22nd layer


class MLXBert:
    """Drop-in for upstream's ``bert_model`` in TextPreprocessor.get_bert_feature (one unpadded sequence)."""

    def __init__(self, model: Any) -> None:
        import torch
        cfg = model.config
        if cfg.num_hidden_layers - 2 != LAYER or cfg.hidden_act != "gelu" or \
                getattr(cfg, "position_embedding_type", "absolute") != "absolute":
            raise ValueError(f"not the expected BERT ({cfg.num_hidden_layers} layers, {cfg.hidden_act})")
        self.heads = int(cfg.num_attention_heads)
        self.eps = float(cfg.layer_norm_eps)
        sd = model.state_dict()

        def arr(key: str, transpose: bool = False) -> mx.array:
            t = sd[key].detach().to(device="cpu", dtype=torch.float16)
            return mx.array((t.T.contiguous() if transpose else t).numpy())

        p = "bert.embeddings."
        self.word, self.pos, self.type = (arr(p + n + "_embeddings.weight") for n in ("word", "position", "token_type"))
        self.emb_ln = (arr(p + "LayerNorm.weight"), arr(p + "LayerNorm.bias"))
        self.layers = []
        for i in range(LAYER):
            q = f"bert.encoder.layer.{i}."
            self.layers.append({
                "qkv_w": mx.concatenate([arr(q + f"attention.self.{n}.weight", True) for n in ("query", "key", "value")],
                                        axis=1),
                "qkv_b": mx.concatenate([arr(q + f"attention.self.{n}.bias") for n in ("query", "key", "value")]),
                "o_w": arr(q + "attention.output.dense.weight", True), "o_b": arr(q + "attention.output.dense.bias"),
                "ln1": (arr(q + "attention.output.LayerNorm.weight"), arr(q + "attention.output.LayerNorm.bias")),
                "i_w": arr(q + "intermediate.dense.weight", True), "i_b": arr(q + "intermediate.dense.bias"),
                "f_w": arr(q + "output.dense.weight", True), "f_b": arr(q + "output.dense.bias"),
                "ln2": (arr(q + "output.LayerNorm.weight"), arr(q + "output.LayerNorm.bias")),
            })
        mx.eval(self.word, self.pos, self.type, self.emb_ln, self.layers)
        self.scale = 1.0 / math.sqrt(self.word.shape[1] // self.heads)

    @staticmethod
    def _f(a: mx.array) -> mx.array:
        return a.astype(mx.float32)

    def _ln(self, x: mx.array, wb: tuple) -> mx.array:
        return mx.fast.layer_norm(x, self._f(wb[0]), self._f(wb[1]), self.eps)

    def features(self, input_ids: mx.array, token_type_ids: mx.array) -> mx.array:
        """(1, T) ids -> (1, T, hidden) output of layer LAYER, float32."""
        f = self._f
        t = input_ids.shape[1]
        x = self._ln(f(self.word[input_ids]) + f(self.pos[:t])[None] + f(self.type[token_type_ids]), self.emb_ln)
        for L in self.layers:
            q, k, v = (a.reshape(1, t, self.heads, -1).transpose(0, 2, 1, 3)
                       for a in mx.split(x @ f(L["qkv_w"]) + f(L["qkv_b"]), 3, axis=-1))
            a = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
            x = self._ln(x + a.transpose(0, 2, 1, 3).reshape(1, t, -1) @ f(L["o_w"]) + f(L["o_b"]), L["ln1"])
            h = x @ f(L["i_w"]) + f(L["i_b"])
            h = h * 0.5 * (1.0 + mx.erf(h * (1.0 / math.sqrt(2.0))))      # BERT's exact (erf) gelu
            x = self._ln(x + h @ f(L["f_w"]) + f(L["f_b"]), L["ln2"])
        return x

    def __call__(self, input_ids: Any, token_type_ids: Any = None, attention_mask: Any = None,
                 output_hidden_states: bool = True, **_: Any) -> dict:
        import numpy as np
        import torch
        if input_ids.shape[0] != 1 or (attention_mask is not None and not bool(attention_mask.all())):
            raise ValueError("MLXBert takes one unpadded sequence")
        ids = mx.array(input_ids.cpu().numpy().astype(np.int32))
        types = mx.array(token_type_ids.cpu().numpy().astype(np.int32)) if token_type_ids is not None else mx.zeros_like(ids)
        out = torch.from_numpy(np.array(self.features(ids, types)))
        return {"hidden_states": (out, out, out)}      # [-3:-2] -> the one state upstream reads

    # upstream moves its BERT between devices and precisions (set_device, enable_half_precision); this one stays put
    def to(self, *_: Any, **__: Any) -> "MLXBert":
        return self

    half = float = eval = lambda self: self      # noqa: E731
