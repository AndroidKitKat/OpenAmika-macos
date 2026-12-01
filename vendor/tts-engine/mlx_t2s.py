# OpenAmika voice server: GPT-SoVITS's GPT (text-to-semantic) decoder on Apple's MLX.
#
# Copyright (c) 2026 MekaHime Inc.
# SPDX-License-Identifier: MIT  (full text in LICENSE next to this file)
"""The GPT stage of GPT-SoVITS on MLX, for Apple Silicon.

Upstream's batched GPT loop (Text2SemanticDecoder.infer_panel_batch_infer, the one TTS.run() uses with
parallel_infer) takes one decode step per semantic token. On PyTorch's MPS backend each step costs about the same as
on the CPU (~39 ms for 24 layers at batch 3 on an M1): the step is bound by the cost of launching its small kernels,
not by arithmetic. MLX builds the step as one lazy graph and evaluates it once, so a step costs a fraction of that.

MLXDecoder.infer_panel_batch_infer is a drop-in for upstream's method: the same arguments, the same results (a list
of token tensors that start with the prompt's tokens, and the step at which each sequence ended), the same rules
(at least 11 tokens before EOS, a sequence stops at a sampled or a greedy EOS, finished sequences leave the batch,
upstream's early stop), and the same sampling (repetition penalty over every token so far, top-p, temperature,
top-k, then one draw by the exponential race). The text side (phoneme and BERT embeddings, positions, left padding)
is computed by upstream's own torch modules once per run, so the decoder starts from exactly upstream's input.
Random draws come from MLX, seeded from torch's generator, so a fixed --seed still gives the same take each time.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

import mlx.core as mx

MIN_TOKENS = 11          # upstream: no EOS before 11 tokens (0.4 s)
MAX_STEPS = 1500         # upstream's hard limit per run
# The key/value caches grow by one token per step, so every step frees buffers of a size the next one never asks for
# again. Left alone, MLX keeps them for reuse: 1.7 GB after one 61-step run at batch 2. Its buffer cache is capped
# and emptied after each run instead (memory is shared with the CPU and the other models on the machine).
CACHE_LIMIT = 64 << 20


class MLXDecoder:
    """MLX copy of one upstream Text2SemanticDecoder's weights, with its batched inference loop."""

    def __init__(self, model: Any) -> None:
        import torch
        self.model = model                       # upstream's decoder: its text side runs as it is
        self.eos = int(model.EOS)
        self.heads = int(model.num_head)
        self.dim = int(model.model_dim)
        sd = {k: v.detach().to(device="cpu", dtype=torch.float32).numpy() for k, v in model.state_dict().items()}

        def arr(key: str, transpose: bool = False) -> mx.array:
            a = sd[key]
            return mx.array(np.ascontiguousarray(a.T) if transpose else a)

        self.layers = []
        for i, layer in enumerate(model.h.layers):
            p = f"h.layers.{i}."
            self.layers.append({
                "qkv_w": arr(p + "self_attn.in_proj_weight", True), "qkv_b": arr(p + "self_attn.in_proj_bias"),
                "out_w": arr(p + "self_attn.out_proj.weight", True), "out_b": arr(p + "self_attn.out_proj.bias"),
                "w1": arr(p + "linear1.weight", True), "b1": arr(p + "linear1.bias"),
                "w2": arr(p + "linear2.weight", True), "b2": arr(p + "linear2.bias"),
                "n1_w": arr(p + "norm1.weight"), "n1_b": arr(p + "norm1.bias"), "n1_eps": float(layer.norm1.eps),
                "n2_w": arr(p + "norm2.weight"), "n2_b": arr(p + "norm2.bias"), "n2_eps": float(layer.norm2.eps),
            })
        self.audio_emb = arr("ar_audio_embedding.word_embeddings.weight")
        self.predict_w = arr("ar_predict_layer.weight", True)
        pos = model.ar_audio_position
        self.audio_alpha = float(pos.alpha.detach().float().cpu())
        self.audio_x_scale = float(pos.x_scale)
        self.audio_pe = mx.array(pos.pe[0].detach().to(device="cpu", dtype=torch.float32).numpy())
        self.scale = 1.0 / math.sqrt(self.dim // self.heads)
        mx.eval(self.layers, self.audio_emb, self.predict_w, self.audio_pe)
        mx.set_cache_limit(CACHE_LIMIT)

    # ---- the transformer ----
    def _block(self, L: dict, x: mx.array, k_cache, v_cache, mask: mx.array):
        b, t, _ = x.shape
        qkv = x @ L["qkv_w"] + L["qkv_b"]
        q, k, v = mx.split(qkv, 3, axis=-1)
        q, k, v = (a.reshape(b, t, self.heads, -1).transpose(0, 2, 1, 3) for a in (q, k, v))
        if k_cache is not None:
            k = mx.concatenate([k_cache, k], axis=2)
            v = mx.concatenate([v_cache, v], axis=2)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        attn = attn.transpose(0, 2, 1, 3).reshape(b, t, self.dim)
        x = x + attn @ L["out_w"] + L["out_b"]
        x = mx.fast.layer_norm(x, L["n1_w"], L["n1_b"], L["n1_eps"])
        x = x + mx.maximum(x @ L["w1"] + L["b1"], 0) @ L["w2"] + L["b2"]
        x = mx.fast.layer_norm(x, L["n2_w"], L["n2_b"], L["n2_eps"])
        return x, k, v

    def _forward(self, x: mx.array, caches: list, mask: mx.array) -> tuple[mx.array, list]:
        new = []
        for L, (k, v) in zip(self.layers, caches):
            x, k, v = self._block(L, x, k, v, mask)
            new.append((k, v))
        return x[:, -1] @ self.predict_w, new

    # ---- sampling, as upstream's AR.models.utils.logits_to_probs + multinomial_sample_one_no_sync ----
    @staticmethod
    def _sample(logits: mx.array, previous: mx.array, top_k, top_p, temperature: float,
                repetition_penalty: float) -> mx.array:
        if repetition_penalty != 1.0:
            score = mx.take_along_axis(logits, previous, axis=1)
            score = mx.where(score < 0, score * repetition_penalty, score / repetition_penalty)
            logits = mx.put_along_axis(logits, previous, score, axis=1)
        if top_p is not None and top_p < 1.0:
            order = mx.argsort(-logits, axis=-1)
            cum = mx.cumsum(mx.softmax(mx.take_along_axis(logits, order, axis=-1), axis=-1), axis=-1)
            drop = cum > top_p
            drop = mx.concatenate([mx.zeros_like(drop[:, :1]), drop[:, 1:]], axis=1)    # keep at least one
            drop = mx.put_along_axis(mx.zeros_like(drop), order, drop, axis=-1)
            logits = mx.where(drop, -mx.inf, logits)
        logits = logits / max(temperature, 1e-5)
        if top_k is not None:
            k = min(int(top_k), logits.shape[-1])
            pivot = mx.min(mx.topk(logits, k, axis=-1), axis=-1, keepdims=True)
            logits = mx.where(logits < pivot, -mx.inf, logits)
        probs = mx.softmax(logits, axis=-1)
        q = -mx.log(mx.random.uniform(shape=probs.shape))          # Exp(1), as torch's exponential_(1)
        return mx.argmax(probs / q, axis=-1)

    # ---- upstream's infer_panel_batch_infer ----
    def infer_panel_batch_infer(self, x, x_lens, prompts, bert_feature, top_k: int = -100, top_p: int = 100,
                                early_stop_num: int = -1, temperature: float = 1.0, repetition_penalty: float = 1.35,
                                **kwargs):
        import torch
        import torch.nn.functional as F
        m = self.model
        if prompts is None:     # upstream itself switches to its other loop here
            return m.infer_panel_naive_batched(x, x_lens, prompts, bert_feature, top_k=top_k, top_p=top_p,
                                               early_stop_num=early_stop_num, temperature=temperature, **kwargs)
        device = prompts.device
        max_len = int(kwargs.get("max_len", x_lens.max()))
        with torch.no_grad():
            rows = []
            for x_item, bert_item in zip(x, bert_feature):          # upstream's text side, unchanged
                e = m.ar_text_embedding(x_item.unsqueeze(0))
                e = e + m.bert_proj(bert_item.transpose(0, 1).unsqueeze(0))
                e = m.ar_text_position(e).squeeze(0)
                rows.append(F.pad(e, (0, 0, max_len - e.shape[0], 0), value=0) if e.shape[0] < max_len else e)
            xs = torch.stack(rows, dim=0)
            y_pos = m.ar_audio_position(m.ar_audio_embedding(prompts))
            xy = torch.concat([xs, y_pos], dim=1).float().cpu().numpy()
        lens = [int(v) for v in x_lens.tolist()]
        bsz, prefix_len = prompts.shape[0], prompts.shape[1]
        x_len, src = xs.shape[1], xs.shape[1] + prefix_len
        mx.random.seed(int(torch.randint(0, 2**31 - 1, (1,)).item()))   # follows upstream's set_seed(seed)

        # prompt-pass mask, True = masked: x rows see x; y rows see x and earlier y; nobody sees left padding of x
        pad = np.zeros((bsz, src), dtype=bool)
        for i, n in enumerate(lens):
            pad[i, : max_len - n] = True
        causal = np.zeros((src, src), dtype=bool)
        causal[:x_len, x_len:] = True
        causal[x_len:, x_len:] = np.triu(np.ones((prefix_len, prefix_len), dtype=bool), 1)
        masked = causal[None] | pad[:, None, :]
        mask = mx.array(np.where(masked, -np.inf, 0.0).astype(np.float32))[:, None]       # (B, 1, S, S)
        row_mask = np.where(pad, -np.inf, 0.0).astype(np.float32)                         # decode steps: (B, S)

        y = mx.array(prompts.cpu().numpy().astype(np.int32))
        caches: list = [(None, None)] * len(self.layers)
        inp = mx.array(xy)
        y_list: list = [None] * bsz
        idx_list: list = [None] * bsz
        live = list(range(bsz))                                  # live row -> original batch index
        for idx in range(MAX_STEPS):
            logits, caches = self._forward(inp, caches, mask)
            if idx < MIN_TOKENS:
                logits = logits[:, :-1]
            samples = self._sample(logits, y, top_k, top_p, temperature, repetition_penalty)
            greedy = mx.argmax(logits, axis=-1)
            y = mx.concatenate([y, samples[:, None].astype(mx.int32)], axis=1)
            mx.eval(y, greedy, caches)
            s, g = np.array(samples), np.array(greedy)
            done = (s == self.eos) | (g == self.eos)
            stop = False
            if done.any():
                y_np = np.array(y)
                for i in np.flatnonzero(done):
                    idx_list[live[i]] = idx
                    y_list[live[i]] = y_np[i, :-1]
                keep = np.flatnonzero(~done)
                live = [live[i] for i in keep]
                if len(keep):
                    sel = mx.array(keep.astype(np.int32))
                    y = y[sel]
                    caches = [(k[sel], v[sel]) for k, v in caches]
                    row_mask = row_mask[keep]
            if (early_stop_num != -1 and (y.shape[1] - prefix_len) > early_stop_num) or idx == MAX_STEPS - 1:
                stop = True
                y_np = np.array(y)
                for i, b in enumerate(live):
                    idx_list[b] = idx
                    y_list[b] = y_np[i, :-1]
            if None not in idx_list:
                stop = True
            if stop:
                break
            # next step: the last token's embedding at its position, attending to all but x's left padding
            row_mask = np.concatenate([row_mask, np.zeros((row_mask.shape[0], 1), dtype=np.float32)], axis=1)
            mask = mx.array(row_mask)[:, None, None, :]
            inp = (self.audio_emb[y[:, -1:]] * self.audio_x_scale
                   + self.audio_alpha * self.audio_pe[prefix_len + idx][None, None, :])
        for i in range(bsz):
            if idx_list[i] is None:
                idx_list[i] = MAX_STEPS - 1
        del caches, y, inp, mask
        mx.clear_cache()
        return [torch.from_numpy(np.asarray(t, dtype=np.int64)).to(device) for t in y_list], idx_list
