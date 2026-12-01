# OpenAmika voice server: GPT-SoVITS's GPT (text-to-semantic) decoder on Apple's MLX.
#
# Copyright (c) 2026 MekaHime Inc.
# SPDX-License-Identifier: MIT  (full text in LICENSE next to this file)
"""The GPT stage of GPT-SoVITS on MLX, for Apple Silicon.

Upstream's batched GPT loop (Text2SemanticDecoder.infer_panel_batch_infer, the one TTS.run() uses with
parallel_infer) takes one decode step per semantic token. On PyTorch's MPS backend each step costs about the same as
on the CPU (~39 ms for 24 layers at batch 3 on an M1): the step is bound by the cost of launching its small kernels,
not by arithmetic. Here a decode step is one compiled MLX graph over key/value caches of a fixed size, so it is
built once and then only run.

MLXDecoder.infer_panel_batch_infer is a drop-in for upstream's method: the same arguments, the same results (a list
of token tensors that start with the prompt's tokens, and the step at which each sequence ended), the same rules
(at least 11 tokens before EOS, a sequence stops at a sampled EOS or when the most likely token is EOS, upstream's
early stop), and the same sampling (repetition penalty over every token so far, top-p, temperature, top-k, then one
draw by the exponential race). A finished sequence stays in the batch until the run ends, its tokens no longer
read, so the step keeps its shape (upstream drops it to save work; at these batch sizes the step costs the same).
The text side (phoneme and BERT embeddings, positions, left padding) is computed by upstream's own torch modules
once per run, so the decoder starts from exactly upstream's input. Random draws come from MLX, seeded from torch's
generator, so a fixed --seed still gives the same take each time.
"""
from __future__ import annotations

import math
from functools import partial
from typing import Any

import numpy as np

import mlx.core as mx

MIN_TOKENS = 11          # upstream: no EOS before 11 tokens (0.4 s)
MAX_STEPS = 1500         # upstream's hard limit per run
CHUNK = 256              # the key/value caches grow by this many positions at a time (one compiled step per size)
CACHE_LIMIT = 64 << 20   # MLX's buffer cache: capped, and emptied after each run (memory is shared with the CPU)


class MLXDecoder:
    """MLX copy of one upstream Text2SemanticDecoder's weights, with its batched inference loop."""

    def __init__(self, model: Any) -> None:
        import torch
        self.model = model                       # upstream's decoder: its text side runs as it is
        self.eos = int(model.EOS)
        self.vocab = int(model.vocab_size)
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
        self._step = partial(mx.compile, inputs=[mx.random.state], outputs=[mx.random.state])(self._decode_step)

    # ---- the transformer ----
    def _attend(self, L: dict, x: mx.array):
        b, t, _ = x.shape
        q, k, v = mx.split(x @ L["qkv_w"] + L["qkv_b"], 3, axis=-1)
        return (a.reshape(b, t, self.heads, -1).transpose(0, 2, 1, 3) for a in (q, k, v))

    def _finish(self, L: dict, x: mx.array, attn: mx.array) -> mx.array:
        b, _, t, _ = attn.shape
        x = x + attn.transpose(0, 2, 1, 3).reshape(b, t, self.dim) @ L["out_w"] + L["out_b"]
        x = mx.fast.layer_norm(x, L["n1_w"], L["n1_b"], L["n1_eps"])
        x = x + mx.maximum(x @ L["w1"] + L["b1"], 0) @ L["w2"] + L["b2"]
        return mx.fast.layer_norm(x, L["n2_w"], L["n2_b"], L["n2_eps"])

    def _prompt_pass(self, x: mx.array, mask: mx.array) -> tuple[mx.array, list, list]:
        ks, vs = [], []
        for L in self.layers:
            q, k, v = self._attend(L, x)
            x = self._finish(L, x, mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask))
            ks.append(k)
            vs.append(v)
        return x[:, -1] @ self.predict_w, ks, vs

    # ---- sampling, as upstream's AR.models.utils.logits_to_probs + multinomial_sample_one_no_sync ----
    def _sample(self, logits: mx.array, seen: mx.array, eos_ok: mx.array, top_k: int, top_p: float,
                temperature: float, repetition_penalty: float) -> tuple[mx.array, mx.array]:
        """(sampled token, most likely token) per row. ``seen`` marks every token a row has so far (upstream gathers
        and scatters over that list: the same thing). Upstream penalizes its logits in place, so its check for a
        most likely EOS sees the penalized ones; so does this one. Before MIN_TOKENS upstream cuts EOS's column off;
        here it is -inf, which leaves the softmax, top-k and argmax over the other tokens the same."""
        logits = mx.where(eos_ok | (mx.arange(self.vocab) != self.eos), logits, -mx.inf)
        if repetition_penalty != 1.0:
            logits = mx.where(seen, mx.where(logits < 0, logits * repetition_penalty, logits / repetition_penalty),
                              logits)
        greedy = mx.argmax(logits, axis=-1)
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
        return mx.argmax(probs / q, axis=-1), greedy

    def _decode_step(self, tok, cpos, pe, ks, vs, pad, seen, eos_ok, top_k, top_p, temperature, repetition_penalty):
        """One token for every row: embed ``tok`` at its position, write its keys and values at cache position
        ``cpos``, attend to every filled position but x's left padding, sample. Compiled once per cache size."""
        x = (self.audio_emb[tok] * self.audio_x_scale + self.audio_alpha * self.audio_pe[pe])[:, None, :]
        cap = ks[0].shape[2]
        visible = (mx.arange(cap)[None, :] <= cpos) & ~pad
        mask = mx.where(visible, 0.0, -mx.inf)[:, None, None, :]
        out_k, out_v = [], []
        for L, K, V in zip(self.layers, ks, vs):
            q, k, v = self._attend(L, x)
            K = mx.slice_update(K, k, cpos.reshape(1), axes=(2,))
            V = mx.slice_update(V, v, cpos.reshape(1), axes=(2,))
            x = self._finish(L, x, mx.fast.scaled_dot_product_attention(q, K, V, scale=self.scale, mask=mask))
            out_k.append(K)
            out_v.append(V)
        sample, greedy = self._sample(x[:, -1] @ self.predict_w, seen, eos_ok, top_k, top_p, temperature,
                                      repetition_penalty)
        seen = seen | (mx.arange(self.vocab)[None, :] == sample[:, None])
        return sample, greedy, out_k, out_v, seen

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
        prompt_np = prompts.cpu().numpy().astype(np.int32)
        bsz, prefix_len = prompt_np.shape
        x_len, src = xs.shape[1], xs.shape[1] + prefix_len
        mx.random.seed(int(torch.randint(0, 2**31 - 1, (1,)).item()))   # follows upstream's set_seed(seed)
        sampling = (top_k, top_p, temperature, repetition_penalty)

        # prompt pass, True = masked: x rows see x; y rows see x and earlier y; nobody sees left padding of x
        pad = np.zeros((bsz, src), dtype=bool)
        for i, n in enumerate(lens):
            pad[i, : max_len - n] = True
        causal = np.zeros((src, src), dtype=bool)
        causal[:x_len, x_len:] = True
        causal[x_len:, x_len:] = np.triu(np.ones((prefix_len, prefix_len), dtype=bool), 1)
        mask = mx.array(np.where(causal[None] | pad[:, None, :], -np.inf, 0.0).astype(np.float32))[:, None]
        logits, ks, vs = self._prompt_pass(mx.array(xy), mask)
        seen = mx.put_along_axis(mx.zeros((bsz, self.vocab), dtype=mx.bool_), mx.array(prompt_np),
                                 mx.array(True), axis=1)
        sample, greedy = self._sample(logits, seen, mx.array(False), *sampling)
        seen = seen | (mx.arange(self.vocab)[None, :] == sample[:, None])

        cap = src
        tokens: list[np.ndarray] = []                 # the sampled token of every row, per step
        idx_list: list = [None] * bsz
        for idx in range(MAX_STEPS):
            s, g = np.array(sample), np.array(greedy)    # waits for this step
            tokens.append(s)
            for i in np.flatnonzero((s == self.eos) | (g == self.eos)):
                if idx_list[i] is None:
                    idx_list[i] = idx
            stop = (early_stop_num != -1 and idx + 1 > early_stop_num) or idx == MAX_STEPS - 1
            if stop or None not in idx_list:
                for i in range(bsz):
                    if idx_list[i] is None:
                        idx_list[i] = idx
                break
            cpos = src + idx                          # where this step's token goes in the caches
            if cpos >= cap:          # grow the caches (and the padding mask) to the next multiple of CHUNK
                cap = (cpos // CHUNK + 1) * CHUNK
                ks = [mx.concatenate([k, mx.zeros((*k.shape[:2], cap - k.shape[2], k.shape[3]))], axis=2) for k in ks]
                vs = [mx.concatenate([v, mx.zeros((*v.shape[:2], cap - v.shape[2], v.shape[3]))], axis=2) for v in vs]
                pad_cap = mx.array(np.concatenate([pad, np.zeros((bsz, cap - src), dtype=bool)], axis=1))
            sample, greedy, ks, vs, seen = self._step(
                sample.astype(mx.int32), mx.array(cpos, dtype=mx.int32), mx.array(prefix_len + idx, dtype=mx.int32),
                ks, vs, pad_cap, seen, mx.array(idx + 1 >= MIN_TOKENS), *sampling)
            mx.async_eval(sample, greedy, ks, vs, seen)
        gen = np.stack(tokens, axis=1)                # (B, steps)
        out = [np.concatenate([prompt_np[i], gen[i, :idx_list[i]]]).astype(np.int64) for i in range(bsz)]
        del ks, vs, seen, sample, greedy
        mx.clear_cache()
        return [torch.from_numpy(t).to(device) for t in out], idx_list
