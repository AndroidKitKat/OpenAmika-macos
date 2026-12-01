"""SenseVoiceSmall on MLX, Apple's own array framework: what her ears run on Apple Silicon (speech_device "mlx").

The network is mlx-audio's port of SenseVoiceSmall, with the weights of speech/models/model.pt (the file PyTorch loads,
pinned by SHA-256), its am.mvn normalisation and its tokenizer. inference() takes and returns what model.py's
SenseVoiceSmall.inference does, and decodes the same way (greedy CTC over every frame, the four tag frames included),
so speech/api.py reads `<|en|><|NEUTRAL|><|Speech|><|withitn|>text` from either. On an M1 the six test clips came out
byte for byte as PyTorch's, tags included, in about 45 ms against about 125 ms on PyTorch's mps.
"""
from __future__ import annotations

import os
import time

import numpy as np

EMO_UNK = 25009                  # <|EMO_UNKNOWN|>: ban_emo_unk forbids it, as model.py does


class SenseVoiceMlx:
    def __init__(self, model):
        self.model = model

    @classmethod
    def from_pretrained(cls, model_dir: str) -> "SenseVoiceMlx":
        import mlx.core as mx
        import torch
        import yaml
        from mlx_audio.stt.models.sensevoice.config import ModelConfig
        from mlx_audio.stt.models.sensevoice.sensevoice import SenseVoiceSmall

        with open(os.path.join(model_dir, "config.yaml"), encoding="utf-8") as f:
            conf = yaml.safe_load(f)
        model = SenseVoiceSmall(ModelConfig.from_dict({"encoder_conf": conf["encoder_conf"],
                                                       "frontend_conf": conf["frontend_conf"]}))
        state = torch.load(os.path.join(model_dir, "model.pt"), map_location="cpu", weights_only=True)
        weights = model.sanitize({k: mx.array(v.float().numpy()) for k, v in state.items()})
        model.load_weights(list(weights.items()), strict=True)
        SenseVoiceSmall.post_load_hook(model, model_dir)        # am.mvn and the sentencepiece tokenizer
        if model._cmvn_means is None or model._tokenizer is None:
            raise RuntimeError(f"{model_dir} lacks am.mvn or chn_jpn_yue_eng_ko_spectok.bpe.model")
        mx.eval(model.parameters())
        return cls(model)

    def transcribe(self, audio: np.ndarray, language: str = "auto", use_itn: bool = True,
                   ban_emo_unk: bool = False) -> str:
        """The raw text of 16 kHz mono float audio, tags first."""
        import mlx.core as mx
        feats = self.model._extract_features(mx.array(audio, dtype=mx.float32))[None]
        log_probs = self.model(feats, language=language, use_itn=use_itn)[0]
        if ban_emo_unk:
            log_probs[:, EMO_UNK] = -float("inf")
        ids = np.array(mx.argmax(log_probs, axis=-1))
        keep = np.concatenate([[True], ids[1:] != ids[:-1]]) if ids.size else ids.astype(bool)
        return self.model._tokenizer.decode([int(t) for t in ids[keep] if t != self.model.blank_id])

    def inference(self, data_in, language: str = "auto", use_itn: bool = False, ban_emo_unk: bool = False,
                  key: list = ("wav_file_tmp_name",), fs: int = 16000, **kwargs):
        """model.py's SenseVoiceSmall.inference for a list of 16 kHz waveforms: ([{key, text}], meta)."""
        t0 = time.perf_counter()
        keys = list(key) * len(data_in) if len(key) < len(data_in) else list(key)
        results = [{"key": k, "text": self.transcribe(np.asarray(a, dtype=np.float32), language, use_itn, ban_emo_unk)}
                   for k, a in zip(keys, data_in)]
        return results, {"inference": f"{time.perf_counter() - t0:0.3f}"}
