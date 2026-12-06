"""AASIST-L and Whisper classifier. Both return logits (batch, 2): [spoof, bonafide]."""
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .aasist_model import Model as AASISTModel

HERE = Path(__file__).parent


class AASIST(nn.Module):
    def __init__(self):
        super().__init__()
        args = json.loads((HERE / "aasist_l.json").read_text())["model_config"]
        self.net = AASISTModel(args)

    def forward(self, x):
        _, logits = self.net(x)
        return logits


class WhisperClassifier(nn.Module):
    def __init__(self, pretrained_name="openai/whisper-small"):
        super().__init__()
        from transformers import WhisperFeatureExtractor, WhisperModel

        self.encoder = WhisperModel.from_pretrained(pretrained_name).encoder
        fe = WhisperFeatureExtractor.from_pretrained(pretrained_name)
        self.register_buffer("mel_filters", torch.tensor(fe.mel_filters, dtype=torch.float32), persistent=False)
        self.register_buffer("window", torch.hann_window(400), persistent=False)
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(self.encoder.config.d_model, 2))

    def log_mel(self, wav):
        wav = F.pad(wav, (0, 480000 - wav.shape[1]))
        stft = torch.stft(wav, 400, 160, window=self.window, return_complex=True)
        mag = stft[..., :-1].abs() ** 2
        mel = self.mel_filters.T @ mag
        log = torch.clamp(mel, min=1e-10).log10()
        log = torch.maximum(log, log.amax(dim=(1, 2), keepdim=True) - 8.0)
        return (log + 4.0) / 4.0

    def forward(self, wav):
        n = wav.shape[1] // 320
        feats = self.log_mel(wav.float())
        h = self.encoder(feats).last_hidden_state[:, :n]
        return self.head(h.mean(dim=1))


def build_model(name):
    if name == "aasist":
        return AASIST()
    if name == "whisper":
        return WhisperClassifier("openai/whisper-small")
    raise ValueError(f"Unknown model: {name}")