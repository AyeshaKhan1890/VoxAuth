"""Loads AASIST-L once and scores a clip with a sliding window."""
import json
import os
from pathlib import Path

import numpy as np
import torch

from src.common.audio import TARGET_SR, crop_or_pad, load_audio

from .networks import build_model
from .scores import p_fake_from_logits
from .windowing import DEFAULT_WINDOW_CONFIG, summarize, window_spans

ROOT = Path(__file__).resolve().parents[2]
MAX_SECONDS = 120  # longer clips: only the first 120 s are analysed
BATCH = 16


def models_dir() -> Path:
    return Path(os.environ.get("VOX_MODELS_DIR", Path.home() / "voxauth_models"))


class Detector:
    def __init__(self, cfg=DEFAULT_WINDOW_CONFIG):
        torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
        self.cfg = cfg
        registry = json.loads((ROOT / "models" / "models.json").read_text(encoding="utf-8"))["models"]
        entry = registry["aasist"]
        ckpt = models_dir() / "aasist" / entry["files"][0]
        if not ckpt.exists():
            raise FileNotFoundError(f"{ckpt} missing. Run: python scripts/download_models.py")
        model = build_model("aasist")
        state = torch.load(ckpt, map_location="cpu", weights_only=True)["model"]
        model.load_state_dict(state, strict=True)  # fails loudly on any mismatch
        self.model = model.eval()
        self.crop = int(entry["crop_samples"])  # 64000 samples = 4 s

    def predict(self, path) -> dict:
        try:
            wav = load_audio(path)
        except Exception as e:
            raise ValueError(f"could not read audio file: {e}")
        total = len(wav)
        if total < TARGET_SR // 10:
            raise ValueError("audio too short (under 0.1 s)")

        limit = MAX_SECONDS * TARGET_SR
        truncated = total > limit
        wav = wav[:limit]

        win = self.crop
        hop = int(self.cfg.hop_s * TARGET_SR)
        spans = window_spans(len(wav), win, hop)

        probs = []
        with torch.inference_mode():
            for i in range(0, len(spans), BATCH):
                chunk = spans[i:i + BATCH]
                x = torch.from_numpy(np.stack([crop_or_pad(wav[s:e], win) for s, e in chunk]))
                for logits in self.model(x).tolist():
                    probs.append(p_fake_from_logits(logits))

        out = summarize(probs, spans, TARGET_SR, self.cfg)
        out.update(
            model="aasist",
            window_seconds=round(win / TARGET_SR, 2),
            hop_seconds=self.cfg.hop_s,
            duration_seconds=round(total / TARGET_SR, 2),
            analysed_seconds=round(len(wav) / TARGET_SR, 2),
            truncated=truncated,
        )
        return out