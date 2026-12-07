"""Loads both detectors once and scores one audio file."""
import json
import os
from pathlib import Path

import torch

from src.common.audio import TARGET_SR, crop_or_pad, load_audio

from .fusion import DEFAULT_CONFIG, fuse
from .networks import build_model
from .scores import p_fake_from_logits

ROOT = Path(__file__).resolve().parents[2]


def models_dir() -> Path:
    return Path(os.environ.get("VOX_MODELS_DIR", Path.home() / "voxauth_models"))


class Detector:
    def __init__(self, cfg=DEFAULT_CONFIG):
        torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
        self.cfg = cfg
        registry = json.loads((ROOT / "models" / "models.json").read_text(encoding="utf-8"))["models"]
        self.models, self.crops = {}, {}
        for name in ("aasist", "whisper"):
            entry = registry[name]
            ckpt = models_dir() / name / entry["files"][0]
            if not ckpt.exists():
                raise FileNotFoundError(f"{ckpt} missing. Run: python scripts/download_models.py")
            model = build_model(name)
            state = torch.load(ckpt, map_location="cpu", weights_only=True)["model"]
            model.load_state_dict(state, strict=True)  # fails loudly on any mismatch
            self.models[name] = model.eval()
            self.crops[name] = entry["crop_samples"]

    def predict(self, path) -> dict:
        try:
            wav = load_audio(path)
        except Exception as e:
            raise ValueError(f"could not read audio file: {e}")
        if len(wav) < TARGET_SR // 10:
            raise ValueError("audio too short (under 0.1 s)")
        p = {}
        with torch.inference_mode():
            for name, model in self.models.items():
                x = torch.from_numpy(crop_or_pad(wav, self.crops[name])).unsqueeze(0)
                p[name] = p_fake_from_logits(model(x)[0].tolist())
        out = fuse(p["aasist"], p["whisper"], self.cfg)
        out["duration_seconds"] = round(len(wav) / TARGET_SR, 2)
        out["seconds_analysed"] = {
            n: round(min(len(wav), c) / TARGET_SR, 2) for n, c in self.crops.items()
        }
        return out