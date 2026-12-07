"""Loads MMS-VITS and Tacotron 2 + HiFi-GAN models and turns Urdu text into WAV bytes."""
import io
import json
import logging
import os
import threading
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .speaker_registry import tacotron_speakers, vits_speakers
from .tacotron_model import TacotronUrduModel
from .text_clean import clean_text

log = logging.getLogger("voxauth.generation")
ROOT = Path(__file__).resolve().parents[2]
BASE_TOKENIZER = "facebook/mms-tts-urd-script_arabic"  # used only if a speaker folder has no tokenizer


def models_dir() -> Path:
    return Path(os.environ.get("VOX_MODELS_DIR", Path.home() / "voxauth_models"))


def _encode_wav(wav: np.ndarray, sample_rate: int) -> bytes:
    """Clip a float32 mono waveform and encode it as 16-bit PCM WAV bytes."""
    clipped = np.clip(wav.astype("float32"), -1.0, 1.0)
    buf = io.BytesIO()
    sf.write(buf, clipped, int(sample_rate), format="WAV", subtype="PCM_16")
    return buf.getvalue()


class Synthesizer:
    """Unified Urdu TTS synthesizer supporting both MMS-VITS speakers and Tacotron 2."""

    def __init__(self):
        torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
        registry = json.loads((ROOT / "models" / "models.json").read_text(encoding="utf-8"))["models"]
        self._lock = threading.Lock()  # one synthesis at a time keeps CPU use predictable
        self._voices = {}
        self._info = []
        self._meta_by_id = {}

        self._load_vits(registry)
        self._load_tacotron(registry)

        if not self._voices:
            raise RuntimeError("No TTS speakers (VITS or Tacotron 2) could be loaded.")

    def _register_speaker(self, sp: dict, synth_fn, sample_rate: int | None, ok: bool) -> None:
        info = {
            "id": sp["id"],
            "label": sp["label"],
            "gender": sp["gender"],
            "model": sp["model"],
            "model_label": sp["model_label"],
            "language": sp["language"],
            "sample_rate": sample_rate,
            "available": ok,
        }
        self._info.append(info)
        self._meta_by_id[sp["id"]] = info
        if ok and synth_fn is not None and sample_rate is not None:
            self._voices[sp["id"]] = (synth_fn, sample_rate)

    def _load_vits(self, registry: dict) -> None:
        vits_list = vits_speakers(registry)
        if not vits_list:
            return
        from transformers import AutoTokenizer, VitsModel

        for sp in vits_list:
            folder = models_dir() / sp["key"] / sp["path"]
            try:
                if not (folder / "config.json").exists():
                    raise FileNotFoundError(f"{folder} has no config.json. Run: python scripts/download_models.py")
                model = VitsModel.from_pretrained(str(folder)).eval()
                try:
                    tokenizer = AutoTokenizer.from_pretrained(str(folder))
                except Exception:
                    tokenizer = AutoTokenizer.from_pretrained(BASE_TOKENIZER)
                sr = int(model.config.sampling_rate)

                def _synth_vits(text: str, m=model, tok=tokenizer) -> np.ndarray:
                    inputs = tok(text, return_tensors="pt")
                    if inputs["input_ids"].shape[1] == 0:
                        raise ValueError("None of these characters are supported by the voice model.")
                    with torch.inference_mode():
                        return m(**inputs).waveform[0].cpu().numpy()

                self._register_speaker(sp, _synth_vits, sr, ok=True)
            except Exception:
                log.exception("Could not load VITS speaker %s", sp["id"])
                self._register_speaker(sp, None, None, ok=False)

    def _load_tacotron(self, registry: dict) -> None:
        for sp in tacotron_speakers(registry):
            acoustic_path = models_dir() / sp["key"] / sp["path"]
            vocoder_path = models_dir() / sp["vocoder_key"] / sp["vocoder_path"]
            try:
                if not acoustic_path.exists():
                    raise FileNotFoundError(f"{acoustic_path} missing. Run: python scripts/download_models.py")
                if not vocoder_path.exists():
                    raise FileNotFoundError(f"{vocoder_path} missing. Run: python scripts/download_models.py")
                taco = TacotronUrduModel(acoustic_path, vocoder_path)
                self._register_speaker(sp, taco.synthesize, taco.sample_rate, ok=True)
            except Exception:
                log.exception("Could not load Tacotron speaker %s", sp["id"])
                self._register_speaker(sp, None, None, ok=False)

    def speakers(self) -> list[dict]:
        return self._info

    def speaker_meta(self, speaker_id: str) -> dict | None:
        return self._meta_by_id.get(speaker_id)

    def synthesize(self, text: str, speaker_id: str) -> bytes:
        cleaned = clean_text(text)
        if speaker_id not in self._voices:
            raise ValueError("Unknown or unavailable speaker.")
        synth_fn, sample_rate = self._voices[speaker_id]
        with self._lock:
            wav = synth_fn(cleaned)
        return _encode_wav(wav, sample_rate)
