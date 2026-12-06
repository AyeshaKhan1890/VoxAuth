"""Audio loading and cropping, matching the detectors' training preprocessing:
mono, 16 kHz, first N samples, repeat-padded if shorter."""
import numpy as np

TARGET_SR = 16000


def to_mono(wav: np.ndarray) -> np.ndarray:
    return wav.mean(axis=1) if wav.ndim > 1 else wav


def crop_or_pad(wav: np.ndarray, crop: int) -> np.ndarray:
    n = len(wav)
    if n == 0:
        raise ValueError("empty audio")
    if n >= crop:
        return wav[:crop]
    return np.tile(wav, int(np.ceil(crop / n)))[:crop]


def load_audio(path, sr: int = TARGET_SR) -> np.ndarray:
    """Read a file, convert to mono float32 at `sr`. Needs soundfile (+ torchaudio to resample)."""
    import soundfile as sf

    wav, file_sr = sf.read(path, dtype="float32")
    wav = to_mono(wav)
    if file_sr != sr:
        import torch
        import torchaudio

        wav = torchaudio.functional.resample(torch.from_numpy(wav), file_sr, sr).numpy()
    return wav