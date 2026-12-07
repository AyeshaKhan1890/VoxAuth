import io
import numpy as np
import pytest
import soundfile as sf
import torch

from api.main import GenerateRequest, app, generate, speakers
from src.deepfake_generation.synthesizer import _encode_wav
from src.deepfake_generation.tacotron_model import HifiganGenerator, Tacotron2, TacotronUrduModel


def test_tacotron_and_hifigan_shapes():
    taco = Tacotron2(num_chars=16, out_channels=80).eval()
    voc = HifiganGenerator(in_channels=80, upsample_initial_channel=128).eval()

    ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    with torch.inference_mode():
        mel = taco.inference(ids, max_steps=12)
        assert mel.ndim == 3 and mel.shape[0] == 1 and mel.shape[1] == 80
        assert 1 <= mel.shape[2] <= 12

        wav = voc(mel)
    assert wav.shape[0] == 1 and wav.shape[1] == 1
    assert wav.shape[2] == mel.shape[2] * 256


def test_tacotron_encode_text_fallbacks_and_errors():
    stub = TacotronUrduModel.__new__(TacotronUrduModel)
    stub.char_to_id = {" ": 0, "ی": 1, "ک": 2, "ا": 3}

    # Arabic Yeh (\u064a), Arabic Kaf (\u0643), ZWNJ (\u200c) should normalize cleanly
    assert stub.encode_text("\u064a\u200c\u0643 \u0627") == [1, 2, 0, 3]

    with pytest.raises(ValueError, match="None of these characters"):
        stub.encode_text("12345")


def test_encode_wav_roundtrip():
    wav = np.sin(np.linspace(0, 2 * np.pi, 1600)).astype("float32") * 2.0
    raw = _encode_wav(wav, 22050)
    assert raw[:4] == b"RIFF"
    data, sr = sf.read(io.BytesIO(raw), dtype="float32")
    assert sr == 22050
    assert len(data) == 1600
    assert np.max(np.abs(data)) <= 1.0


def test_api_speakers_and_generate_handlers():
    class _FakeSynth:
        def speakers(self):
            return [
                {"id": "sp1_male", "label": "Speaker 1 (male)", "gender": "male", "model": "vits", "model_label": "MMS-VITS", "language": "ur", "sample_rate": 16000, "available": True},
                {"id": "tacotron", "label": "Tacotron 2 (Urdu)", "gender": "single", "model": "tacotron", "model_label": "Tacotron 2 + HiFi-GAN", "language": "ur", "sample_rate": 22050, "available": True},
            ]

        def speaker_meta(self, speaker_id):
            return next((s for s in self.speakers() if s["id"] == speaker_id), None)

        def synthesize(self, text, speaker_id):
            sr = 22050 if speaker_id == "tacotron" else 16000
            return _encode_wav(np.zeros(400, dtype="float32"), sr)

    prev_synth = getattr(app.state, "synthesizer", None)
    prev_loaded = getattr(app.state, "generator_loaded", False)
    try:
        app.state.synthesizer = _FakeSynth()
        app.state.generator_loaded = True
        sp_resp = speakers()
        assert sp_resp["generator_loaded"] is True
        assert [s["id"] for s in sp_resp["speakers"]] == ["sp1_male", "tacotron"]

        resp = generate(GenerateRequest(text="سلام", speaker="tacotron", language="ur"))
        assert resp.status_code == 200
        assert resp.media_type == "audio/wav"
        assert resp.headers["X-Model"] == "tacotron"
        assert resp.headers["X-Sample-Rate"] == "22050"
        assert resp.body[:4] == b"RIFF"
    finally:
        app.state.synthesizer = prev_synth
        app.state.generator_loaded = prev_loaded
