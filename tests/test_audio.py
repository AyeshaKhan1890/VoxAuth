import numpy as np
import pytest

from src.common.audio import crop_or_pad, to_mono


def test_long_audio_is_cropped_to_first_samples():
    wav = np.arange(100, dtype="float32")
    out = crop_or_pad(wav, 10)
    assert len(out) == 10
    assert (out == wav[:10]).all()


def test_short_audio_is_repeat_padded():
    out = crop_or_pad(np.array([1, 2, 3], dtype="float32"), 8)
    assert out.tolist() == [1, 2, 3, 1, 2, 3, 1, 2]


def test_exact_length_unchanged():
    wav = np.ones(5, dtype="float32")
    assert len(crop_or_pad(wav, 5)) == 5


def test_empty_audio_rejected():
    with pytest.raises(ValueError):
        crop_or_pad(np.array([], dtype="float32"), 10)


def test_stereo_to_mono():
    stereo = np.array([[1.0, 3.0], [2.0, 4.0]], dtype="float32")
    assert to_mono(stereo).tolist() == [2.0, 3.0]