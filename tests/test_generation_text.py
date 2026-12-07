import pytest

from src.deepfake_generation.speaker_registry import generation_speakers, tacotron_speakers, vits_speakers
from src.deepfake_generation.text_clean import MAX_CHARS, clean_text


def test_clean_text_collapses_whitespace():
    assert clean_text("  یہ   ایک\nجملہ ہے  ") == "یہ ایک جملہ ہے"


def test_empty_rejected():
    with pytest.raises(ValueError):
        clean_text("   ")


def test_too_long_rejected():
    with pytest.raises(ValueError):
        clean_text("ا" * (MAX_CHARS + 1))


def test_non_urdu_rejected():
    with pytest.raises(ValueError):
        clean_text("hello world")


def test_invisible_marks_removed():
    assert clean_text("یہ\u200b جملہ\u200e") == "یہ جملہ"


def test_non_string_rejected():
    with pytest.raises(ValueError):
        clean_text(None)


REGISTRY = {
    "aasist": {"files": ["urdu/aasist_finetuned.pt"]},
    "vits_sp2_female": {"files": ["vits/sp2_female/"]},
    "vits_sp1_male": {"files": ["vits/sp1_male/"]},
    "tacotron": {"files": ["tacotron/tacotron_finetune.pth"]},
    "tacotron_vocoder": {"files": ["tacotron/tacotron_vocoder.pth"]},
}


def test_speakers_sorted_and_labelled():
    sp = vits_speakers(REGISTRY)
    assert [s["id"] for s in sp] == ["sp1_male", "sp2_female"]
    assert sp[0]["label"] == "Speaker 1 (male)"
    assert sp[0]["path"] == "vits/sp1_male"


def test_tacotron_and_generation_speakers():
    taco = tacotron_speakers(REGISTRY)
    assert len(taco) == 1
    assert taco[0]["id"] == "tacotron"
    assert taco[0]["model"] == "tacotron"

    all_sp = generation_speakers(REGISTRY)
    assert [s["id"] for s in all_sp] == ["sp1_male", "sp2_female", "tacotron"]
    assert [s["model"] for s in all_sp] == ["vits", "vits", "tacotron"]

    assert tacotron_speakers({"tacotron": {"files": ["a.pth"]}}) == []