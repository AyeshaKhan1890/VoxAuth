import pytest
from src.deepfake_detection.fusion import DEFAULT_CONFIG, FusionConfig, band, fuse

@pytest.mark.parametrize("p_a,p_w,expected", [
    (0.95, 0.95, "FAKE"),
    (0.05, 0.05, "REAL"),
    (0.95, 0.50, "LIKELY_FAKE"),
    (0.50, 0.95, "LIKELY_FAKE"),
    (0.05, 0.50, "LIKELY_REAL"),
    (0.50, 0.05, "LIKELY_REAL"),
    (0.50, 0.50, "UNCERTAIN"),
    (0.95, 0.05, "CONFLICT"),
    (0.05, 0.95, "CONFLICT"),
])
def test_all_nine_cells(p_a, p_w, expected):
    assert fuse(p_a, p_w)["verdict"] == expected


def test_boundaries_belong_to_outer_bands():
    lo, hi = 0.4, 0.6
    assert band(lo, lo, hi) == "low"
    assert band(hi, lo, hi) == "high"
    assert band(0.5, lo, hi) == "mid"


def test_default_config_boundaries():
    for m in ("aasist", "whisper"):
        lo, hi = DEFAULT_CONFIG.t_lo[m], DEFAULT_CONFIG.t_hi[m]
        assert band(lo, lo, hi) == "low"
        assert band(hi, lo, hi) == "high"


def test_output_has_both_model_scores():
    out = fuse(0.9, 0.1)
    assert out["models"]["aasist"]["p_fake"] == 0.9
    assert out["models"]["whisper"]["p_fake"] == 0.1


def test_invalid_probability_rejected():
    with pytest.raises(ValueError):
        fuse(1.2, 0.5)


def test_bad_config_rejected():
    with pytest.raises(ValueError):
        FusionConfig("x", {"aasist": 0.9, "whisper": 0.2},
                     {"aasist": 0.1, "whisper": 0.8},
                     {"aasist": 0.5, "whisper": 0.5})
