import math

import pytest

from src.deepfake_detection.scores import p_fake_from_logits


def test_equal_logits_give_half():
    assert p_fake_from_logits([1.0, 1.0]) == pytest.approx(0.5)


def test_spoof_logit_higher_means_fake():
    assert p_fake_from_logits([3.0, -1.0]) > 0.9
    assert p_fake_from_logits([-1.0, 3.0]) < 0.1


def test_matches_softmax():
    l0, l1 = 0.7, -0.4
    expected = math.exp(l0) / (math.exp(l0) + math.exp(l1))
    assert p_fake_from_logits([l0, l1]) == pytest.approx(expected)


def test_extreme_logits_do_not_overflow():
    assert p_fake_from_logits([2000.0, -2000.0]) == pytest.approx(1.0)
    assert p_fake_from_logits([-2000.0, 2000.0]) == pytest.approx(0.0)


def test_wrong_length_rejected():
    with pytest.raises(ValueError):
        p_fake_from_logits([1.0, 2.0, 3.0])