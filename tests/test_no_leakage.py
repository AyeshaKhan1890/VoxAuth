"""Anyone can run `pytest tests/` to confirm the committed manifests do not leak.

Skips automatically if the manifests have not been generated yet.
"""
from itertools import combinations
from pathlib import Path

import pandas as pd
import pytest

MANIFESTS = Path(__file__).resolve().parent.parent / "data" / "manifests"
SPLITS = ("train", "val", "test")


def _load(prefix):
    files = [MANIFESTS / f"{prefix}_{s}.csv" for s in SPLITS]
    if not all(f.exists() for f in files):
        pytest.skip(f"{prefix} manifests not generated yet")
    return {s: pd.read_csv(MANIFESTS / f"{prefix}_{s}.csv", dtype=str, keep_default_na=False)
            for s in SPLITS}


@pytest.mark.parametrize("prefix", ["generation", "detection_real"])
def test_speakers_disjoint(prefix):
    d = _load(prefix)
    for a, b in combinations(SPLITS, 2):
        assert not set(d[a]["speaker_id"]) & set(d[b]["speaker_id"]), f"{prefix}: {a}/{b} share speakers"


@pytest.mark.parametrize("prefix", ["generation", "detection_real"])
def test_audio_disjoint(prefix):
    d = _load(prefix)
    for a, b in combinations(SPLITS, 2):
        assert not set(d[a]["audio_path"]) & set(d[b]["audio_path"]), f"{prefix}: {a}/{b} share audio"


def test_generation_and_detection_use_same_split():
    g, r = _load("generation"), _load("detection_real")
    for s in SPLITS:
        assert set(g[s]["audio_path"]) == set(r[s]["audio_path"]), f"{s}: generation/detection mismatch"
