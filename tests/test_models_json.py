import json
from pathlib import Path

REGISTRY = Path(__file__).resolve().parents[1] / "models" / "models.json"


def test_registry_shape():
    models = json.loads(REGISTRY.read_text(encoding="utf-8"))["models"]
    assert models
    for name, entry in models.items():
        assert set(entry) >= {"repo", "revision", "files"}, name
        assert entry["files"], name
    for name, entry in models.items():
        if name.startswith("aasist"):
            assert {"sample_rate", "crop_samples"} <= set(entry), name
    expected_tts = {"vits_sp1_male", "vits_sp2_female", "vits_sp3_male", "tacotron", "tacotron_vocoder"}
    assert expected_tts <= set(models)