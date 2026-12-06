import json
from pathlib import Path

REGISTRY = Path(__file__).resolve().parents[1] / "models" / "models.json"


def test_registry_shape():
    models = json.loads(REGISTRY.read_text(encoding="utf-8"))["models"]
    assert models
    for name, entry in models.items():
        assert set(entry) >= {"repo", "revision", "files"}, name
        assert entry["files"], name