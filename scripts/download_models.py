"""Download model files from Hugging Face repos listed in models/models.json.
An entry ending in '/' is downloaded as a whole folder."""
import argparse
import json
import os
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "models" / "models.json"


def models_dir() -> Path:
    return Path(os.environ.get("VOX_MODELS_DIR", Path.home() / "voxauth_models"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*", help="models to download (default: all)")
    parser.add_argument("--allow-unpinned", action="store_true",
                        help="use branch 'main' when no commit SHA is set (dev only)")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        print("HF_TOKEN is not set. Set it and open a new terminal.")
        return 1

    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))["models"]
    names = args.names or list(registry)

    for name in names:
        if name not in registry:
            print(f"Unknown model: {name}")
            return 1
        entry = registry[name]
        revision = entry["revision"]
        if revision.startswith("REPLACE"):
            if not args.allow_unpinned:
                print(f"[skip] {name}: no commit SHA set in models.json")
                continue
            revision = "main"
        dest = models_dir() / name
        dest.mkdir(parents=True, exist_ok=True)
        for filename in entry["files"]:
            if filename.endswith("/"):
                snapshot_download(
                    repo_id=entry["repo"], revision=revision, token=token,
                    allow_patterns=[filename + "*"], local_dir=dest,
                )
                print(f"[ok] {name}/{filename} (folder) -> {dest / filename}")
            else:
                path = hf_hub_download(
                    repo_id=entry["repo"], filename=filename, revision=revision,
                    token=token, local_dir=dest,
                )
                print(f"[ok] {name}/{filename} -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())