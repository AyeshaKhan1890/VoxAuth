"""Score audio files in folders and summarise the verdicts.
Usage: python scripts/score_folder.py "real=C:\\clips\\real" "fake=C:\\clips\\fake" --limit 20
"""
import argparse
import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.deepfake_detection.detector import Detector  # noqa: E402

EXT = {".wav", ".flac", ".mp3", ".ogg"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+", help="label=folder")
    ap.add_argument("--limit", type=int, default=20)
    args = ap.parse_args()

    det = Detector()
    for item in args.folders:
        label, _, folder = item.partition("=")
        files = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in EXT)[: args.limit]
        verdicts = collections.Counter()
        a, w = [], []
        for f in files:
            try:
                r = det.predict(str(f))
            except ValueError as e:
                print("skip", f.name, e)
                continue
            verdicts[r["verdict"]] += 1
            a.append(r["models"]["aasist"]["p_fake"])
            w.append(r["models"]["whisper"]["p_fake"])
        n = len(a)
        print(f"\n[{label}] {n} files")
        print("  verdicts:", dict(verdicts))
        if n:
            print(f"  mean p_fake: aasist={sum(a)/n:.3f}  whisper={sum(w)/n:.3f}")


if __name__ == "__main__":
    main()