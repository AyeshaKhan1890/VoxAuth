"""Score folders with the windowed AASIST detector.
Usage: python scripts/score_folder.py "real=DIR" "fake=DIR" --limit 40
"""
import argparse
import collections
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.deepfake_detection.detector import Detector  # noqa: E402

EXT = {".wav", ".flac", ".mp3", ".ogg"}


def auc(fake, real):
    if not fake or not real:
        return None
    return sum((f > r) + 0.5 * (f == r) for f in fake for r in real) / (len(fake) * len(real))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--limit", type=int, default=30)
    args = ap.parse_args()

    det = Detector()
    scores = {}
    for item in args.folders:
        label, _, folder = item.partition("=")
        files = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in EXT)
        random.Random(0).shuffle(files)
        verdicts, cols = collections.Counter(), {"mean": [], "max": []}
        for f in files[: args.limit]:
            try:
                r = det.predict(str(f))
            except ValueError as e:
                print("skip", f.name, e)
                continue
            verdicts[r["verdict"]] += 1
            cols["mean"].append(r["score"])
            cols["max"].append(r["max_score"])
        scores[label] = cols
        n = len(cols["mean"])
        print(f"\n[{label}] {n} files  verdicts: {dict(verdicts)}")
        if n:
            for k, v in cols.items():
                print(f"  {k:5s} mean={sum(v)/n:.3f}  share above 0.5={sum(x > 0.5 for x in v)/n:.0%}")
    if "real" in scores and "fake" in scores:
        print("\nAUC (1.0 perfect, 0.5 no signal):")
        for k in ("mean", "max"):
            print(f"  {k}: {auc(scores['fake'][k], scores['real'][k]):.3f}")


if __name__ == "__main__":
    main()