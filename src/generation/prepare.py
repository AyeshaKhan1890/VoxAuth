"""Read-only manifest audit and reproducible, speaker-specific TTS input export.

Run from the repository root: python -m src.generation.prepare --help
Uses only the standard library; never modifies data/manifests.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import unicodedata
import wave
from collections import Counter
from itertools import combinations
from pathlib import Path, PurePosixPath, PureWindowsPath

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("train", "val", "test")
FIELDS = {"audio_path", "speaker_id", "transcript", "duration", "split", "gender", "age"}


def text_key(text):
    """Conservative evaluation key; preserve Urdu letters and diacritics."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def safe_relative(value):
    path = PurePosixPath(value)
    if (not value or "\\" in value or path.is_absolute()
            or PureWindowsPath(value).drive or ".." in path.parts):
        raise ValueError(f"Unsafe relative audio path: {value!r}")
    return path


def load_and_audit(manifest_dir):
    data, checksums = {}, {}
    for split in SPLITS:
        path = manifest_dir / f"generation_{split}.csv"
        rows = read_csv(path)
        if not rows:
            raise ValueError(f"Empty manifest: {path}")
        if not FIELDS <= rows[0].keys():
            raise ValueError(f"Missing columns in {path}: {FIELDS - rows[0].keys()}")
        seen = set()
        for row in rows:
            safe_relative(row["audio_path"])
            duration = float(row["duration"])
            if (row["split"] != split or not row["speaker_id"]
                    or not text_key(row["transcript"])
                    or not math.isfinite(duration) or duration <= 0):
                raise ValueError(f"Invalid row in {path}: {row['audio_path']}")
            if row["audio_path"] in seen:
                raise ValueError(f"Duplicate audio in {path}: {row['audio_path']}")
            seen.add(row["audio_path"])
        data[split] = rows
        checksums[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    overlaps = {}
    for a, b in combinations(SPLITS, 2):
        for field in ("speaker_id", "audio_path"):
            if {r[field] for r in data[a]} & {r[field] for r in data[b]}:
                raise ValueError(f"Leakage: {a} and {b} share {field}")
        overlaps[f"{a}/{b}"] = len(
            {text_key(r["transcript"]) for r in data[a]}
            & {text_key(r["transcript"]) for r in data[b]})
    stats_path = manifest_dir / "speaker_stats_train.csv"
    checksums[stats_path.name] = hashlib.sha256(stats_path.read_bytes()).hexdigest()
    stats = read_csv(stats_path)
    speakers = {r["speaker_id"] for r in data["train"]}
    if len(stats) != len(speakers) or {r["speaker_id"] for r in stats} != speakers:
        raise ValueError("Speaker stats do not match the training manifest; ask the data owner to rerun scripts.")
    counts = Counter(r["speaker_id"] for r in data["train"])
    minutes = Counter()
    for row in data["train"]:
        minutes[row["speaker_id"]] += float(row["duration"]) / 60
    for row in stats:
        speaker = row["speaker_id"]
        if int(row["n_clips"]) != counts[speaker] or abs(float(row["minutes"]) - minutes[speaker]) > 0.11:
            raise ValueError(f"Stale stats for {speaker}; ask the data owner to rerun scripts.")
    candidates = sorted(
        [r for r in stats if r["tts_candidate"].lower() == "true" and float(r["minutes"]) >= 30],
        key=lambda r: (-float(r["minutes"]), r["speaker_id"]))
    report = {
        "manifest_sha256": checksums,
        "splits": {s: {"clips": len(rows), "speakers": len({r['speaker_id'] for r in rows}),
                       "hours": round(sum(float(r['duration']) for r in rows) / 3600, 2)}
                   for s, rows in data.items()},
        "speaker_and_audio_disjoint": True,
        "shared_unique_transcripts_nfc_whitespace": overlaps,
        "tts_candidate_speakers": len(candidates),
        "ranked_candidates": candidates,
    }
    return data, report


def partition_speaker(rows, seed, fraction):
    """Keep duplicate transcripts together in a train-only development holdout."""
    keys = sorted({text_key(r["transcript"]) for r in rows})
    if len(keys) < 2:
        raise ValueError("Need at least two distinct transcripts per target speaker")
    random.Random(seed).shuffle(keys)
    count = min(len(keys) - 1, max(1, round(len(keys) * fraction)))
    heldout = set(keys[:count])
    return ([r for r in rows if text_key(r["transcript"]) not in heldout],
            [r for r in rows if text_key(r["transcript"]) in heldout])


def check_audio(rows, data_root):
    """Check all required train audio; fail rather than silently drop missing files."""
    root = data_root.resolve(strict=True)
    for row in rows:
        path = (root / row["audio_path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Audio escapes data root: {path}")
        if not path.is_file():
            raise ValueError(f"Missing audio: {path}")
        with wave.open(str(path), "rb") as audio:
            if audio.getnchannels() != 1 or audio.getframerate() != 16000 or audio.getsampwidth() != 2:
                raise ValueError(f"Expected 16 kHz mono PCM16 WAV: {path}")
            duration = audio.getnframes() / audio.getframerate()
            if abs(duration - float(row["duration"])) > 0.15:
                raise ValueError(f"Audio duration differs from manifest: {path}")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare(data, report, out, speakers, seed=42, fraction=0.05, prompt_limit=100, data_root=None):
    candidate_ids = {r["speaker_id"] for r in report["ranked_candidates"]}
    if not speakers or len(set(speakers)) != len(speakers) or not set(speakers) <= candidate_ids:
        raise ValueError("Select distinct training speakers marked tts_candidate with >=30 minutes")
    # Refuse writes into the committed manifest directory or an existing experiment.
    if out.exists():
        raise ValueError(f"Output already exists; use a new experiment directory: {out}")
    selected = [r for r in data["train"] if r["speaker_id"] in speakers]
    if data_root is not None:
        check_audio(selected, data_root)
    partitions = {s: partition_speaker([r for r in selected if r["speaker_id"] == s], seed, fraction)
                  for s in speakers}
    # Official val supplies text only. Never feed its unseen speakers to a
    # closed-set speaker embedding, and never include val recordings in training.
    train_text = {text_key(r["transcript"]) for r in data["train"]}
    prompts = {}
    for row in sorted(data["val"], key=lambda r: r["audio_path"]):
        key = text_key(row["transcript"])
        if key not in train_text:
            prompts.setdefault(key, {"transcript": row["transcript"], "text_source_split": "val",
                                     "source_audio_path": row["audio_path"],
                                     "source_speaker_id": row["speaker_id"]})
    prompt_rows = list(prompts.values())
    random.Random(seed).shuffle(prompt_rows)
    prompt_rows = prompt_rows[:prompt_limit]
    if not prompt_rows:
        raise ValueError("No unseen validation text available; coordinate an evaluation protocol with the data owner")
    out.mkdir(parents=True)
    for speaker, (train, dev) in partitions.items():
        target = out / speaker
        target.mkdir()
        write_jsonl(target / "train.jsonl", train)
        write_jsonl(target / "dev.jsonl", dev)
    write_jsonl(out / "quality_prompts_val.jsonl", prompt_rows)
    # Character inventory comes exclusively from the actual optimization rows.
    characters = sorted({char for train, _ in partitions.values()
                         for row in train for char in row["transcript"]})
    write_json(out / "characters.json", characters)
    recipe = {
        "seed": seed, "training_source_split": "train", "audio_verified": data_root is not None,
        "data_root": str(data_root.resolve()) if data_root else None,
        "source_sample_rate": 16000,
        "speakers": [{"speaker_id": s, "train_clips": len(partitions[s][0]),
                      "dev_clips": len(partitions[s][1])} for s in speakers],
        "development_policy": "transcript-grouped holdout from selected train speakers; not official val",
        "quality_policy": "official val text unseen in full train; synthesize in selected train voices",
        "quality_prompts": len(prompt_rows), "manifest_sha256": report["manifest_sha256"],
        "status": "inputs_prepared; models_not_trained",
    }
    write_json(out / "experiment.json", recipe)
    return recipe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, default=ROOT / "data/manifests")
    sub = parser.add_subparsers(dest="command", required=True)
    audit = sub.add_parser("audit")
    audit.add_argument("--output", type=Path)
    export = sub.add_parser("prepare")
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--speakers", nargs="+", default=["spk_0272", "spk_0297"])
    export.add_argument("--seed", type=int, default=42)
    export.add_argument("--dev-fraction", type=float, default=0.05)
    export.add_argument("--prompt-limit", type=int, default=100)
    export.add_argument("--data-root", type=Path, help="Verify every selected WAV; omit for manifest-only preparation")
    args = parser.parse_args()
    try:
        data, report = load_and_audit(args.manifest_dir)
        protected = (ROOT / "data/manifests").resolve()
        if args.output:
            dest = args.output.resolve()
            if any(p == dest or p in dest.parents for p in (protected, args.manifest_dir.resolve())):
                raise ValueError("Output must be outside the source manifest directory")
            sources = {f"generation_{s}.csv" for s in SPLITS} | {"speaker_stats_train.csv"}
            if dest.name in sources:
                raise ValueError("Output cannot use a source manifest filename")
        if args.command == "audit":
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                write_json(args.output, report)
            print(json.dumps({k: v for k, v in report.items() if k != "ranked_candidates"}, indent=2))
        else:
            if not 0 < args.dev_fraction < 1 or args.prompt_limit < 1:
                raise ValueError("dev-fraction must be between 0 and 1; prompt-limit must be positive")
            print(json.dumps(prepare(data, report, args.output, args.speakers, args.seed,
                                     args.dev_fraction, args.prompt_limit, args.data_root), indent=2))
    except (ValueError, OSError, KeyError, wave.Error) as exc:
        parser.exit(1, f"Preparation failed: {exc}\n")


if __name__ == "__main__":
    main()
