"""Step 2: filter validated clips, clean text, convert audio to 16 kHz mono.

Resumable: clips already converted are skipped, so you can stop (Ctrl+C) and
re-run. Needs ffmpeg on PATH.

Usage (from repo root):
    python src/data_prep/02_preprocess.py
    python src/data_prep/02_preprocess.py --limit 200     # quick trial run
"""
import argparse
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from tqdm import tqdm

from common_io import clean_text, load_config, load_durations, read_tsv


def convert(src, dst, sr, fmt):
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(src),
           "-ac", "1", "-ar", str(sr)]
    cmd += ["-c:a", "pcm_s16le"] if fmt == "wav" else ["-c:a", "flac"]
    cmd.append(str(dst))
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode == 0 and dst.exists() and dst.stat().st_size > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only process first N filtered clips")
    args = ap.parse_args()

    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found. Install it and make sure `ffmpeg -version` works.")

    cfg = load_config()
    a, t = cfg["audio"], cfg["text"]
    src = cfg["sources"]["common_voice_ur"]
    raw = cfg["data_root"] / src["raw_dir"]
    out_dir = cfg["data_root"] / src["processed_dir"]
    clips_out = out_dir / "clips"
    clips_out.mkdir(parents=True, exist_ok=True)

    df = read_tsv(raw / "validated.tsv").merge(load_durations(raw), on="path", how="left")
    n0 = len(df)
    log = {}

    df["up_votes"] = pd.to_numeric(df["up_votes"], errors="coerce").fillna(0)
    df["down_votes"] = pd.to_numeric(df["down_votes"], errors="coerce").fillna(0)
    df["transcript"] = df["sentence"].map(clean_text)

    on_disk = set(os.listdir(raw / "clips"))
    masks = {
        "missing_audio_file": ~df["path"].isin(on_disk),
        "missing_duration": df["duration_s"].isna(),
        "too_short": df["duration_s"] < a["min_duration_s"],
        "too_long": df["duration_s"] > a["max_duration_s"],
        "short_or_empty_text": df["transcript"].str.len() < t["min_chars"],
        "downvoted": df["down_votes"] >= df["up_votes"],
    }
    keep = pd.Series(True, index=df.index)
    for name, m in masks.items():
        log[name] = int((m & keep).sum())  # count each clip once, in order
        keep &= ~m
    df = df[keep].copy()
    if args.limit:
        df = df.head(args.limit)
    print(f"Validated clips: {n0} -> kept after filtering: {len(df)}")
    for k, v in log.items():
        print(f"  dropped ({k}): {v}")

    ext = a["format"]
    df["clip_id"] = df["path"].str.replace(r"\.mp3$", "", regex=True)
    df["out_path"] = df["clip_id"].map(lambda c: clips_out / f"{c}.{ext}")

    todo = [(raw / "clips" / p, o) for p, o in zip(df["path"], df["out_path"]) if not o.exists()]
    print(f"Converting {len(todo)} clips ({len(df) - len(todo)} already done) with {a['workers']} workers...")

    failed = set()
    with ThreadPoolExecutor(max_workers=a["workers"]) as ex:
        futs = list(tqdm(ex.map(lambda sd: convert(sd[0], sd[1], a["sample_rate"], ext), todo),
                         total=len(todo)))
    for (s, o), ok in zip(todo, futs):
        if not ok:
            failed.add(o)
            if o.exists():
                o.unlink()
    if failed:
        print(f"WARNING: {len(failed)} clips failed to convert and were dropped.")
    df = df[~df["out_path"].isin(failed)]

    meta = pd.DataFrame({
        "clip_id": df["clip_id"],
        "audio_path": df["clip_id"].map(lambda c: f"{src['processed_dir']}/clips/{c}.{ext}"),
        "speaker_raw": df["client_id"],
        "transcript": df["transcript"],
        "duration": df["duration_s"].round(3),
        "gender": df["gender"].replace("", "unknown"),
        "age": df["age"].replace("", "unknown"),
    })
    out = out_dir / "clean_metadata.csv"
    meta.to_csv(out, index=False, encoding="utf-8")
    print(f"Saved {len(meta)} rows -> {out}")


if __name__ == "__main__":
    main()
