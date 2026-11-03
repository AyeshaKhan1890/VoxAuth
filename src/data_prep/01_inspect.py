"""Step 1: inspect Common Voice Urdu and write a stats JSON.

Usage (from repo root):
    python src/data_prep/01_inspect.py
"""
import json
import os

import pandas as pd

from common_io import load_config, load_durations, read_tsv


def main():
    cfg = load_config()
    src = cfg["sources"]["common_voice_ur"]
    raw = cfg["data_root"] / src["raw_dir"]

    val = read_tsv(raw / "validated.tsv")
    dur = load_durations(raw)
    df = val.merge(dur, on="path", how="left")
    df["up_votes"] = pd.to_numeric(df["up_votes"], errors="coerce").fillna(0)
    df["down_votes"] = pd.to_numeric(df["down_votes"], errors="coerce").fillna(0)

    clips_on_disk = set(os.listdir(raw / "clips"))
    missing_file = int((~df["path"].isin(clips_on_disk)).sum())
    missing_dur = int(df["duration_s"].isna().sum())

    per_spk = df.groupby("client_id").agg(
        n=("path", "count"), sec=("duration_s", "sum")
    )
    stats = {
        "validated_clips": int(len(df)),
        "speakers": int(df["client_id"].nunique()),
        "hours": round(float(df["duration_s"].sum() / 3600), 2),
        "clips_missing_on_disk": missing_file,
        "clips_missing_duration": missing_dur,
        "empty_sentences": int((df["sentence"].str.strip() == "").sum()),
        "unique_sentences": int(df["sentence"].nunique()),
        "duration_percentiles_s": {
            str(q): round(float(df["duration_s"].quantile(q)), 2)
            for q in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
        },
        "clips_per_speaker": {
            "median": float(per_spk["n"].median()),
            "mean": round(float(per_spk["n"].mean()), 1),
            "max": int(per_spk["n"].max()),
            "speakers_with_>=100_clips": int((per_spk["n"] >= 100).sum()),
            "speakers_with_>=500_clips": int((per_spk["n"] >= 500).sum()),
        },
        "speakers_with_>=30_min": int((per_spk["sec"] >= 1800).sum()),
        "speakers_with_>=60_min": int((per_spk["sec"] >= 3600).sum()),
        "top10_speakers_by_minutes": [
            {"speaker_rank": i + 1, "clips": int(r.n), "minutes": round(r.sec / 60, 1)}
            for i, r in enumerate(per_spk.sort_values("sec", ascending=False).head(10).itertuples())
        ],
        "gender_clips": df["gender"].replace("", "unknown").value_counts().to_dict(),
        "age_clips": df["age"].replace("", "unknown").value_counts().to_dict(),
        "clips_with_down_votes>=up_votes": int((df["down_votes"] >= df["up_votes"]).sum()),
    }

    # Are the official splits speaker-disjoint?
    official = {}
    for name in ("train", "dev", "test"):
        f = raw / f"{name}.tsv"
        if f.exists():
            official[name] = set(read_tsv(f)["client_id"])
    overlap = {}
    names = list(official)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap[f"{names[i]}&{names[j]}"] = len(official[names[i]] & official[names[j]])
    stats["official_split_speaker_overlap"] = overlap

    print(json.dumps(stats, indent=2, ensure_ascii=False))
    cfg["stats_dir"].mkdir(parents=True, exist_ok=True)
    out = cfg["stats_dir"] / "inspect_common_voice_ur.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
