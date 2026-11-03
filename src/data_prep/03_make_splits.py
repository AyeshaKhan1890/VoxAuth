"""Step 3: speaker-disjoint train/val/test split + manifests + leakage checks.

Reads  <data_root>/processed/cv_ur/clean_metadata.csv  (from step 2)
Writes (small files, commit these):
    data/manifests/generation_{train,val,test}.csv
    data/manifests/detection_real_{train,val,test}.csv   (real class only; fakes added later)
    data/manifests/speaker_stats_train.csv               (who is usable for TTS)
    results/data_prep/splits_summary.json
Writes (private, NOT committed, stays under data_root):
    processed/cv_ur/speaker_map.csv                      (raw client_id <-> spk_XXXX)

Usage (from repo root):
    python src/data_prep/03_make_splits.py
"""
import json
import random

import pandas as pd

from common_io import load_config

SPLITS = ("train", "val", "test")


def assign_speakers(meta, cfg_s):
    """Shuffle speakers (fixed seed) and fill splits until each reaches its clip share."""
    rng = random.Random(cfg_s["seed"])
    counts = meta.groupby("speaker_id").size()
    speakers = sorted(counts.index)
    rng.shuffle(speakers)
    total = int(counts.sum())
    t_end = cfg_s["train"] * total
    v_end = (cfg_s["train"] + cfg_s["val"]) * total
    mapping, cum = {}, 0
    for s in speakers:
        mapping[s] = "train" if cum < t_end else ("val" if cum < v_end else "test")
        cum += int(counts[s])
    return mapping


def check_no_leakage(meta, enforce_sentences):
    """Hard checks. Raises SystemExit if anything leaks between splits."""
    by = {s: meta[meta["split"] == s] for s in SPLITS}
    problems = []
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            if set(by[a]["speaker_id"]) & set(by[b]["speaker_id"]):
                problems.append(f"speaker overlap: {a} & {b}")
            if set(by[a]["audio_path"]) & set(by[b]["audio_path"]):
                problems.append(f"audio file overlap: {a} & {b}")
            if enforce_sentences and set(by[a]["transcript"]) & set(by[b]["transcript"]):
                problems.append(f"sentence overlap: {a} & {b}")
    if problems:
        raise SystemExit("LEAKAGE CHECK FAILED:\n  " + "\n  ".join(problems))
    print("Leakage check passed: no shared speakers, audio files"
          + (", or sentences" if enforce_sentences else "") + " between splits.")


def main():
    cfg = load_config()
    cs = cfg["splits"]
    src = cfg["sources"]["common_voice_ur"]
    proc = cfg["data_root"] / src["processed_dir"]
    meta = pd.read_csv(proc / "clean_metadata.csv", dtype=str, keep_default_na=False,
                       encoding="utf-8")
    meta["duration"] = meta["duration"].astype(float)

    # Anonymise speakers: raw Common Voice hash -> spk_0001 ... (map stays private)
    raw_ids = sorted(meta["speaker_raw"].unique())
    spk_map = {r: f"spk_{i + 1:04d}" for i, r in enumerate(raw_ids)}
    meta["speaker_id"] = meta["speaker_raw"].map(spk_map)
    pd.DataFrame({"speaker_raw": list(spk_map), "speaker_id": list(spk_map.values())}) \
        .to_csv(proc / "speaker_map.csv", index=False)

    meta["split"] = meta["speaker_id"].map(assign_speakers(meta, cs))

    # Same sentence must not be spoken in two splits. Evaluation sets are kept
    # intact (priority test > val > train): overlapping clips are removed from
    # the larger/less critical side.
    dropped = {"val": 0, "train": 0}
    if cs["enforce_sentence_disjoint"]:
        test_s = set(meta.loc[meta["split"] == "test", "transcript"])
        m = (meta["split"] == "val") & meta["transcript"].isin(test_s)
        dropped["val"] = int(m.sum())
        meta = meta[~m]
        val_s = set(meta.loc[meta["split"] == "val", "transcript"])
        m = (meta["split"] == "train") & meta["transcript"].isin(test_s | val_s)
        dropped["train"] = int(m.sum())
        meta = meta[~m]
        print(f"Sentence overlap removed: {dropped['train']} train clips, {dropped['val']} val clips "
              f"(test set untouched).")

    check_no_leakage(meta, cs["enforce_sentence_disjoint"])

    mdir = cfg["manifest_dir"]
    mdir.mkdir(parents=True, exist_ok=True)
    summary = {"seed": cs["seed"], "dropped_for_sentence_overlap": dropped, "splits": {}}
    # NB: speaker-disjointness is the hard guarantee; sentence-disjointness is on top of it.
    for s in SPLITS:
        d = meta[meta["split"] == s]
        d[["audio_path", "speaker_id", "transcript", "duration", "split", "gender", "age"]] \
            .to_csv(mdir / f"generation_{s}.csv", index=False, encoding="utf-8")
        det = pd.DataFrame({"audio_path": d["audio_path"], "label": "real",
                            "speaker_id": d["speaker_id"], "source": "commonvoice",
                            "duration": d["duration"], "split": s})
        det.to_csv(mdir / f"detection_real_{s}.csv", index=False, encoding="utf-8")
        summary["splits"][s] = {
            "clips": int(len(d)),
            "speakers": int(d["speaker_id"].nunique()),
            "hours": round(float(d["duration"].sum() / 3600), 2),
        }

    tr = meta[meta["split"] == "train"]
    st = tr.groupby("speaker_id").agg(
        n_clips=("audio_path", "count"), minutes=("duration", lambda x: round(x.sum() / 60, 1)),
        gender=("gender", lambda x: x.mode().iat[0]), age=("age", lambda x: x.mode().iat[0]),
    ).reset_index().sort_values("minutes", ascending=False)
    st["tts_candidate"] = st["minutes"] >= cs["tts_min_minutes"]
    st.to_csv(mdir / "speaker_stats_train.csv", index=False)
    summary["tts_candidate_speakers"] = int(st["tts_candidate"].sum())

    cfg["stats_dir"].mkdir(parents=True, exist_ok=True)
    with open(cfg["stats_dir"] / "splits_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
