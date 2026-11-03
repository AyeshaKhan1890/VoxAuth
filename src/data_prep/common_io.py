"""Shared helpers for the data-prep scripts."""
import csv
import os
import re
import unicodedata
from pathlib import Path

import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent  # src/data_prep -> src -> repo root


def load_config(path=None):
    path = path or os.environ.get("VOX_CONFIG")  # optional override, handy for tests
    path = Path(path) if path else HERE / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = Path(cfg["data_root"])
    cfg["data_root"] = root if root.is_absolute() else (REPO_ROOT / root)
    for key in ("manifest_dir", "stats_dir"):
        p = Path(cfg[key])
        cfg[key] = p if p.is_absolute() else (REPO_ROOT / p)
    return cfg


def read_tsv(path):
    """Read a Common Voice TSV. QUOTE_NONE is required: sentences contain quotes."""
    return pd.read_csv(
        path,
        sep="\t",
        quoting=csv.QUOTE_NONE,
        encoding="utf-8",
        dtype=str,
        keep_default_na=False,
        on_bad_lines="warn",
    )


# Arabic-script letters that often sneak into Urdu text -> Urdu forms
_CHAR_MAP = {
    "ي": "ی",  # Arabic yeh -> Farsi/Urdu yeh
    "ى": "ی",  # alef maksura -> Urdu yeh
    "ك": "ک",  # Arabic kaf -> Urdu kaf
}
_ZERO_WIDTH = re.compile("[​‌‍‎‏﻿]")
_SPACES = re.compile(r"\s+")


def clean_text(s: str) -> str:
    """Light, conservative Urdu text normalisation for TTS/ASR."""
    s = unicodedata.normalize("NFC", s)
    s = _ZERO_WIDTH.sub("", s)
    for a, b in _CHAR_MAP.items():
        s = s.replace(a, b)
    s = _SPACES.sub(" ", s).strip()
    return s


def load_durations(raw_dir: Path) -> pd.DataFrame:
    """clip_durations.tsv -> DataFrame[path, duration_s]."""
    d = read_tsv(raw_dir / "clip_durations.tsv")
    cols = list(d.columns)
    path_col = "clip" if "clip" in cols else cols[0]
    dur_col = next((c for c in cols if c.lower().startswith("duration")), cols[1])
    out = pd.DataFrame(
        {
            "path": d[path_col],
            "duration_s": pd.to_numeric(d[dur_col], errors="coerce") / 1000.0,
        }
    )
    return out.drop_duplicates("path")
