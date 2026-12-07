"""Sliding-window helpers and clip-level verdict. No torch import, so CI can test it."""
from dataclasses import dataclass


@dataclass(frozen=True)
class WindowConfig:
    hop_s: float = 2.0
    t_lo: float = 0.4          # window/clip is "low" (authentic) at or below this
    t_hi: float = 0.6          # window/clip is "high" (fake) at or above this
    strong_lo: float = 0.2     # mean at or below this -> high confidence REAL
    strong_hi: float = 0.8     # mean at or above this -> high confidence FAKE
    partial_share: float = 0.25  # share of flagged windows that makes a clip PARTIAL
    version: str = "aasist-0.4-0.6-hop2"

    def __post_init__(self):
        if not (0.0 <= self.strong_lo <= self.t_lo < self.t_hi <= self.strong_hi <= 1.0):
            raise ValueError("need 0 <= strong_lo <= t_lo < t_hi <= strong_hi <= 1")
        if self.hop_s <= 0 or not (0.0 < self.partial_share <= 1.0):
            raise ValueError("bad hop_s or partial_share")


DEFAULT_WINDOW_CONFIG = WindowConfig()


def band(p, lo, hi):
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"probability out of range: {p}")
    if p <= lo:
        return "low"
    if p >= hi:
        return "high"
    return "mid"


def window_spans(n_samples, win, hop):
    """(start, end) sample spans. The last window is aligned to the end of the clip."""
    if n_samples <= 0 or win <= 0 or hop <= 0:
        raise ValueError("n_samples, win and hop must be positive")
    if n_samples <= win:
        return [(0, n_samples)]
    starts = list(range(0, n_samples - win + 1, hop))
    if starts[-1] + win < n_samples:
        starts.append(n_samples - win)
    return [(s, s + win) for s in starts]


def _merge(segments):
    merged = []
    for s, e in segments:
        if merged and s <= merged[-1][1] + 1e-9:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [{"start": s, "end": e} for s, e in merged]


def summarize(probs, spans, sr, cfg=DEFAULT_WINDOW_CONFIG):
    if not probs or len(probs) != len(spans):
        raise ValueError("need one probability per window")
    n = len(probs)
    mean = sum(probs) / n
    share = sum(p >= cfg.t_hi for p in probs) / n

    if mean >= cfg.t_hi:
        verdict, level = "FAKE", ("high" if mean >= cfg.strong_hi else "medium")
    elif share >= cfg.partial_share:
        verdict, level = "PARTIAL", "medium"
    elif mean <= cfg.t_lo:
        verdict, level = "REAL", ("high" if mean <= cfg.strong_lo else "medium")
    else:
        verdict, level = "UNCERTAIN", "low"

    windows = [
        {
            "start": round(s / sr, 2),
            "end": round(e / sr, 2),
            "p_fake": round(p, 4),
            "band": band(p, cfg.t_lo, cfg.t_hi),
        }
        for (s, e), p in zip(spans, probs)
    ]
    flagged = [(w["start"], w["end"]) for w in windows if w["band"] == "high"]
    return {
        "verdict": verdict,
        "confidence_level": level,
        "score": round(mean, 4),
        "max_score": round(max(probs), 4),
        "fake_share": round(share, 4),
        "fake_segments": _merge(flagged),
        "windows": windows,
        "config_version": cfg.version,
    }