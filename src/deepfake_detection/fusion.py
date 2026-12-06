"""Fusion of AASIST and Whisper scores into one verdict. No torch import here."""
from dataclasses import dataclass

MODELS = ("aasist", "whisper")


@dataclass(frozen=True)
class FusionConfig:
    version: str
    t_lo: dict  # below this, the model says "real"
    t_hi: dict  # above this, the model says "fake"
    w: dict     # weights for the fused score; must sum to 1

    def __post_init__(self):
        for m in MODELS:
            if not (0.0 <= self.t_lo[m] < self.t_hi[m] <= 1.0):
                raise ValueError(f"{m}: need 0 <= t_lo < t_hi <= 1")
        if abs(sum(self.w[m] for m in MODELS) - 1.0) > 1e-6:
            raise ValueError("weights must sum to 1")


# PLACEHOLDER values. Replace with fitted values from scripts/fit_fusion.py.
DEFAULT_CONFIG = FusionConfig(
    version="interim-0.4-0.6",
    t_lo={"aasist": 0.4, "whisper": 0.4},
    t_hi={"aasist": 0.6, "whisper": 0.6},
    w={"aasist": 0.5, "whisper": 0.5},
)

RULES = {
    ("high", "high"): ("FAKE", "high"),
    ("low", "low"): ("REAL", "high"),
    ("high", "mid"): ("LIKELY_FAKE", "medium"),
    ("mid", "high"): ("LIKELY_FAKE", "medium"),
    ("low", "mid"): ("LIKELY_REAL", "medium"),
    ("mid", "low"): ("LIKELY_REAL", "medium"),
    ("mid", "mid"): ("UNCERTAIN", "low"),
    ("high", "low"): ("CONFLICT", "low"),
    ("low", "high"): ("CONFLICT", "low"),
}


def band(p, lo, hi):
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"probability out of range: {p}")
    if p <= lo:
        return "low"
    if p >= hi:
        return "high"
    return "mid"


def fuse(p_aasist, p_whisper, cfg=DEFAULT_CONFIG):
    b_a = band(p_aasist, cfg.t_lo["aasist"], cfg.t_hi["aasist"])
    b_w = band(p_whisper, cfg.t_lo["whisper"], cfg.t_hi["whisper"])
    verdict, level = RULES[(b_a, b_w)]
    return {
        "verdict": verdict,
        "confidence_level": level,
        "fused_score": cfg.w["aasist"] * p_aasist + cfg.w["whisper"] * p_whisper,
        "agreement": 1.0 - abs(p_aasist - p_whisper),
        "models": {
            "aasist": {"p_fake": p_aasist, "band": b_a},
            "whisper": {"p_fake": p_whisper, "band": b_w},
        },
        "config_version": cfg.version,
    }