"""Convert raw model logits to p_fake. No torch import, so CI can test it."""
import math
from collections.abc import Sequence

SPOOF_INDEX = 0     # as trained: index 0 = spoof
BONAFIDE_INDEX = 1  # index 1 = bonafide (real)


def p_fake_from_logits(logits: Sequence[float]) -> float:
    """Same as softmax(logits)[SPOOF_INDEX], computed stably."""
    if len(logits) != 2:
        raise ValueError(f"expected 2 logits, got {len(logits)}")
    d = float(logits[SPOOF_INDEX]) - float(logits[BONAFIDE_INDEX])
    if d >= 0:
        return 1.0 / (1.0 + math.exp(-d))
    e = math.exp(d)
    return e / (1.0 + e)