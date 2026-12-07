"""Turns VITS and Tacotron entries in models.json into speaker metadata. No torch import."""
import re

_VITS_PATTERN = re.compile(r"^vits_(sp(\d+)_(male|female))$")


def vits_speakers(registry):
    """Return sorted MMS-VITS speaker descriptors from a models.json mapping."""
    found = []
    for key, entry in registry.items():
        m = _VITS_PATTERN.match(key)
        if not m:
            continue
        speaker_id, number, gender = m.groups()
        found.append({
            "order": int(number),
            "id": speaker_id,
            "key": key,
            "label": f"Speaker {number} ({gender})",
            "gender": gender,
            "model": "vits",
            "model_label": "MMS-VITS",
            "language": "ur",
            "path": entry["files"][0].rstrip("/"),
        })
    return sorted(found, key=lambda s: s["order"])


def tacotron_speakers(registry):
    """Return Tacotron 2 speaker descriptor if acoustic and vocoder entries exist."""
    if "tacotron" not in registry or "tacotron_vocoder" not in registry:
        return []
    return [{
        "order": 1,
        "id": "tacotron",
        "key": "tacotron",
        "vocoder_key": "tacotron_vocoder",
        "label": "Tacotron 2 (Urdu)",
        "gender": "single",
        "model": "tacotron",
        "model_label": "Tacotron 2 + HiFi-GAN",
        "language": "ur",
        "path": registry["tacotron"]["files"][0],
        "vocoder_path": registry["tacotron_vocoder"]["files"][0],
    }]


def generation_speakers(registry):
    """Return all configured TTS speakers (MMS-VITS followed by Tacotron 2)."""
    return vits_speakers(registry) + tacotron_speakers(registry)
