"""Cleaning and validation of text before synthesis. No torch import."""
import re
import unicodedata

MAX_CHARS = 300

_ARABIC_SCRIPT = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
# Control characters, zero-width space, bidi marks, BOM. Zero-width (non-)joiners
# U+200C/U+200D are kept: Urdu typography uses them.
_JUNK = re.compile(
    "[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F-\u009F"
    "\u200B\u200E\u200F\u202A-\u202E\u2066-\u2069\uFEFF]"
)


def clean_text(text, max_chars=MAX_CHARS):
    if not isinstance(text, str):
        raise ValueError("Text must be a string.")
    t = unicodedata.normalize("NFC", text)
    t = _JUNK.sub("", t)
    t = re.sub(r"\s+", " ", t).strip()
    if not t:
        raise ValueError("Please enter some text.")
    if len(t) > max_chars:
        raise ValueError(f"Text is too long ({len(t)} characters). The maximum is {max_chars}.")
    if not _ARABIC_SCRIPT.search(t):
        raise ValueError("Please enter Urdu text written in Urdu (Arabic) script.")
    return t