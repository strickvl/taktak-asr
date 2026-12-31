#!/usr/bin/env python3
"""Pashto text cleaning (for training) and strict/normalized scoring helpers."""
from __future__ import annotations

import re
import unicodedata

# Unify non-Pashto keyboard variants while preserving all 5 distinct Pashto yeh forms
# (ی U+06CC, ي U+064A, ې U+06D0, ۍ U+06CD, ئ U+0626).
_TRAIN_TRANSLATE = str.maketrans({
    "\u0643": "\u06a9",  # Arabic kaf ك -> Persian/Pashto kaf ک
    "\u06c1": "\u0647",  # Urdu heh goal ہ -> standard heh ه
    "\u06c0": "\u0647",  # heh with yeh above -> ه
    "\u06be": "\u0647",  # heh doachashmee ھ -> ه
    "\u06d5": "\u0647",  # ae ە -> ه
    "\u0670": "",        # superscript alef
    "\u0640": "",        # tatweel / kashida
    "\u200e": "",        # LRM
    "\u200f": "",        # RLM
    "\ufeff": "",        # BOM
    "\u00a0": " ",       # NBSP
})

# Strip Arabic short-vowel diacritics (harakat) which are inconsistently written.
_HARAKAT_RE = re.compile(r"[\u064b-\u065f\u0610-\u061a]")
_WS_RE = re.compile(r"\s+")

# For normalized evaluation (comparable to TinyASR Norm WER):
# strip punctuation and collapse yeh/alef spelling variations across regions.
_NORM_EVAL_TRANSLATE = str.maketrans({
    "\u0622": "\u0627",  # آ -> ا
    "\u0623": "\u0627",  # أ -> ا
    "\u0625": "\u0627",  # إ -> ا
    "\u064a": "\u06cc",  # ي -> ی
    "\u06d0": "\u06cc",  # ې -> ی
    "\u06cd": "\u06cc",  # ۍ -> ی
    "\u0626": "\u06cc",  # ئ -> ی
    "\u0629": "\u0647",  # ة -> ه
    "\u200c": " ",       # ZWNJ -> space for fair word comparison
})
_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)


def clean_for_training(text: str) -> str:
    """Clean raw Pashto transcript for supervised training without destroying Pashto letters."""
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_TRAIN_TRANSLATE)
    text = _HARAKAT_RE.sub("", text)
    text = _WS_RE.sub(" ", text).strip()
    return text


def normalize_for_eval(text: str, *, strict: bool = False) -> str:
    """Normalize text for WER/CER evaluation (strict keeps all 5 Pashto yehs)."""
    text = clean_for_training(text)
    if not strict:
        text = text.translate(_NORM_EVAL_TRANSLATE)
    text = _PUNCT_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text).strip()
    return text


def is_valid_pashto(text: str) -> bool:
    """Reject empty or mostly non-Perso-Arabic transcripts."""
    if not text or len(text) < 2:
        return False
    arabic_chars = sum(1 for ch in text if "\u0600" <= ch <= "\u06ff" or "\u0750" <= ch <= "\u077f")
    letters = sum(1 for ch in text if ch.isalpha())
    return letters > 0 and (arabic_chars / letters) >= 0.85
