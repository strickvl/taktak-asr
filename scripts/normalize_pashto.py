#!/usr/bin/env python3
"""Pashto text cleaning (for training) and strict/normalized scoring helpers."""
from __future__ import annotations

import re
import unicodedata

# Unify non-Pashto keyboard variants while preserving all 5 distinct Pashto yeh forms
# (ی U+06CC, ي U+064A, ې U+06D0, ۍ U+06CD, ئ U+0626).
_TRAIN_TRANSLATE = str.maketrans({
    "\u0643": "\u06a9",  # Arabic kaf ك -> Persian/Pashto kaf ک
    "\u06af": "\u06ab",  # Persian gaf گ -> Pashto gaf ګ
    "\u0649": "\u06cc",  # Arabic alef maksura ى -> Pashto/Farsi yeh ی
    "\u06c1": "\u0647",  # Urdu heh goal ہ -> standard heh ه
    "\u06c0": "\u0647",  # heh with yeh above -> ه
    "\u06be": "\u0647",  # heh doachashmee ھ -> ه
    "\u06d5": "\u0647",  # ae ە -> ه
    "\u0670": "",        # superscript alef
    "\u0640": "",        # tatweel / kashida
    "\u200e": "",        # LRM
    "\u200f": "",        # RLM
    "\u2022": " ",       # bullet • (common CV22 prompt prefix)
    "\ufeff": "",        # BOM
    "\u00a0": " ",       # NBSP
})

# Strip XML-style annotation tags such as <hesitation>, <noise>, <laughter>
_TAG_RE = re.compile(r"<[^>]*>")
_BRACKET_RE = re.compile(r"\[[^\]]*\]")
# Strip Arabic short-vowel diacritics (harakat) which are inconsistently written.
_HARAKAT_RE = re.compile(r"[\u064b-\u065f\u0610-\u061a]")
_WS_RE = re.compile(r"\s+")

# For normalized evaluation: strip punctuation and collapse yeh/alef spelling variations across regions.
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
_DIGIT_RE = re.compile(r"[0-9\u0660-\u0669\u06f0-\u06f9]")


def clean_for_training(text: str) -> str:
    """Clean raw Pashto transcript for supervised training without destroying Pashto letters."""
    text = unicodedata.normalize("NFC", text)
    text = _TAG_RE.sub(" ", text)
    text = _BRACKET_RE.sub(" ", text)
    text = text.translate(_TRAIN_TRANSLATE)
    text = _HARAKAT_RE.sub("", text)
    text = _WS_RE.sub(" ", text).strip()
    return text


def normalize_for_eval(text: str, *, strict: bool = False) -> str:
    """Normalize text for WER/CER evaluation (punctuation stripped in both modes; strict preserves all 5 Pashto yehs)."""
    text = clean_for_training(text)
    if not strict:
        text = text.translate(_NORM_EVAL_TRANSLATE)
    text = _PUNCT_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text).strip()
    return text


def has_digits(text: str) -> bool:
    """Return True if text contains ASCII or Arabic/Persian numerals."""
    return bool(_DIGIT_RE.search(text))


def is_valid_pashto(text: str) -> bool:
    """Reject empty or mostly non-Perso-Arabic transcripts."""
    if not text or len(text) < 2:
        return False
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return False
    arabic_letters = sum(1 for ch in letters if "\u0600" <= ch <= "\u06ff" or "\u0750" <= ch <= "\u077f")
    return (arabic_letters / len(letters)) >= 0.85
