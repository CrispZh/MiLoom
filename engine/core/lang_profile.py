# -*- coding: utf-8 -*-
"""Language profiles for Tibetan (bo), Mongolian (mn) and Uyghur (ug).

Every profile describes script ranges, sentence/clause boundaries, the
length unit used by HybridChunking, and characters that must never be
separated from their neighbour (FVS / ZWNJ protection).
"""

import re

LANG_NAMES = {
    "bo": {"en": "Tibetan", "zh": "藏文"},
    "mn": {"en": "Mongolian", "zh": "蒙古文"},
    "ug": {"en": "Uyghur", "zh": "维吾尔文"},
    "zh": {"en": "Chinese", "zh": "中文"},
    "en": {"en": "English", "zh": "英文"},
    "mixed": {"en": "Mixed", "zh": "混合语种"},
}

# Unicode ranges used for language detection. Order matters: the first
# matching range wins when counting a character.
SCRIPT_RANGES = [
    ("bo", [(0x0F00, 0x0FFF)]),
    ("mn", [(0x1800, 0x18AF), (0x11660, 0x1167F)]),
    ("ug", [(0x0600, 0x06FF), (0x0750, 0x077F), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)]),
    ("zh", [(0x4E00, 0x9FFF), (0x3400, 0x4DBF)]),
    ("en", [(0x0041, 0x005A), (0x0061, 0x007A)]),
]

SENT_END = {
    "bo": set("།༎༔"),
    "mn": set("᠃᠉.!?。！？"),
    "ug": set("۔؟!?.。！？"),
    "zh": set("。！？!?；;"),
    "en": set(".!?"),
}

SENT_RE = {
    # A boundary is the delimiter(s) plus the whitespace that follows.
    "bo": re.compile(r"[།༎༔]+[ \t\u00a0]*|[\n]+"),
    "mn": re.compile(r"[᠃᠉]+[ \t\u202f\u00a0]*|[.!?。！？]+[ \t\u202f\u00a0]*|[\n]+"),
    "ug": re.compile(r"[۔؟!?.。！？]+[ \t\u00a0]*|[\n]+"),
    "zh": re.compile(r"[。！？!?；;]+[ \t\u00a0]*|[\n]+"),
    "en": re.compile(r"[.!?]+[ \t\u00a0]*|[\n]+"),
}

CLAUSE_RE = {
    "bo": re.compile(r"[་]+[ \t]*"),
    "mn": re.compile(r"[᠂,，;；:：]+[ \t\u202f]*"),
    "ug": re.compile(r"[،,，;；:：]+[ \t]*"),
    "zh": re.compile(r"[，、；：,;:]+[ \t]*"),
    "en": re.compile(r"[,;:]+[ \t]*"),
}

WORD_RE = re.compile(r"[\s\u202f\u00a0]+")
# Traditional Mongolian uses NNBSP (U+202F) as a word-internal joiner between a
# stem and its suffix. It must not be treated as whitespace, otherwise chunks
# can split a word between the stem and suffix.
WORD_RE_MN = re.compile(r"[^\S\u202f]+")

# Characters that must not be left dangling at the end of a chunk.
PROTECT_END = {
    "mn": set("\u180B\u180C\u180D\u180E\u180F"),
    "ug": set("\u200C"),
    "bo": set("\u0F0B"),
}

DEFAULTS = {
    "bo": {"target": 350, "min": 200, "max": 450, "unit": "syllables"},
    "mn": {"target": 92, "min": 54, "max": 130, "unit": "words"},
    "ug": {"target": 100, "min": 70, "max": 140, "unit": "words"},
    "zh": {"target": 400, "min": 150, "max": 700, "unit": "chars"},
    "en": {"target": 220, "min": 80, "max": 400, "unit": "words"},
    "mixed": {"target": 300, "min": 100, "max": 600, "unit": "chars"},
}


def _in_ranges(code, ranges):
    for lo, hi in ranges:
        if lo <= code <= hi:
            return True
    return False


def detect_language(text, sample_limit=20000):
    """Return (lang, confidence, scores) from Unicode block ratios."""
    sample = (text or "")[:sample_limit]
    counts = {k: 0 for k, _ in SCRIPT_RANGES}
    for ch in sample:
        if ch.isspace():
            continue
        code = ord(ch)
        for lang, ranges in SCRIPT_RANGES:
            if _in_ranges(code, ranges):
                counts[lang] += 1
                break
    total = sum(counts.values())
    if total == 0:
        return "mixed", 0.0, counts
    scores = {k: round(v / total, 4) for k, v in counts.items()}
    order = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top_lang, top_score = order[0]
    if top_score < 0.55:
        return "mixed", top_score, scores
    return top_lang, top_score, scores


def count_units(text, lang):
    """Length unit used by HybridChunking."""
    if not text or not text.strip():
        return 0
    if lang == "bo":
        return len(re.findall(r"[་།༎༔]", text)) + 1
    if lang == "mn":
        return len([w for w in WORD_RE_MN.split(text.strip()) if w])
    if lang in ("ug", "en"):
        return len([w for w in WORD_RE.split(text.strip()) if w])
    return len(re.sub(r"\s", "", text))


def char_per_unit(lang):
    return {"bo": 4.2, "mn": 10.0, "ug": 8.0, "en": 6.0, "zh": 1.0}.get(lang, 1.0)


def is_sentence_end(ch, lang):
    return ch in SENT_END.get(lang, SENT_END["en"])


def profile(lang):
    lang = lang if lang in DEFAULTS else "en"
    return {
        "lang": lang,
        "name": LANG_NAMES.get(lang, LANG_NAMES["en"]),
        **DEFAULTS[lang],
        "sentence_end": "".join(sorted(SENT_END.get(lang, SENT_END["en"]))),
    }
