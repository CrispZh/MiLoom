# -*- coding: utf-8 -*-
"""HybridChunking: structure-aware, language-specific segmentation.

Pipeline: normalize -> sentence boundaries -> split long sentences at
clause/word/syllable boundaries -> merge short neighbours -> validate
(no broken words, no dangling FVS / ZWNJ).
"""

import re
import unicodedata

from . import lang_profile as lp


_BOILERPLATE_PREFIX = (
    "تەرجىمان:", "سېلىشتۇرغۇچى:", "مەنبەسى:", "مۇھەررىر:",
    "译者:", "校对:", "来源:", "责任编辑:", "编辑:",
    "Translator:", "Proofreader:", "Source:", "Editor:",
)
_BOILERPLATE_TIB = ("རྩོམ་སྒྲིག་འགན་ཁུར་བ", "ཡོང་ཁུངས།", "ཡོང་ཁུངས:")


def strip_boilerplate(text):
    """Drop byline / source / editor / publish-time metadata lines.

    These lines (e.g. "تەرجىمان: ...", "يوللانغان ۋاقىت: 2025-09-07 10:52")
    carry no article body and would otherwise be chunked into training data.
    """
    kept = []
    for line in text.split("\n"):
        s = line.strip()
        if not s:
            kept.append(line)
            continue
        low = s.lower()
        if s.startswith(_BOILERPLATE_PREFIX) or low.startswith(_BOILERPLATE_PREFIX):
            continue
        if ("يوللانغان ۋاقىت" in s or "تەھرىر:" in s) and len(s) < 200:
            continue
        if s.startswith(_BOILERPLATE_TIB):
            continue
        kept.append(line)
    return "\n".join(kept)


def normalize_text(text):
    if text is None:
        return ""
    text = str(text).replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\ufeff", "").replace("\u200b", "").replace("\u2060", "")
    text = unicodedata.normalize("NFC", text)
    text = strip_boilerplate(text)
    cleaned = []
    for ch in text:
        if ch in "\n\t":
            cleaned.append(ch)
        elif ord(ch) < 32:
            continue
        else:
            cleaned.append(ch)
    text = "".join(cleaned)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip("\n")


def _spans_from_pattern(text, pattern):
    spans = []
    start = 0
    for m in pattern.finditer(text):
        end = m.end()
        if end > start and text[start:end].strip():
            spans.append((start, end))
        start = max(start, end)
    if start < len(text) and text[start:].strip():
        spans.append((start, len(text)))
    return spans


def sentence_spans(text, lang):
    return _spans_from_pattern(text, lp.SENT_RE.get(lang, lp.SENT_RE["en"]))


def _paragraph_spans(text):
    spans = []
    start = 0
    for m in re.finditer(r"\n\s*\n", text):
        if text[start:m.start()].strip():
            spans.append((start, m.start()))
        start = m.end()
    if text[start:].strip():
        spans.append((start, len(text)))
    return spans


def _line_spans(text):
    return [(m.start(), m.end()) for m in re.finditer(r"[^\n]+", text) if m.group().strip()]


def _custom_spans(text, delimiter):
    if not delimiter:
        return sentence_spans(text, "en")
    pattern = re.compile(delimiter) if delimiter.startswith("/") and delimiter.endswith("/") else re.compile(re.escape(delimiter))
    spans = []
    start = 0
    for m in pattern.finditer(text):
        end = m.end()
        if end > start and text[start:end].strip():
            spans.append((start, end))
        start = max(start, end)
    if start < len(text) and text[start:].strip():
        spans.append((start, len(text)))
    return spans


def _snap_end(text, end, limit, lang):
    """Move a cut position right if it would split a protected cluster."""
    guard = lp.PROTECT_END.get(lang, set())
    while end < limit and text[end - 1] in guard:
        end += 1
    if lang == "mn":
        # NNBSP joins a stem to its suffix; never cut immediately after it.
        while end < limit and text[end - 1] == "\u202f":
            while end < limit and text[end] not in " \t\n\u00a0":
                end += 1
            if end < limit and text[end] in " \t\n\u00a0":
                end += 1
    return end


def split_long_span(text, span, lang, max_units):
    """Split a single oversized span at safe boundaries."""
    s, e = span
    if e - s <= 1:
        return [span]
    result = []
    cur = s
    units = 0
    last_boundary = None
    i = s
    if lang == "bo":
        boundary_chars = set("་།༎༔ \t\n")
    elif lang == "mn":
        boundary_chars = set(" \t\n\u00a0")
    elif lang in ("ug", "en"):
        boundary_chars = set(" \t\n\u202f\u00a0")
    else:
        boundary_chars = set(" \t\n，。！？；：,.;:!?")
    while i < e:
        ch = text[i]
        if lang == "bo":
            if ch in "་།༎༔":
                units += 1
                last_boundary = i + 1
        elif lang in ("mn", "ug", "en"):
            if ch in boundary_chars:
                if text[cur:i].strip():
                    units += 1
                last_boundary = i + 1
        else:
            if ch not in " \t\n":
                units += 1
            last_boundary = i + 1
        i += 1
        if units >= max_units:
            cut = last_boundary if last_boundary and last_boundary > cur else i
            cut = _snap_end(text, cut, e, lang)
            if text[cur:cut].strip():
                result.append((cur, cut))
            cur = cut
            units = 0
            last_boundary = None
    if cur < e and text[cur:e].strip():
        result.append((cur, e))
    return result or [span]


def _pack(text, pieces, lang, target, min_units, max_units):
    packed = []
    cur = None
    for piece in pieces:
        if not text[piece[0]:piece[1]].strip():
            continue
        if cur is None:
            cur = piece
            continue
        cur_units = lp.count_units(text[cur[0]:cur[1]], lang)
        piece_units = lp.count_units(text[piece[0]:piece[1]], lang)
        if cur_units < target and cur_units + piece_units <= max_units:
            cur = (cur[0], piece[1])
        else:
            packed.append(cur)
            cur = piece
    if cur is not None:
        packed.append(cur)
    if len(packed) >= 2:
        last, prev = packed[-1], packed[-2]
        last_units = lp.count_units(text[last[0]:last[1]], lang)
        joined_units = lp.count_units(text[prev[0]:last[1]], lang)
        if last_units < min_units and joined_units <= max_units:
            packed[-2:] = [(prev[0], last[1])]
    return packed


def _validate(text, start, end, lang, min_units, max_units, is_last):
    seg = text[start:end]
    units = lp.count_units(seg, lang)
    chars = len(seg)
    warnings = []
    if units > max_units * 1.2:
        warnings.append("over_max")
    if units < min_units * 0.6 and not is_last:
        warnings.append("under_min")
    stripped = seg.rstrip()
    if stripped:
        tail = stripped[-1]
        if lp.PROTECT_END.get(lang) and tail in lp.PROTECT_END[lang]:
            warnings.append("broken_word")
        if lang == "bo" and stripped[0] in "་།༎༔":
            warnings.append("leading_tsheg")
        if not lp.is_sentence_end(tail, lang) and tail not in "\n" and not is_last:
            if lang not in ("zh", "en") or not lp.is_sentence_end(tail, lang):
                warnings.append("no_sentence_end")
    return units, chars, warnings


def chunk_text(text, lang="en", target=None, min_units=None, max_units=None,
               mode="auto", delimiter=None):
    lang = lang if lang in lp.DEFAULTS else "en"
    defaults = lp.DEFAULTS[lang]
    target = int(target or defaults["target"])
    min_units = int(min_units or defaults["min"])
    max_units = int(max_units or defaults["max"])
    if min_units >= max_units:
        min_units = max(1, max_units // 3)
    if target > max_units:
        target = max_units

    normalized = normalize_text(text or "")
    if not normalized:
        return {"text": "", "chunks": [], "stats": {"count": 0, "chars": 0,
                "avg_units": 0, "min_units": 0, "max_units": 0,
                "warnings": 0, "over_max": 0, "under_min": 0}}

    if mode == "line":
        base = _line_spans(normalized)
    elif mode == "paragraph":
        base = _paragraph_spans(normalized)
    elif mode == "custom":
        base = _custom_spans(normalized, delimiter)
    else:
        base = sentence_spans(normalized, lang)

    if not base:
        base = [(0, len(normalized))]

    pieces = []
    for span in base:
        if lp.count_units(normalized[span[0]:span[1]], lang) > max_units:
            pieces.extend(split_long_span(normalized, span, lang, max_units))
        else:
            pieces.append(span)

    packed = _pack(normalized, pieces, lang, target, min_units, max_units)

    chunks = []
    warning_total = 0
    over_max = 0
    under_min = 0
    all_units = []
    for idx, (s, e) in enumerate(packed):
        is_last = idx == len(packed) - 1
        units, chars, warnings = _validate(normalized, s, e, lang, min_units, max_units, is_last)
        warning_total += len(warnings)
        over_max += 1 if "over_max" in warnings else 0
        under_min += 1 if "under_min" in warnings else 0
        all_units.append(units)
        chunks.append({
            "id": f"c{idx + 1}",
            "start": s,
            "end": e,
            "text": normalized[s:e],
            "chars": chars,
            "units": units,
            "warnings": warnings,
        })

    stats = {
        "count": len(chunks),
        "chars": len(normalized),
        "avg_units": round(sum(all_units) / len(all_units), 1) if all_units else 0,
        "min_units": min(all_units) if all_units else 0,
        "max_units": max(all_units) if all_units else 0,
        "warnings": warning_total,
        "over_max": over_max,
        "under_min": under_min,
        "unit": defaults["unit"],
        "lang": lang,
    }
    return {"text": normalized, "chunks": chunks, "stats": stats}
