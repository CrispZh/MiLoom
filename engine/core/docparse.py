# -*- coding: utf-8 -*-
"""Document parsing for MiLoom.

Formats: txt, md, docx (Mammoth -> Markdown), json, jsonl, csv.
PDF is not supported yet and fails with a clear message instead of
silently returning garbage. MinerU / VLM support can be added later.
"""

import csv
import io
import json
import os
import re

MAX_TEXT = 2_000_000

TEXT_EXT = {".txt", ".text", ".md", ".markdown"}
JSON_EXT = {".json"}
JSONL_EXT = {".jsonl"}
CSV_EXT = {".csv"}
DOCX_EXT = {".docx"}
PDF_EXT = {".pdf"}


class UnsupportedFormat(Exception):
    pass


def decode_bytes(raw):
    # utf-8-sig only strips a BOM; report the public encoding as UTF-8.
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return raw.decode("utf-16"), "utf-16"
        except UnicodeDecodeError:
            pass
    # UTF-16/UTF-32 files without a BOM show many NUL bytes.
    if raw and raw.count(b"\x00") > len(raw) // 4:
        for enc in ("utf-16-le", "utf-16-be"):
            try:
                text = raw.decode(enc)
                if "\x00" not in text:
                    return text, enc
            except UnicodeDecodeError:
                continue
    for enc in ("utf-8-sig", "utf-8", "gb18030", "big5", "latin-1"):
        try:
            return raw.decode(enc), ("utf-8" if enc == "utf-8-sig" else enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace"), "utf-8(replace)"


def _stringify(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, indent=2)


def _get_path(obj, path):
    cur = obj
    for part in str(path).split("."):
        part = part.strip()
        if not part:
            continue
        if isinstance(cur, list):
            try:
                cur = cur[int(part)]
            except (ValueError, IndexError):
                return None
        elif isinstance(cur, dict):
            if part not in cur:
                return None
            cur = cur[part]
        else:
            return None
    return cur


TEXT_KEYS = (
    "source_text", "source", "text", "content", "document", "chunk",
    "translation", "body", "input", "sentence", "passage", "article", "paragraph",
)
QA_KEYS = (
    ("instruction", "question", "prompt", "human", "user"),
    ("output", "answer", "response", "completion", "gpt", "assistant"),
)
LANG_KEYS = ("bo", "mn", "ug", "zh", "en")


def _join_dialog(items):
    """Join conversations/messages-like lists into plain text."""
    if not isinstance(items, list):
        return ""
    parts = []
    for msg in items:
        if isinstance(msg, dict):
            value = msg.get("value")
            if value is None:
                value = msg.get("content")
            if isinstance(value, list):
                blocks = []
                for block in value:
                    if isinstance(block, dict) and isinstance(block.get("text"), str):
                        blocks.append(block["text"].strip())
                    elif isinstance(block, str) and block.strip():
                        blocks.append(block.strip())
                value = "\n".join(b for b in blocks if b)
            if isinstance(value, str) and value.strip():
                parts.append(value.strip())
        elif isinstance(msg, str) and msg.strip():
            parts.append(msg.strip())
    return "\n".join(parts)


def _value_to_text(value):
    """Convert a selected field value to readable text (never raw JSON dumps)."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, bool):
        return ""
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, dict):
        parts = []
        for v in value.values():
            text = _value_to_text(v)
            if text:
                parts.append(text)
        return "\n\n".join(parts)
    if isinstance(value, list):
        joined = _join_dialog(value)
        if joined:
            return joined
        parts = []
        for v in value:
            text = _value_to_text(v)
            if text:
                parts.append(text)
        return "\n\n".join(parts)
    return _stringify(value).strip()


def _collect_fields(records, limit=40):
    """Collect top-level and flattened nested field paths, preserving order."""
    out = []

    def walk(obj, prefix, depth):
        if not isinstance(obj, dict) or depth > 4:
            return
        for key, value in obj.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, dict) and value:
                walk(value, path, depth + 1)
            elif path not in out:
                out.append(path)

    for rec in records:
        if isinstance(rec, dict):
            walk(rec, "", 0)
            if len(out) >= limit:
                break
    return out[:limit]


def _ensure_body(fmt, body, field, fields):
    if body.strip():
        return
    hint = ", ".join(fields) if fields else "(none)"
    if field:
        names = ", ".join(field) if isinstance(field, (list, tuple)) else str(field)
        raise UnsupportedFormat(
            f"No text found for field(s) '{names}' in {fmt}. Available fields: {hint}"
        )
    raise UnsupportedFormat(
        f"No text extracted from {fmt}. Available fields: {hint}. "
        "Use the field parameter to choose one or more fields."
    )


def _unwrap_records(data):
    """Accept [..] or {records|data|items|samples: [..]} wrappers."""
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("records", "data", "items", "samples", "examples", "rows"):
            value = data.get(key)
            if isinstance(value, list):
                return value
    return [data]


def _record_to_text(rec):
    """Pick target-language text, never metadata like lang/name/total."""
    if isinstance(rec, str):
        return rec.strip()
    if isinstance(rec, list):
        return "\n".join(_stringify(v).strip() for v in rec).strip()
    if not isinstance(rec, dict):
        return _stringify(rec).strip()

    lang = str(rec.get("lang") or rec.get("language") or "").strip().lower()
    if lang:
        value = rec.get(lang)
        if isinstance(value, str) and value.strip():
            return value.strip()
        for key, value in rec.items():
            if str(key).strip().lower() == lang and isinstance(value, str) and value.strip():
                return value.strip()

    for key in TEXT_KEYS:
        value = rec.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, (dict, list)):
            nested = _record_to_text(value)
            if nested:
                return nested

    for key in ("conversations", "messages"):
        joined = _join_dialog(rec.get(key))
        if joined:
            return joined

    qa_parts = []
    for group in QA_KEYS:
        for key in group:
            value = rec.get(key)
            if isinstance(value, str) and value.strip():
                qa_parts.append(value.strip())
                break
    if qa_parts:
        return "\n".join(qa_parts)

    for value in rec.values():
        if isinstance(value, (dict, list)):
            nested = _record_to_text(value)
            if nested:
                return nested

    for key in LANG_KEYS:
        value = rec.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _records_to_text(records, field=None):
    records = _unwrap_records(records)
    flat = []
    for rec in records:
        if isinstance(rec, dict) and any(isinstance(rec.get(k), list) for k in ("records", "data", "items", "samples", "examples", "rows")):
            flat.extend(_unwrap_records(rec))
        else:
            flat.append(rec)
    records = flat
    fields = _collect_fields(records, limit=40)

    if isinstance(field, (list, tuple)):
        selected = [str(f).strip() for f in field if str(f).strip()]
    elif isinstance(field, str) and field.strip():
        selected = [field.strip()]
    else:
        selected = []

    chunks = []
    for rec in records:
        if selected:
            values = []
            for path in selected:
                val = _get_path(rec, path)
                text = _value_to_text(val)
                if text:
                    values.append(text)
            if values:
                chunks.append("\n\n".join(values))
        else:
            text = _record_to_text(rec)
            if text:
                chunks.append(text)
    return "\n\n".join(chunks), fields


def _json_text(raw, field=None):
    text, enc = decode_bytes(raw)
    text = text.lstrip("\ufeff")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise UnsupportedFormat(f"Invalid JSON: {exc.msg} (line {exc.lineno})") from exc
    records = _unwrap_records(data)
    body, fields = _records_to_text(records, field)
    _ensure_body("JSON", body, field, fields)
    return body, {"encoding": enc, "records": len(records), "fields": fields}


def _jsonl_text(raw, field=None):
    text, enc = decode_bytes(raw)
    records = []
    errors = 0
    for line in text.splitlines():
        line = line.lstrip("\ufeff").strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            errors += 1
    if not records:
        raise UnsupportedFormat("No valid JSONL records found")
    body, fields = _records_to_text(records, field)
    _ensure_body("JSONL", body, field, fields)
    return body, {"encoding": enc, "records": len(records),
                  "fields": fields, "invalid_lines": errors}


def _csv_text(raw, field=None):
    text, enc = decode_bytes(raw)
    text = text.lstrip("\ufeff")
    reader = csv.DictReader(io.StringIO(text))
    records = [dict(row) for row in reader]
    if not records:
        raise UnsupportedFormat("No CSV rows found")
    body, fields = _records_to_text(records, field)
    _ensure_body("CSV", body, field, fields)
    return body, {"encoding": enc, "records": len(records), "fields": fields}


def _docx_text(raw):
    try:
        import mammoth
    except ImportError as exc:
        raise UnsupportedFormat("python package 'mammoth' is not installed") from exc
    try:
        with io.BytesIO(raw) as stream:
            if hasattr(mammoth, "convert_to_markdown"):
                try:
                    result = mammoth.convert_to_markdown(stream)
                    body = result.value
                except TypeError:
                    result = mammoth.convert_to_markdown(stream)
                    body = result.value
                body = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", body)
                body = re.sub(r"<[^>]+>", "", body)
            else:
                body = mammoth.extract_raw_text(stream).value
    except Exception as exc:
        raise UnsupportedFormat(f"DOCX parsing failed: {exc}") from exc
    return body, {"converter": "mammoth"}


def extract(filename, raw, field=None):
    """Parse an uploaded document. Returns dict with text and metadata."""
    name = os.path.basename(filename or "")
    ext = os.path.splitext(name)[1].lower()

    if ext in PDF_EXT:
        raise UnsupportedFormat(
            "PDF parsing is not supported yet. "
            "Please convert the PDF to DOCX, Markdown or TXT."
        )

    warnings = []
    if ext in DOCX_EXT or raw[:4] == b"PK\x03\x04":
        body, meta = _docx_text(raw)
        fmt = "docx"
    elif ext in JSONL_EXT:
        body, meta = _jsonl_text(raw, field)
        fmt = "jsonl"
    elif ext in JSON_EXT:
        body, meta = _json_text(raw, field)
        fmt = "json"
    elif ext in CSV_EXT:
        body, meta = _csv_text(raw, field)
        fmt = "csv"
    elif ext in TEXT_EXT or not ext:
        body, enc = decode_bytes(raw)
        fmt = "markdown" if ext in {".md", ".markdown"} else "text"
        meta = {"encoding": enc}
    else:
        body, enc = decode_bytes(raw)
        fmt = ext.lstrip(".") or "text"
        meta = {"encoding": enc}
        warnings.append("unknown_extension_treated_as_text")

    body = body.replace("\r\n", "\n").replace("\r", "\n")
    if len(body) > MAX_TEXT:
        body = body[:MAX_TEXT]
        warnings.append("truncated_to_2m_chars")

    meta.update({
        "filename": name,
        "format": fmt,
        "chars": len(body),
        "lines": body.count("\n") + 1 if body else 0,
        "paragraphs": len([p for p in re.split(r"\n\s*\n", body) if p.strip()]),
        "warnings": warnings,
    })
    return {"text": body, "meta": meta}
