# -*- coding: utf-8 -*-
"""MiLoom Engine web app.

Flask backend for the MiLoom project page + data factory:
document parsing, language detection, trilingual HybridChunking,
streaming SFT generation through a configured vLLM endpoint, and export.
"""

import csv
import io
import json
import os
import re
import time
import threading
import uuid
from datetime import datetime

from flask import Flask, Response, jsonify, redirect, request, send_from_directory, stream_with_context

from core import docparse, examples, lang_profile, segment, vllm_client

BASE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(BASE, "static")
SAMPLES = os.path.join(BASE, "samples")
OUTPUTS = os.environ.get("MILOOM_OUTPUTS", os.path.join(BASE, "outputs"))
UPLOADS = os.path.join(BASE, "uploads")
LOGS = os.path.join(BASE, "logs")
CONFIG_PATH = os.path.join(BASE, "config.json")

for folder in (OUTPUTS, UPLOADS, SAMPLES, LOGS):
    os.makedirs(folder, exist_ok=True)

DEFAULT_CONFIG = {
    "port": 5051,
    "mode": "mock",
    "vllm": {
        "base_url": "http://127.0.0.1:8000/v1",
        "model": "default",
        "api_key": "",
        "enable_thinking": False,
        "timeout": 300,
    },
    "sampling": {"temperature": 0.3, "max_tokens": 1024},
    "generation_delay": 1.8,
}

DOCS = {}
_GEN_LOCK = threading.Lock()
_GEN_LAST_TS = 0.0

app = Flask(__name__, static_folder=STATIC, static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024
app.config["JSON_AS_ASCII"] = False


def load_config():
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, encoding="utf-8") as f:
                stored = json.load(f)
            for key in ("port", "mode", "generation_delay"):
                if key in stored:
                    cfg[key] = stored[key]
            for key in ("vllm", "sampling"):
                if isinstance(stored.get(key), dict):
                    cfg[key].update(stored[key])
        except Exception:
            pass
    return cfg


def save_config(cfg):
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


CONFIG = load_config()


def sse(payload):
    return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"


def make_excerpt(text, limit=420):
    """First coherent segment of the parsed text, used as a visual sample."""
    text = (text or "").strip()
    if not text:
        return ""
    parts = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    first = parts[0] if parts else text
    if len(first) <= limit:
        return first
    window = first[:limit]
    cut = -1
    for ch in "།༎༔᠃᠉۔؟.!?。！？\n":
        pos = window.rfind(ch)
        if pos > cut:
            cut = pos
    if cut > limit * 0.35:
        return first[:cut + 1].strip()
    return window.rstrip() + "…"


def parse_qa(raw):
    text = (raw or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    start = text.find("{")
    if start < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        obj = None
    if not isinstance(obj, dict):
        obj = _salvage_qa(text)
    if not isinstance(obj, dict):
        return None
    q = obj.get("question")
    a = obj.get("answer")
    if isinstance(q, str) and isinstance(a, str):
        return {"question": q.strip(), "answer": a.strip()}
    return None


def _salvage_qa(text):
    """Recover question/answer from truncated or slightly malformed JSON."""
    out = {}
    for key in ("question", "answer"):
        m = re.search(r'"' + key + r'"\s*:\s*"((?:[^"\\]|\\.)*)"', text, re.S)
        if not m:
            continue
        try:
            out[key] = json.loads('"' + m.group(1) + '"')
        except Exception:
            out[key] = m.group(1)
    if out.get("question") and out.get("answer"):
        return out
    return None



@app.get("/")
def index():
    # Serve the product UI directly at the root URL.
    return send_from_directory(STATIC, "index.html")


@app.get("/live")
def live():
    return send_from_directory(STATIC, "index.html")


@app.get("/api/examples")
def api_examples():
    """Bundled example runs (no LLM API needed) for offline review/export."""
    return jsonify(examples.load_all())


@app.get("/api/health")
def api_health():
    vllm = vllm_client.check_health(CONFIG["vllm"], timeout=8) if CONFIG.get("mode") == "vllm" else {"ok": False, "skipped": True}
    return jsonify({
        "ok": True,
        "mode": CONFIG.get("mode"),
        "vllm": vllm,
        "languages": ["bo", "mn", "ug", "zh", "en"],
    })


@app.get("/api/config")
def api_get_config():
    cfg = json.loads(json.dumps(CONFIG))
    cfg["vllm"]["api_key"] = "***" if cfg["vllm"].get("api_key") else ""
    cfg["vllm"]["has_key"] = bool(CONFIG["vllm"].get("api_key"))
    return jsonify(cfg)


@app.post("/api/config")
def api_set_config():
    data = request.get_json(force=True, silent=True) or {}
    if data.get("mode") in ("mock", "vllm"):
        CONFIG["mode"] = data["mode"]
    for key in ("vllm", "sampling"):
        if isinstance(data.get(key), dict):
            for k, v in data[key].items():
                if k == "api_key" and v == "***":
                    continue
                CONFIG[key][k] = v
    save_config(CONFIG)
    return jsonify({"ok": True, "config": {"mode": CONFIG["mode"], "vllm": {**CONFIG["vllm"], "api_key": "***"}}})


def _normalize_fields(value):
    """Normalize field/fields input to None or a list of field paths."""
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
        if value.startswith("["):
            try:
                value = json.loads(value)
            except Exception:
                value = [part.strip() for part in value.split(",") if part.strip()]
        elif "," in value:
            value = [part.strip() for part in value.split(",") if part.strip()]
        else:
            value = [value]
    if isinstance(value, (list, tuple)):
        out = []
        for item in value:
            if item is None:
                continue
            name = str(item).strip()
            if name and name not in out:
                out.append(name)
        return out or None
    return None


def _form_fields():
    raw = request.form.get("fields")
    if raw is not None:
        selected = _normalize_fields(raw)
        if selected:
            return selected
    values = request.form.getlist("field")
    selected = []
    for value in values:
        for name in (_normalize_fields(value) or []):
            if name not in selected:
                selected.append(name)
    return selected or None


def _json_fields(data):
    for key in ("fields", "field"):
        selected = _normalize_fields(data.get(key))
        if selected:
            return selected
    return None


@app.post("/api/upload")
def api_upload():
    file = request.files.get("file")
    if not file or not file.filename:
        return jsonify({"error": "No file uploaded"}), 400
    raw = file.read()
    if not raw:
        return jsonify({"error": "Uploaded file is empty"}), 400
    field = _form_fields()
    try:
        parsed = docparse.extract(file.filename, raw, field)
    except docparse.UnsupportedFormat as exc:
        return jsonify({"error": str(exc)}), 415
    doc_id = uuid.uuid4().hex[:16]
    DOCS[doc_id] = {"filename": file.filename, "raw": raw, "field": field}
    while len(DOCS) > 20:
        DOCS.pop(next(iter(DOCS)))
    text = segment.normalize_text(parsed["text"])
    meta = parsed.get("meta") or {}
    meta["chars"] = len(text)
    meta["paragraphs"] = len([p for p in re.split(r"\n\s*\n", text) if p.strip()])
    meta["records"] = meta["paragraphs"]
    parsed["meta"] = meta
    lang, confidence, scores = lang_profile.detect_language(text)
    return jsonify({
        "doc_id": doc_id,
        "meta": parsed["meta"],
        "text": text,
        "excerpt": make_excerpt(text),
        "language": {"lang": lang, "confidence": confidence, "scores": scores},
        "profile": lang_profile.profile(lang),
    })


@app.post("/api/parse_text")
def api_parse_text():
    data = request.get_json(force=True, silent=True) or {}
    text = segment.normalize_text(data.get("text") or "")
    if not text.strip():
        return jsonify({"error": "Text is empty"}), 400
    doc_id = uuid.uuid4().hex[:16]
    DOCS[doc_id] = {"filename": "pasted-text.txt", "raw": text.encode("utf-8"), "field": None}
    while len(DOCS) > 20:
        DOCS.pop(next(iter(DOCS)))
    lang, confidence, scores = lang_profile.detect_language(text)
    paragraphs = len([p for p in re.split(r"\n\s*\n", text) if p.strip()])
    return jsonify({
        "doc_id": doc_id,
        "meta": {"format": "text", "chars": len(text), "records": paragraphs or 1,
                 "paragraphs": paragraphs, "encoding": "utf-8"},
        "text": text,
        "excerpt": make_excerpt(text),
        "language": {"lang": lang, "confidence": confidence, "scores": scores},
        "profile": lang_profile.profile(lang),
    })


@app.post("/api/extract")
def api_extract():
    data = request.get_json(force=True, silent=True) or {}
    doc_id = data.get("doc_id")
    field = _json_fields(data)
    item = DOCS.get(doc_id)
    if not item:
        return jsonify({"error": "Unknown doc_id, please upload again"}), 404
    try:
        parsed = docparse.extract(item["filename"], item["raw"], field)
    except docparse.UnsupportedFormat as exc:
        return jsonify({"error": str(exc)}), 415
    item["field"] = field
    text = segment.normalize_text(parsed["text"])
    meta = parsed.get("meta") or {}
    meta["chars"] = len(text)
    meta["paragraphs"] = len([p for p in re.split(r"\n\s*\n", text) if p.strip()])
    meta["records"] = meta["paragraphs"]
    parsed["meta"] = meta
    lang, confidence, scores = lang_profile.detect_language(text)
    return jsonify({
        "doc_id": doc_id,
        "meta": meta,
        "text": text,
        "excerpt": make_excerpt(text),
        "language": {"lang": lang, "confidence": confidence, "scores": scores},
        "profile": lang_profile.profile(lang),
    })


@app.post("/api/detect")
def api_detect():
    data = request.get_json(force=True, silent=True) or {}
    text = data.get("text") or ""
    lang, confidence, scores = lang_profile.detect_language(text)
    return jsonify({"lang": lang, "confidence": confidence, "scores": scores,
                    "profile": lang_profile.profile(lang)})


@app.post("/api/chunk")
def api_chunk():
    data = request.get_json(force=True, silent=True) or {}
    text = data.get("text") or ""
    if not text.strip():
        return jsonify({"error": "Text is empty"}), 400
    lang = data.get("lang") or lang_profile.detect_language(text)[0]
    try:
        result = segment.chunk_text(
            text,
            lang=lang,
            target=data.get("target"),
            min_units=data.get("min_units"),
            max_units=data.get("max_units"),
            mode=data.get("mode") or "auto",
            delimiter=data.get("delimiter") or None,
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500
    return jsonify(result)


@app.post("/api/recount")
def api_recount():
    """Recompute units / warnings after manual edits, splits or merges."""
    data = request.get_json(force=True, silent=True) or {}
    texts = data.get("texts") or []
    lang = data.get("lang") or "en"
    min_units = int(data.get("min_units") or lang_profile.DEFAULTS.get(lang, lang_profile.DEFAULTS["en"])["min"])
    max_units = int(data.get("max_units") or lang_profile.DEFAULTS.get(lang, lang_profile.DEFAULTS["en"])["max"])
    items = []
    for idx, text in enumerate(texts):
        units = lang_profile.count_units(text, lang)
        warnings = []
        if units > max_units * 1.2:
            warnings.append("over_max")
        if units < min_units * 0.6:
            warnings.append("under_min")
        stripped = (text or "").rstrip()
        if stripped:
            tail = stripped[-1]
            if lang_profile.PROTECT_END.get(lang) and tail in lang_profile.PROTECT_END[lang]:
                warnings.append("broken_word")
            if lang == "bo" and stripped[0] in "་།༎༔":
                warnings.append("leading_tsheg")
            if not lang_profile.is_sentence_end(tail, lang) and tail not in "\n":
                warnings.append("no_sentence_end")
        items.append({"units": units, "chars": len(text), "warnings": warnings})
    return jsonify({"items": items})


@app.post("/api/generate")
def api_generate():
    data = request.get_json(force=True, silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Text is empty"}), 400
    lang = data.get("lang") or lang_profile.detect_language(text)[0]
    task = data.get("task") or "fact"
    mode = data.get("mode") or CONFIG.get("mode") or "mock"
    if mode != "vllm":
        return jsonify({
            "error": "Preview mode: no model API configured; generation is unavailable. "
                     "Set mode to 'vllm' with your own OpenAI-compatible endpoint to generate."
        }), 400
    temperature = float(data.get("temperature", CONFIG["sampling"].get("temperature", 0.3)))
    default_max = CONFIG["sampling"].get("max_tokens", 1024)
    if lang == "mn":
        default_max = CONFIG["sampling"].get("mn_max_tokens", default_max)
    max_tokens = int(data.get("max_tokens", default_max))

    # Give the UI a short beat after "Generate" is clicked before the first
    # batch of chunks is sent to the model. Only the start of a new batch waits;
    # chunks already in flight are not delayed.
    gen_delay = float(CONFIG.get("generation_delay", 1.8))
    if gen_delay > 0:
        global _GEN_LAST_TS
        with _GEN_LOCK:
            now = time.time()
            if now - _GEN_LAST_TS > 30:
                _GEN_LAST_TS = now + gen_delay
                wait = gen_delay
            else:
                _GEN_LAST_TS = now
                wait = 0.0
        if wait > 0:
            time.sleep(wait)

    def worker():
        start = time.time()
        first = None
        chars = 0
        pieces = []
        last_emit = start
        last_chars = 0
        try:
            yield sse({"stage": "infer_start", "mode": mode, "task": task,
                       "lang": lang, "max_tokens": max_tokens})
            stream = vllm_client.stream_chat(CONFIG["vllm"], task, lang, text,
                                              temperature, max_tokens)
            early_parsed = None
            for piece in stream:
                if first is None:
                    first = time.time()
                chars += len(piece)
                pieces.append(piece)
                yield sse({"chunk": piece})
                now = time.time()
                if chars - last_chars >= 24 or now - last_emit >= 0.3:
                    yield sse({
                        "stage": "infer_progress",
                        "chars": chars,
                        "elapsed_ms": round((now - start) * 1000),
                        "speed": min(9999.9, round(chars / max(now - start, 0.05), 1)),
                    })
                    last_emit = now
                    last_chars = chars
                # Stop as soon as a complete JSON answer is available instead of
                # generating all the way to max_tokens.
                if piece and "}" in piece:
                    cand = parse_qa("".join(pieces))
                    if cand:
                        early_parsed = cand
                        break
            try:
                stream.close()
            except Exception:
                pass
            raw = "".join(pieces)
            yield sse({"stage": "parse_start", "chars": chars})
            parsed = early_parsed or parse_qa(raw)
            if not parsed:
                try:
                    os.makedirs(LOGS, exist_ok=True)
                    with open(os.path.join(LOGS, "gen_fail.log"), "a", encoding="utf-8") as fh:
                        fh.write("=" * 60 + "\n")
                        fh.write(f"{datetime.now().isoformat()} lang={lang} task={task} "
                                 f"chars={chars} max_tokens={max_tokens} temp={temperature}\n")
                        fh.write(raw[-4000:] + "\n")
                except Exception:
                    pass
            yield sse({
                "stage": "parse_done",
                "ok": bool(parsed),
                "question_len": len(parsed["question"]) if parsed else 0,
                "answer_len": len(parsed["answer"]) if parsed else 0,
            })
            elapsed = max(time.time() - start, 1e-6)
            yield sse({
                "done": True,
                "mode": mode,
                "chars": chars,
                "latency_ms": round(elapsed * 1000),
                "first_token_ms": round((first - start) * 1000) if first else None,
                "tok_per_s": round(chars / elapsed, 1),
                "parsed": parsed,
            })
        except Exception as exc:
            yield sse({"error": str(exc)})

    return Response(stream_with_context(worker()), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


TASK_LABELS = {
    "fact": "Fact-Detail",
    "fact_detail": "Fact-Detail",
    "fact-detail": "Fact-Detail",
    "logic": "Logical-Reasoning",
    "logical": "Logical-Reasoning",
    "logical_reasoning": "Logical-Reasoning",
    "logical-reasoning": "Logical-Reasoning",
    "jd": "Unanswerable",
    "ua": "Unanswerable",
    "unanswerable": "Unanswerable",
}
LANGUAGE_LABELS = {
    "bo": "Tibetan",
    "mn": "Mongolian",
    "ug": "Uyghur",
    "zh": "Chinese",
    "en": "English",
}


def _export_metadata(rec):
    task = rec.get("task") or rec.get("category") or ""
    task_key = str(task).strip().lower()
    task = TASK_LABELS.get(task_key, task)
    language = rec.get("lang") or rec.get("language") or ""
    language = LANGUAGE_LABELS.get(str(language).strip().lower(), language)
    raw = rec.get("source_text")
    if raw is None:
        raw = rec.get("raw")
    if raw is None:
        raw = rec.get("source", "")
    return {
        "language": language,
        "task": task,
        "raw": raw or "",
    }


@app.post("/api/export")
def api_export():
    data = request.get_json(force=True, silent=True) or {}
    records = data.get("records") or []
    schema = (data.get("schema") or "sharegpt").lower()
    file_format = (data.get("file") or data.get("format") or "jsonl").lower()
    if schema not in ("sharegpt", "alpaca"):
        return jsonify({"error": "schema must be sharegpt or alpaca"}), 400
    if file_format not in ("json", "jsonl", "csv"):
        return jsonify({"error": "file must be json, jsonl, or csv"}), 400
    approved = [r for r in records if str(r.get("status", "")).lower() == "approved"]
    if not approved:
        return jsonify({"error": "No approved records to export"}), 400

    def convert(rec):
        instruction = rec.get("instruction", "")
        output = rec.get("output", "")
        input_text = rec.get("input", "") or ""
        meta = _export_metadata(rec)
        if schema == "alpaca":
            return {
                "language": meta["language"],
                "task": meta["task"],
                "raw": meta["raw"],
                "instruction": instruction,
                "input": input_text,
                "output": output,
            }
        return {
            "language": meta["language"],
            "task": meta["task"],
            "raw": meta["raw"],
            "conversations": [
                {"from": "human", "value": instruction},
                {"from": "gpt", "value": output},
            ],
        }

    payload = [convert(r) for r in approved]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    ext = file_format
    name = f"miloom_approved_{schema}_{ts}.{ext}"
    path = os.path.join(OUTPUTS, name)
    if file_format == "csv":
        fields = (["language", "task", "raw", "instruction", "input", "output"] if schema == "alpaca"
                  else ["language", "task", "raw", "human", "gpt"])
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for item in payload:
                if schema == "alpaca":
                    row = dict(item)
                else:
                    conv = item.get("conversations") or []
                    row = {
                        "language": item.get("language", ""),
                        "task": item.get("task", ""),
                        "raw": item.get("raw", ""),
                        "human": conv[0]["value"] if len(conv) > 0 else "",
                        "gpt": conv[1]["value"] if len(conv) > 1 else "",
                    }
                writer.writerow(row)
    else:
        with open(path, "w", encoding="utf-8") as f:
            if file_format == "json":
                json.dump(payload, f, ensure_ascii=False, indent=2)
            else:
                f.write("\n".join(json.dumps(r, ensure_ascii=False) for r in payload))
    return jsonify({"ok": True, "filename": name, "count": len(payload),
                    "url": f"/api/download/{name}"})


@app.get("/api/download/<path:filename>")
def api_download(filename):
    return send_from_directory(OUTPUTS, filename, as_attachment=True)


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "File exceeds the 25 MB upload limit"}), 413


if __name__ == "__main__":
    port = int(os.environ.get("PORT", CONFIG.get("port", 5051)))
    print(f"MiLoom Engine running at http://127.0.0.1:{port}/  mode={CONFIG.get('mode')}")
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
