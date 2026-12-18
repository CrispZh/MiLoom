# -*- coding: utf-8 -*-
"""Bundled example loader.

Reads the 9 example output files under examples/outputs/ (3 languages x 3
tasks, each file randomly exported as json/jsonl/csv and alpaca/sharegpt)
and returns normalized cells for the web UI preload.
"""

import csv
import json
import os

from . import lang_profile

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES_DIR = os.path.join(os.path.dirname(BASE), "examples", "outputs")

LANG_CODE = {"BO": "bo", "MN": "mn", "UG": "ug"}
TASK_CODE = {"FD": "fact_detail", "LR": "logical_reasoning", "UA": "unanswerable"}


def _read_records(path):
    ext = os.path.splitext(path)[1].lower()
    with open(path, encoding="utf-8-sig", newline="") as f:
        if ext == ".json":
            data = json.load(f)
            if isinstance(data, dict):
                data = data.get("records") or data.get("data") or data.get("items") or []
            return data if isinstance(data, list) else []
        if ext == ".jsonl":
            rows = []
            for line in f:
                line = line.lstrip("\ufeff").strip()
                if line:
                    rows.append(json.loads(line))
            return rows
        if ext == ".csv":
            reader = csv.DictReader(f)
            return [dict(row) for row in reader]
    return []


def _normalize(rec, lang_key, task_key):
    if not isinstance(rec, dict):
        return None
    instruction = ""
    output = ""
    conv = rec.get("conversations")
    if isinstance(conv, list):
        for msg in conv:
            if not isinstance(msg, dict):
                continue
            who = str(msg.get("from") or msg.get("role") or "").lower()
            val = msg.get("value") if msg.get("value") is not None else msg.get("content", "")
            if not isinstance(val, str):
                val = str(val)
            if who in ("human", "user") and not instruction:
                instruction = val
            elif who in ("gpt", "assistant") and not output:
                output = val
    if not instruction:
        instruction = rec.get("instruction") or rec.get("human") or ""
    if not output:
        output = rec.get("output") or rec.get("gpt") or ""
    source = rec.get("source_text")
    if source is None:
        source = rec.get("raw")
    if source is None:
        source = rec.get("source")
    if source is None:
        source = ""
    return {
        "source_text": str(source),
        "instruction": str(instruction),
        "input": str(rec.get("input") or ""),
        "output": str(output),
        "status": "pending",
        "lang": lang_key,
        "task": task_key,
    }


def load_all():
    """Return {"ok": true, "cells": {"bo_fact_detail": {...}, ...}}."""
    cells = {}
    if not os.path.isdir(EXAMPLES_DIR):
        return {"ok": True, "cells": cells}
    for fn in sorted(os.listdir(EXAMPLES_DIR)):
        stem, ext = os.path.splitext(fn)
        if ext.lower() not in (".json", ".jsonl", ".csv"):
            continue
        parts = stem.upper().split("_")
        if len(parts) < 2 or parts[0] not in LANG_CODE or parts[1] not in TASK_CODE:
            continue
        lang_key = LANG_CODE[parts[0]]
        task_key = TASK_CODE[parts[1]]
        path = os.path.join(EXAMPLES_DIR, fn)
        try:
            rows = _read_records(path)
        except Exception:
            continue
        results = []
        for row in rows:
            item = _normalize(row, lang_key, task_key)
            if item and (item["source_text"] or item["instruction"] or item["output"]):
                results.append(item)
        if not results:
            continue
        chunks = []
        seen = set()
        for item in results:
            text = item["source_text"]
            if not text or text in seen:
                continue
            seen.add(text)
            chunks.append({
                "id": len(chunks) + 1,
                "text": text,
                "chars": len(text),
                "units": lang_profile.count_units(text, lang_key),
                "warnings": [],
            })
        display_name = f"{lang_key}.txt"
        meta = {
            "filename": display_name,
            "format": "txt",
            "chars": sum(len(c["text"]) for c in chunks),
            "records": len(results),
            "paragraphs": len(chunks),
            "encoding": "utf-8",
            "example_file": fn,
            "example_format": ext.lstrip(".").lower(),
        }
        cells[f"{lang_key}_{task_key}"] = {
            "lang": lang_key,
            "task": task_key,
            "file": display_name,
            "format": "txt",
            "meta": meta,
            "chunks": chunks,
            "results": results,
        }
    return {"ok": True, "cells": cells}
