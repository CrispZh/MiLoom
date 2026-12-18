# -*- coding: utf-8 -*-
"""OpenAI-compatible streaming client for vLLM."""

import json

import requests


def stream_chat(cfg, task, language, text, temperature=0.3, max_tokens=1024):
    base = (cfg.get("base_url") or "").rstrip("/")
    if not base:
        raise ValueError("vLLM base_url is empty")
    url = base + "/chat/completions"
    payload = {
        "model": cfg.get("model") or "default",
        "messages": [{"role": "user", "content": text}],
        "task": task,
        "language": language,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "stream": True,
    }
    if cfg.get("enable_thinking") is not None:
        payload["chat_template_kwargs"] = {
            "enable_thinking": bool(cfg.get("enable_thinking"))
        }
    headers = {"Content-Type": "application/json"}
    if cfg.get("api_key"):
        headers["Authorization"] = "Bearer " + str(cfg["api_key"])

    timeout = (10, int(cfg.get("timeout") or 300))
    with requests.post(url, json=payload, headers=headers, stream=True, timeout=timeout) as resp:
        if resp.status_code >= 400:
            detail = resp.text[:500]
            raise RuntimeError(f"vLLM HTTP {resp.status_code}: {detail}")
        for raw in resp.iter_lines(decode_unicode=True):
            if not raw:
                continue
            line = raw.strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            content = delta.get("content") or ""
            if content:
                yield content


def check_health(cfg, timeout=3):
    base = (cfg.get("base_url") or "").rstrip("/")
    if not base:
        return {"ok": False, "error": "base_url is empty"}
    headers = {}
    if cfg.get("api_key"):
        headers["Authorization"] = "Bearer " + str(cfg["api_key"])
    try:
        resp = requests.get(base + "/models", headers=headers, timeout=timeout)
        if resp.status_code >= 400:
            return {"ok": False, "error": f"HTTP {resp.status_code}"}
        data = resp.json()
        models = [m.get("id") for m in data.get("data", []) if isinstance(m, dict)]
        return {"ok": True, "models": models[:20]}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
