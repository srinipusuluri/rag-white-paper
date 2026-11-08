"""Minimal dependency-free LLM adapters (REST). 'extractive' means no LLM."""
import json, os, urllib.request


def _post(url, body, headers):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def available(cfg):
    return cfg.llm_backend != "extractive"


def complete(cfg, system, user, max_tokens=None):
    mt = max_tokens or cfg.max_tokens
    b = cfg.llm_backend
    if b == "anthropic":
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY not set")
        r = _post("https://api.anthropic.com/v1/messages",
                  {"model": cfg.llm_model, "max_tokens": mt, "temperature": cfg.temperature, "system": system,
                   "messages": [{"role": "user", "content": user}]},
                  {"x-api-key": key, "anthropic-version": "2023-06-01"})
        return "".join(p.get("text", "") for p in r["content"])
    if b == "openai":
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY not set")
        r = _post("https://api.openai.com/v1/chat/completions",
                  {"model": cfg.llm_model, "max_tokens": mt, "temperature": cfg.temperature,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
                  {"authorization": "Bearer " + key})
        return r["choices"][0]["message"]["content"]
    if b == "ollama":
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        r = _post(host + "/api/chat",
                  {"model": cfg.llm_model, "stream": False, "options": {"temperature": cfg.temperature, "num_predict": mt},
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}, {})
        return r["message"]["content"]
    raise ValueError("no LLM backend")
