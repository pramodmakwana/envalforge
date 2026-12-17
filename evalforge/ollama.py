"""Minimal client for a local Ollama server (https://github.com/ollama/ollama/blob/main/docs/api.md).

Uses only the standard library so EvalForge needs no extra dependency for Ollama.
The server address comes from the `host` option, else OLLAMA_HOST, else localhost:11434.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Optional

DEFAULT_HOST = "http://localhost:11434"


class OllamaError(RuntimeError):
    pass


def resolve_host(host: Optional[str] = None) -> str:
    h = host or os.environ.get("OLLAMA_HOST") or DEFAULT_HOST
    if not h.startswith(("http://", "https://")):
        h = "http://" + h
    return h.rstrip("/")


def chat(host: str, payload: dict[str, Any], timeout: float = 300) -> dict[str, Any]:
    """POST /api/chat with stream=false and return the decoded response."""
    body = json.dumps({**payload, "stream": False}).encode()
    req = urllib.request.Request(f"{host}/api/chat", data=body,
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:300]
        raise OllamaError(f"Ollama HTTP {e.code} at {host}: {detail}") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise OllamaError(f"cannot reach Ollama at {host}: {e}. Is `ollama serve` running?") from e


def list_models(host: str, timeout: float = 10) -> list[str]:
    try:
        with urllib.request.urlopen(f"{host}/api/tags", timeout=timeout) as r:
            return [m["name"] for m in json.loads(r.read().decode()).get("models", [])]
    except (urllib.error.URLError, OSError) as e:
        raise OllamaError(f"cannot reach Ollama at {host}: {e}") from e
