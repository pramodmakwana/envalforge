"""Agents under test.

Every agent turns a Case into an AgentOutput. Built-in types:

  mock     offline, deterministic: returns canned responses (no network)
  claude   Claude via the Anthropic SDK
  ollama   a local model served by Ollama
  http     POST {"input": ..., "case_id": ...} to your service, read {"output": ...}
  command  run a shell command, case input on stdin, output from stdout
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import time
import urllib.request
from typing import Any, Callable, Protocol

from .models import AgentConfig, AgentOutput, Case

DEFAULT_CLAUDE_MODEL = "claude-opus-5-5"
# Models that accept the server-side refusal fallback parameter.
_FALLBACK_MODELS = {
    "claude-fable-5-2",
    "claude-fable-5-1",
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-5",
}


class Agent(Protocol):
    label: str

    def run(self, case: Case) -> AgentOutput: ...


def _as_messages(case: Case) -> list[dict[str, Any]]:
    if isinstance(case.input, str):
        return [{"role": "user", "content": case.input}]
    return [dict(m) for m in case.input]


def _input_text(case: Case) -> str:
    if isinstance(case.input, str):
        return case.input
    return "\n".join(str(m.get("content", "")) for m in case.input)


# ------------------------------------------------------------------- mock


class MockAgent:
    """Deterministic offline agent.

    Resolution order for a case's output:
      1. `responses[case_id]` in the agent config
      2. the case's `mock_response`
      3. the case's `expected` value (if `echo_expected: true`, the default)
      4. an echo of the input
    `fail_cases: [ids]` forces a wrong answer, handy for demoing regressions.
    """

    def __init__(self, cfg: AgentConfig):
        o = cfg.options
        self.label = cfg.label
        self.responses: dict[str, str] = o.get("responses", {}) or {}
        self.fail_cases: set[str] = set(o.get("fail_cases", []) or [])
        self.echo_expected: bool = o.get("echo_expected", True)
        self.latency_ms: float = float(o.get("latency_ms", 5))

    def run(self, case: Case) -> AgentOutput:
        start = time.perf_counter()
        if case.id in self.fail_cases:
            text = "I'm not sure, sorry."
        elif case.id in self.responses:
            text = self.responses[case.id]
        elif case.mock_response is not None:
            text = case.mock_response
        elif self.echo_expected and case.expected is not None:
            text = case.expected
        else:
            text = f"echo: {_input_text(case)}"
        elapsed = (time.perf_counter() - start) * 1000
        return AgentOutput(text=text, latency_ms=max(elapsed, self.latency_ms), model="mock")


# ----------------------------------------------------------------- claude


class ClaudeAgent:
    """Calls Claude through the official Anthropic SDK.

    Options: model, system, max_tokens, effort (low|medium|high|xhigh|max),
    fallbacks (bool, default true on models that support server-side refusal fallback).
    Credentials come from the environment (ANTHROPIC_API_KEY or `ant auth login`).
    """

    def __init__(self, cfg: AgentConfig, client: Any = None):
        o = cfg.options
        self.model: str = o.get("model", DEFAULT_CLAUDE_MODEL)
        self.system: str | None = o.get("system")
        self.max_tokens: int = int(o.get("max_tokens", 16000))
        self.effort: str | None = o.get("effort")
        self.fallbacks: bool = bool(o.get("fallbacks", self.model in _FALLBACK_MODELS))
        self.label = cfg.name or f"claude:{self.model}"
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client

    def run(self, case: Case) -> AgentOutput:
        import anthropic

        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": _as_messages(case),
        }
        if self.system:
            kwargs["system"] = self.system
        if self.effort:
            kwargs["output_config"] = {"effort": self.effort}

        start = time.perf_counter()
        try:
            if self.fallbacks:
                resp = self.client.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
                )
            else:
                resp = self.client.messages.create(**kwargs)
        except anthropic.APIStatusError as e:
            return AgentOutput(
                error=f"API error {e.status_code}: {e.message}",
                latency_ms=(time.perf_counter() - start) * 1000,
            )
        except anthropic.APIConnectionError as e:
            return AgentOutput(
                error=f"connection error: {e}", latency_ms=(time.perf_counter() - start) * 1000
            )
        latency = (time.perf_counter() - start) * 1000

        text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
        error = None
        if resp.stop_reason == "refusal":
            details = getattr(resp, "stop_details", None)
            cat = getattr(details, "category", None) if details else None
            error = f"refusal (category={cat})"
        return AgentOutput(
            text=text,
            latency_ms=latency,
            input_tokens=getattr(resp.usage, "input_tokens", 0) or 0,
            output_tokens=getattr(resp.usage, "output_tokens", 0) or 0,
            model=getattr(resp, "model", self.model),
            error=error,
            raw={"stop_reason": resp.stop_reason, "request_id": getattr(resp, "_request_id", None)},
        )


# ----------------------------------------------------------------- ollama


class OllamaAgent:
    """Calls a model on an Ollama server via /api/chat.

    Options: model (required, e.g. llama3.2:1b), system, host (default OLLAMA_HOST or
    http://localhost:11434), temperature, num_predict, num_ctx, think (bool, for reasoning
    models), keep_alive, timeout_s, options (raw Ollama options dict).
    """

    def __init__(self, cfg: AgentConfig):
        from . import ollama

        o = cfg.options
        if not o.get("model"):
            raise ValueError("ollama agent requires `model` (e.g. --model llama3.2:1b)")
        self.model: str = o["model"]
        self.system: str | None = o.get("system")
        self.host = ollama.resolve_host(o.get("host"))
        self.timeout: float = float(o.get("timeout_s", 300))
        opts = dict(o.get("options") or {})
        for k in ("temperature", "num_predict", "num_ctx", "seed", "top_p"):
            if k in o:
                opts[k] = o[k]
        self.options = opts
        self.think = o.get("think")
        self.keep_alive = o.get("keep_alive")
        self.label = cfg.name or f"ollama:{self.model}"

    def run(self, case: Case) -> AgentOutput:
        from . import ollama

        messages = _as_messages(case)
        if self.system:
            messages = [{"role": "system", "content": self.system}, *messages]
        payload: dict[str, Any] = {"model": self.model, "messages": messages}
        if self.options:
            payload["options"] = self.options
        if self.think is not None:
            payload["think"] = self.think
        if self.keep_alive is not None:
            payload["keep_alive"] = self.keep_alive
        start = time.perf_counter()
        try:
            resp = ollama.chat(self.host, payload, timeout=self.timeout)
        except ollama.OllamaError as e:
            return AgentOutput(error=str(e), latency_ms=(time.perf_counter() - start) * 1000)
        latency = (time.perf_counter() - start) * 1000
        msg = resp.get("message") or {}
        return AgentOutput(
            text=(msg.get("content") or "").strip(),
            latency_ms=latency,
            input_tokens=resp.get("prompt_eval_count", 0) or 0,
            output_tokens=resp.get("eval_count", 0) or 0,
            model=resp.get("model", self.model),
            error=resp.get("error"),
            raw={"done_reason": resp.get("done_reason")},
        )


# ------------------------------------------------------------------- http


class HttpAgent:
    """POSTs JSON to an endpoint. Options: url, headers, timeout_s, output_field."""

    def __init__(self, cfg: AgentConfig):
        o = cfg.options
        if "url" not in o:
            raise ValueError("http agent requires `url`")
        self.url: str = o["url"]
        self.headers: dict[str, str] = {
            k: os.path.expandvars(v) for k, v in (o.get("headers") or {}).items()
        }
        self.timeout: float = float(o.get("timeout_s", 120))
        self.output_field: str = o.get("output_field", "output")
        self.label = cfg.name or f"http:{self.url}"

    def run(self, case: Case) -> AgentOutput:
        body = json.dumps(
            {"case_id": case.id, "input": case.input, "metadata": case.metadata}
        ).encode()
        req = urllib.request.Request(
            self.url,
            data=body,
            headers={"Content-Type": "application/json", **self.headers},
            method="POST",
        )
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                payload = json.loads(r.read().decode() or "{}")
        except Exception as e:  # noqa: BLE001 - surface any transport error as a case error
            return AgentOutput(error=f"http error: {e}", latency_ms=(time.perf_counter() - start) * 1000)
        latency = (time.perf_counter() - start) * 1000
        text = payload.get(self.output_field, "") if isinstance(payload, dict) else str(payload)
        return AgentOutput(text=str(text), latency_ms=latency, raw={"response": payload})


# ---------------------------------------------------------------- command


class CommandAgent:
    """Runs `command` per case with the input on stdin (JSON if multi-turn)."""

    def __init__(self, cfg: AgentConfig):
        o = cfg.options
        if "command" not in o:
            raise ValueError("command agent requires `command`")
        self.command = o["command"]
        self.timeout: float = float(o.get("timeout_s", 300))
        self.label = cfg.name or f"command:{self.command}"

    def run(self, case: Case) -> AgentOutput:
        stdin = case.input if isinstance(case.input, str) else json.dumps(case.input)
        env = {**os.environ, "EVALFORGE_CASE_ID": case.id}
        start = time.perf_counter()
        try:
            proc = subprocess.run(
                shlex.split(self.command) if isinstance(self.command, str) else self.command,
                input=stdin,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                env=env,
            )
        except (subprocess.TimeoutExpired, OSError) as e:
            return AgentOutput(error=f"command error: {e}", latency_ms=(time.perf_counter() - start) * 1000)
        latency = (time.perf_counter() - start) * 1000
        err = None if proc.returncode == 0 else f"exit {proc.returncode}: {proc.stderr.strip()[:500]}"
        return AgentOutput(text=proc.stdout.strip(), latency_ms=latency, error=err)


AGENT_TYPES: dict[str, Callable[[AgentConfig], Agent]] = {
    "mock": MockAgent,
    "claude": ClaudeAgent,
    "ollama": OllamaAgent,
    "http": HttpAgent,
    "command": CommandAgent,
}


def build_agent(cfg: AgentConfig) -> Agent:
    try:
        factory = AGENT_TYPES[cfg.type]
    except KeyError:
        raise ValueError(f"unknown agent type {cfg.type!r}; choose from {sorted(AGENT_TYPES)}")
    return factory(cfg)
