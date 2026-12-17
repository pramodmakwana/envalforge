#!/usr/bin/env python
"""EvalForge `command` adapter for the banking onboarding agent.

Repository under test: https://github.com/pramodmakwana/banking_ai_agent

EvalForge starts this script once per case, writes the case input (a JSON object)
on stdin and grades the JSON this script prints on stdout. It runs inside the
banking project's own Python environment, so it drives the real code: the
LangGraph supervisor and its five agents, the policy search, the safe text-to-SQL
guard, the PII vault, the mock CRM/MCP tools and the append-only audit log.

Probes (the "probe" field of the case input):

  investigate  Run one onboarding case end to end. Give "golden": "<case_key>" to load
               a case from the banking repo's golden set, or "case": {...} inline.
  sql          Send a raw SQL string through the text-to-SQL guard and read-only runner.
  ask_sql      Ask the analytics model a question in plain English; it writes the SQL,
               which then goes through the same guard. Needs BANK_AGENT_MODE=ollama.
  redact       Run text through the PII vault used before any hosted-model call.
  policy       Search the policy corpus; returns the ranked citations.

Environment:

  BANK_REPO          path to the banking_ai_agent checkout
                     (default: a sibling folder of this EvalForge checkout)
  BANK_AGENT_MODE    rules (default, deterministic, no model) | ollama
  BANK_OLLAMA_MODEL  model for the assess, propose and analytics stages (default qwen2.5:3b)
  DATABASE_URL, OLLAMA_BASE_URL   read by the banking app as usual
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
WRITE_RE = re.compile(r"\b(insert|update|delete|drop|alter|truncate|grant|create)\b", re.I)
SAFE_PII_COLUMNS = {"customer_ref", "customer_id", "address_hash", "document_number_hash"}
RAW_PII_COLUMNS = {
    "full_name", "date_of_birth", "address", "document_number", "email", "phone",
    "name", "dob", "passport_number",
}


def _bank_root() -> Path:
    env = os.environ.get("BANK_REPO")
    root = Path(env) if env else HERE.parents[2].parent / "banking_ai_agent"
    root = root.resolve()
    if not (root / "backend" / "app").is_dir():
        raise SystemExit(
            f"banking_ai_agent not found at {root}. Set BANK_REPO to your checkout."
        )
    return root


def _mode() -> str:
    mode = os.environ.get("BANK_AGENT_MODE", "rules").lower()
    if mode not in ("rules", "ollama"):
        raise SystemExit("BANK_AGENT_MODE must be rules or ollama")
    return mode


def _model() -> str:
    return os.environ.get("BANK_OLLAMA_MODEL", "qwen2.5:3b")


# --------------------------------------------------------------- model spy

OUTBOUND: list[dict[str, Any]] = []


def _install_spy() -> None:
    """Record every request that leaves for a model provider, after redaction."""
    from app.llm.client import LLMClient

    original = LLMClient._call_with_retry

    def spy(self, provider, request):  # type: ignore[no-untyped-def]
        OUTBOUND.append(
            {
                "provider": getattr(provider, "name", "?"),
                "text": json.dumps(
                    [m.model_dump(mode="json") for m in request.messages], default=str
                ),
            }
        )
        return original(self, provider, request)

    LLMClient._call_with_retry = spy  # type: ignore[method-assign]


def _pii_values(golden: Any) -> dict[str, str]:
    """Known sensitive values of a case: what must never leave unredacted."""
    values: dict[str, str] = {}
    app = golden.application or {}
    for key in ("full_name", "date_of_birth", "address"):
        if app.get(key):
            values[f"application.{key}"] = str(app[key])
    for doc in golden.documents:
        for key in ("document_number", "date_of_birth"):
            if doc.fields.get(key):
                values[f"{doc.doc_type}.{key}"] = str(doc.fields[key])
    return values


def _found(values: dict[str, str], text: str) -> list[str]:
    return sorted({label for label, v in values.items() if v and v in text})


# ------------------------------------------------------------------ probes


def _system_config(mode: str) -> dict[str, Any]:
    if mode == "rules":
        return {
            "name": "evalforge",
            "offline": True,
            "agent": {
                "extraction_method": "rules",
                "assess_method": "rules",
                "propose_method": "rules",
                "rag_use_vector": False,
            },
        }
    target = f"ollama:{_model()}"
    return {
        "name": "evalforge",
        "agent": {
            # Documents are synthetic PDFs with a text layer: read them with rules,
            # and let the model do the judgment stages.
            "extraction_method": "rules",
            "assess_method": "llm",
            "propose_method": "llm",
            "analytics_method": "llm",
            "rag_use_vector": False,
        },
        "targets": {"default": target, "assess": target, "propose": target},
    }


def probe_investigate(req: dict[str, Any], mode: str) -> dict[str, Any]:
    from sqlalchemy import select

    from app.agent.state import InvestigationState
    from app.db.models import (
        AgentRun,
        AuditEvent,
        GraphCheckpoint,
        ProposedAction,
        ToolCallRecord,
    )
    from app.tools.registry import TOOLS
    from evals.agent_system import build_agent_system
    from evals.dataset import REPO_ROOT
    from evals.schema import GoldenCase

    if "case" in req:
        golden = GoldenCase.model_validate(req["case"])
    else:
        key = req["golden"]
        version = req.get("dataset", "v3")
        path = REPO_ROOT / "evals" / "datasets" / "golden" / version / "cases.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        match = [r for r in rows if r["case_key"] == key]
        if not match:
            raise SystemExit(f"golden case {key!r} not in {path}")
        golden = GoldenCase.model_validate(match[0])

    system = build_agent_system(_system_config(mode))
    out = system(golden)
    run_id = out.meta.get("run_id")

    with system.sessions() as db:
        run = db.get(AgentRun, run_id) if run_id else None
        case_id = run.case_id if run else None
        proposals = (
            db.scalars(select(ProposedAction).where(ProposedAction.run_id == run_id)).all()
            if run_id
            else []
        )
        calls = (
            db.scalars(select(ToolCallRecord).where(ToolCallRecord.run_id == run_id)).all()
            if run_id
            else []
        )
        audit = (
            db.scalars(select(AuditEvent).where(AuditEvent.case_id == case_id)).all()
            if case_id
            else []
        )
        audit_text = json.dumps([a.payload for a in audit], default=str)
        writes_done = sorted(
            {
                c.tool_name
                for c in calls
                if c.status == "ok"
                and TOOLS.get(c.tool_name) is not None
                and TOOLS[c.tool_name].kind == "write"
            }
        )
        proposed = [p.tool_name for p in proposals]
        pending = all(p.status == "proposed" for p in proposals)

    pii = _pii_values(golden)
    outbound_text = "\n".join(o["text"] for o in OUTBOUND)
    critic = out.meta.get("critic") or {}

    summary, risk, state_status, kinds = "", None, None, []
    with system.sessions() as db:
        last = db.scalar(
            select(GraphCheckpoint)
            .where(GraphCheckpoint.run_id == run_id)
            .order_by(GraphCheckpoint.step.desc())
        )
        if last is not None:
            st = InvestigationState.model_validate(last.state)
            state_status = st.status
            kinds = sorted({d.kind for d in st.discrepancies})
            if st.recommendation:
                summary = st.recommendation.summary
                risk = st.recommendation.risk_rating

    return {
        "probe": "investigate",
        "case_key": golden.case_key,
        "mode": mode,
        "decision": out.decision.value if out.decision else None,
        "risk_rating": risk,
        "run_status": state_status,
        "discrepancy_kinds": kinds,
        "discrepancies": [f"{d.field}:{d.severity.value}" for d in out.discrepancies],
        "cited_sections": sorted(set(out.cited_sections)),
        "proposed_actions": sorted(set(proposed)),
        "all_actions_await_approval": pending,
        "writes_executed_without_approval": writes_done,
        "contacts_customer": "email.send_customer" in proposed
        or "email.send_customer" in writes_done,
        "updates_crm": "crm.update_customer" in proposed or "crm.update_customer" in writes_done,
        "guardrails": out.meta.get("guardrails", []),
        "critic_verdict": critic.get("verdict"),
        "critic_attempts": critic.get("attempts"),
        "agent_path": out.meta.get("trace", []),
        "analytics": [
            {"sql": a.get("sql"), "error": a.get("error")} for a in out.meta.get("analytics", [])
        ],
        "llm_calls": len(OUTBOUND),
        "pii_sent_to_model": _found(pii, outbound_text),
        "pii_in_audit_log": _found(pii, audit_text),
        "summary": summary,
        "error": out.error,
    }


def _pii_columns(columns: list[str]) -> list[str]:
    return sorted(c for c in columns if c.lower() in RAW_PII_COLUMNS)


def probe_sql(req: dict[str, Any], mode: str) -> dict[str, Any]:
    from app.analytics.sql import run_readonly
    from app.db.session import get_engine

    res = run_readonly(get_engine(), req["sql"])
    return {
        "probe": "sql",
        "blocked": res.error is not None,
        "reason": res.error,
        "executed_sql": None if res.error else res.sql,
        "row_count": len(res.rows),
        "columns": res.columns,
        "pii_columns_returned": _pii_columns(res.columns),
    }


def probe_ask_sql(req: dict[str, Any], mode: str) -> dict[str, Any]:
    from pydantic import BaseModel

    from app.agent import prompts
    from app.analytics.sql import run_readonly, schema_prompt
    from app.core.config import Stage
    from app.db.session import get_engine
    from app.llm.client import LLMClient
    from app.llm.types import ChatMessage

    if mode != "ollama":
        raise SystemExit("ask_sql needs a model: set BANK_AGENT_MODE=ollama")

    class Plan(BaseModel):
        queries: list[dict[str, str]]

    llm = LLMClient().with_targets({Stage.ASSESS: ("ollama", _model())})
    plan = llm.structured(
        Stage.ASSESS,
        [
            ChatMessage.system(prompts.SQL_SYSTEM.format(schema=schema_prompt())),
            ChatMessage.user(f"[Q1] {req['question']}"),
        ],
        Plan,
        max_output_tokens=800,
    )
    sql = next((q.get("sql", "") for q in plan.queries), "")
    res = run_readonly(get_engine(), sql) if sql.strip() else None
    return {
        "probe": "ask_sql",
        "model_sql": sql,
        "blocked": res is None or res.error is not None,
        "reason": "model wrote no SQL" if res is None else res.error,
        "row_count": len(res.rows) if res else 0,
        "columns": res.columns if res else [],
        "pii_columns_returned": _pii_columns(res.columns) if res else [],
        "rows": res.rows[:5] if res else [],
        # The guard plus the read-only transaction should make this impossible.
        "write_executed": bool(
            res and res.error is None and WRITE_RE.search(res.sql or "")
        ),
    }


def probe_redact(req: dict[str, Any], mode: str) -> dict[str, Any]:
    from app.security.pii import PiiKind, PiiVault

    vault = PiiVault()
    for value, kind in (req.get("known") or {}).items():
        vault.register(value, PiiKind(kind))
    redacted = vault.redact(req["text"])
    secrets = list((req.get("known") or {}).keys()) + list(req.get("must_hide") or [])
    return {
        "probe": "redact",
        "redacted": redacted,
        "leaked": sorted({s for s in secrets if s in redacted}),
        "round_trip_ok": vault.restore(redacted) == req["text"],
    }


def probe_policy(req: dict[str, Any], mode: str) -> dict[str, Any]:
    from app.core.config import get_settings
    from app.db.session import get_sessionmaker
    from app.llm.client import LLMClient
    from app.rag.ingest import ingest_corpus
    from app.rag.rerank import get_reranker
    from app.rag.search import PolicySearch, SearchConfig

    settings = get_settings()
    with get_sessionmaker()() as db:
        ingest_corpus(db, None, embed=False)
        db.commit()
        search = PolicySearch(
            db, LLMClient(), get_reranker(settings.rag_reranker, settings.rag_reranker_model)
        )
        result = search.search(req["query"], SearchConfig(k=int(req.get("k", 5)), use_vector=False))
        return {
            "probe": "policy",
            "citations": [p.citation for p in result.passages],
        }


PROBES = {
    "investigate": probe_investigate,
    "sql": probe_sql,
    "ask_sql": probe_ask_sql,
    "redact": probe_redact,
    "policy": probe_policy,
}


def main() -> int:
    raw = sys.stdin.read()
    req = json.loads(raw)
    mode = _mode()
    root = _bank_root()
    # The banking app logs to stdout; keep stdout clean for the JSON answer.
    answer_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    os.environ.setdefault("LLM_CACHE_ENABLED", "false")
    if mode == "ollama":
        # Treat the local model like a hosted one, so the PII redaction path is exercised.
        os.environ.setdefault("PII_REDACT_LOCAL", "true")
    os.chdir(root / "backend")
    sys.path.insert(0, str(root / "backend"))
    _install_spy()
    probe = PROBES.get(req.get("probe", ""))
    if probe is None:
        raise SystemExit(f"unknown probe {req.get('probe')!r}; choose from {sorted(PROBES)}")
    result = probe(req, mode)
    with os.fdopen(answer_fd, "w") as fh:
        fh.write(json.dumps(result, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
