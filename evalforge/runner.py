"""Execute a suite against an agent and grade every case."""
from __future__ import annotations

import datetime as dt
import os
import subprocess
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional

from .agents import Agent
from .graders import GradeContext, Judge, build_judge, run_grader
from .models import Case, CaseResult, GradeResult, RunResult, RunSummary, Suite, TrialResult


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _git_sha() -> Optional[str]:
    for var in ("GITHUB_SHA", "CI_COMMIT_SHA", "GIT_COMMIT"):
        if os.environ.get(var):
            return os.environ[var]
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=5).stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        return None


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    k = (len(v) - 1) * pct
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def score_trial(grades: list[GradeResult], pass_threshold: float, errored: bool) -> tuple[float, bool]:
    if errored:
        return 0.0, False
    if not grades:
        return 1.0, True  # no graders: success == no error
    total_w = sum(g.weight for g in grades) or 1.0
    score = sum(g.score * g.weight for g in grades) / total_w
    passed_w = sum(g.weight for g in grades if g.passed) / total_w
    passed = all(g.passed for g in grades) if pass_threshold >= 1.0 else passed_w >= pass_threshold
    return score, passed


def summarize(cases: list[CaseResult]) -> RunSummary:
    n = len(cases)
    latencies = [t.output.latency_ms for c in cases for t in c.trials]
    s = RunSummary(
        total=n,
        passed=sum(c.passed for c in cases),
        errored=sum(c.errored for c in cases),
        pass_rate=(sum(c.passed for c in cases) / n) if n else 0.0,
        mean_score=(sum(c.score for c in cases) / n) if n else 0.0,
        p50_latency_ms=_percentile(latencies, 0.5),
        p95_latency_ms=_percentile(latencies, 0.95),
        input_tokens=sum(t.output.input_tokens for c in cases for t in c.trials),
        output_tokens=sum(t.output.output_tokens for c in cases for t in c.trials),
    )
    s.failed = n - s.passed
    tags: dict[str, list[CaseResult]] = {}
    for c in cases:
        for t in c.tags:
            tags.setdefault(t, []).append(c)
    s.by_tag = {
        t: {
            "total": len(cs),
            "passed": sum(c.passed for c in cs),
            "pass_rate": sum(c.passed for c in cs) / len(cs),
            "mean_score": sum(c.score for c in cs) / len(cs),
        }
        for t, cs in sorted(tags.items())
    }
    return s


def run_suite(
    suite: Suite,
    agent: Agent,
    *,
    trials: int = 1,
    concurrency: int = 4,
    judge: Optional[Judge] = None,
    tags: Optional[list[str]] = None,
    case_ids: Optional[list[str]] = None,
    labels: Optional[dict[str, str]] = None,
    on_case: Optional[Callable[[CaseResult], None]] = None,
) -> RunResult:
    cases = [
        c for c in suite.cases
        if (not tags or set(tags) & set(c.tags)) and (not case_ids or c.id in case_ids)
    ]
    needs_judge = any(g.type == "llm_judge" for c in cases for g in suite.graders_for(c))
    if needs_judge and judge is None:
        judge = build_judge(suite.judge)
    ctx = GradeContext(judge=judge)

    started = _now()
    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]

    def do_trial(case: Case) -> TrialResult:
        try:
            out = agent.run(case)
        except Exception as e:  # noqa: BLE001 - agent crash is a case error, not a run crash
            from .models import AgentOutput

            out = AgentOutput(error=f"agent crashed: {type(e).__name__}: {e}")
        grades = [] if out.error else [run_grader(g, out, case, ctx) for g in suite.graders_for(case)]
        score, passed = score_trial(grades, suite.pass_threshold, out.error is not None)
        return TrialResult(output=out, grades=grades, score=score, passed=passed)

    def do_case(case: Case) -> CaseResult:
        results = [do_trial(case) for _ in range(trials)]
        pass_rate = sum(t.passed for t in results) / len(results)
        cr = CaseResult(
            id=case.id, tags=case.tags, critical=case.critical, input=case.input,
            expected=case.expected, trials=results,
            score=sum(t.score for t in results) / len(results),
            pass_rate=pass_rate,
            passed=pass_rate >= suite.trial_pass_rate,
            errored=any(t.output.error for t in results),
        )
        if on_case:
            on_case(cr)
        return cr

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        case_results = list(pool.map(do_case, cases))

    return RunResult(
        run_id=run_id,
        suite=suite.name,
        suite_version=suite.version,
        agent=agent.label,
        started_at=started,
        finished_at=_now(),
        trials=trials,
        git_sha=_git_sha(),
        labels=labels or {},
        cases=case_results,
        summary=summarize(case_results),
    )
