"""HTML reports, the multi-run dashboard, and Markdown summaries for CI."""
from __future__ import annotations

import datetime as dt
import os
from pathlib import Path
from typing import Optional

from jinja2 import Environment, PackageLoader, select_autoescape

from .compare import Comparison
from .gate import GateResult
from .models import RunResult


def _env() -> Environment:
    env = Environment(loader=PackageLoader("evalforge", "templates"),
                      autoescape=select_autoescape(["html"]))
    env.globals.update(
        pct=lambda v: f"{v * 100:.1f}%",
        signed_pct=lambda v: f"{v * 100:+.1f} pts",
        ms=lambda v: f"{v / 1000:.2f}s" if v >= 1000 else f"{v:.0f}ms",
    )
    return env


def render_report(run: RunResult, comparison: Optional[Comparison] = None,
                  gate: Optional[GateResult] = None) -> str:
    return _env().get_template("report.html").render(run=run, cmp=comparison, gate=gate)


def render_dashboard(runs: list[RunResult], baselines: dict[str, RunResult],
                     links: Optional[dict[str, str]] = None) -> str:
    suites: dict[str, list[RunResult]] = {}
    for r in sorted(runs, key=lambda r: r.started_at):
        suites.setdefault(r.suite, []).append(r)
    points = {
        name: [{"run_id": r.run_id, "agent": r.agent, "pass_rate": r.summary.pass_rate,
                "mean_score": r.summary.mean_score} for r in rs[-30:]]
        for name, rs in suites.items()
    }
    return _env().get_template("dashboard.html").render(
        runs=runs, suites=suites, baselines=baselines, points=points, links=links or {},
        generated=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    )


def write(path: str | Path, html: str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(html, encoding="utf-8")
    return p


def markdown_summary(run: RunResult, comparison: Optional[Comparison] = None,
                     gate: Optional[GateResult] = None) -> str:
    s = run.summary
    lines: list[str] = []
    if gate:
        lines.append(f"## {'✅ Release gate passed' if gate.passed else '❌ Release gate failed'}: {run.suite}")
    else:
        lines.append(f"## EvalForge: {run.suite}")
    lines.append(f"Run `{run.run_id}` · agent `{run.agent}`" + (f" · commit `{run.git_sha[:10]}`" if run.git_sha else ""))
    lines.append("")
    lines.append("| Metric | Value |" + (" Δ vs baseline |" if comparison else ""))
    lines.append("|---|---|" + ("---|" if comparison else ""))
    rows = [
        ("Pass rate", f"{s.pass_rate:.1%} ({s.passed}/{s.total})",
         f"{comparison.pass_rate_delta * 100:+.1f} pts" if comparison else None),
        ("Mean score", f"{s.mean_score:.3f}", f"{comparison.mean_score_delta:+.3f}" if comparison else None),
        ("Errors", str(s.errored), None),
        ("p95 latency", f"{s.p95_latency_ms:.0f} ms",
         f"{comparison.p95_latency_delta_ms:+.0f} ms" if comparison else None),
    ]
    if comparison:
        rows.append(("Regressions", str(len(comparison.regressions)), f"{len(comparison.fixes)} fixed"))
    for name, val, delta in rows:
        lines.append(f"| {name} | {val} |" + (f" {delta or ''} |" if comparison else ""))
    if gate:
        lines += ["", "### Gate checks", ""]
        for c in gate.checks:
            lines.append(f"- {'✅' if c.passed else '❌'} {c.message}")
    failing = [c for c in run.cases if not c.passed]
    if failing:
        lines += ["", f"### Failing cases ({len(failing)})", ""]
        for c in failing[:25]:
            why = ""
            t = c.trials[0] if c.trials else None
            if t and t.output.error:
                why = t.output.error
            elif t:
                why = "; ".join(f"{g.grader}: {g.detail}" for g in t.grades if not g.passed)
            lines.append(f"- `{c.id}`: {why[:200]}")
        if len(failing) > 25:
            lines.append(f"- … and {len(failing) - 25} more")
    return "\n".join(lines) + "\n"


def append_github_summary(md: str) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(md + "\n")
