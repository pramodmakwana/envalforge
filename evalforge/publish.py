"""Publish run reports into a folder that lives in the repo (e.g. docs/reports/).

Layout (all static, works on GitHub Pages):

  <dir>/index.html                      dashboard of every published run
  <dir>/<suite>/latest.html             newest report for the suite
  <dir>/<suite>/latest.md               newest Markdown summary
  <dir>/<suite>/<run_id>.html           one report per run
  <dir>/<suite>/<run_id>.md             one Markdown summary per run
  <dir>/data/<suite>/<run_id>.json      the raw run (feeds the dashboard)
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from .compare import Comparison
from .gate import GateResult
from .loader import load_run
from .models import RunResult
from .report import markdown_summary, render_dashboard, render_report, write
from .store import _slug


def publish_run(run: RunResult, out_dir: str | Path, comparison: Optional[Comparison] = None,
                gate: Optional[GateResult] = None, baseline: Optional[RunResult] = None) -> Path:
    out = Path(out_dir)
    suite = _slug(run.suite)
    data = out / "data" / suite / f"{run.run_id}.json"
    data.parent.mkdir(parents=True, exist_ok=True)
    data.write_text(run.model_dump_json(indent=2), encoding="utf-8")

    html = render_report(run, comparison, gate)
    md = markdown_summary(run, comparison, gate)
    report = write(out / suite / f"{run.run_id}.html", html)
    write(out / suite / "latest.html", html)
    write(out / suite / f"{run.run_id}.md", md)
    write(out / suite / "latest.md", md)
    build_index(out, baselines={run.suite: baseline} if baseline else None)
    return report


def build_index(out_dir: str | Path, baselines: Optional[dict[str, RunResult]] = None) -> Path:
    out = Path(out_dir)
    runs = [load_run(p) for p in sorted((out / "data").glob("*/*.json"))]
    links = {r.run_id: f"{_slug(r.suite)}/{r.run_id}.html" for r in runs}
    return write(out / "index.html", render_dashboard(runs, {k: v for k, v in (baselines or {}).items() if v}, links))
