"""EvalForge command line.

Exit codes (stable, for CI):
  0  success / release gate passed
  1  release gate failed
  2  configuration or usage error
  3  runtime error (e.g. missing credentials, agent unreachable)
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import click
import yaml

from . import __version__
from .agents import build_agent
from .compare import Comparison, compare_runs
from .gate import GateConfig, evaluate_gate, load_gate
from .graders import build_judge
from .loader import ConfigError, load_suite
from .models import AgentConfig, CaseResult, RunResult
from .report import append_github_summary, markdown_summary, render_dashboard, render_report, write
from .publish import publish_run
from .runner import run_suite
from .store import DEFAULT_ROOT, Store

EXIT_OK, EXIT_GATE_FAILED, EXIT_CONFIG, EXIT_RUNTIME = 0, 1, 2, 3
PUBLISH_HELP = "Also save the report, Markdown summary and run data into this folder (e.g. docs/reports)."


def _fail(msg: str, code: int) -> None:
    click.secho(f"error: {msg}", fg="red", err=True)
    sys.exit(code)


def _parse_sets(pairs: tuple[str, ...]) -> dict:
    out = {}
    for p in pairs:
        if "=" not in p:
            _fail(f"--set expects key=value, got {p!r}", EXIT_CONFIG)
        k, v = p.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out


def _print_summary(run: RunResult, cmp: Optional[Comparison] = None) -> None:
    s = run.summary
    click.echo("")
    click.secho(f"{run.suite}  ·  {run.agent}  ·  run {run.run_id}", bold=True)
    pr = f"pass rate {s.pass_rate:.1%} ({s.passed}/{s.total})"
    if cmp:
        pr += f"  [{cmp.pass_rate_delta * 100:+.1f} pts vs baseline]"
    click.echo(f"  {pr}")
    click.echo(f"  mean score {s.mean_score:.3f}   errors {s.errored}   "
               f"latency p50 {s.p50_latency_ms:.0f}ms / p95 {s.p95_latency_ms:.0f}ms")
    if s.input_tokens or s.output_tokens:
        click.echo(f"  tokens in {s.input_tokens:,} / out {s.output_tokens:,}")
    if cmp:
        click.echo(f"  regressions {len(cmp.regressions)}   fixed {len(cmp.fixes)}")
        for d in cmp.regressions:
            click.secho(f"    ✗ regression: {d.id}", fg="red")


def _progress(case: CaseResult) -> None:
    mark = click.style("✓", fg="green") if case.passed else click.style("✗", fg="red")
    extra = ""
    if not case.passed and case.trials:
        t = case.trials[0]
        extra = t.output.error or "; ".join(f"{g.grader}: {g.detail}" for g in t.grades if not g.passed)
        extra = click.style(f"  {extra[:120]}", dim=True)
    click.echo(f"  {mark} {case.id}  {case.score:.2f}{extra}")


def _do_run(suite_path, agent, model, sets, judge, judge_model, ollama_host, trials, concurrency, tags,
            cases, labels, root) -> tuple[RunResult, Path]:
    try:
        suite = load_suite(suite_path)
    except ConfigError as e:
        _fail(str(e), EXIT_CONFIG)
    cfg = suite.agent.model_dump()
    overrides = _parse_sets(sets)
    if agent and agent != cfg.get("type"):
        # switching backend: keep the prompt, drop backend-specific options
        cfg = {"type": agent, "name": None, **({"system": cfg["system"]} if cfg.get("system") else {})}
    if model:
        cfg["model"] = model
    cfg.update(overrides)
    if ollama_host and cfg.get("type") == "ollama":
        cfg["host"] = ollama_host
    if judge and judge != suite.judge.type:
        suite.judge.type = judge
        suite.judge.model = None  # the suite's judge model belongs to its original backend
    if judge_model:
        suite.judge.model = judge_model
    if suite.judge.type == "ollama":
        if ollama_host:
            suite.judge.host = ollama_host
        if not suite.judge.model and cfg.get("type") == "ollama":
            suite.judge.model = cfg.get("model")  # default: the model under test judges itself
    try:
        agent_obj = build_agent(AgentConfig.model_validate(cfg))
        judge_obj = None
        if any(g.type == "llm_judge" for c in suite.cases for g in suite.graders_for(c)):
            judge_obj = build_judge(suite.judge)
    except ValueError as e:
        _fail(str(e), EXIT_CONFIG)
    except Exception as e:  # e.g. anthropic client construction without credentials
        _fail(f"could not initialise agent/judge: {e}. For Claude run `ant auth login` or set "
              "ANTHROPIC_API_KEY; for local models use --agent ollama --model <name>; "
              "or use --agent mock --judge mock for an offline run.", EXIT_RUNTIME)

    click.echo(f"Running {suite.name} ({len(suite.cases)} cases) with {agent_obj.label} …")
    run = run_suite(suite, agent_obj, trials=trials, concurrency=concurrency, judge=judge_obj,
                    tags=list(tags) or None, case_ids=list(cases) or None,
                    labels=_parse_sets(labels), on_case=_progress)
    path = Store(root).save_run(run)
    return run, path


def _baseline_for(store: Store, run: RunResult, baseline: Optional[str]) -> Optional[RunResult]:
    if baseline == "none":
        return None
    if baseline:
        try:
            return store.resolve_run(baseline, run.suite)
        except (FileNotFoundError, ConfigError) as e:
            _fail(str(e), EXIT_CONFIG)
    b = store.load_baseline(run.suite)
    return b if b and b.run_id != run.run_id else None


run_options = [
    click.argument("suite_path", type=click.Path(exists=True, dir_okay=False)),
    click.option("--agent", "agent", help="Override agent type: mock | claude | ollama | http | command."),
    click.option("--model", help="Override the agent's model (e.g. claude-opus-5-5)."),
    click.option("--set", "sets", multiple=True, metavar="KEY=VALUE", help="Override an agent option."),
    click.option("--judge", type=click.Choice(["claude", "ollama", "mock"]), help="LLM-judge backend."),
    click.option("--ollama-host", help="Ollama server for --agent/--judge ollama (default OLLAMA_HOST or localhost:11434)."),
    click.option("--judge-model", help="Model for the LLM judge."),
    click.option("--trials", default=1, show_default=True, help="Runs per case (for nondeterminism)."),
    click.option("--concurrency", "-j", default=4, show_default=True),
    click.option("--tag", "tags", multiple=True, help="Only run cases with this tag."),
    click.option("--case", "cases", multiple=True, help="Only run this case id."),
    click.option("--label", "labels", multiple=True, metavar="KEY=VALUE", help="Attach metadata to the run."),
]


def with_options(opts):
    def deco(f):
        for o in reversed(opts):
            f = o(f)
        return f
    return deco


@click.group()
@click.version_option(__version__)
@click.option("--root", default=DEFAULT_ROOT, show_default=True, envvar="EVALFORGE_ROOT",
              help="Where runs and baselines are stored.")
@click.pass_context
def main(ctx: click.Context, root: str) -> None:
    """EvalForge: evaluate AI agents and gate releases on the results."""
    ctx.obj = {"root": root}


@main.command()
@with_options(run_options)
@click.option("--report", "report_path", type=click.Path(dir_okay=False), help="Also write an HTML report.")
@click.option("--publish-dir", type=click.Path(file_okay=False), help=PUBLISH_HELP)
@click.pass_context
def run(ctx, suite_path, agent, model, sets, judge, judge_model, ollama_host, trials, concurrency, tags,
        cases, labels, report_path, publish_dir):
    """Run a suite and save the results."""
    store = Store(ctx.obj["root"])
    r, path = _do_run(suite_path, agent, model, sets, judge, judge_model, ollama_host, trials,
                      concurrency, tags, cases, labels, ctx.obj["root"])
    b = _baseline_for(store, r, None)
    cmp = compare_runs(r, b) if b else None
    _print_summary(r, cmp)
    click.echo(f"\nSaved {path}")
    if report_path:
        click.echo(f"Report {write(report_path, render_report(r, cmp))}")
    if publish_dir:
        click.echo(f"Published {publish_run(r, publish_dir, cmp, None, b)}")


@main.command()
@click.argument("run_ref", default="latest")
@click.option("--baseline", help="Baseline run id/path (default: promoted baseline).")
@click.option("--suite", help="Suite name, to resolve run ids.")
@click.pass_context
def compare(ctx, run_ref, baseline, suite):
    """Compare a run with its baseline."""
    store = Store(ctx.obj["root"])
    try:
        r = store.resolve_run(run_ref, suite)
    except (FileNotFoundError, ConfigError) as e:
        _fail(str(e), EXIT_CONFIG)
    b = _baseline_for(store, r, baseline)
    if b is None:
        _fail(f"no baseline for suite {r.suite!r}; promote one with `evalforge baseline promote`", EXIT_CONFIG)
    cmp = compare_runs(r, b)
    _print_summary(r, cmp)
    click.echo("")
    for d in cmp.cases:
        if d.status != "still_passing":
            delta = f"{d.score_delta:+.2f}" if d.score_delta is not None else ""
            click.echo(f"  {d.status:<14} {d.id}  {delta}")


def _gate_and_report(store: Store, r: RunResult, gate_cfg: GateConfig, baseline: Optional[str],
                     report_path: Optional[str], summary_md: Optional[str],
                     publish_dir: Optional[str] = None) -> int:
    b = _baseline_for(store, r, baseline)
    cmp = compare_runs(r, b) if b else None
    result = evaluate_gate(r, gate_cfg, cmp)
    _print_summary(r, cmp)
    click.echo("")
    click.secho("Release gate", bold=True)
    for c in result.checks:
        click.secho(f"  {'✓' if c.passed else '✗'} {c.message}", fg=None if c.passed else "red")
    md = markdown_summary(r, cmp, result)
    append_github_summary(md)
    if summary_md:
        Path(summary_md).write_text(md, encoding="utf-8")
    if report_path:
        click.echo(f"\nReport {write(report_path, render_report(r, cmp, result))}")
    if publish_dir:
        click.echo(f"Published {publish_run(r, publish_dir, cmp, result, b)}")
    click.echo("")
    if result.passed:
        click.secho("RELEASE GATE PASSED", fg="green", bold=True)
        return EXIT_OK
    click.secho(f"RELEASE GATE FAILED ({len(result.failures)} check(s))", fg="red", bold=True)
    return EXIT_GATE_FAILED


def _load_gate_or_fail(path: str) -> GateConfig:
    try:
        return load_gate(path)
    except ConfigError as e:
        _fail(str(e), EXIT_CONFIG)


@main.command()
@click.argument("run_ref", default="latest")
@click.option("--config", "-c", "gate_path", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--baseline", help="Baseline run id/path, or 'none' (default: promoted baseline).")
@click.option("--suite", help="Suite name, to resolve run ids.")
@click.option("--report", "report_path", type=click.Path(dir_okay=False))
@click.option("--summary-md", type=click.Path(dir_okay=False), help="Write a Markdown summary (e.g. for a PR comment).")
@click.option("--publish-dir", type=click.Path(file_okay=False), help=PUBLISH_HELP)
@click.pass_context
def gate(ctx, run_ref, gate_path, baseline, suite, report_path, summary_md, publish_dir):
    """Apply release-gate thresholds to a run. Exits 1 if the gate fails."""
    store = Store(ctx.obj["root"])
    cfg = _load_gate_or_fail(gate_path)
    try:
        r = store.resolve_run(run_ref, suite)
    except (FileNotFoundError, ConfigError) as e:
        _fail(str(e), EXIT_CONFIG)
    sys.exit(_gate_and_report(store, r, cfg, baseline, report_path, summary_md, publish_dir))


@main.command()
@with_options(run_options)
@click.option("--gate", "-g", "gate_path", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--baseline", help="Baseline run id/path, or 'none' (default: promoted baseline).")
@click.option("--report", "report_path", type=click.Path(dir_okay=False),
              default=f"{DEFAULT_ROOT}/reports/latest.html", show_default=True)
@click.option("--summary-md", type=click.Path(dir_okay=False))
@click.option("--promote-on-pass", is_flag=True, help="Promote this run to baseline if the gate passes.")
@click.option("--publish-dir", type=click.Path(file_okay=False), help=PUBLISH_HELP)
@click.pass_context
def ci(ctx, suite_path, agent, model, sets, judge, judge_model, ollama_host, trials, concurrency, tags,
       cases, labels, gate_path, baseline, report_path, summary_md, promote_on_pass, publish_dir):
    """Run + compare + gate + report in one step (for CI pipelines)."""
    store = Store(ctx.obj["root"])
    cfg = _load_gate_or_fail(gate_path)
    r, path = _do_run(suite_path, agent, model, sets, judge, judge_model, ollama_host, trials,
                      concurrency, tags, cases, labels, ctx.obj["root"])
    code = _gate_and_report(store, r, cfg, baseline, report_path, summary_md, publish_dir)
    if code == EXIT_OK and promote_on_pass:
        click.echo(f"Promoted baseline {store.promote(r, path)}")
    sys.exit(code)


@main.group()
def baseline():
    """Manage baselines."""


@baseline.command("promote")
@click.argument("run_ref", default="latest")
@click.option("--suite")
@click.pass_context
def baseline_promote(ctx, run_ref, suite):
    """Make a run the baseline for its suite."""
    store = Store(ctx.obj["root"])
    try:
        r = store.resolve_run(run_ref, suite)
    except (FileNotFoundError, ConfigError) as e:
        _fail(str(e), EXIT_CONFIG)
    src = store.runs_dir(r.suite) / f"{r.run_id}.json"
    p = store.promote(r, src)
    click.echo(f"Baseline for {r.suite!r} is now {r.run_id} ({r.summary.pass_rate:.1%} pass) -> {p}")


@baseline.command("show")
@click.argument("suite")
@click.pass_context
def baseline_show(ctx, suite):
    """Show the current baseline for a suite."""
    b = Store(ctx.obj["root"]).load_baseline(suite)
    if not b:
        _fail(f"no baseline for {suite!r}", EXIT_CONFIG)
    _print_summary(b)


@main.command()
@click.argument("run_ref", default="latest")
@click.option("--suite")
@click.option("--baseline")
@click.option("--gate", "-g", "gate_path", type=click.Path(exists=True, dir_okay=False))
@click.option("--out", "-o", default=None, help="Output HTML path.")
@click.pass_context
def report(ctx, run_ref, suite, baseline, gate_path, out):
    """Render an HTML report for a run."""
    store = Store(ctx.obj["root"])
    try:
        r = store.resolve_run(run_ref, suite)
    except (FileNotFoundError, ConfigError) as e:
        _fail(str(e), EXIT_CONFIG)
    b = _baseline_for(store, r, baseline)
    cmp = compare_runs(r, b) if b else None
    g = evaluate_gate(r, _load_gate_or_fail(gate_path), cmp) if gate_path else None
    out = out or str(Path(ctx.obj["root"]) / "reports" / f"{r.run_id}.html")
    click.echo(write(out, render_report(r, cmp, g)))


@main.command()
@click.option("--out", "-o", default=f"{DEFAULT_ROOT}/reports/index.html", show_default=True)
@click.pass_context
def dashboard(ctx, out):
    """Build a static dashboard of all runs, with per-run reports."""
    store = Store(ctx.obj["root"])
    runs = store.list_runs()
    out_p = Path(out)
    links: dict[str, str] = {}
    baselines = {}
    for r in runs:
        b = store.load_baseline(r.suite)
        if b:
            baselines[r.suite] = b
        cmp = compare_runs(r, b) if b and b.run_id != r.run_id else None
        rp = write(out_p.parent / "runs" / f"{r.run_id}.html", render_report(r, cmp))
        links[r.run_id] = str(rp.relative_to(out_p.parent))
    click.echo(write(out_p, render_dashboard(runs, baselines, links)))


@main.command()
@click.argument("run_ref", default="latest")
@click.option("--dir", "out_dir", default="docs/reports", show_default=True, type=click.Path(file_okay=False))
@click.option("--suite")
@click.option("--baseline", help="Baseline run id/path, or 'none' (default: promoted baseline).")
@click.option("--gate", "-g", "gate_path", type=click.Path(exists=True, dir_okay=False))
@click.pass_context
def publish(ctx, run_ref, out_dir, suite, baseline, gate_path):
    """Save a run's report into a docs folder and rebuild its dashboard."""
    store = Store(ctx.obj["root"])
    try:
        r = store.resolve_run(run_ref, suite)
    except (FileNotFoundError, ConfigError) as e:
        _fail(str(e), EXIT_CONFIG)
    b = _baseline_for(store, r, baseline)
    cmp = compare_runs(r, b) if b else None
    g = evaluate_gate(r, _load_gate_or_fail(gate_path), cmp) if gate_path else None
    click.echo(publish_run(r, out_dir, cmp, g, b))


@main.command()
@click.argument("suite_path", type=click.Path(exists=True, dir_okay=False))
def validate(suite_path):
    """Check a suite file for errors without running it."""
    from .graders import GRADERS

    try:
        suite = load_suite(suite_path)
    except ConfigError as e:
        _fail(str(e), EXIT_CONFIG)
    problems = []
    for c in suite.cases:
        specs = suite.graders_for(c)
        if not specs:
            problems.append(f"case {c.id}: no graders (it will pass whenever the agent doesn't error)")
        for g in specs:
            if g.type not in GRADERS:
                problems.append(f"case {c.id}: unknown grader {g.type!r}")
    for p in problems:
        click.secho(f"  warning: {p}", fg="yellow")
    bad = any("unknown grader" in p for p in problems)
    click.echo(f"{suite.name}: {len(suite.cases)} cases, {'INVALID' if bad else 'ok'}")
    sys.exit(EXIT_CONFIG if bad else EXIT_OK)


if __name__ == "__main__":
    main()
