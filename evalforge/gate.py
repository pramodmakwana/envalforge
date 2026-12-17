"""Release gate: turn a run (+ optional baseline comparison) into a ship / no-ship decision."""
from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .compare import Comparison
from .loader import ConfigError, load_yaml_mapping
from .models import RunResult


class TagThreshold(BaseModel):
    model_config = ConfigDict(extra="forbid")
    min_pass_rate: Optional[float] = None
    min_mean_score: Optional[float] = None


class GateConfig(BaseModel):
    """All thresholds are optional; only the ones you set are enforced."""

    model_config = ConfigDict(extra="forbid")

    # absolute quality bars
    min_pass_rate: Optional[float] = None
    min_mean_score: Optional[float] = None
    max_error_rate: Optional[float] = None
    max_p95_latency_ms: Optional[float] = None
    require_critical: bool = True
    required_cases: list[str] = Field(default_factory=list)
    tags: dict[str, TagThreshold] = Field(default_factory=dict)
    # relative to baseline (skipped when no baseline is available)
    max_regressions: Optional[int] = None
    max_pass_rate_drop: Optional[float] = None
    max_mean_score_drop: Optional[float] = None
    max_p95_latency_increase_ms: Optional[float] = None
    require_baseline: bool = False


def load_gate(path: str) -> GateConfig:
    data = load_yaml_mapping(path)
    data = data.get("gate", data)
    try:
        return GateConfig.model_validate(data)
    except ValidationError as e:
        raise ConfigError(f"{path}: invalid gate config\n{e}") from e


class Check(BaseModel):
    name: str
    passed: bool
    actual: Any = None
    threshold: Any = None
    message: str = ""


class GateResult(BaseModel):
    passed: bool
    checks: list[Check]
    run_id: str
    baseline_run_id: Optional[str] = None

    @property
    def failures(self) -> list[Check]:
        return [c for c in self.checks if not c.passed]


def _fmt(x: Any) -> str:
    return f"{x + 0.0:.3f}".replace("-0.000", "0.000") if isinstance(x, float) else str(x)


def evaluate_gate(run: RunResult, cfg: GateConfig, comparison: Optional[Comparison] = None) -> GateResult:
    s = run.summary
    checks: list[Check] = []

    def add(name: str, ok: bool, actual: Any, thr: Any, op: str) -> None:
        checks.append(Check(name=name, passed=ok, actual=actual, threshold=thr,
                            message=f"{name}: {_fmt(actual)} (required {op} {_fmt(thr)})"))

    if cfg.min_pass_rate is not None:
        add("pass_rate", s.pass_rate >= cfg.min_pass_rate, s.pass_rate, cfg.min_pass_rate, ">=")
    if cfg.min_mean_score is not None:
        add("mean_score", s.mean_score >= cfg.min_mean_score, s.mean_score, cfg.min_mean_score, ">=")
    if cfg.max_error_rate is not None:
        rate = s.errored / s.total if s.total else 0.0
        add("error_rate", rate <= cfg.max_error_rate, rate, cfg.max_error_rate, "<=")
    if cfg.max_p95_latency_ms is not None:
        add("p95_latency_ms", s.p95_latency_ms <= cfg.max_p95_latency_ms, s.p95_latency_ms,
            cfg.max_p95_latency_ms, "<=")

    if cfg.require_critical:
        failed = [c.id for c in run.cases if c.critical and not c.passed]
        checks.append(Check(name="critical_cases", passed=not failed, actual=failed, threshold=[],
                            message="critical cases: all passed" if not failed
                            else f"critical cases failed: {', '.join(failed)}"))
    for cid in cfg.required_cases:
        c = run.case(cid)
        ok = bool(c and c.passed)
        checks.append(Check(name=f"required:{cid}", passed=ok, actual="pass" if ok else
                            ("missing" if c is None else "fail"), threshold="pass",
                            message=f"required case {cid}: {'pass' if ok else 'FAIL' if c else 'missing from run'}"))
    for tag, t in cfg.tags.items():
        stats = s.by_tag.get(tag)
        if stats is None:
            checks.append(Check(name=f"tag:{tag}", passed=False, message=f"tag {tag!r}: no cases in run"))
            continue
        if t.min_pass_rate is not None:
            add(f"tag:{tag}:pass_rate", stats["pass_rate"] >= t.min_pass_rate, stats["pass_rate"],
                t.min_pass_rate, ">=")
        if t.min_mean_score is not None:
            add(f"tag:{tag}:mean_score", stats["mean_score"] >= t.min_mean_score, stats["mean_score"],
                t.min_mean_score, ">=")

    relative = [cfg.max_regressions, cfg.max_pass_rate_drop, cfg.max_mean_score_drop,
                cfg.max_p95_latency_increase_ms]
    if comparison is None:
        if cfg.require_baseline:
            checks.append(Check(name="baseline", passed=False, message="baseline required but not found"))
        elif any(v is not None for v in relative):
            checks.append(Check(name="baseline", passed=True,
                                message="no baseline: relative checks skipped"))
    else:
        if cfg.max_regressions is not None:
            regs = comparison.regressions
            checks.append(Check(
                name="regressions", passed=len(regs) <= cfg.max_regressions, actual=len(regs),
                threshold=cfg.max_regressions,
                message=f"regressions vs baseline: {len(regs)} (allowed {cfg.max_regressions})"
                + (f" -> {', '.join(r.id for r in regs)}" if regs else "")))
        if cfg.max_pass_rate_drop is not None:
            drop = -comparison.pass_rate_delta
            add("pass_rate_drop", drop <= cfg.max_pass_rate_drop, drop, cfg.max_pass_rate_drop, "<=")
        if cfg.max_mean_score_drop is not None:
            drop = -comparison.mean_score_delta
            add("mean_score_drop", drop <= cfg.max_mean_score_drop, drop, cfg.max_mean_score_drop, "<=")
        if cfg.max_p95_latency_increase_ms is not None:
            inc = comparison.p95_latency_delta_ms
            add("p95_latency_increase_ms", inc <= cfg.max_p95_latency_increase_ms, inc,
                cfg.max_p95_latency_increase_ms, "<=")

    return GateResult(
        passed=all(c.passed for c in checks),
        checks=checks,
        run_id=run.run_id,
        baseline_run_id=comparison.baseline_run if comparison else None,
    )
