"""Compare a run against a baseline run."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

from .models import RunResult

Status = Literal["regression", "fixed", "still_passing", "still_failing", "new", "removed"]


class CaseDiff(BaseModel):
    id: str
    status: Status
    baseline_score: Optional[float] = None
    current_score: Optional[float] = None

    @property
    def score_delta(self) -> Optional[float]:
        if self.baseline_score is None or self.current_score is None:
            return None
        return self.current_score - self.baseline_score


class Comparison(BaseModel):
    baseline_run: str
    current_run: str
    pass_rate_delta: float
    mean_score_delta: float
    p95_latency_delta_ms: float
    cases: list[CaseDiff] = Field(default_factory=list)

    def of(self, status: Status) -> list[CaseDiff]:
        return [c for c in self.cases if c.status == status]

    @property
    def regressions(self) -> list[CaseDiff]:
        return self.of("regression")

    @property
    def fixes(self) -> list[CaseDiff]:
        return self.of("fixed")


def compare_runs(current: RunResult, baseline: RunResult) -> Comparison:
    diffs: list[CaseDiff] = []
    base_by_id = {c.id: c for c in baseline.cases}
    cur_ids = set()
    for c in current.cases:
        cur_ids.add(c.id)
        b = base_by_id.get(c.id)
        if b is None:
            status: Status = "new"
        elif b.passed and not c.passed:
            status = "regression"
        elif not b.passed and c.passed:
            status = "fixed"
        else:
            status = "still_passing" if c.passed else "still_failing"
        diffs.append(CaseDiff(id=c.id, status=status, current_score=c.score,
                              baseline_score=b.score if b else None))
    for b in baseline.cases:
        if b.id not in cur_ids:
            diffs.append(CaseDiff(id=b.id, status="removed", baseline_score=b.score))
    order = {"regression": 0, "fixed": 1, "still_failing": 2, "new": 3, "removed": 4, "still_passing": 5}
    diffs.sort(key=lambda d: (order[d.status], d.id))
    cs, bs = current.summary, baseline.summary
    return Comparison(
        baseline_run=baseline.run_id,
        current_run=current.run_id,
        pass_rate_delta=cs.pass_rate - bs.pass_rate,
        mean_score_delta=cs.mean_score - bs.mean_score,
        p95_latency_delta_ms=cs.p95_latency_ms - bs.p95_latency_ms,
        cases=diffs,
    )
