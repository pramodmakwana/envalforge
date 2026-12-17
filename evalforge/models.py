"""Core data models: suites, cases, grader specs, run results."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class GraderSpec(BaseModel):
    """One grader attached to a case. Extra keys are grader-specific options."""

    model_config = ConfigDict(extra="allow")

    type: str
    weight: float = 1.0
    name: Optional[str] = None

    @property
    def options(self) -> dict[str, Any]:
        return dict(self.model_extra or {})

    @property
    def label(self) -> str:
        return self.name or self.type


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    input: str | list[dict[str, Any]]
    """A user prompt, or a list of {role, content} messages for multi-turn cases."""
    expected: Optional[str] = None
    tags: list[str] = Field(default_factory=list)
    graders: list[GraderSpec] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    mock_response: Optional[str] = None
    """Canned output used by the offline mock agent."""
    critical: bool = False
    """Critical cases must pass for the release gate to pass."""


class AgentConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: str = "mock"
    name: Optional[str] = None

    @property
    def options(self) -> dict[str, Any]:
        return dict(self.model_extra or {})

    @property
    def label(self) -> str:
        if self.name:
            return self.name
        model = self.options.get("model")
        return f"{self.type}:{model}" if model else self.type


class JudgeConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: Literal["claude", "ollama", "mock"] = "claude"
    model: Optional[str] = None
    """Defaults to claude-opus-5-5 for claude; required for ollama."""
    effort: str = "low"
    host: Optional[str] = None
    """Ollama server address (default OLLAMA_HOST or http://localhost:11434)."""


class Suite(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    version: str = "1"
    agent: AgentConfig = Field(default_factory=AgentConfig)
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    default_graders: list[GraderSpec] = Field(default_factory=list)
    pass_threshold: float = 1.0
    """A trial passes when the weighted share of passing graders >= this (1.0 = all must pass)."""
    trial_pass_rate: float = 1.0
    """With --trials N, a case passes when this share of its trials pass."""
    cases: list[Case]

    @field_validator("cases")
    @classmethod
    def _unique_ids(cls, cases: list[Case]) -> list[Case]:
        seen: set[str] = set()
        for c in cases:
            if c.id in seen:
                raise ValueError(f"duplicate case id: {c.id}")
            seen.add(c.id)
        if not cases:
            raise ValueError("suite has no cases")
        return cases

    def graders_for(self, case: Case) -> list[GraderSpec]:
        return case.graders or self.default_graders


# ---------------------------------------------------------------- results


class GradeResult(BaseModel):
    grader: str
    score: float
    passed: bool
    weight: float = 1.0
    detail: str = ""


class AgentOutput(BaseModel):
    text: str = ""
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    model: Optional[str] = None
    error: Optional[str] = None
    raw: dict[str, Any] = Field(default_factory=dict)


class TrialResult(BaseModel):
    output: AgentOutput
    grades: list[GradeResult] = Field(default_factory=list)
    score: float = 0.0
    passed: bool = False


class CaseResult(BaseModel):
    id: str
    tags: list[str] = Field(default_factory=list)
    critical: bool = False
    input: Any = None
    expected: Optional[str] = None
    trials: list[TrialResult] = Field(default_factory=list)
    score: float = 0.0
    passed: bool = False
    pass_rate: float = 0.0
    errored: bool = False

    @property
    def mean_latency_ms(self) -> float:
        if not self.trials:
            return 0.0
        return sum(t.output.latency_ms for t in self.trials) / len(self.trials)


class RunSummary(BaseModel):
    total: int = 0
    passed: int = 0
    failed: int = 0
    errored: int = 0
    pass_rate: float = 0.0
    mean_score: float = 0.0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    by_tag: dict[str, dict[str, float]] = Field(default_factory=dict)


class RunResult(BaseModel):
    run_id: str
    suite: str
    suite_version: str = "1"
    agent: str
    started_at: str
    finished_at: str = ""
    trials: int = 1
    git_sha: Optional[str] = None
    labels: dict[str, str] = Field(default_factory=dict)
    cases: list[CaseResult] = Field(default_factory=list)
    summary: RunSummary = Field(default_factory=RunSummary)

    def case(self, case_id: str) -> Optional[CaseResult]:
        for c in self.cases:
            if c.id == case_id:
                return c
        return None
