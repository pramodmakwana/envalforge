"""On-disk layout for runs and baselines.

  <root>/runs/<suite>/<run_id>.json     every run (gitignored by default)
  <root>/baselines/<suite>.json         the promoted baseline (commit this)
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Optional

from .loader import load_run
from .models import RunResult

DEFAULT_ROOT = ".evalforge"


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", name).strip("-") or "suite"


class Store:
    def __init__(self, root: str | Path = DEFAULT_ROOT):
        self.root = Path(root)

    def runs_dir(self, suite: str) -> Path:
        return self.root / "runs" / _slug(suite)

    def baseline_path(self, suite: str) -> Path:
        return self.root / "baselines" / f"{_slug(suite)}.json"

    def save_run(self, run: RunResult) -> Path:
        d = self.runs_dir(run.suite)
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{run.run_id}.json"
        p.write_text(run.model_dump_json(indent=2), encoding="utf-8")
        return p

    def list_runs(self, suite: Optional[str] = None) -> list[RunResult]:
        base = self.root / "runs"
        dirs = [self.runs_dir(suite)] if suite else (sorted(base.iterdir()) if base.exists() else [])
        runs: list[RunResult] = []
        for d in dirs:
            if d.is_dir():
                runs.extend(load_run(p) for p in sorted(d.glob("*.json")))
        runs.sort(key=lambda r: r.started_at)
        return runs

    def resolve_run(self, ref: str, suite: Optional[str] = None) -> RunResult:
        """A path, a run id, or 'latest'."""
        if Path(ref).exists():
            return load_run(ref)
        runs = self.list_runs(suite)
        if ref == "latest":
            if not runs:
                raise FileNotFoundError("no runs found")
            return runs[-1]
        for r in runs:
            if r.run_id == ref or r.run_id.startswith(ref):
                return r
        raise FileNotFoundError(f"run not found: {ref}")

    def load_baseline(self, suite: str) -> Optional[RunResult]:
        p = self.baseline_path(suite)
        return load_run(p) if p.exists() else None

    def promote(self, run: RunResult, source: Optional[Path] = None) -> Path:
        p = self.baseline_path(run.suite)
        p.parent.mkdir(parents=True, exist_ok=True)
        if source and source.exists():
            shutil.copyfile(source, p)
        else:
            p.write_text(run.model_dump_json(indent=2), encoding="utf-8")
        return p
