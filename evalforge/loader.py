"""Load suites, gate configs and run results from disk."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from .models import RunResult, Suite


class ConfigError(Exception):
    """Raised for invalid user-supplied configuration (exit code 2)."""


def _read_yaml(path: str | Path) -> Any:
    p = Path(path)
    if not p.exists():
        raise ConfigError(f"file not found: {p}")
    try:
        return yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ConfigError(f"invalid YAML in {p}: {e}") from e


def load_suite(path: str | Path) -> Suite:
    data = _read_yaml(path)
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: suite must be a YAML mapping")
    # Allow cases to live in separate files: `cases_from: [a.yaml, b.jsonl]`
    extra = data.pop("cases_from", None)
    if extra:
        base = Path(path).parent
        data.setdefault("cases", [])
        for rel in extra if isinstance(extra, list) else [extra]:
            data["cases"].extend(_load_cases_file(base / rel))
    try:
        return Suite.model_validate(data)
    except ValidationError as e:
        raise ConfigError(f"{path}: invalid suite\n{e}") from e


def _load_cases_file(path: Path) -> list[dict]:
    if path.suffix == ".jsonl":
        import json

        if not path.exists():
            raise ConfigError(f"file not found: {path}")
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    data = _read_yaml(path)
    if isinstance(data, dict) and "cases" in data:
        data = data["cases"]
    if not isinstance(data, list):
        raise ConfigError(f"{path}: expected a list of cases")
    return data


def load_run(path: str | Path) -> RunResult:
    p = Path(path)
    if not p.exists():
        raise ConfigError(f"run file not found: {p}")
    try:
        return RunResult.model_validate_json(p.read_text(encoding="utf-8"))
    except ValidationError as e:
        raise ConfigError(f"{p}: invalid run file\n{e}") from e


def load_yaml_mapping(path: str | Path) -> dict:
    data = _read_yaml(path) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a YAML mapping")
    return data
