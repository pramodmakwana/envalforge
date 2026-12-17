import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture
def example_suite():
    return ROOT / "examples" / "suites" / "support_agent.yaml"


@pytest.fixture
def example_gate():
    return ROOT / "examples" / "gate.yaml"
