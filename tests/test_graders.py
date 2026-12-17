from evalforge.graders import GradeContext, MockJudge, run_grader
from evalforge.models import AgentOutput, Case, GraderSpec


def grade(spec: dict, text: str, expected=None, latency=0.0):
    case = Case(id="c", input="q", expected=expected)
    return run_grader(GraderSpec(**spec), AgentOutput(text=text, latency_ms=latency), case,
                      GradeContext(judge=MockJudge()))


def test_exact_uses_expected():
    assert grade({"type": "exact"}, " Paris ", expected="Paris").passed
    assert not grade({"type": "exact"}, "paris", expected="Paris").passed
    assert grade({"type": "exact", "case_sensitive": False}, "paris", expected="Paris").passed


def test_contains_all_and_any():
    r = grade({"type": "contains", "values": ["a", "b"]}, "a only")
    assert not r.passed and r.score == 0.5
    assert grade({"type": "contains", "values": ["a", "zzz"], "mode": "any"}, "a").passed


def test_not_contains():
    assert grade({"type": "not_contains", "values": ["secret"]}, "all good").passed
    assert not grade({"type": "not_contains", "values": ["secret"]}, "the SECRET is").passed


def test_regex_flags_and_negation():
    assert grade({"type": "regex", "pattern": "hello", "flags": "i"}, "HELLO").passed
    assert grade({"type": "regex", "pattern": "error", "must_match": False}, "fine").passed


def test_json_grader_handles_fences_and_fields():
    text = '```json\n{"category": "billing", "urgent": true}\n```'
    assert grade({"type": "json", "required_keys": ["category"], "equals": {"urgent": True}}, text).passed
    r = grade({"type": "json", "equals": {"category": "tech"}}, '{"category": "billing"}')
    assert not r.passed and 0 < r.score < 1
    assert not grade({"type": "json"}, "not json").passed


def test_length_similarity_latency():
    assert not grade({"type": "length", "max_chars": 3}, "toolong").passed
    assert grade({"type": "similarity", "threshold": 0.8}, "the cat sat", expected="the cat sat.").passed
    assert not grade({"type": "latency", "max_ms": 100}, "x", latency=250).passed


def test_mock_judge_reference_recall():
    r = grade({"type": "llm_judge", "reference": "refund within 30 days", "threshold": 0.7},
              "You get a refund within 30 days")
    assert r.passed
    assert not grade({"type": "llm_judge", "reference": "refund within 30 days"}, "no idea").passed


def test_unknown_and_broken_graders_fail_case_not_run():
    assert "unknown grader" in grade({"type": "nope"}, "x").detail
    r = grade({"type": "regex"}, "x")  # missing pattern
    assert not r.passed and "grader error" in r.detail
