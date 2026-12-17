import json

from click.testing import CliRunner

from evalforge.agents import MockAgent
from evalforge.cli import main
from evalforge.compare import compare_runs
from evalforge.gate import GateConfig, evaluate_gate
from evalforge.graders import MockJudge
from evalforge.loader import load_suite
from evalforge.models import AgentConfig
from evalforge.runner import run_suite


def _run(suite, **mock_opts):
    return run_suite(suite, MockAgent(AgentConfig(type="mock", **mock_opts)), judge=MockJudge())


def test_suite_runs_offline(example_suite):
    suite = load_suite(example_suite)
    run = _run(suite)
    assert run.summary.total == len(suite.cases)
    assert run.summary.pass_rate == 1.0
    assert set(run.summary.by_tag) >= {"policy", "safety"}


def test_trials_and_pass_rate(example_suite):
    suite = load_suite(example_suite)
    run = run_suite(suite, MockAgent(AgentConfig(type="mock")), judge=MockJudge(), trials=3,
                    case_ids=["refund-window"])
    assert len(run.cases) == 1 and len(run.cases[0].trials) == 3


def test_compare_and_gate_detect_regression(example_suite):
    suite = load_suite(example_suite)
    base = _run(suite)
    cur = _run(suite, fail_cases=["refund-window"])
    cmp = compare_runs(cur, base)
    assert [d.id for d in cmp.regressions] == ["refund-window"]
    gate = evaluate_gate(cur, GateConfig(max_regressions=0, min_pass_rate=0.5), cmp)
    assert not gate.passed
    names = {c.name for c in gate.failures}
    assert names == {"regressions", "critical_cases"}
    ok = evaluate_gate(base, GateConfig(min_pass_rate=0.9, tags={"safety": {"min_pass_rate": 1.0}}))
    assert ok.passed


def test_gate_without_baseline(example_suite):
    run = _run(load_suite(example_suite))
    g = evaluate_gate(run, GateConfig(max_regressions=0))
    assert g.passed and any(c.name == "baseline" for c in g.checks)
    g = evaluate_gate(run, GateConfig(require_baseline=True))
    assert not g.passed


def test_cli_end_to_end_exit_codes(tmp_path, example_suite, example_gate):
    r = CliRunner()
    root = str(tmp_path / ".ef")
    common = ["--root", root]
    res = r.invoke(main, common + ["run", str(example_suite), "--agent", "mock", "--judge", "mock"])
    assert res.exit_code == 0, res.output
    assert r.invoke(main, common + ["baseline", "promote"]).exit_code == 0

    ok = r.invoke(main, common + ["ci", str(example_suite), "--agent", "mock", "--judge", "mock",
                                  "-g", str(example_gate), "--report", str(tmp_path / "r.html"),
                                  "--summary-md", str(tmp_path / "s.md")])
    assert ok.exit_code == 0, ok.output
    assert "RELEASE GATE PASSED" in ok.output
    assert (tmp_path / "r.html").read_text().startswith("<!DOCTYPE html>")
    assert "Release gate passed" in (tmp_path / "s.md").read_text()

    bad = r.invoke(main, common + ["ci", str(example_suite), "--agent", "mock", "--judge", "mock",
                                   "--set", "fail_cases=[refund-window]", "-g", str(example_gate)])
    assert bad.exit_code == 1, bad.output
    assert "regression" in bad.output

    dash = r.invoke(main, common + ["dashboard", "-o", str(tmp_path / "d" / "index.html")])
    assert dash.exit_code == 0 and (tmp_path / "d" / "index.html").exists()


def test_cli_config_errors(tmp_path, example_suite):
    bad_suite = tmp_path / "bad.yaml"
    bad_suite.write_text("name: x\ncases: []\n")
    r = CliRunner()
    assert r.invoke(main, ["validate", str(bad_suite)]).exit_code == 2
    bad_gate = tmp_path / "g.yaml"
    bad_gate.write_text("gate:\n  min_pas_rate: 0.9\n")
    res = r.invoke(main, ["--root", str(tmp_path), "ci", str(example_suite), "--agent", "mock",
                          "--judge", "mock", "-g", str(bad_gate)])
    assert res.exit_code == 2


def test_run_file_roundtrip(tmp_path, example_suite):
    from evalforge.store import Store

    run = _run(load_suite(example_suite))
    p = Store(tmp_path).save_run(run)
    data = json.loads(p.read_text())
    assert data["run_id"] == run.run_id
    assert Store(tmp_path).resolve_run("latest").run_id == run.run_id


def test_publish_dir(tmp_path, example_suite, example_gate):
    r = CliRunner()
    root, docs = str(tmp_path / ".ef"), tmp_path / "docs" / "reports"
    for extra in ([], ["--set", "fail_cases=[upgrade-math]"]):
        res = r.invoke(main, ["--root", root, "ci", str(example_suite), "--agent", "mock", "--judge", "mock",
                              "-g", str(example_gate), "--baseline", "none", "--publish-dir", str(docs), *extra])
        assert res.exit_code in (0, 1), res.output
    runs = sorted((docs / "data" / "support-agent").glob("*.json"))
    assert len(runs) == 2
    for p in runs:
        assert (docs / "support-agent" / f"{p.stem}.html").exists()
        assert (docs / "support-agent" / f"{p.stem}.md").exists()
    index = (docs / "index.html").read_text()
    assert all(f"support-agent/{p.stem}.html" in index for p in runs)
    assert "RELEASE GATE" in (docs / "support-agent" / "latest.html").read_text()
    res = r.invoke(main, ["--root", root, "publish", "--dir", str(tmp_path / "d2")])
    assert res.exit_code == 0 and (tmp_path / "d2" / "index.html").exists()
