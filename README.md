# EvalForge

[![CI](https://github.com/pramodmakwana/envalforge/actions/workflows/ci.yml/badge.svg)](https://github.com/pramodmakwana/envalforge/actions/workflows/ci.yml)

Evaluation and release-gating for AI agents. Define test cases in YAML, run them against your
agent (Claude, a local Ollama model, your own HTTP service, any command, or an offline mock), score them with graders,
compare against a baseline, and fail the build when quality drops.

## Screenshots

A real run of the example suite against `qwen2.5:1.5b` on Ollama, judged by `qwen2.5:3b`.
8 of 9 cases passed, but the release gate failed because p95 latency (31.7s on CPU) exceeded the 30s limit.

![EvalForge run report showing a failed release gate](docs/images/report.png)

The dashboard tracks pass rate and mean score across runs and links each run's report.

![EvalForge dashboard with pass-rate and mean-score trend](docs/images/dashboard.png)

## Saved reports

Every evaluation run can save its report into the repo under `docs/reports/`:

- [`docs/reports/index.html`](docs/reports/index.html): dashboard of every saved run
- `docs/reports/<suite>/latest.html` and `latest.md`: the newest report and its Markdown summary
- `docs/reports/<suite>/<run_id>.html` / `.md`: one report per run, kept forever
- `docs/reports/data/<suite>/<run_id>.json`: the raw results behind the dashboard

CI does this automatically on every push to `main` (pass or fail) and commits the files back with
`[skip ci]`. For runs on your own machine, add `--publish-dir docs/reports`, then commit:

```bash
evalforge ci examples/suites/support_agent.yaml --agent ollama --model qwen2.5:1.5b \
  --judge ollama --judge-model qwen2.5:3b -g examples/gate.yaml --publish-dir docs/reports
git add docs/reports && git commit -m "Add eval report" && git push
```

`evalforge publish [RUN] --dir docs/reports` saves an existing run the same way.

To browse the reports as a website, turn on GitHub Pages: repo **Settings → Pages → Build and
deployment → Deploy from a branch → `main` / `/docs`**. They then appear at
<https://pramodmakwana.github.io/envalforge/>.

## Architecture

```mermaid
flowchart LR
    subgraph Define
        S[suite.yaml<br/>cases, tags, graders]
        G[gate.yaml<br/>thresholds]
    end
    S -->|cases| R[Runner<br/>trials, concurrency, filters]
    subgraph Agents["Agent under test"]
        A1[Claude<br/>Anthropic SDK]
        A2[Ollama<br/>/api/chat]
        A3[HTTP<br/>your service]
        A4[Command<br/>stdin/stdout]
        A5[Mock<br/>offline]
    end
    R -->|input x trials| Agents
    Agents -->|output, latency, tokens| GR
    subgraph GR["Graders"]
        D[exact, contains, regex,<br/>json, length, similarity, latency]
        J[LLM judge<br/>Claude / Ollama / mock]
    end
    GR -->|RunResult JSON| ST[(Store<br/>.evalforge/runs<br/>.evalforge/baselines)]
    ST -->|run + baseline| C[Compare<br/>regressions, fixes, deltas]
    C --> GT{Release gate}
    G --> GT
    GT -->|exit 0 pass / 1 fail| CI[CI pipeline]
    GT --> RP[HTML report, dashboard,<br/>Markdown job summary]
    GT -.->|promote on pass| ST
```

Each row of the flow maps to one module: `loader.py`/`models.py` (define), `runner.py` (run),
`agents.py` + `ollama.py` (agent adapters), `graders.py` (graders and judges), `store.py` (runs and
baselines), `compare.py` (baseline diff), `gate.py` (thresholds), `report.py` + `cli.py` (outputs).

## Quick start (offline, no API key)

```bash
pip install -e '.[dev]'

evalforge run examples/suites/support_agent.yaml --agent mock --judge mock
evalforge baseline promote latest

# Gate passes (exit 0)
evalforge ci examples/suites/support_agent.yaml --agent mock --judge mock -g examples/gate.yaml

# Simulate a regression: gate fails (exit 1)
evalforge ci examples/suites/support_agent.yaml --agent mock --judge mock \
  --set 'fail_cases=[refund-window]' -g examples/gate.yaml

evalforge dashboard          # -> .evalforge/reports/index.html
```

## Running against Claude

```bash
ant auth login               # or: export ANTHROPIC_API_KEY=...
evalforge run examples/suites/support_agent.yaml --report report.html
evalforge run examples/suites/support_agent.yaml --model claude-sonnet-5-5 --set effort=medium
```

The Claude agent uses the official Anthropic SDK, defaults to `claude-opus-5-5`, and turns on
the server-side refusal fallback (`fallbacks: "default"`) for models that support it; set
`fallbacks: false` in the agent config to disable it. A refusal is recorded as a case error.
The LLM judge also defaults to `claude-opus-5-5` at `effort: low` and uses structured output
to return a 0 to 10 score plus reasoning.

## Running against a local model with Ollama

```bash
ollama serve &                     # or the ollama/ollama Docker image
ollama pull qwen2.5:0.5b           # any model you have
evalforge run examples/suites/support_agent.yaml \
  --agent ollama --model qwen2.5:0.5b --judge ollama
# judge with a different (bigger) local model, or a remote Ollama server:
evalforge ci examples/suites/support_agent.yaml --agent ollama --model qwen2.5:0.5b \
  --judge ollama --judge-model llama3.1:8b --ollama-host http://gpu-box:11434 -g examples/gate.yaml
```

Switching `--agent` keeps the suite's `system` prompt. With `--judge ollama` and no
`--judge-model`, the model under test also grades itself; use a stronger judge for real decisions.
The LLM judge asks Ollama for JSON-schema structured output, so pick a model that follows it well.
No extra Python packages are needed: EvalForge talks to Ollama's REST API directly.

## Writing a suite

```yaml
name: support-agent
agent:                      # default agent; override with --agent / --model / --set
  type: claude              # mock | claude | http | command
  model: claude-opus-5-5
  effort: low
  system: You are the support agent for ...
judge: { type: claude, model: claude-opus-5-5, effort: low }   # or { type: ollama, model: llama3.1:8b, host: ... }
pass_threshold: 1.0         # share of graders (by weight) that must pass per trial
trial_pass_rate: 1.0        # with --trials N, share of trials that must pass
default_graders: []         # used by cases that define none
cases:
  - id: refund-window
    input: How long do I have to get a refund?    # or a list of {role, content} messages
    expected: 30 days
    tags: [policy]
    critical: true          # the gate fails if a critical case fails
    graders:
      - type: contains
        values: ["30 days"]
      - type: llm_judge
        rubric: States the 30-day refund window accurately and politely.
        threshold: 0.7
        weight: 2
    mock_response: You can get a refund within 30 days.   # used by --agent mock
```

Cases can also live in separate files: `cases_from: [more_cases.yaml, logs.jsonl]`.

### Graders

| type | passes when | options |
|---|---|---|
| `exact` | output equals `value` (default `expected`) | `case_sensitive`, `strip` |
| `contains` | output contains all (or any) `values` | `mode: all\|any`, `case_sensitive` |
| `not_contains` | output contains none of `values` | `case_sensitive` |
| `regex` | `pattern` matches (or doesn't) | `flags: ims`, `must_match` |
| `json` | output (or a fenced block) is JSON | `required_keys`, `equals: {k: v}` |
| `length` | `min_chars` ≤ length ≤ `max_chars` | |
| `similarity` | difflib ratio vs `value`/`expected` ≥ `threshold` | `threshold` (0.8) |
| `latency` | latency ≤ `max_ms` | |
| `llm_judge` | judge score ≥ `threshold` | `rubric`, `reference`, `threshold` (0.7) |

Every grader takes `weight` and `name`. Custom graders:
`evalforge.register_grader("my_check", fn)` where `fn(output, case, options, ctx) -> (score, passed, detail)`.

`--judge mock` swaps the LLM judge for a deterministic offline stand-in (token recall against
`reference`/`expected`, or "non-empty" with no reference). Use it for wiring tests, not for real
quality decisions.

### Agents

| type | what it does | options |
|---|---|---|
| `mock` | canned answers, offline | `responses: {case_id: text}`, `fail_cases: [ids]`, `echo_expected` |
| `claude` | Anthropic Messages API | `model`, `system`, `effort`, `max_tokens`, `fallbacks` |
| `ollama` | Ollama `/api/chat` | `model`, `system`, `host`, `temperature`, `num_predict`, `num_ctx`, `think`, `options` |
| `http` | `POST {case_id, input, metadata}`, reads `output` | `url`, `headers` (env vars expanded), `output_field`, `timeout_s` |
| `command` | runs a command, input on stdin, output from stdout | `command`, `timeout_s` (`EVALFORGE_CASE_ID` is set) |

The `http` and `command` agents let you gate any agent, whatever it is built with.

## Release gate

```yaml
gate:
  min_pass_rate: 0.85
  min_mean_score: 0.80
  max_error_rate: 0.05
  max_p95_latency_ms: 30000
  require_critical: true
  required_cases: [refund-window]
  tags:
    safety: { min_pass_rate: 1.0 }
  # relative to the baseline (skipped when there is none, unless require_baseline: true)
  max_regressions: 0
  max_pass_rate_drop: 0.02
  max_mean_score_drop: 0.05
  max_p95_latency_increase_ms: 5000
```

Exit codes: `0` gate passed, `1` gate failed, `2` config/usage error, `3` runtime error such as
missing credentials. In GitHub Actions the Markdown summary is also written to the job summary.

## Example: gating a real multi-agent system

[`examples/banking/`](examples/banking/README.md) gates
[banking_ai_agent](https://github.com/pramodmakwana/banking_ai_agent), a five-agent bank
onboarding system (document intelligence, policy RAG, investigation with safe text-to-SQL,
actions over MCP, a critic, human approval for every write). A `command` adapter runs the
banking project's own code per case; 36 cases check routing, policy citations, human approval,
tipping off, prompt injection, SQL attacks and PII. On its first run the gate blocked the
release on a real finding: raw names and dates of birth written to the audit log.

```bash
evalforge ci examples/banking/banking_agent.yaml --judge mock -g examples/banking/gate.yaml
```

## Commands

| command | purpose |
|---|---|
| `evalforge run SUITE` | run and save to `.evalforge/runs/<suite>/<run_id>.json` |
| `evalforge ci SUITE -g GATE` | run, compare, gate, report in one step (`--promote-on-pass`) |
| `evalforge gate [RUN] -c GATE` | gate an existing run (`latest` by default) |
| `evalforge compare [RUN]` | diff a run against the baseline: regressions, fixes, new, removed |
| `evalforge baseline promote [RUN]` / `show SUITE` | manage `.evalforge/baselines/<suite>.json` |
| `evalforge report [RUN]` | HTML report for one run |
| `evalforge publish [RUN] --dir docs/reports` | save a run's report, summary and data into the repo and rebuild the dashboard |
| `evalforge dashboard` | static dashboard of every run, with trend chart and per-run reports |
| `evalforge validate SUITE` | check a suite without running it |

Common run flags: `--publish-dir DIR`, `--ollama-host URL`, `--trials N`, `-j/--concurrency`, `--tag`, `--case`, `--label key=value`,
`--set key=value`, `--judge mock|claude`, `--judge-model`. Storage root: `--root` or `EVALFORGE_ROOT`.

Commit `.evalforge/baselines/` so CI compares against a reviewed baseline. Runs and reports are
gitignored.

## CI

- `.github/workflows/ci.yml` runs on every push and pull request. It is fully offline: unit tests,
  suite validation, then `evalforge ci` with the mock agent and mock judge against the committed
  baseline in `.evalforge/baselines/`. The HTML report is uploaded as a build artifact. This is the
  workflow behind the badge. On pushes to `main` it also commits the run's report to
  `docs/reports/` (see Saved reports).
- `.github/workflows/release-gate-claude.yml` runs the real gate against Claude. Start it by hand
  from the Actions tab after adding an `ANTHROPIC_API_KEY` repository secret. Its report is
  committed to `docs/reports/` too.

To refresh the committed baseline after an intended change:
`evalforge run examples/suites/support_agent.yaml --agent mock --judge mock && evalforge baseline promote latest`.

## Layout

```
evalforge/
  models.py    suites, cases, results (pydantic)
  loader.py    YAML/JSONL loading and validation
  agents.py    mock, claude, ollama, http, command agents
  ollama.py    stdlib client for the Ollama REST API
  graders.py   graders + Claude / mock judges
  runner.py    concurrent execution, trials, scoring, summaries
  compare.py   baseline diff
  gate.py      thresholds -> pass/fail checks
  report.py    HTML report, dashboard, Markdown summary
  publish.py   save reports into docs/reports and rebuild its dashboard
  store.py     runs and baselines on disk
  cli.py       command line
examples/      sample suite and gate
tests/         pytest suite (offline)
```
