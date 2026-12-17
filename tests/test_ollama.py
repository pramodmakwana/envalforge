import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from click.testing import CliRunner

from evalforge.agents import OllamaAgent
from evalforge.cli import main
from evalforge.graders import OllamaJudge
from evalforge.models import AgentConfig, Case, JudgeConfig


@pytest.fixture
def fake_ollama():
    """A stand-in Ollama server: echoes canned answers and records requests."""
    calls = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(body)
            if "format" in body:  # judge call
                content = json.dumps({"reasoning": "fine", "score": 8})
            else:
                content = "Refunds are available within 30 days."
            out = {"model": body["model"], "message": {"role": "assistant", "content": content},
                   "done": True, "done_reason": "stop", "prompt_eval_count": 12, "eval_count": 7}
            data = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = HTTPServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_port}", calls
    srv.shutdown()


def test_ollama_agent(fake_ollama):
    host, calls = fake_ollama
    agent = OllamaAgent(AgentConfig(type="ollama", model="tiny", host=host, system="sys", temperature=0))
    out = agent.run(Case(id="a", input="refund?"))
    assert out.text.startswith("Refunds") and out.output_tokens == 7 and out.error is None
    assert calls[0]["messages"][0] == {"role": "system", "content": "sys"}
    assert calls[0]["options"] == {"temperature": 0} and calls[0]["stream"] is False


def test_ollama_agent_unreachable():
    agent = OllamaAgent(AgentConfig(type="ollama", model="tiny", host="http://127.0.0.1:9", timeout_s=2))
    assert "cannot reach Ollama" in agent.run(Case(id="a", input="x")).error


def test_ollama_judge_structured_output(fake_ollama):
    host, calls = fake_ollama
    score, why = OllamaJudge(JudgeConfig(type="ollama", model="tiny", host=host)).grade(
        Case(id="a", input="q"), "answer", "rubric", None)
    assert score == 0.8 and why == "fine"
    assert calls[0]["format"]["properties"].keys() >= {"score", "reasoning"}


def test_cli_with_ollama(fake_ollama, tmp_path, example_suite):
    host, calls = fake_ollama
    res = CliRunner().invoke(main, ["--root", str(tmp_path), "run", str(example_suite),
                                    "--agent", "ollama", "--model", "tiny", "--judge", "ollama",
                                    "--ollama-host", host, "--case", "refund-window",
                                    "--case", "empathetic-outage"])
    assert res.exit_code == 0, res.output
    assert "ollama:tiny" in res.output
    # suite system prompt is kept when switching backend; judge defaults to the agent's model
    assert calls[0]["messages"][0]["role"] == "system"
    assert all(c["model"] == "tiny" for c in calls)
