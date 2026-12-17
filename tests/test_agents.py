from types import SimpleNamespace

from evalforge.agents import ClaudeAgent, CommandAgent, MockAgent
from evalforge.models import AgentConfig, Case


def test_mock_agent_resolution_order():
    cfg = AgentConfig(type="mock", responses={"a": "override"}, fail_cases=["b"])
    agent = MockAgent(cfg)
    assert agent.run(Case(id="a", input="q", mock_response="canned")).text == "override"
    assert agent.run(Case(id="b", input="q", mock_response="canned")).text != "canned"
    assert agent.run(Case(id="c", input="q", mock_response="canned")).text == "canned"
    assert agent.run(Case(id="d", input="q", expected="exp")).text == "exp"
    assert agent.run(Case(id="e", input="hi")).text == "echo: hi"


class FakeMessages:
    def __init__(self, resp):
        self.resp, self.calls = resp, []

    def create(self, **kw):
        self.calls.append(kw)
        return self.resp


def _resp(text="hello", stop="end_turn"):
    return SimpleNamespace(
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
        stop_reason=stop, stop_details=None, model="claude-opus-5-5",
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
    )


def test_claude_agent_uses_fallbacks_on_supported_models():
    msgs = FakeMessages(_resp())
    client = SimpleNamespace(beta=SimpleNamespace(messages=msgs), messages=FakeMessages(_resp()))
    agent = ClaudeAgent(AgentConfig(type="claude", system="be brief", effort="low"), client=client)
    out = agent.run(Case(id="x", input="hi"))
    assert out.text == "hello" and out.input_tokens == 10 and out.error is None
    call = msgs.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert call["fallbacks"] == "default"
    assert call["betas"] == ["server-side-fallback-2026-07-01"]
    assert call["output_config"] == {"effort": "low"}
    assert call["system"] == "be brief"
    assert "thinking" not in call and "temperature" not in call


def test_claude_agent_without_fallbacks_and_refusal():
    plain = FakeMessages(_resp(text="", stop="refusal"))
    client = SimpleNamespace(beta=SimpleNamespace(messages=FakeMessages(_resp())), messages=plain)
    agent = ClaudeAgent(AgentConfig(type="claude", model="claude-haiku-5-5"), client=client)
    out = agent.run(Case(id="x", input=[{"role": "user", "content": "hi"}]))
    assert plain.calls and "fallbacks" not in plain.calls[0]
    assert out.error and out.error.startswith("refusal")


def test_command_agent(tmp_path):
    agent = CommandAgent(AgentConfig(type="command", command="tr a-z A-Z"))
    out = agent.run(Case(id="x", input="shout"))
    assert out.text == "SHOUT" and out.error is None
    bad = CommandAgent(AgentConfig(type="command", command="false")).run(Case(id="x", input=""))
    assert bad.error
