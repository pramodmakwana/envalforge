"""EvalForge: evaluation and release-gating platform for AI agents."""

__version__ = "0.1.0"

from .agents import build_agent  # noqa: E402
from .compare import compare_runs  # noqa: E402
from .gate import GateConfig, evaluate_gate, load_gate  # noqa: E402
from .graders import register_grader  # noqa: E402
from .loader import load_suite  # noqa: E402
from .runner import run_suite  # noqa: E402

__all__ = ["build_agent", "compare_runs", "GateConfig", "evaluate_gate", "load_gate",
           "register_grader", "load_suite", "run_suite", "__version__"]
