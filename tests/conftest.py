"""Shared fixtures built on the survey's running example: an import failure caused by a
declared dependency missing from the active environment."""

import pytest

from agentexp.model import Executor, Feedback, Step, Trajectory
from agentexp.store import SQLiteGraphStore

IMPORT_ERROR = "ModuleNotFoundError: No module named 'requests'"


@pytest.fixture(autouse=True)
def _no_embedding_keys(monkeypatch):
    """The command line and the web UI default to ``auto``, which picks an embedder when its
    key is set. Without the keys here it resolves to ``bm25``, so the suite stays offline on a
    machine that has them; a test that wants one sets it."""
    from agentexp.llm.specs import AUTO_EMBEDDERS

    for _, keys in AUTO_EMBEDDERS:
        for key in keys:
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("AGENTEXP_NO_DOTENV", "1")


@pytest.fixture
def repair_trajectory() -> Trajectory:
    """The agent traces an import failure to a missing dependency, restores it, and reruns."""
    return Trajectory(
        task="Make the failing test suite of the shop-api project pass",
        steps=[
            Step(
                action="run: pytest",
                observation=f"ImportError while importing test module tests/test_cart.py\n{IMPORT_ERROR}",
                error=IMPORT_ERROR,
            ),
            Step(action="read: requirements.txt", observation="requests==2.32.3\nflask==3.0.3"),
            Step(
                action="run: pip show requests",
                observation="WARNING: Package(s) not found: requests",
            ),
            Step(
                action="run: pip install -r requirements.txt",
                observation="Successfully installed requests-2.32.3",
            ),
            Step(action="run: pytest", observation="12 passed in 0.84s"),
        ],
        output="Installed the declared dependency; all tests pass.",
        feedback=[Feedback(source="verifier", value=1.0, text="12 passed")],
        outcome="success",
        executor=Executor(model="claude-sonnet-5-5", agent="coder", tools=["shell"]),
        task_family="python-test-repair",
    )


@pytest.fixture
def failed_attempt() -> Trajectory:
    """An earlier attempt at a similar import failure that changed application code first."""
    return Trajectory(
        task="Make the failing test suite of the billing project pass",
        steps=[
            Step(
                action="run: pytest",
                observation="ModuleNotFoundError: No module named 'stripe'",
                error="ModuleNotFoundError: No module named 'stripe'",
            ),
            Step(action="edit: billing/client.py (wrap import in try/except)", observation="ok"),
            Step(
                action="run: pytest",
                observation="NameError: name 'stripe' is not defined",
                error="NameError: name 'stripe' is not defined",
            ),
        ],
        feedback=[Feedback(source="verifier", value=0.0, text="3 failed")],
        outcome="failure",
        end="budget_exhausted",
        task_family="python-test-repair",
    )


@pytest.fixture
def store() -> SQLiteGraphStore:
    s = SQLiteGraphStore(":memory:")
    yield s
    s.close()
