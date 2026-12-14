"""Example trajectories for an empty library: the survey's running example (a missing
dependency behind an import failure), an earlier attempt that edited code instead, and an
unrelated task so retrieval has something to tell apart. Data only; forming experience from
them needs no model."""

from __future__ import annotations

from agentexp.model import Feedback, Step, Trajectory

FAMILY = "python-test-repair"


def trajectories() -> list[Trajectory]:
    return [
        Trajectory(
            task="Make the failing test suite of the shop-api project pass",
            steps=[
                Step(
                    action="run: pytest",
                    observation="ImportError while importing test module tests/test_cart.py\n"
                    "ModuleNotFoundError: No module named 'requests'",
                    error="ModuleNotFoundError: No module named 'requests'",
                ),
                Step(action="read: requirements.txt", observation="requests==2.32.3\nflask==3.0.3"),
                Step(action="run: pip show requests", observation="WARNING: Package(s) not found"),
                Step(
                    action="run: pip install -r requirements.txt",
                    observation="Successfully installed requests-2.32.3",
                ),
                Step(action="run: pytest", observation="12 passed in 0.84s"),
            ],
            outcome="success",
            feedback=[Feedback(source="verifier", value=1.0, text="12 passed")],
            task_family=FAMILY,
            tags=["example"],
        ),
        Trajectory(
            task="Make the failing test suite of the billing project pass",
            steps=[
                Step(
                    action="run: pytest",
                    observation="ModuleNotFoundError: No module named 'stripe'",
                    error="ModuleNotFoundError: No module named 'stripe'",
                ),
                Step(
                    action="edit: billing/client.py (wrap import in try/except)", observation="ok"
                ),
                Step(
                    action="run: pytest",
                    observation="NameError: name 'stripe' is not defined",
                    error="NameError: name 'stripe' is not defined",
                ),
            ],
            outcome="failure",
            end="budget_exhausted",
            feedback=[Feedback(source="verifier", value=0.0, text="3 failed")],
            task_family=FAMILY,
            tags=["example"],
        ),
        Trajectory(
            task="Publish version 1.4.0 of the docs-site package",
            steps=[
                Step(action="run: pytest", observation="48 passed"),
                Step(action="edit: CHANGELOG.md (add 1.4.0 notes)", observation="ok"),
                Step(action="run: git tag v1.4.0 && git push --tags", observation="pushed"),
            ],
            outcome="success",
            feedback=[Feedback(source="verifier", value=1.0, text="release published")],
            task_family="python-release",
            tags=["example"],
        ),
    ]
