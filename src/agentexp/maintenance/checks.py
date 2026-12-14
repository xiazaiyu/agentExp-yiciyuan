"""The three check levels behind maintenance decisions.

A *support* check examines content against recorded evidence and does not measure benefit.
A *paired* comparison runs the same tasks with and without the unit's guidance. A
*collection-level* test runs them with the library including and excluding the unit, because a
unit that helps alone may add nothing, or harm, alongside the units it would join.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel

from agentexp.cost import record_agent_run
from agentexp.formation.checks import check_candidate
from agentexp.llm.base import LLM, LLMError, complete_json
from agentexp.maintenance.policy import CheckTask
from agentexp.model import ExperienceUnit, Precedent, Trajectory
from agentexp.store.base import GraphStore
from agentexp.utilization.adaptation import SituatedGuidance

Runner = Callable[[str, SituatedGuidance | None], Trajectory]
"""Runs the agent on a task with the given guidance (or none) and returns its trajectory."""


def support_problems(store: GraphStore, unit: ExperienceUnit) -> list[str]:
    """Formation checks against the trajectories in the store."""
    ids = {e.trajectory_id for e in unit.evidence}
    if isinstance(unit.guidance, Precedent):
        ids.add(unit.guidance.trajectory_id)
    known = {i: t for i in ids if (t := store.get_trajectory(i)) is not None}
    return check_candidate(unit.model_copy(update={"status": "candidate"}), known)


class _Verdict(BaseModel):
    supported: bool
    reason: str


def judge_support(
    llm: LLM, store: GraphStore, unit: ExperienceUnit
) -> tuple[bool | None, str]:
    """Ask whether the cited segments support the guidance under its stated conditions.

    Returns ``None`` when the judge gives no verdict (malformed output or a provider error):
    an unjudged candidate is not a supported one, so admission must not treat it as such."""
    segments = []
    for ref in unit.evidence:
        trajectory = store.get_trajectory(ref.trajectory_id)
        if trajectory is not None:
            segments.append(f"({ref.role})\n{trajectory.render(ref.step_span)}")
    prompt = (
        "Do these trajectory segments support the guidance under its stated conditions? "
        "Judge support only, not whether following it would help.\n\n"
        f"Guidance: {unit.guidance_text()}\nApplies when: {unit.conditions.when}\n\n"
        + "\n\n".join(segments)
    )
    try:
        verdict = complete_json(llm, prompt, _Verdict)
    except LLMError as exc:
        return None, f"support judge failed: {exc}"
    if verdict is None:
        return None, "support judge returned no verdict"
    return verdict.supported, verdict.reason


Verdict = Literal["pass", "fail", "inconclusive", "no_tasks"]


@dataclass
class Comparison:
    """Paired outcomes, one (with, without) pair per task and repeat.

    The standard error comes from the per-pair differences, so it shrinks only when the arms
    differ consistently. With fewer than two pairs it is unknown, and the comparison can
    pass or fail only on its point estimate when ``z`` is 0."""

    level: Literal["paired", "collection"]
    pairs: list[tuple[bool, bool]] = field(default_factory=list)
    skipped: int = 0
    """Tasks on which the unit would not be supplied, so with and without do not differ."""

    @property
    def n(self) -> int:
        return len(self.pairs)

    @property
    def with_successes(self) -> int:
        return sum(w for w, _ in self.pairs)

    @property
    def without_successes(self) -> int:
        return sum(o for _, o in self.pairs)

    @property
    def gain(self) -> float:
        return (self.with_successes - self.without_successes) / self.n if self.n else 0.0

    @property
    def stderr(self) -> float:
        if self.n < 2:
            return math.inf
        diffs = [int(w) - int(o) for w, o in self.pairs]
        mean = sum(diffs) / self.n
        variance = sum((d - mean) ** 2 for d in diffs) / (self.n - 1)
        return math.sqrt(variance / self.n)

    def bounds(self, z: float) -> tuple[float, float]:
        spread = 0.0 if z == 0 else z * self.stderr
        return self.gain - spread, self.gain + spread

    def verdict(self, z: float, min_gain: float) -> Verdict:
        if not self.n:
            return "no_tasks"
        lower, upper = self.bounds(z)
        if lower > min_gain:
            return "pass"
        if upper <= min_gain:
            return "fail"
        return "inconclusive"

    def describe(self) -> str:
        if not self.n:
            return f"{self.level} comparison: no task where the unit would be supplied"
        text = (
            f"{self.level} comparison: {self.with_successes}/{self.n} with, "
            f"{self.without_successes}/{self.n} without, gain {self.gain:+.2f}"
        )
        if math.isfinite(self.stderr):
            text += f" ± {self.stderr:.2f}"
        if self.skipped:
            text += f"; {self.skipped} task(s) skipped as not applicable"
        return text


def compare(
    level: Literal["paired", "collection"],
    runner: Runner,
    tasks: Sequence[CheckTask],
    with_guidance: Callable[[CheckTask], SituatedGuidance | None],
    without_guidance: Callable[[CheckTask], SituatedGuidance | None],
    *,
    repeats: int = 1,
) -> Comparison:
    """Run each task ``repeats`` times in both arms. ``with_guidance`` returns ``None`` when
    the unit would not be supplied for the task; the task is then skipped, since both arms
    would run the same guidance. The arms alternate which runs first."""
    result = Comparison(level)
    for task in tasks:
        guided = with_guidance(task)
        if guided is None:
            result.skipped += 1
            continue
        unguided = without_guidance(task)
        for r in range(max(1, repeats)):
            arms = [(True, guided), (False, unguided)]
            outcomes = {}
            for is_with, guidance in arms if r % 2 == 0 else arms[::-1]:
                started = time.perf_counter()
                try:
                    outcomes[is_with] = runner(task.task, guidance).outcome == "success"
                finally:
                    record_agent_run(time.perf_counter() - started)
            result.pairs.append((outcomes[True], outcomes[False]))
    return result
