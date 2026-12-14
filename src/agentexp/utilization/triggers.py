"""Experience triggering: when to consult experience.

Each trigger states what it observes. A schedule fires at task entry, a signal fires after an
observed error or before an action that is hard to undo, and a manual trigger leaves the
decision to the agent. Triggers that rely on the agent's own judgment miss confident errors.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

from pydantic import BaseModel

from agentexp.model import Step


@dataclass
class TriggerState:
    task: str
    history: Sequence[Step] = field(default_factory=tuple)
    next_action: str | None = None
    explicit: bool = False


class TriggerDecision(BaseModel):
    consult: bool
    gate: Literal["retrieve", "inject"] = "retrieve"
    reason: str = ""


class Trigger(Protocol):
    name: str

    def decide(self, state: TriggerState) -> TriggerDecision: ...


class TaskStartTrigger:
    """Schedule: consult once, before the first action."""

    name = "task_start"

    def decide(self, state: TriggerState) -> TriggerDecision:
        start = not state.history
        return TriggerDecision(consult=start, reason="task start" if start else "")


class ErrorTrigger:
    """Signal: consult after the last action reported an error. Misses silent failures."""

    name = "error"

    def decide(self, state: TriggerState) -> TriggerDecision:
        error = state.history[-1].error if state.history else None
        return TriggerDecision(consult=bool(error), reason=f"error: {error}" if error else "")


class LoopTrigger:
    """Signal: consult when the last ``repeats`` steps are identical, so the agent is not
    getting anywhere although nothing may report an error. It fires once per run of repeats;
    other silent failures need a check of the effect, which it does not do."""

    name = "loop"

    def __init__(self, repeats: int = 3) -> None:
        self.repeats = max(2, repeats)

    def decide(self, state: TriggerState) -> TriggerDecision:
        seen = [(s.action, s.observation, s.error) for s in state.history]
        tail = seen[-self.repeats :]
        stuck = len(tail) == self.repeats and len(set(tail)) == 1
        # Fire when the run reaches ``repeats``, not again while it goes on.
        longer = len(seen) > self.repeats and seen[-self.repeats - 1] == seen[-1]
        hit = stuck and not longer
        return TriggerDecision(
            consult=hit, reason=f"repeated {self.repeats} times: {tail[0][0]}" if hit else ""
        )


class EveryStepTrigger:
    name = "every_step"

    def decide(self, state: TriggerState) -> TriggerDecision:
        return TriggerDecision(consult=True, reason="every step")


DESTRUCTIVE_PATTERNS = (
    r"\brm\s+-[a-z]*r[a-z]*f|\brm\s+-[a-z]*f[a-z]*r",
    r"\bgit\s+push\b.*--force|\bgit\s+push\b.*\s-f\b",
    r"\bgit\s+reset\s+--hard\b",
    r"\bdrop\s+(table|database)\b",
    r"\btruncate\s+table\b",
    r"\bdelete\s+from\b",
    r"\bmkfs\b|\bdd\s+if=",
    r"\boverwrite\b",
)


class BeforeIrreversibleTrigger:
    """Signal: consult before an action matching a destructive pattern, because consulting
    after an irreversible failure is too late."""

    name = "before_irreversible"

    def __init__(self, patterns: Sequence[str] = DESTRUCTIVE_PATTERNS) -> None:
        self._patterns = [re.compile(p, re.IGNORECASE) for p in patterns]

    def decide(self, state: TriggerState) -> TriggerDecision:
        action = state.next_action or ""
        hit = next((p.pattern for p in self._patterns if p.search(action)), None)
        return TriggerDecision(
            consult=hit is not None, reason=f"irreversible action: {action}" if hit else ""
        )


class ManualTrigger:
    """The agent asks explicitly, e.g. through a tool call."""

    name = "manual"

    def decide(self, state: TriggerState) -> TriggerDecision:
        return TriggerDecision(consult=state.explicit, reason="manual" if state.explicit else "")


class AnyTrigger:
    def __init__(self, *triggers: Trigger) -> None:
        self.triggers = triggers
        self.name = "any(" + ",".join(t.name for t in triggers) + ")"

    def decide(self, state: TriggerState) -> TriggerDecision:
        fired = [(t, t.decide(state)) for t in self.triggers]
        reasons = [f"{t.name}: {d.reason}" for t, d in fired if d.consult]
        return TriggerDecision(consult=bool(reasons), reason="; ".join(reasons))


def default_trigger() -> Trigger:
    return AnyTrigger(
        TaskStartTrigger(),
        ErrorTrigger(),
        LoopTrigger(),
        BeforeIrreversibleTrigger(),
        ManualTrigger(),
    )
