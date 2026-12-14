"""What the agent knows about its current situation, and the request it searches with."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, Field

from agentexp.model import Step


class Context(BaseModel):
    """Facts that applicability conditions are checked against. ``None`` means unknown, so a
    condition about it stays unresolved instead of being treated as false."""

    tools: list[str] | None = None
    permissions: list[str] | None = None
    facts: dict[str, bool | str] = Field(default_factory=dict)
    executor: str | None = None
    task_family: str | None = None
    project: str | None = None
    """The project the request is made in; ``None`` outside any project. Selection ranks the
    project's own experience first, then general experience, then other projects'."""
    environment: dict[str, Any] = Field(default_factory=dict)


class Query(BaseModel):
    """A retrieval request. It keeps observed symptoms as observed, without turning a
    suspected cause into a search term."""

    task: str
    subgoal: str | None = None
    symptoms: list[str] = Field(default_factory=list)
    observations: list[str] = Field(default_factory=list)
    help: str | None = None
    next_action: str | None = None
    """The action the agent is about to take, when it consults before acting: a pitfall is
    found by what the agent is about to do, not by the task it is doing."""
    points: list[str] = Field(default_factory=list)
    """The decisions the task turns on, when they are known before acting (for example from
    a short analysis of a question): experience acts on a decision, not on the topic of the
    task, so each point is searched as a focus of its own."""

    @classmethod
    def from_history(
        cls,
        task: str,
        history: Sequence[Step] = (),
        *,
        subgoal: str | None = None,
        help: str | None = None,
        next_action: str | None = None,
        window: int = 3,
    ) -> Query:
        recent = list(history)[-window:]
        return cls(
            task=task,
            subgoal=subgoal,
            symptoms=[s.error for s in recent if s.error],
            observations=[s.observation[-300:] for s in recent[-1:] if s.observation],
            help=help,
            next_action=next_action,
        )

    def text(self) -> str:
        parts = [self.task, self.subgoal or "", self.next_action or "", *self.symptoms]
        parts.extend([self.help or "", *self.points])
        return "\n".join(p for p in parts if p)

    def focus_text(self) -> str:
        """What sets this consultation apart from the others of the episode. Every
        consultation shares the task; on its own, the task would bring every step the same
        experience."""
        parts = [self.subgoal or "", self.next_action or "", *self.symptoms, self.help or ""]
        return "\n".join(p for p in parts if p)
