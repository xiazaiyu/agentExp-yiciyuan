"""Judged selection: one model call decides which candidates fit the current decision and
restates the chosen ones for it.

Matching can tell that a request is about dependency errors, not whether a given lesson holds
here; keyed conditions settle tools and permissions, but most conditions are prose. The judge
reads each candidate's conditions against the request, may choose none, and rewrites what it
keeps. Rewriting is held to removing what does not bear on the request, binding abstract
references to entities the request already names, and reordering: in practice an unchecked
rewrite adds sources and steps of its own, which nothing in the library supports.

A failed call supplies nothing. Supplying the candidates unjudged would be exactly the
copy-paste reuse the judge exists to prevent.
"""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel

from agentexp.llm.base import LLM, complete_json
from agentexp.utilization.context import Context, Query
from agentexp.utilization.selection import JudgeError, Selected, evidence_basis

_STATUS = {"supported": "holds", "contradicted": "does not hold here", "unresolved": "unverified"}
_LABEL = {"trajectory": "precedent", "semantic": "lesson", "procedural": "procedure"}

PROMPT = """You choose which stored experience, if any, should guide an agent's current \
decision, and restate the chosen items for it. Experience helps only where its conditions \
hold; applying another task's practice where they do not is worse than using none.

## Current request
Task: {task}
Subgoal: {subgoal}
Decision points: {points}
Observed symptoms: {symptoms}
Latest observation: {observation}
Available tools: {tools}
Permissions: {permissions}
Executor: {executor}

## Candidates
{candidates}

## Rules
1. Check each candidate's conditions against the current request. Skip it when they do not \
hold, when it does not bear on the request, or when the request asks for a different approach. \
A candidate whose basis is one paper's findings holds in that paper's setting (its models, \
tasks, scale): skip it unless the request is in that setting, however close the topic. \
Choosing none is a valid answer.
2. Choose at most {limit}, most important first. The chosen items are used together and must \
not contradict each other; when two conflict, keep the one that fits the request better.
3. Rewrite each chosen item for the current request in at most {max_chars} characters. Only \
remove parts that do not bear on it, replace abstract references with entities, files, tools, \
or values the request already names, and reorder. Do not add sources, tools, commands, steps, \
parameters, entities, numbers, or conclusions that neither the item nor the request contains. \
Binding fills a reference; it never changes what the item is about: keep its own models, tasks, \
data, and setting. An item that holds only for another subject fails rule 1; skip it rather than \
restate it for this request. Keep the item's checks and limits. Conditions are for judging \
fit; do not copy them into the rewrite, and do not mention experience, candidates, or \
reference labels.
4. If a chosen candidate has a reminder, restate it for the request as one line of at most \
{max_reminder} characters; otherwise leave reminder empty.

Return {{"selected": [{{"ref": "E1", "guidance": "...", "reminder": ""}}]}}."""


class _Choice(BaseModel):
    ref: str
    guidance: str = ""
    reminder: str = ""


class _Choices(BaseModel):
    selected: list[_Choice]


class Judge:
    """Chooses among the selector's candidates and adapts them in the same call.

    ``limit`` caps the supplied set; give the selector a wider ``max_units`` so the judge has
    something to choose from. ``adapt=False`` keeps the choice but supplies stored guidance.
    A rewrite longer than ``max_chars`` drops its item rather than being cut, since a cut can
    lose a condition or a check."""

    def __init__(
        self,
        llm: LLM,
        *,
        limit: int = 3,
        adapt: bool = True,
        max_chars: int = 800,
        max_reminder_chars: int = 120,
    ) -> None:
        self.llm = llm
        self.limit = limit
        self.adapt = adapt
        self.max_chars = max_chars
        self.max_reminder_chars = max_reminder_chars

    def choose(self, items: Sequence[Selected], query: Query, context: Context) -> list[Selected]:
        """Return the chosen items in the judge's order, possibly none. Raises
        ``JudgeError`` when the model fails or answers with something unusable."""
        if not items or self.limit <= 0:
            return []
        try:
            out = complete_json(self.llm, self.prompt(items, query, context), _Choices)
        except Exception as exc:  # a provider error must not break the agent's loop
            raise JudgeError(f"judge call failed: {exc}") from exc
        if out is None:
            raise JudgeError("judge returned no valid JSON")
        by_ref = {f"E{n}": item for n, item in enumerate(items, 1)}
        chosen: list[Selected] = []
        for choice in out.selected:
            item = by_ref.pop(choice.ref.strip().upper(), None)
            if item is None or len(chosen) >= self.limit:
                continue
            if not self.adapt:
                chosen.append(item)
                continue
            guidance = choice.guidance.strip()
            if not guidance or len(guidance) > self.max_chars:
                continue
            reminder = None
            if item.unit.reminder:
                reminder = choice.reminder.strip()
                if not reminder or len(reminder) > self.max_reminder_chars:
                    reminder = item.unit.reminder
            chosen.append(item.model_copy(update={"adapted": guidance, "reminder": reminder}))
        return chosen

    def prompt(self, items: Sequence[Selected], query: Query, context: Context) -> str:
        def known(values: list[str] | None) -> str:
            return "unknown" if values is None else ", ".join(values) or "none"

        return PROMPT.format(
            task=query.task,
            subgoal=query.subgoal or "-",
            points="; ".join(query.points) or "-",
            symptoms="; ".join(query.symptoms) or "-",
            observation="; ".join(query.observations) or "-",
            tools=known(context.tools),
            permissions=known(context.permissions),
            executor=context.executor or "unknown",
            candidates="\n\n".join(_candidate(n, item) for n, item in enumerate(items, 1)),
            limit=self.limit,
            max_chars=self.max_chars,
            max_reminder=self.max_reminder_chars,
        )


def _candidate(n: int, item: Selected) -> str:
    unit = item.unit
    lines = [
        f"[E{n}] {_LABEL[unit.form]} (reliability {unit.reliability.mean:.2f})",
        f"Applies when: {unit.conditions.when}",
    ]
    lines += [f"- {check.condition.describe()} ({_STATUS[check.status]})" for check in item.checks]
    basis = evidence_basis(unit)
    if basis:
        lines.append(f"Basis: {basis}")
    lines.append("Guidance:")
    lines.extend(f"  {line}" for line in (item.text or unit.guidance_text()).splitlines())
    if unit.reminder:
        lines.append(f"Reminder: {unit.reminder}")
    return "\n".join(lines)
