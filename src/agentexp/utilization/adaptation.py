"""Experience adaptation and application: turn the selected set into situated guidance A_{k,t}
for the current decision. Adaptation never writes a unit; an in-episode correction becomes
experience only through formation and maintenance."""

from __future__ import annotations

import re
from typing import Literal, Protocol

from pydantic import BaseModel, Field

from agentexp.llm.base import LLM, complete_json
from agentexp.model import ApplicationFunction, ExperienceUnit, Form, Procedure
from agentexp.utilization.context import Context, Query
from agentexp.utilization.selection import Selected, Selection, evidence_basis

_DEFAULT_FUNCTION: dict[Form, ApplicationFunction] = {
    "trajectory": "generation",
    "semantic": "decision",
    "procedural": "procedure_reuse",
}


class GuidanceItem(BaseModel):
    unit_id: str
    form: Form
    text: str
    original: str
    when: str
    function: ApplicationFunction
    open_checks: list[str] = []
    unmet: list[str] = []
    source: str = "match"
    reliability: float = 0.5
    version: int = 1
    code: str | None = None
    reminder: str | None = None
    repeated: bool = False
    """An earlier consultation of the same episode already supplied this version."""
    adapted: bool = False
    judged: bool = False
    """A judge already checked the conditions against this request."""
    scope: Literal["project", "general", "other"] = "general"
    """The unit's project relative to the request's (see ``scope_of``)."""
    condensed: bool = False
    """Supplied without its decision guide ("How to decide"; see ``Selected.condensed``)."""
    origin_title: str | None = None
    """Clean document or paper title when the unit was learned from reading (``doc:...``), for
    display. It is not rendered to the agent: ``basis`` is."""
    domain: str | None = None
    """Controlled two-level subject domain when known."""
    task: str | None = None
    """Concise functional task phrase this item governs when known."""
    basis: str | None = None
    """What the guidance rests on when that limits how far it carries (``evidence_basis``)."""
    library_id: str | None = None
    """Source experience library id when consulting across multiple libraries."""
    library_name: str | None = None
    """Display name of the source experience library, if known."""


class StrategyStep(BaseModel):
    """One concrete step in a synthesized strategy."""

    action: str
    basis: list[str] = Field(default_factory=list)
    """Provenance labels: experience item refs like ``[1]`` and/or ``context``."""
    check: str = ""
    """Optional verification or guard condition for this step."""


class Contingency(BaseModel):
    """A situational branch or fallback for adapting on the fly."""

    when: str
    action: str
    basis: list[str] = Field(default_factory=list)


class SynthesizedStrategy(BaseModel):
    """Ephemeral, context-adapted strategy synthesized from selected experience and immediate
    context. Never written back as a unit."""

    assessment: str
    """Diagnosis of the current situation relative to the selected experience."""
    steps: list[StrategyStep] = Field(default_factory=list)
    contingencies: list[Contingency] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    """Checks, limits, or tool/permission boundaries that must hold."""
    referenced_unit_ids: list[str] = Field(default_factory=list)
    """Selected unit ids cited by this strategy (internal provenance; omitted in render)."""

    def render(self) -> str:
        """Render the strategy for the executor without leaking internal unit ids."""
        lines = [
            "Synthesized strategy for the current situation (derived from experience and "
            "immediate context; current observations and task requirements take precedence):"
        ]
        if self.assessment:
            lines.append(f"Situation: {self.assessment}")
        if self.steps:
            lines.append("Plan:")
            for n, step in enumerate(self.steps, 1):
                basis = f" (basis: {', '.join(step.basis)})" if step.basis else ""
                lines.append(f"  {n}. {step.action}{basis}")
                if step.check:
                    lines.append(f"     Check: {step.check}")
        if self.contingencies:
            lines.append("Contingencies:")
            for branch in self.contingencies:
                basis = f" (basis: {', '.join(branch.basis)})" if branch.basis else ""
                lines.append(f"  - If {branch.when}: {branch.action}{basis}")
        if self.constraints:
            lines.append("Guardrails:")
            for guard in self.constraints:
                lines.append(f"  - {guard}")
        return "\n".join(lines)


class SituatedGuidance(BaseModel):
    """A_{k,t}: guidance supplied for one decision, possibly empty. Ephemeral by design."""

    decision: Literal["use", "none", "renew_search", "not_triggered"]
    items: list[GuidanceItem] = []
    strategy: SynthesizedStrategy | None = None
    reason: str = ""
    adapter: str = "direct"
    usage_id: str | None = None

    def is_empty(self) -> bool:
        return not self.items and self.strategy is None

    def unit_ids(self) -> list[str]:
        return [i.unit_id for i in self.items]

    def render(self) -> str:
        """A prompt block for the executor; empty when there is nothing to supply. Unit ids
        stay out of the text so they cannot leak into the agent's output."""
        if not self.items and self.strategy is None:
            return ""
        blocks: list[str] = []
        if self.strategy is not None:
            blocks.append(self.strategy.render())
        if self.items:
            lines = [
                "Experience from earlier tasks. Check it against the current situation before "
                "relying on it; current observations take precedence, and so do your instructions "
                "and the task's requirements where they conflict with it."
            ]
            for n, item in enumerate(self.items, 1):
                label = {
                    "trajectory": "precedent",
                    "semantic": "lesson",
                    "procedural": "procedure",
                }
                scope_parts = [p for p in (item.domain, item.task) if p]
                scope_tag = f" [{' · '.join(scope_parts)}]" if scope_parts else ""
                lines.append(
                    f"[{n}] {label[item.form]}{scope_tag} (reliability {item.reliability:.2f})"
                )
                if item.basis:
                    lines.append(f"    Basis: {item.basis}")
                lines.extend(f"    {line}" for line in item.text.splitlines())
                # A judged restatement has been checked against the request, except where it
                # rests on one paper: the agent then needs that paper's setting to see the
                # finding's reach, which the restatement no longer shows.
                if not item.judged or item.basis:
                    lines.append(f"    Applies when: {item.when}")
                if item.open_checks:
                    lines.append(f"    Check first: {'; '.join(item.open_checks)}")
                if item.unmet:
                    lines.append(f"    Not met here: {'; '.join(item.unmet)}")
                if item.code:
                    lines.append("    Code:")
                    lines.extend(f"      {line}" for line in item.code.splitlines())
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)

    def render_reminders(self) -> str:
        """The reminders of the supplied items, for the end of every request while this
        guidance is in use: the last thing the agent reads before deciding. Appending them
        there, rather than to the guidance block, leaves a cached prompt prefix intact."""
        lines = [f"- {item.reminder}" for item in self.items if item.reminder]
        if not lines:
            return ""
        return "Before you continue, check:\n" + "\n".join(lines)


class Adapter(Protocol):
    name: str

    def adapt(self, selection: Selection, query: Query, context: Context) -> SituatedGuidance: ...


_DOC_ID_PREFIX = re.compile(r"^\d{4}\.[a-z0-9-]+\.[a-z0-9-]+\s*[—–-]\s*", re.IGNORECASE)
_UNREAD_SUFFIX = re.compile(r"\s*\(passages not yet learned from\)\s*$", re.IGNORECASE)


def _document_title(unit: ExperienceUnit) -> str | None:
    """Extract a clean paper or document title from ``unit.source`` when it starts with ``doc:``."""
    raw = (unit.source or "").strip()
    if not raw.startswith("doc:"):
        return None
    title = raw.removeprefix("doc:").strip()
    title = _DOC_ID_PREFIX.sub("", title)
    title = _UNREAD_SUFFIX.sub("", title).strip()
    return title or None


def _item(selected: Selected) -> GuidanceItem:
    unit: ExperienceUnit = selected.unit
    text = selected.text or unit.guidance_text(details=True)
    return GuidanceItem(
        unit_id=unit.id,
        form=unit.form,
        text=selected.adapted or text,
        original=text,
        when=unit.conditions.when,
        function=unit.application or _DEFAULT_FUNCTION[unit.form],
        open_checks=selected.open_checks,
        unmet=selected.unmet,
        source=selected.source,
        reliability=unit.reliability.mean,
        version=unit.version,
        code=unit.guidance.code if isinstance(unit.guidance, Procedure) else None,
        reminder=selected.reminder or unit.reminder,
        adapted=selected.adapted is not None,
        judged=selected.adapted is not None,
        scope=selected.scope,
        condensed=selected.condensed,
        origin_title=_document_title(unit),
        domain=unit.domain,
        task=unit.task,
        basis=evidence_basis(unit),
        library_id=selected.library_id,
        library_name=selected.library_name,
    )


class DirectUse:
    """Supply the selected guidance as stored. The default: rewriting what does not need it
    only risks distorting guidance its evidence supports."""

    name = "direct"

    def adapt(self, selection: Selection, query: Query, context: Context) -> SituatedGuidance:
        return SituatedGuidance(
            decision=selection.decision,
            items=[_item(s) for s in selection.items],
            reason=selection.reason,
            adapter=self.name,
        )


class _Rewrite(BaseModel):
    unit_id: str
    text: str


class _Rewrites(BaseModel):
    items: list[_Rewrite]


_REWRITE_RULES = (
    "Rewrite only by removing what does not bear on the current task, replacing abstract "
    "references with entities, files, tools, or values the task already names, and "
    "reordering. Do not add sources, tools, commands, steps, parameters, entities, numbers, "
    "or conclusions that neither the stored guidance nor the task contains. Keep its checks "
    "and limits, and do not copy the applicability conditions into the text."
)


class _LLMAdapter:
    """Rewrites the selected guidance in one call. A rewrite longer than ``max_chars`` keeps
    the stored text for that item rather than being cut, since a cut can lose a check."""

    name = "llm"
    instruction = ""

    def __init__(self, llm: LLM, *, max_chars: int = 600) -> None:
        self.llm = llm
        self.max_chars = max_chars

    def adapt(self, selection: Selection, query: Query, context: Context) -> SituatedGuidance:
        base = DirectUse().adapt(selection, query, context)
        return self._rewrite(base, query, context, extra="")

    def _rewrite(
        self, base: SituatedGuidance, query: Query, context: Context, extra: str
    ) -> SituatedGuidance:
        if base.is_empty():
            return base.model_copy(update={"adapter": self.name})
        if not extra and all(i.judged and i.adapted for i in base.items):
            return base
        listing = "\n\n".join(
            f"unit_id: {i.unit_id}\nform: {i.form}\napplies when: {i.when}\nguidance:\n{i.text}"
            for i in base.items
        )
        tools = context.tools if context.tools is not None else "unknown"
        permissions = context.permissions if context.permissions is not None else "unknown"
        prompt = (
            f"{self.instruction}\n\n{_REWRITE_RULES} Use at most {self.max_chars} characters "
            "per item. Return every unit_id, unchanged if no change is needed."
            f"\n\nCurrent task: {query.task}\n"
            f"Subgoal: {query.subgoal or '-'}\n"
            f"Decision points: {'; '.join(query.points) or '-'}\n"
            f"Observed symptoms: {'; '.join(query.symptoms) or '-'}\n"
            f"Latest observation: {'; '.join(query.observations) or '-'}\n"
            f"Available tools: {tools}\n"
            f"Permissions: {permissions}\n"
            f"{extra}\nSelected guidance:\n\n{listing}"
        )
        try:
            out = complete_json(self.llm, prompt, _Rewrites)
        except Exception:  # a provider error must not break the agent's loop, as in the judge
            out = None
        if out is None:
            return base.model_copy(update={"adapter": f"{self.name} (fallback: direct)"})
        rewrites = {
            r.unit_id: r.text.strip()
            for r in out.items
            if r.text.strip() and len(r.text.strip()) <= self.max_chars
        }
        items = [
            item.model_copy(update={"text": rewrites[item.unit_id], "adapted": True})
            if rewrites.get(item.unit_id, item.text.strip()) != item.text.strip()
            else item
            for item in base.items
        ]
        return base.model_copy(update={"items": items, "adapter": self.name})


class ContextualGrounding(_LLMAdapter):
    """Bind references in the guidance to the current entities, files, tools, and interface."""

    name = "contextual_grounding"
    instruction = (
        "Rewrite each guidance item so that its references point to the entities, files, "
        "tools, and interface elements of the current task."
    )


class GuidanceSpecialization(_LLMAdapter):
    """Reduce each item to the check or action that matters for the current decision."""

    name = "guidance_specialization"
    instruction = (
        "Reduce each guidance item to the part that matters for the current decision, stated "
        "as a concrete check or action."
    )


class ProceduralReconfiguration(_LLMAdapter):
    """Remove or reorder procedure steps to fit current tools and state. Inserting steps is
    not done: nothing in the library would support them."""

    name = "procedural_reconfiguration"
    instruction = (
        "For procedures, remove or reorder steps so they fit the current tools, permissions, "
        "and state, keeping every step's preconditions established before it runs. A step "
        "the stored guidance does not contain is not yours to add. Leave items that are not "
        "procedures unchanged."
    )


class FeedbackRevision(_LLMAdapter):
    """Revise guidance already supplied in this episode after feedback exposes a mismatch."""

    name = "feedback_revision"
    instruction = (
        "The guidance below was supplied earlier in this episode and the feedback shows a "
        "mismatch. Revise each item so that it fits what the feedback revealed."
    )

    def revise(
        self, guidance: SituatedGuidance, feedback: str, query: Query, context: Context
    ) -> SituatedGuidance:
        revised = self._rewrite(guidance, query, context, extra=f"Feedback: {feedback}\n")
        return revised.model_copy(update={"usage_id": guidance.usage_id, "strategy": None})


class _StrategyStepOut(BaseModel):
    action: str
    basis: list[str] = Field(default_factory=list)
    check: str = ""


class _ContingencyOut(BaseModel):
    when: str
    action: str
    basis: list[str] = Field(default_factory=list)


class _StrategyOut(BaseModel):
    assessment: str = ""
    steps: list[_StrategyStepOut] = Field(default_factory=list)
    contingencies: list[_ContingencyOut] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)


_STRATEGY_RULES = (
    "Synthesize a concrete, actionable strategy for the current situation by combining "
    "applicable items from the selected experience with the immediate context (subgoal, next "
    "action, symptoms, latest observations, facts, and environment). You may derive new "
    "tactical steps, decision branches, and fallback contingencies needed to adapt on the fly, "
    "including bridging gaps between stored experience and what is happening now.\n"
    "Rules:\n"
    "1. Applicability filter: check each item's `Applies when` condition against the current "
    "task first. Ignore any item (`E1`, `E2`, ...) whose domain, task type, or precondition "
    "does not hold here—never force-fit unrelated items into steps or contingencies.\n"
    "2. Breadth and anti-narrowing: when the task asks for open-ended design, troubleshooting, "
    "or methodological advice, build a complete end-to-end framework via `context` (covering "
    "upstream input/retrieval quality control such as source authority, freshness, and "
    "deduplication, core classification/arbitration, structured output, and evaluation) and "
    "embed applicable experience items as specialized high-depth techniques and pitfall checks—"
    "never let niche items displace upstream stages or narrow the plan to one sub-case.\n"
    "3. Provenance: every step and contingency must declare its `basis` using experience refs "
    '("E1", "E2", ...) where it draws from experience, and/or "context" where it is derived '
    "from immediate context. Do not name papers or studies in step descriptions, and omit raw "
    "benchmark percentages. An item whose `Basis` is one paper's findings holds in that "
    "paper's setting: use it only where the current task is in that setting, and never state "
    "it as a general rule.\n"
    "4. Hard constraints: when Available tools or Permissions are known (not 'unknown'), never "
    "propose a tool or permission that is absent from those lists. Preserve critical checks, "
    "limits, and guardrails from applicable experience.\n"
    "5. Keep the strategy concise, concrete, and directly usable for the next decision. Do not "
    "mention internal unit ids or candidate labels in the prose."
)


def _normalize_basis(
    raw: list[str], by_ref: dict[str, tuple[str, str]]
) -> tuple[list[str], list[str]]:
    """Map LLM basis labels (``E1``, ``1``, ``[1]``, ``context``) to display labels and unit ids."""
    labels: list[str] = []
    unit_ids: list[str] = []
    for token in raw:
        cleaned = token.strip().strip("[]").upper()
        if not cleaned:
            continue
        if cleaned == "CONTEXT":
            if "context" not in labels:
                labels.append("context")
            continue
        key = cleaned if cleaned.startswith("E") else f"E{cleaned}"
        if key in by_ref:
            display, uid = by_ref[key]
            if display not in labels:
                labels.append(display)
            if uid not in unit_ids:
                unit_ids.append(uid)
    if not labels:
        labels.append("context")
    return labels, unit_ids


class StrategySynthesis:
    """Synthesize a situated, context-adapted strategy from the selected experience set and the
    immediate runtime context, while keeping the supporting items intact for attribution.

    Unlike item-by-item rewriters, this adapter may combine multiple experiences and derive new
    tactical steps and contingency branches from the immediate context, provided each step states
    its provenance (experience refs vs ``context``) and respects known tool/permission boundaries.
    An over-long or failed synthesis falls back to ``DirectUse`` rather than truncating."""

    name = "strategy_synthesis"

    def __init__(
        self,
        llm: LLM,
        *,
        max_chars: int = 1600,
        max_steps: int = 6,
        max_contingencies: int = 4,
    ) -> None:
        self.llm = llm
        self.max_chars = max_chars
        self.max_steps = max_steps
        self.max_contingencies = max_contingencies

    def adapt(self, selection: Selection, query: Query, context: Context) -> SituatedGuidance:
        base = DirectUse().adapt(selection, query, context)
        if base.is_empty():
            return base.model_copy(update={"adapter": self.name})
        prompt = self._prompt(base, query, context)
        try:
            out = complete_json(self.llm, prompt, _StrategyOut)
        except Exception:  # a provider error must not break the agent's loop
            out = None
        if out is None:
            return base.model_copy(update={"adapter": f"{self.name} (fallback: direct)"})
        strategy = self._build(out, base.items)
        if strategy is None or len(strategy.render()) > self.max_chars:
            return base.model_copy(update={"adapter": f"{self.name} (fallback: direct)"})
        return base.model_copy(update={"strategy": strategy, "adapter": self.name})

    def _prompt(self, base: SituatedGuidance, query: Query, context: Context) -> str:
        def known(values: list[str] | None) -> str:
            return "unknown" if values is None else ", ".join(values) or "none"

        facts = ", ".join(f"{k}={v}" for k, v in context.facts.items()) or "-"
        env = ", ".join(f"{k}={v}" for k, v in context.environment.items()) or "-"
        entries: list[str] = []
        for n, item in enumerate(base.items, 1):
            parts = [
                f"[E{n}] {item.form} (reliability {item.reliability:.2f})",
                f"Applies when: {item.when}",
            ]
            if item.basis:
                parts.append(f"Basis: {item.basis}")
            if item.open_checks:
                parts.append(f"Open checks: {'; '.join(item.open_checks)}")
            if item.unmet:
                parts.append(f"Unmet non-essential conditions: {'; '.join(item.unmet)}")
            parts.append(f"Guidance:\n{item.text}")
            if item.code:
                parts.append(f"Code:\n{item.code}")
            entries.append("\n".join(parts))
        listing = "\n\n".join(entries)
        return (
            f"{_STRATEGY_RULES}\n"
            f"Use at most {self.max_steps} steps, at most {self.max_contingencies} contingencies, "
            f"and stay under {self.max_chars} characters total.\n\n"
            f"## Immediate context\n"
            f"Current task: {query.task}\n"
            f"Subgoal: {query.subgoal or '-'}\n"
            f"Next action: {query.next_action or '-'}\n"
            f"Decision points: {'; '.join(query.points) or '-'}\n"
            f"Observed symptoms: {'; '.join(query.symptoms) or '-'}\n"
            f"Latest observation: {'; '.join(query.observations) or '-'}\n"
            f"Help request: {query.help or '-'}\n"
            f"Available tools: {known(context.tools)}\n"
            f"Permissions: {known(context.permissions)}\n"
            f"Known facts: {facts}\n"
            f"Environment: {env}\n"
            f"Executor: {context.executor or 'unknown'}\n\n"
            f"## Selected experience\n{listing}\n\n"
            'Return JSON: {"assessment": "...", "steps": [{"action": "...", "basis": ["E1", '
            '"context"], "check": "..."}], "contingencies": [{"when": "...", "action": "...", '
            '"basis": ["E1", "context"]}], "constraints": ["..."]}.'
        )

    def _build(
        self, out: _StrategyOut, items: list[GuidanceItem]
    ) -> SynthesizedStrategy | None:
        by_ref = {f"E{n}": (f"[{n}]", item.unit_id) for n, item in enumerate(items, 1)}
        assessment = out.assessment.strip()
        referenced: list[str] = []
        steps: list[StrategyStep] = []
        for raw_step in out.steps[: self.max_steps]:
            action = raw_step.action.strip()
            if not action:
                continue
            labels, uids = _normalize_basis(raw_step.basis, by_ref)
            for uid in uids:
                if uid not in referenced:
                    referenced.append(uid)
            steps.append(StrategyStep(action=action, basis=labels, check=raw_step.check.strip()))
        contingencies: list[Contingency] = []
        for raw_branch in out.contingencies[: self.max_contingencies]:
            when = raw_branch.when.strip()
            action = raw_branch.action.strip()
            if not when or not action:
                continue
            labels, uids = _normalize_basis(raw_branch.basis, by_ref)
            for uid in uids:
                if uid not in referenced:
                    referenced.append(uid)
            contingencies.append(Contingency(when=when, action=action, basis=labels))
        constraints = [c.strip() for c in out.constraints if c.strip()]
        if not assessment and not steps:
            return None
        return SynthesizedStrategy(
            assessment=assessment,
            steps=steps,
            contingencies=contingencies,
            constraints=constraints,
            referenced_unit_ids=referenced,
        )


ADAPTER_NAMES: tuple[str, ...] = (
    "direct",
    "strategy_synthesis",
    "contextual_grounding",
    "guidance_specialization",
    "procedural_reconfiguration",
)


def adapter_from_name(name: str, llm: LLM | None = None) -> Adapter:
    """Build a built-in adapter by name. LLM-backed adapters require ``llm``."""
    key = (name or "direct").strip().lower()
    if key == "direct":
        return DirectUse()
    if key not in ADAPTER_NAMES:
        raise ValueError(
            f"unknown adapter {name!r}; expected one of {', '.join(ADAPTER_NAMES)}"
        )
    if llm is None:
        raise ValueError(f"adapter {key!r} needs an LLM")
    if key == "strategy_synthesis":
        return StrategySynthesis(llm)
    if key == "contextual_grounding":
        return ContextualGrounding(llm)
    if key == "guidance_specialization":
        return GuidanceSpecialization(llm)
    return ProceduralReconfiguration(llm)
