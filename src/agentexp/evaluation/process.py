"""Process evaluation (survey section 7.3): where reuse succeeds or fails between triggering
and application, with the repository held fixed.

- ``utilization_report`` reads the usage log: consultations per gate, the funnel from
  retrieved to applied, how often the agent proceeded without experience, what consulting
  cost, and, given annotations, what the candidate pool held against what was delivered and
  how many decision points that needed guidance were never consulted.
- ``replay`` (the four-condition replay of 7.3.3) repeats one decision with the original
  unit, no unit, an independently checked replacement, and an irrelevant length-matched unit,
  with the executor and delivery interface fixed, to estimate the unit's net contribution.
  Sensitivity alone shows dependence, not benefit: following harmful guidance also changes
  behavior.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
from pydantic import BaseModel

from agentexp.evaluation.downstream import Difference
from agentexp.llm.base import embed
from agentexp.maintenance.checks import Runner
from agentexp.model import Cost, ExperienceUnit, Lesson
from agentexp.store.base import GraphStore
from agentexp.text import content_words
from agentexp.utilization.adaptation import SituatedGuidance
from agentexp.utilization.context import Context, Query
from agentexp.utilization.selection import Selected, Selection

if TYPE_CHECKING:
    from agentexp.library import ExperienceLibrary


# --- 7.3.1: triggering and selection from the usage log -------------------------------------


class SelectionScores(BaseModel):
    """Against annotated relevant units per consultation. ``pool_recall`` is what retrieval
    found; ``delivery_recall`` what reached the agent; the gap is lost in selection."""

    annotated: int
    pool_recall: float
    delivery_recall: float
    delivery_precision: float
    correct_abstentions: int
    """Consultations with nothing relevant to supply that supplied nothing."""
    false_supplies: int
    """Consultations with nothing relevant to supply that supplied something."""


class UtilizationReport(BaseModel):
    consultations: int
    by_gate: dict[str, int]
    """Consultations by the trigger that opened them (``manual`` for direct calls)."""
    mean_retrieved: float
    mean_selected: float
    mean_supplied: float
    applied_share: float | None
    """Of supplied units in consultations whose use was reported, the share applied."""
    proceeded_without: float
    """Share of consultations that supplied nothing: a justified continuation without
    experience is a correct outcome, not a failure."""
    cost: Cost
    cost_per_consultation: Cost | None
    selection: SelectionScores | None = None
    missed: float | None = None
    """Share of annotated decision points that needed guidance and were not consulted."""


def utilization_report(
    store: GraphStore,
    *,
    relevant: Mapping[str, set[str]] | None = None,
    needed: Sequence[tuple[str, int]] = (),
) -> UtilizationReport:
    """``relevant`` maps a usage id to the unit ids that would have been right to supply
    (empty when nothing applied). ``needed`` lists (episode id, step) decision points at
    which the repository held applicable guidance; a point with no consultation at that step
    is a missed consultation."""
    events = store.list_usage()
    n = len(events)
    gates: dict[str, int] = {}
    for e in events:
        gate = e.trigger.split(":", 1)[0]
        gates[gate] = gates.get(gate, 0) + 1
    reported = [e for e in events if e.applied is not None and e.supplied]
    supplied_reported = sum(len(e.supplied) for e in reported)
    cost = sum((e.cost for e in events if e.cost is not None), Cost())
    metered = sum(1 for e in events if e.cost is not None)

    def mean(values: list[int]) -> float:
        return sum(values) / len(values) if values else 0.0

    report = UtilizationReport(
        consultations=n,
        by_gate=gates,
        mean_retrieved=mean([len(e.retrieved) for e in events]),
        mean_selected=mean([len(e.selected) for e in events]),
        mean_supplied=mean([len(e.supplied) for e in events]),
        applied_share=(
            sum(len(e.applied or []) for e in reported) / supplied_reported
            if supplied_reported
            else None
        ),
        proceeded_without=(sum(1 for e in events if not e.supplied) / n) if n else 0.0,
        cost=cost,
        cost_per_consultation=_divide(cost, metered) if metered else None,
    )
    if relevant is not None:
        report.selection = _selection_scores(events, relevant)
    if needed:
        consulted = {(e.episode_id, e.step) for e in events}
        report.missed = sum(1 for point in needed if tuple(point) not in consulted) / len(needed)
    return report


def _selection_scores(events, relevant: Mapping[str, set[str]]) -> SelectionScores:
    pool, delivered, precision = [], [], []
    abstained = false_supplies = 0
    annotated = 0
    for e in events:
        if e.id not in relevant:
            continue
        annotated += 1
        wanted = set(relevant[e.id])
        supplied = set(e.supplied)
        if not wanted:
            if supplied:
                false_supplies += 1
            else:
                abstained += 1
            continue
        pool.append(len(wanted & set(e.retrieved)) / len(wanted))
        delivered.append(len(wanted & supplied) / len(wanted))
        if supplied:
            precision.append(len(wanted & supplied) / len(supplied))

    def mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else math.nan

    return SelectionScores(
        annotated=annotated,
        pool_recall=mean(pool),
        delivery_recall=mean(delivered),
        delivery_precision=mean(precision),
        correct_abstentions=abstained,
        false_supplies=false_supplies,
    )


def _divide(cost: Cost, n: int) -> Cost:
    return Cost.model_validate(
        {
            name: (value / n if isinstance(value, float) else value // n)
            for name, value in cost.model_dump().items()
        }
    )


# --- 7.3.3: four-condition replay ---------------------------------------------------------


class ReplayReport(BaseModel):
    unit_id: str
    rates: dict[str, float]
    net: Difference
    """Original against no unit: the unit's net contribution at this decision."""
    beyond_presence: Difference
    """Original against an irrelevant unit of the same length: more than having text there."""
    against_replacement: Difference
    """Original against an independently checked replacement."""
    irrelevant_text: str
    repeats: int


def replay(
    runner: Runner,
    library: ExperienceLibrary,
    task: str,
    unit_id: str,
    *,
    replacement: ExperienceUnit,
    irrelevant: ExperienceUnit | None = None,
    repeats: int = 3,
    context: Context | None = None,
) -> ReplayReport:
    """Run the decision ``repeats`` times under each of the four conditions, rotating their
    order, with every unit delivered through the library's adapter. ``runner`` is the
    maintenance runner: it runs the agent on the task with the given guidance. Encode the
    decision state in ``task`` when the decision is not the task's start.

    Without ``irrelevant``, the admitted unit least similar to the original is used, cut or
    repeated to the original's length."""
    unit = library.get(unit_id)
    if unit is None:
        raise KeyError(f"no unit {unit_id}")
    context = context or Context()
    filler = irrelevant or _irrelevant(library, unit)
    query = Query(task=task)

    def deliver(u: ExperienceUnit) -> SituatedGuidance:
        deliver_guide = bool(
            library.selector_options.get(
                "deliver_decision_guide",
                library.selector_options.get("deliver_reasoning", True),
            )
        )
        item = Selected(
            unit=u,
            score=1.0,
            source="replay",
            checks=[],
            open_checks=[],
            utility=0.5,
            text=u.guidance_text(decision_guide=deliver_guide, details=True),
        )
        return library.adapter.adapt(Selection(decision="use", items=[item]), query, context)

    conditions: list[tuple[str, SituatedGuidance | None]] = [
        ("original", deliver(unit)),
        ("none", None),
        ("replacement", deliver(replacement)),
        ("irrelevant", deliver(filler)),
    ]
    outcomes: dict[str, list[bool]] = {name: [] for name, _ in conditions}
    for r in range(max(1, repeats)):
        shift = r % len(conditions)
        for name, guidance in conditions[shift:] + conditions[:shift]:
            outcomes[name].append(runner(task, guidance).outcome == "success")
    original = outcomes["original"]
    return ReplayReport(
        unit_id=unit_id,
        rates={name: sum(v) / len(v) for name, v in outcomes.items()},
        net=Difference.paired(original, outcomes["none"]),
        beyond_presence=Difference.paired(original, outcomes["irrelevant"]),
        against_replacement=Difference.paired(original, outcomes["replacement"]),
        irrelevant_text=filler.guidance_text(),
        repeats=max(1, repeats),
    )


def _irrelevant(library: ExperienceLibrary, unit: ExperienceUnit) -> ExperienceUnit:
    others = [u for u in library.units(status="admitted") if u.id != unit.id]
    if not others:
        raise ValueError("no other admitted unit to build an irrelevant control from; pass one")
    texts = [unit.guidance_text(), *(u.guidance_text() for u in others)]
    if library.embedder is None:  # lexical: the least shared content words
        words = set(content_words(texts[0]))

        def shared(other: ExperienceUnit) -> float:
            other_words = set(content_words(other.guidance_text()))
            return len(words & other_words) / max(1, len(words | other_words))

        farthest = min(others, key=shared)
    else:
        vectors = np.asarray(embed(library.embedder, texts), dtype=np.float64)
        norms = np.linalg.norm(vectors, axis=1)
        norms[norms == 0] = 1.0
        vectors /= norms[:, None]
        farthest = others[int(np.argmin(vectors[1:] @ vectors[0]))]
    text = _match_length(farthest.guidance_text(), len(unit.guidance_text()))
    return ExperienceUnit(
        guidance=Lesson(text=text),
        conditions=farthest.conditions,
        status="admitted",
        origin=farthest.origin,
    )


def _match_length(text: str, length: int) -> str:
    text = text.strip() or "."
    while len(text) < length:
        text = f"{text} {text}"
    if len(text) <= length:
        return text
    cut = text[:length]
    return cut[: cut.rfind(" ")] if " " in cut else cut
