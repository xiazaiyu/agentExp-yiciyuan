"""Experience selection: check fit, weigh expected benefit, and fix the supplied set, which may
be empty. Similarity alone is a poor guide: a similar unit may assume unavailable tools or
permissions."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict

from agentexp.model import Condition, ExperienceUnit, Precedent, RelationType, Trajectory
from agentexp.store.base import GraphStore
from agentexp.utilization.context import Context, Query
from agentexp.utilization.retrieval import SCOPE_WEIGHTS, Candidate, Scope, scope_of, scope_weight

if TYPE_CHECKING:
    from agentexp.utilization.judge import Judge

ConditionStatus = Literal["supported", "contradicted", "unresolved"]


class ConditionCheck(BaseModel):
    condition: Condition
    status: ConditionStatus
    reason: str = ""


class ApplicabilityChecker:
    """Checks keyed conditions against the Context. Unkeyed or unknown conditions stay
    unresolved and travel on as open checks."""

    def check(self, unit: ExperienceUnit, context: Context) -> list[ConditionCheck]:
        return [self._check(c, context) for c in unit.conditions.items]

    def _check(self, condition: Condition, context: Context) -> ConditionCheck:
        kind, _, value = (condition.key or "").partition(":")
        status: ConditionStatus = "unresolved"
        if kind == "tool" and context.tools is not None:
            status = "supported" if value in context.tools else "contradicted"
        elif kind == "permission" and context.permissions is not None:
            status = "supported" if value in context.permissions else "contradicted"
        elif kind == "fact":
            name, _, expected = value.partition("=")
            if name in context.facts:
                actual = context.facts[name]
                holds = str(actual) == expected if expected else bool(actual)
                status = "supported" if holds else "contradicted"
        elif kind == "executor" and context.executor is not None:
            status = "supported" if value.lower() in context.executor.lower() else "contradicted"
        if condition.excludes and status != "unresolved":
            # The key names the excluded situation: it holding contradicts the condition.
            status = "contradicted" if status == "supported" else "supported"
        return ConditionCheck(condition=condition, status=status)


def evidence_basis(unit: ExperienceUnit) -> str | None:
    """What the unit rests on, for whoever weighs it (the judge, the agent): a unit read from a
    paper or document is one study's finding in its own setting, not a general rule. The title
    stays out: an agent given it credits the paper in its answer instead of checking whether
    the finding carries over."""
    if not (unit.source or "").startswith("doc:"):
        return None
    basis = "findings reported in one paper/document, under its own setting"
    if "not yet observed" in unit.reliability.notes:
        basis += "; not yet observed in execution"
    return basis


def gain_weight(store: GraphStore, unit_id: str, executor: str | None = None) -> float:
    """0.5 plus half the observed gain, clamped to [0, 1]; neutral without enough data. The
    gain observed with ``executor`` counts when it rests on enough episodes of its own,
    otherwise the gain over all executors."""
    raw = store.get_meta(f"gain:{unit_id}")
    record = json.loads(raw) if raw else None
    own = ((record or {}).get("executors") or {}).get(executor) if executor else None
    if own and own.get("sufficient"):
        record = own
    if not record or not record.get("sufficient") or record.get("gain") is None:
        return 0.5
    return 0.5 + 0.5 * max(-1.0, min(1.0, float(record["gain"])))


class JudgeError(RuntimeError):
    """The judge's answer could not be used; selection then supplies nothing."""


class Selected(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    unit: ExperienceUnit
    score: float
    source: str
    checks: list[ConditionCheck]
    open_checks: list[str]
    unmet: list[str] = []
    """Non-essential conditions that do not hold here."""
    utility: float
    """The gain weight used in ranking: 0.5 is neutral, 0 and 1 are a confident loss or
    gain of the whole success rate."""
    adapted: str | None = None
    """The judge's restatement for the current request; the unit itself is unchanged."""
    scope: Scope = "general"
    """The unit's project relative to the request's: its own, general, or another's."""
    text: str = ""
    """The guidance as it is delivered (see ``Selector.deliver_decision_guide``); empty means the
    unit's full guidance text."""
    reminder: str | None = None
    requires: list[str] = []
    """The units it depends on; they are supplied with it or it is not supplied."""
    condensed: bool = False
    """Delivered without its decision guide ("How to decide"), past
    ``Selector.decision_guide_units`` or because in full it did not fit the delivery budget;
    the stored unit keeps it."""
    library_id: str | None = None
    """Source experience library id when consulting across multiple libraries."""
    library_name: str | None = None
    """Display name of the source experience library, if known."""


class Selection(BaseModel):
    decision: Literal["use", "renew_search", "none"]
    items: list[Selected] = []
    retrieved: list[str] = []
    excluded: list[tuple[str, str]] = []
    conflicts: list[tuple[str, str]] = []
    reason: str = ""
    explored: bool = False
    """Ranked without observed gain (an exploration turn)."""
    searches: int = 1
    """Retrieval passes behind the selection: 2 when every candidate of the first pool was
    excluded and the library searched past it once."""


class Selector:
    """Filters by applicability, ranks by relevance, reliability, and observed gain, then
    builds the set: drops near-duplicates and alternatives, flags conflicts, adds required
    units, and stops at the delivery budget. A unit enters together with everything it
    requires or not at all.

    With a ``judge``, that set is a candidate pool (size it with ``max_units``): one model
    call keeps the candidates whose conditions hold for the request and restates them, and a
    failed call supplies nothing.

    Observed gain is the success rate with the unit applied minus without it, within task
    families, as the last maintenance sweep estimated it (downweighting, section 6.4). It
    counts only once it rests on enough episodes on both sides; until then a unit ranks as
    neutral. The term is bounded, so a downweighted unit that is clearly the most relevant
    can still be supplied, and every ``explore_every``-th selection ignores gain altogether,
    so a downweighted unit keeps receiving the uses that could show it recovered: a drop in
    use caused by downweighting is not itself evidence of declining value."""

    def __init__(
        self,
        store: GraphStore,
        *,
        checker: ApplicabilityChecker | None = None,
        max_units: int = 5,
        max_chars: int = 4000,
        weights: tuple[float, float, float] = (0.6, 0.2, 0.2),
        add_required: bool = True,
        judge: Judge | None = None,
        explore_every: int = 10,
        deliver_decision_guide: bool = True,
        scope_weights: tuple[float, float, float] = SCOPE_WEIGHTS,
        min_relevance: float = 0.0,
        decision_guide_units: int | None = 1,
        recency_weight: float = 0.01,
    ) -> None:
        """``min_relevance`` is a floor on ``Candidate.relevance`` for units found by
        matching (units reached through a relation are exempt). Ranking only compares the
        candidates with each other, so without a floor or a judge the best of a poor pool is
        still supplied. Off by default: the right value depends on the embedder and on how
        long requests are.

        ``deliver_decision_guide=False`` leaves a unit's decision guide ("How to decide") out
        of what the agent reads; it stays stored, for maintenance and review. On by default:
        a threshold or branch stated only there is lost without it, and leaving it out saves
        no delivery budget, which fills up with further, usually less relevant units (see
        design.md and experiments/reasoning).

        ``decision_guide_units`` is how many supplied units, in rank order, carry their decision
        guide; the rest are delivered condensed, without it (``None``: all of them). A unit that
        does not fit in full is condensed before it is skipped either way.

        ``recency_weight`` adds to the ranking score in proportion to how recent a unit is
        among the candidates (``unit_time``: the oldest gets 0, the newest the full weight),
        so that among otherwise equal units the newer one ranks first. Small by default: it
        breaks near-ties, not real differences in relevance, reliability, or gain. Time is
        compared by day: units of the same day count as equally new. Exact ties go to the
        newer unit regardless; 0 turns the term off."""
        self.store = store
        self.checker = checker or ApplicabilityChecker()
        self.max_units = max_units
        self.max_chars = max_chars
        self.decision_guide_units = decision_guide_units
        self.weights = weights
        self.add_required = add_required
        self.judge = judge
        self.explore_every = explore_every
        self.deliver_decision_guide = deliver_decision_guide
        self.min_relevance = min_relevance
        self.recency_weight = recency_weight
        self.scope_weights = scope_weights
        """Scales a unit's score by its project relative to ``context.project`` (see
        ``scope_weight``): scope ranks, it never excludes."""

    def select(
        self, candidates: Sequence[Candidate], context: Context, query: Query | None = None
    ) -> Selection:
        """``query`` is the request the judge checks fit against; without a judge only the
        keyed conditions in ``context`` are checked."""
        retrieved = [c.unit.id for c in candidates]
        if not candidates:
            return Selection(decision="none", reason="no candidates retrieved")
        excluded: list[tuple[str, str]] = []
        viable: list[Selected] = []
        top = max(_match_score(c) for c in candidates) or 1.0
        w_rel, w_reliability, w_utility = self.weights
        explored = self._explore_turn()
        recency = _recency(candidates)
        for c in candidates:
            if c.source == "match" and c.relevance < self.min_relevance:
                excluded.append(
                    (c.unit.id, f"relevance {c.relevance:.2f} below {self.min_relevance:.2f}")
                )
                continue
            item = self._assess(
                c,
                context,
                top,
                w_rel,
                w_reliability,
                0.0 if explored else w_utility,
                recency=recency.get(c.unit.id, 0.0),
            )
            if isinstance(item, str):
                excluded.append((c.unit.id, item))
            else:
                viable.append(item)
        viable.sort(key=lambda s: (s.score, _day(s.unit)), reverse=True)

        chosen: list[Selected] = []
        conflicts: list[tuple[str, str]] = []
        chars = 0
        by_id = {s.unit.id: s for s in viable}
        judging = self.judge is not None
        for item in viable:
            if len(chosen) >= self.max_units:
                break
            chosen_ids = {s.unit.id for s in chosen}
            if item.unit.id in chosen_ids:
                continue
            repeat = self._repeats(item, chosen)
            if repeat:
                excluded.append((item.unit.id, repeat))
                continue
            group, missing = self._with_required(item, by_id, chosen, context, excluded)
            if missing:
                excluded.append((item.unit.id, missing))
                continue
            clash = self._clash(group, chosen_ids)
            if clash:
                conflicts.append((item.unit.id, clash))
                excluded.append((item.unit.id, f"conflicts with {clash}"))
                continue
            if not judging:
                if (
                    self.decision_guide_units is not None
                    and len(chosen) >= self.decision_guide_units
                ):
                    group = [_condensed(s) for s in group]
                size = _size(group)
                if chosen and chars + size > self.max_chars and len(chosen) + len(group) <= (
                    self.max_units
                ):
                    # Rank first: a unit that does not fit in full goes in without its decision
                    # guide (or expanded precedent steps) before a shorter, lower-ranked
                    # unit takes its room.
                    group = [_condensed(s, drop_precedent_steps=True) for s in group]
                    size = _size(group)
                if len(chosen) + len(group) > self.max_units or (
                    chosen and chars + size > self.max_chars
                ):
                    needs = " with what it requires" if len(group) > 1 else ""
                    excluded.append((item.unit.id, f"over the delivery budget{needs}"))
                    continue
                chars += size
            elif len(chosen) + len(group) > self.max_units:
                needs = " with what it requires" if len(group) > 1 else ""
                excluded.append((item.unit.id, f"over the delivery budget{needs}"))
                continue
            chosen.extend(group)

        if not chosen:
            return Selection(
                decision="renew_search",
                retrieved=retrieved,
                excluded=excluded,
                conflicts=conflicts,
                reason="every candidate was excluded",
                explored=explored,
            )
        selection = Selection(
            decision="use",
            items=chosen,
            retrieved=retrieved,
            excluded=excluded,
            conflicts=conflicts,
            explored=explored,
        )
        if self.judge is None:
            return selection
        return self._judged(selection, query or Query(task=""), context)

    def _judged(self, selection: Selection, query: Query, context: Context) -> Selection:
        if self.judge is None:
            return selection
        pool = [s for s in selection.items if not s.source.startswith("required by ")]
        try:
            kept = self.judge.choose(pool, query, context)
        except JudgeError as exc:
            return selection.model_copy(
                update={
                    "decision": "none",
                    "items": [],
                    "excluded": selection.excluded
                    + [(s.unit.id, "judge failed") for s in selection.items],
                    "reason": str(exc),
                }
            )
        # A kept unit brings the units it requires, directly or through them: the judge's own
        # version where it kept one too, otherwise as selected.
        offered = {s.unit.id: s for s in selection.items}
        chosen = {s.unit.id: s for s in kept}
        items: list[Selected] = []
        placed: set[str] = set()
        queue = list(kept)
        while queue:
            item = queue.pop(0)
            if item.unit.id in placed:
                continue
            items.append(item)
            placed.add(item.unit.id)
            queue[:0] = [
                chosen.get(dep) or offered[dep] for dep in item.requires if dep in offered
            ]
        dropped = [
            (s.unit.id, "not chosen by the judge")
            for s in selection.items
            if s.unit.id not in placed
        ]
        # Apply post-judge decision-guide condensation in the judge's final rank order for
        # unadapted items, so an item promoted to #1 after an earlier candidate was rejected
        # keeps its decision guide.
        final_items: list[Selected] = []
        chars = 0
        for idx, item in enumerate(items):
            if self.decision_guide_units is not None and idx >= self.decision_guide_units:
                item = _condensed(item)
            size = len(item.adapted or item.text or item.unit.guidance_text())
            if final_items and chars + size > self.max_chars and item.adapted is None:
                item = _condensed(item, drop_precedent_steps=True)
                size = len(item.text or item.unit.guidance_text())
            if final_items and chars + size > self.max_chars:
                dropped.append((item.unit.id, "over the delivery budget"))
                continue
            final_items.append(item)
            chars += size
        return selection.model_copy(
            update={
                "decision": "use" if final_items else "none",
                "items": final_items,
                "excluded": selection.excluded + dropped,
                "reason": "" if final_items else "the judge found no candidate that fits",
            }
        )

    def _assess(
        self,
        c: Candidate,
        context: Context,
        top: float,
        w_rel: float,
        w_reliability: float,
        w_utility: float,
        *,
        recency: float = 0.0,
    ) -> Selected | str:
        """``recency`` is the unit's place in the candidates' time range, 0 (oldest) to 1
        (newest); it adds ``recency_weight`` times that to the score."""
        checks = self.checker.check(c.unit, context)
        for check in checks:
            if check.status == "contradicted" and check.condition.essential:
                return f"contradicted: {check.condition.describe()}"
        open_checks = [ch.condition.describe() for ch in checks if ch.status == "unresolved"]
        unmet = [ch.condition.describe() for ch in checks if ch.status == "contradicted"]
        u = gain_weight(self.store, c.unit.id, context.executor)
        raw = _match_score(c)
        score = w_rel * (raw / top) + w_reliability * c.unit.reliability.mean + w_utility * u
        score += self.recency_weight * recency
        score *= scope_weight(c.unit, context.project, self.scope_weights)
        return Selected(
            unit=c.unit,
            score=score,
            source=c.source,
            checks=checks,
            open_checks=open_checks,
            unmet=unmet,
            utility=u,
            scope=scope_of(c.unit, context.project),
            text=self._delivered_text(c.unit),
            library_id=c.library_id,
            library_name=c.library_name,
        )

    def _delivered_text(self, unit: ExperienceUnit) -> str:
        if isinstance(unit.guidance, Precedent):
            return _precedent_text(self.store, unit.guidance)
        return unit.guidance_text(decision_guide=self.deliver_decision_guide, details=True)

    def _explore_turn(self) -> bool:
        if self.explore_every <= 0:
            return False
        with self.store.transaction():
            count = int(self.store.get_meta("selection:count") or 0) + 1
            self.store.set_meta("selection:count", str(count))
        return count % self.explore_every == 0

    def _related(
        self, unit_id: str, others: set[str], types: tuple[RelationType, ...]
    ) -> str | None:
        for rel in self.store.relations(unit_id, types=list(types), direction="both"):
            other = rel.dst if rel.src == unit_id else rel.src
            if other in others:
                return other
        return None

    def _repeats(self, item: Selected, chosen: Sequence[Selected]) -> str | None:
        """Why the item adds nothing to the chosen set, if it does not."""
        chosen_ids = {s.unit.id for s in chosen}
        near = self._related(
            item.unit.id, chosen_ids, ("similar_to", "merged_into", "supersedes")
        )
        if near is None:
            # Similarity links need an embedder; identical wording needs none.
            same = _advice(item.unit)
            near = next((s.unit.id for s in chosen if _advice(s.unit) == same), None)
        if near:
            return f"near-duplicate of {near}"
        # Findings from one document share its setting: a second one crowds out other aspects
        # of the request rather than adding one (experiments/nlp_frontier).
        source = item.unit.source or ""
        if source.startswith("doc:"):
            same_doc = next((s.unit.id for s in chosen if s.unit.source == source), None)
            if same_doc:
                return f"same document as {same_doc}"
        other = self._related(item.unit.id, chosen_ids, ("alternative_to",))
        return f"alternative to {other}" if other else None

    def _clash(self, group: Sequence[Selected], chosen_ids: set[str]) -> str | None:
        seen = set(chosen_ids)
        for member in group:
            clash = self._related(member.unit.id, seen, ("conflicts_with",))
            if clash:
                return clash
            seen.add(member.unit.id)
        return None

    def _with_required(
        self,
        item: Selected,
        by_id: dict[str, Selected],
        chosen: Sequence[Selected],
        context: Context,
        excluded: list[tuple[str, str]],
    ) -> tuple[list[Selected], str | None]:
        """The item followed by everything it requires that is not chosen yet, or why one of
        those cannot be supplied."""
        if not self.add_required:
            return [item], None
        group = [item]
        seen = {s.unit.id for s in chosen} | {item.unit.id}
        index = 0
        while index < len(group):
            current = group[index]
            needed: list[str] = []
            for rel in self.store.relations(current.unit.id, types=["requires"]):
                needed.append(rel.dst)
                if rel.dst in seen:
                    continue
                dep = by_id.get(rel.dst)
                if dep is None:
                    unit = self.store.get_unit(rel.dst)
                    if unit is None or unit.status != "admitted":
                        return [], f"requires {rel.dst}, which is not available"
                    assessed = self._assess(
                        Candidate(
                            unit=unit,
                            score=item.score,
                            library_id=current.library_id,
                            library_name=current.library_name,
                        ),
                        context,
                        1.0,
                        *self.weights,
                    )
                    if isinstance(assessed, str):
                        if (unit.id, assessed) not in excluded:
                            excluded.append((unit.id, assessed))
                        return [], f"requires {unit.id}, which is excluded ({assessed})"
                    dep = assessed
                if self._related(
                    dep.unit.id, seen, ("similar_to", "merged_into", "supersedes")
                ):
                    continue  # a near-duplicate already in the set covers it
                seen.add(dep.unit.id)
                group.append(dep.model_copy(update={"source": f"required by {current.unit.id}"}))
            group[index] = current.model_copy(update={"requires": needed})
            index += 1
        return group, None


def unit_time(unit: ExperienceUnit) -> datetime:
    """When a unit's experience dates from: the publication time of the source it was learned
    from (``source_time``, the start of the stated year or month), else when it was formed
    here (``created_at``)."""
    if unit.source_time:
        parts = [int(p) for p in unit.source_time.split("-")]
        parts += [1] * (3 - len(parts))
        return datetime(parts[0], parts[1], parts[2], tzinfo=UTC)
    t = unit.created_at
    return t if t.tzinfo is not None else t.replace(tzinfo=UTC)


def _day(unit: ExperienceUnit) -> int:
    """The day a unit dates from (``unit_time``), as an ordinal: recency is compared by day,
    so units formed moments apart count as equally new."""
    return unit_time(unit).date().toordinal()


def _recency(candidates: Sequence[Candidate]) -> dict[str, float]:
    """Each candidate's day scaled linearly over the pool's range: 0 for the oldest, 1 for
    the newest; empty when all date from the same day."""
    days = {c.unit.id: _day(c.unit) for c in candidates}
    if not days:
        return {}
    lo, hi = min(days.values()), max(days.values())
    if hi <= lo:
        return {}
    return {uid: (d - lo) / (hi - lo) for uid, d in days.items()}


def _match_score(c: Candidate) -> float:
    if c.raw_score is not None and c.score == c._retriever_score:
        return c.raw_score
    return c.score


def _size(group: Sequence[Selected]) -> int:
    return sum(len(s.text or s.unit.guidance_text()) for s in group)


def _precedent_text(store: GraphStore, precedent: Precedent, max_steps: int = 6) -> str:
    """Summary plus key observed steps from the cited trajectory segment so a precedent carries
    concrete actions, errors, and observations rather than an action-name list alone."""
    trajectory: Trajectory | None = store.get_trajectory(precedent.trajectory_id)
    if trajectory is None or not trajectory.steps:
        return precedent.summary
    start, end = precedent.step_span if precedent.step_span else (0, len(trajectory.steps) - 1)
    start = max(0, start)
    end = min(len(trajectory.steps) - 1, end)
    if start > end:
        return precedent.summary
    indices = list(range(start, end + 1))
    if len(indices) > max_steps:
        # Keep the first step, any error/recovery steps, and the final confirmation steps.
        important = {indices[0], indices[-1]}
        for idx in indices:
            if trajectory.steps[idx].error:
                important.add(idx)
                if idx + 1 <= end:
                    important.add(idx + 1)
        picked = sorted(important)[:max_steps]
        for idx in reversed(indices):
            if len(picked) >= max_steps:
                break
            if idx not in picked:
                picked.append(idx)
        indices = sorted(picked)
    lines = [precedent.summary, "Observed segment:"]
    for i in indices:
        step = trajectory.steps[i]
        act = step.action if len(step.action) <= 160 else step.action[:157] + "..."
        detail = step.error or step.observation
        obs = detail if len(detail) <= 200 else detail[:197] + "..."
        line = f"  [{i}] {act}"
        if obs:
            line += f" -> {obs}"
        lines.append(line)
    return "\n".join(lines)


def _condensed(item: Selected, *, drop_precedent_steps: bool = False) -> Selected:
    """The item without its decision guide ("How to decide"), as ``deliver_decision_guide=False``
    delivers it. The directive, the analysis, and a procedure's details stay. Precedents hold no
    decision guide and condense to their summary only when ``drop_precedent_steps`` is set for
    budget fitting."""
    if item.adapted is not None:
        return item
    if isinstance(item.unit.guidance, Precedent) and not drop_precedent_steps:
        return item
    text = item.unit.guidance_text(decision_guide=False, details=True)
    if len(text) >= len(item.text or item.unit.guidance_text()):
        return item
    return item.model_copy(update={"text": text, "condensed": True})


def _advice(unit: ExperienceUnit) -> tuple:
    """What makes two units say the same thing: the guidance's words in order (ignoring case
    and punctuation), under the same conditions and in the same project. Anything looser would
    treat "A before B" and "B before A", or a negation, as the same advice."""
    text = unit.guidance_text(decision_guide=False, details=True)
    conditions = sorted(c.describe() for c in unit.conditions.items)
    return (
        tuple(re.findall(r"\w+", text.lower())),
        unit.conditions.when.strip().lower(),
        tuple(conditions),
        unit.project,
    )
