"""Maintenance implements Update(R_k, E_k, T_k): admit candidates, consolidate repeated units,
refine units that new evidence contradicts, and retire units that no longer pay off.

``plan()`` decides; ``apply()`` writes, inside one transaction, with a versioned history
record per change. ``maintain(dry_run=True)`` returns the plan without applying it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel

from agentexp.cost import meter
from agentexp.formation.base import DEFAULT_LANGUAGE, ConditionOut, language_help
from agentexp.llm.base import LLM, Embedder, complete_json, embed
from agentexp.maintenance import regions
from agentexp.maintenance.checks import (
    Comparison,
    Runner,
    compare,
    judge_support,
    support_problems,
)
from agentexp.maintenance.policy import (
    CheckTask,
    MaintenanceDecision,
    MaintenancePlan,
    MaintenancePolicy,
    Operation,
    Stage,
    check_tasks,
)
from agentexp.model import (
    CheckLevel,
    Condition,
    Conditions,
    EvidenceRef,
    ExperienceUnit,
    Feedback,
    HistoryRecord,
    Lesson,
    Outcome,
    Precedent,
    Procedure,
    Relation,
    RelationType,
    Status,
    default_title,
)
from agentexp.organization import index_unit, link_provenance, link_similar, link_variants
from agentexp.organization.keys import index_keys_batch
from agentexp.organization.linker import link_judged
from agentexp.store.base import GraphStore, IndexKey
from agentexp.text import lexical_similarity
from agentexp.utilization.adaptation import Adapter, DirectUse, SituatedGuidance
from agentexp.utilization.context import Query
from agentexp.utilization.retrieval import Candidate, Retriever
from agentexp.utilization.selection import Selector
from agentexp.utilization.usage import utility, utility_gain

_DEPENDENT_TYPES: list[RelationType] = [
    "part_of",
    "specializes",
    "variant_of",
    "requires",
    "implemented_by",
]


class _Discard(Exception):
    """Raised to roll back a trial write while keeping its result."""


class _RefineOut(BaseModel):
    verdict: Literal["contradicts", "unrelated", "unclear"]
    reason: str = ""
    when: str | None = None
    add_conditions: list[ConditionOut] = []
    revised_text: str | None = None
    revised_steps: list[str] | None = None
    revised_title: str | None = None
    revised_analysis: str | None = None
    revised_decision_guide: str | None = None
    span: tuple[int, int] | None = None


_REFINE_PROMPT = """An agent applied this experience and the episode failed.

Guidance: {guidance}
Applies when: {when}
Conditions: {conditions}

Failed episode:
{trajectory}

Does the failure contradict the guidance under its stated conditions? Answer "contradicts" only
if the episode shows the guidance was wrong or applied outside a condition it should have
stated; "unrelated" if the failure had another cause; "unclear" otherwise. If it contradicts,
prefer narrowing the conditions (a new "when" and added conditions) over rewriting the guidance;
give revised_text (or revised_steps for a procedure whose steps were wrong) only if the guidance
itself was wrong: the directive or description alone, without its "Why" or "How to decide" lines,
plus revised_analysis and revised_decision_guide where those no longer hold, and revised_title
if the title no longer names what the unit says.
Give span: the [start, end] step numbers of the failed episode that show it."""


class Maintainer:
    def __init__(
        self,
        store: GraphStore,
        embedder: Embedder | None,
        *,
        llm: LLM | None = None,
        policy: MaintenancePolicy | None = None,
        runner: Runner | None = None,
        adapter: Adapter | None = None,
        retriever_options: dict[str, Any] | None = None,
        selector_options: dict[str, Any] | None = None,
        language: str = DEFAULT_LANGUAGE,
    ) -> None:
        self.store = store
        self.language = language
        self.embedder = embedder
        self.llm = llm
        self.policy = policy or MaintenancePolicy()
        self.runner = runner
        self.adapter = adapter or DirectUse()
        """The adapter the library supplies guidance through; checks run the same one."""
        self.retriever_options = retriever_options or {}
        self.selector_options = selector_options or {}

    # --- entry points ---------------------------------------------------------------------

    def maintain(
        self,
        candidates: Sequence[ExperienceUnit] | None = None,
        *,
        dry_run: bool = False,
        sweep: bool = True,
    ) -> MaintenancePlan:
        with meter() as metered:
            plan = self.plan(candidates, sweep=sweep)
            if not dry_run:
                plan = self.apply(plan)
        return plan.model_copy(update={"cost": metered.cost})

    def plan(
        self, candidates: Sequence[ExperienceUnit] | None = None, *, sweep: bool = True
    ) -> MaintenancePlan:
        """Admission and failure review always run; they touch only what is new. A ``sweep``
        also reconsiders deferred candidates and reviews the whole repository (consolidation,
        retirement), which reads every unit and the whole usage log and, with a runner,
        reruns checks; ``sweep=False`` leaves that for a later pass."""
        if candidates is None:
            statuses: list[Status] = ["candidate", "deferred"] if sweep else ["candidate"]
            candidates = self.store.list_units(status=statuses)
        prefetched_vectors: dict[str, np.ndarray] = {}
        if self.embedder is not None and len(candidates) > 1:
            unique_texts = list(dict.fromkeys(u.guidance_text() for u in candidates))
            if unique_texts:
                vecs = embed(self.embedder, unique_texts)
                prefetched_vectors = {
                    text: _unit_vector(vec)
                    for text, vec in zip(unique_texts, vecs, strict=True)
                }
        plan = MaintenancePlan(
            decisions=[self._admission(u, prefetched_vectors) for u in candidates]
        )
        review_regions = self.policy.nominate_regions or self.policy.consolidate_regions
        stages: tuple[tuple[Stage, bool, Callable[[MaintenancePlan], None]], ...] = (
            ("refinement", self.policy.review_failures, self._review_failures),
            ("consolidation", sweep and self.policy.consolidate, self._consolidation),
            ("consolidation", sweep and review_regions, self._regions),
            ("retirement", sweep, self._retirement),
        )
        for stage, enabled, review in stages:
            if enabled:
                start = len(plan.decisions)
                review(plan)
                for decision in plan.decisions[start:]:
                    decision.stage = stage
        return plan

    def apply(self, plan: MaintenancePlan) -> MaintenancePlan:
        precomputed_keys: dict[str, list[IndexKey]] = {}
        admit_units = [
            u
            for d in plan.decisions
            if d.operation == "admit"
            and (u := (d.unit if d.unit is not None else self.store.get_unit(d.unit_id)))
            is not None
        ]
        if len(admit_units) > 1:
            precomputed_keys = index_keys_batch(self.store, self.embedder, admit_units)
        with self.store.transaction():
            for decision in plan.decisions:
                if decision.operation == "admit":
                    self._apply_admit(decision, precomputed_keys.get(decision.unit_id))
                else:
                    getattr(self, f"_apply_{decision.operation}")(decision)
            for usage_id in plan.reviewed_usage:
                event = self.store.get_usage(usage_id)
                if event is not None:
                    self.store.put_usage(event.model_copy(update={"reviewed": True}))
            for unit_id, gain in plan.gains.items():
                self.store.set_meta(f"gain:{unit_id}", json.dumps(gain))
        if self.policy.judge_relations and self.llm is not None:
            for decision in plan.decisions:  # outside the transaction: these are model calls
                if decision.operation != "admit":
                    continue
                unit = self.store.get_unit(decision.unit_id)
                if unit is not None and unit.status == "admitted":
                    link_judged(self.store, self.llm, unit, embedder=self.embedder)
        return plan.model_copy(update={"applied": True})

    # --- archive tiers --------------------------------------------------------------------

    def restore(self, unit_id: str, reason: str) -> MaintenancePlan:
        """Bring a retired (archived) unit back as a candidate and run admission on it: a
        restored unit is revalidated under current checks, not trusted because it was once
        admitted. ``rollback`` remains the forced restore."""
        unit = self.store.get_unit(unit_id)
        if unit is None or unit.status != "retired":
            raise ValueError(f"{unit_id} is not a retired unit")
        flags = [f for f in unit.flags if f != "restored"] + ["restored"]
        with self.store.transaction():
            candidate = self._write(
                unit.model_copy(update={"status": "candidate", "flags": flags}),
                "restore",
                "none",
                reason,
            )
        return self.maintain([candidate], sweep=False)

    def purge(self, unit_id: str, reason: str) -> HistoryRecord:
        """Delete a retired or rejected unit for good (privacy, contamination). Its content,
        snapshots, keys, relations, and adapted text in usage events are erased; one tombstone
        history record remains. Refused while an active unit depends on it or carries it in
        its lineage: repair those first (``invalidate`` handles a bad source)."""
        unit = self.store.get_unit(unit_id)
        if unit is None:
            raise KeyError(f"no unit {unit_id}")
        if unit.status not in ("retired", "rejected"):
            raise ValueError(f"retire {unit_id} before purging it")
        active = ("candidate", "deferred", "admitted")
        dependents = [
            rel.src
            for rel in self.store.relations(unit_id, types=_DEPENDENT_TYPES, direction="in")
            if (dep := self.store.get_unit(rel.src)) is not None and dep.status in active
        ]
        carriers = [
            u.id for u in self.store.list_units(status=list(active)) if unit_id in u.lineage
        ]
        if dependents or carriers:
            raise ValueError(
                f"{unit_id} is still relied on by {', '.join(sorted({*dependents, *carriers}))}"
            )
        self.store.set_meta(f"gain:{unit_id}", "null")
        return self.store.purge_unit(unit_id, reason)

    # --- source corrections ---------------------------------------------------------------

    def invalidate(
        self, trajectory_id: str, reason: str, *, dry_run: bool = False
    ) -> MaintenancePlan:
        """Withdraw a trajectory as evidence: it was poisoned, invalid, or mislabeled beyond
        repair. Units lose the support it gave; a unit left with none is retired (or rejected,
        if not yet admitted); units that carry an affected unit forward are flagged. The
        trajectory is kept, tagged ``invalidated``, and formation no longer reads it."""
        trajectory = self._trajectory(trajectory_id)
        plan = MaintenancePlan(
            decisions=[
                d
                for unit in self._citing(trajectory_id)
                for d in self._withdraw(unit, trajectory_id, f"source invalidated: {reason}")
            ]
        )
        if dry_run:
            return plan
        with meter() as metered, self.store.transaction():
            if "invalidated" not in trajectory.tags:
                tags = [*trajectory.tags, "invalidated"]
                self.store.put_trajectory(trajectory.model_copy(update={"tags": tags}))
            plan = self.apply(plan)
        return plan.model_copy(update={"cost": metered.cost})

    def relabel(
        self,
        trajectory_id: str,
        outcome: Outcome,
        *,
        feedback: Sequence[Feedback] = (),
        reason: str = "",
        dry_run: bool = False,
    ) -> MaintenancePlan:
        """Correct a trajectory's outcome when later evidence arrives: a delayed verdict, an
        audit of a model evaluator's label. Consultations linked to it take the new outcome
        and are reviewed again. A success or failure unit formed on the old label loses that
        support; other units citing it are flagged."""
        trajectory = self._trajectory(trajectory_id)
        old = trajectory.outcome
        why = f"outcome relabeled {old} -> {outcome}" + (f": {reason}" if reason else "")
        decisions: list[MaintenanceDecision] = []
        for unit in self._citing(trajectory_id) if outcome != old else []:
            if old in unit.types and old in ("success", "failure"):
                decisions += self._withdraw(unit, trajectory_id, why)
            else:
                decisions.append(
                    MaintenanceDecision(
                        operation="flag",
                        unit_id=unit.id,
                        reason=why,
                        patch={"flag": f"review:source_relabeled:{trajectory_id}"},
                    )
                )
        plan = MaintenancePlan(decisions=decisions)
        if dry_run:
            return plan
        with meter() as metered, self.store.transaction():
            updated = trajectory.model_copy(
                update={"outcome": outcome, "feedback": [*trajectory.feedback, *feedback]}
            )
            self.store.put_trajectory(updated)
            for event in self.store.list_usage():
                if event.trajectory_id == trajectory_id:
                    self.store.put_usage(
                        event.model_copy(update={"outcome": outcome, "reviewed": False})
                    )
            plan = self.apply(plan)
        return plan.model_copy(update={"cost": metered.cost})

    def _trajectory(self, trajectory_id: str):
        trajectory = self.store.get_trajectory(trajectory_id)
        if trajectory is None:
            raise KeyError(f"no trajectory {trajectory_id}")
        return trajectory

    def _citing(self, trajectory_id: str) -> list[ExperienceUnit]:
        """Live units whose guidance or supporting evidence comes from the trajectory."""
        return [
            u
            for u in self.store.list_units(status=["candidate", "deferred", "admitted"])
            if _precedent_of(u) == trajectory_id
            or any(e.trajectory_id == trajectory_id and e.role == "supports" for e in u.evidence)
        ]

    def _withdraw(
        self, unit: ExperienceUnit, trajectory_id: str, reason: str
    ) -> list[MaintenanceDecision]:
        remaining = [
            e
            for e in unit.evidence
            if e.role == "supports" and e.trajectory_id != trajectory_id
        ]
        # Units learned from a document rest on its passages alone, like formed ones.
        unsupported = _precedent_of(unit) == trajectory_id or (
            not remaining and (unit.origin == "agent_formed" or _from_document(unit))
        )
        if unsupported:
            op = "retire" if unit.status == "admitted" else "reject"
            decisions = [
                MaintenanceDecision(
                    operation=op,
                    unit_id=unit.id,
                    check_level="support",
                    reason=f"{reason}; no other support",
                )
            ]
        else:
            decisions = [
                MaintenanceDecision(
                    operation="drop_evidence",
                    unit_id=unit.id,
                    check_level="support",
                    reason=reason,
                    patch={"trajectory_id": trajectory_id},
                )
            ]
        # Units that absorbed this one carry its evidence themselves and are found directly;
        # its lineage descendants are flagged in case they restate it.
        for other in self.store.list_units(status="admitted"):
            if unit.id in other.lineage:
                decisions.append(
                    MaintenanceDecision(
                        operation="flag",
                        unit_id=other.id,
                        reason=f"carries {unit.id} forward; {reason}",
                        patch={"flag": f"review:lineage_affected:{unit.id}"},
                    )
                )
        return decisions

    def retire(self, unit_id: str, reason: str) -> ExperienceUnit:
        self._unit(unit_id)  # KeyError for an unknown id
        decision = MaintenanceDecision(operation="retire", unit_id=unit_id, reason=reason)
        with self.store.transaction():
            self._apply_retire(decision)
        return self._unit(unit_id)

    def rollback(self, unit_id: str, version: int) -> ExperienceUnit:
        """Restore the unit as it was at ``version``, recorded as a new version."""
        records = [h for h in self.store.history(unit_id) if h.version == version]
        if not records:
            raise ValueError(f"unit {unit_id} has no version {version}")
        restored = ExperienceUnit.model_validate(records[-1].snapshot)
        with self.store.transaction():
            unit = self.store.update_unit(
                restored, operation="rollback", reason=f"rolled back to version {version}"
            )
            if unit.status == "admitted":
                self._reindex(unit)
            else:
                self.store.delete_keys(unit.id)
        return unit

    # --- admission ------------------------------------------------------------------------

    def _admission(
        self,
        unit: ExperienceUnit,
        prefetched_vectors: dict[str, np.ndarray] | None = None,
    ) -> MaintenanceDecision:
        def decide(op: Operation, level: CheckLevel, reason: str, target: str | None = None):
            return MaintenanceDecision(
                operation=op,
                unit_id=unit.id,
                stage="admission",
                check_level=level,
                reason=reason,
                target_id=target,
                unit=unit,
            )

        problems = support_problems(self.store, unit)
        if problems:
            return decide("reject", "support", "; ".join(problems))
        duplicate = self._duplicate_of(unit, prefetched_vectors)
        if duplicate is not None:
            return decide("absorb", "support", f"duplicate of {duplicate.id}", duplicate.id)
        from_pack = (unit.source or "").startswith("pack:") and not self.policy.trust_packs
        # A pack's claim of human authorship is not evidence of it.
        authored = unit.origin == "human_authored" and not from_pack
        checks_configured = self.runner is not None and (
            self.policy.paired_tasks or self.policy.collection_tasks
        )
        if from_pack and not checks_configured:
            return decide(
                "defer",
                "none",
                f"from {unit.source}: needs a paired or collection check (or trust_packs)",
            )
        if authored and not self.policy.admit_authored:
            return decide("defer", "none", "authored skills wait for review")
        if (
            self.policy.defer_self_labeled
            and not authored
            and unit.reliability.label_source == "self"
        ):
            return decide("defer", "support", "the outcome label is only self-assessed")

        level: CheckLevel = "none" if authored else "support"
        reason = (
            "authored skill: admitted on its stated conditions"
            if authored
            else "cited document passages exist; not yet observed in execution"
            if _from_document(unit)
            else "cited trajectory segments exist"
        )
        if self.llm is not None and self.policy.judge_support and unit.evidence:
            supported, why = judge_support(self.llm, self.store, unit)
            if supported is None:  # unjudged: wait for the next pass rather than admit
                return decide("defer", "none", why)
            if not supported:
                return decide("reject", "support", f"evidence does not support it: {why}")
            reason = f"{why} (not yet observed in execution)" if _from_document(unit) else why
        comparisons: tuple[tuple[CheckLevel, Sequence[Any], Callable[..., Comparison]], ...] = (
            ("paired", self.policy.paired_tasks, self._paired),
            ("collection", self.policy.collection_tasks, self._collection),
        )
        for kind, tasks, check in comparisons:
            if self.runner is None or not tasks:
                continue
            result = check(unit)
            verdict = result.verdict(self.policy.confidence_z, self.policy.min_gain)
            if verdict == "fail":
                return decide("reject", kind, f"{result.describe()}: no gain")
            if verdict == "inconclusive":
                return decide("defer", level, f"{result.describe()}: inconclusive")
            if verdict == "no_tasks":
                return decide("defer", level, result.describe())
            level, reason = kind, result.describe()
        if from_pack and level not in ("paired", "collection"):
            return decide("defer", level, f"from {unit.source}: no paired or collection check ran")
        return decide("admit", level, reason)

    def _duplicate_of(
        self,
        unit: ExperienceUnit,
        prefetched_vectors: dict[str, np.ndarray] | None = None,
    ) -> ExperienceUnit | None:
        text = unit.guidance_text(decision_guide=False)
        if self.embedder is not None:
            full_text = unit.guidance_text()
            if prefetched_vectors is not None and full_text in prefetched_vectors:
                vector = prefetched_vectors[full_text]
            else:
                vector = _unit_vector(embed(self.embedder, [full_text])[0])
            candidates = self.store.search_vectors(vector.tolist(), limit=10)
        else:
            vector = None
            candidates = self.store.search_lexical(text, limit=10)
        for other_id, _ in candidates:
            other = self.store.get_unit(other_id)
            if other is None or other.id == unit.id or other.status != "admitted":
                continue
            if other.form != unit.form or not _same_conditions(unit, other):
                continue
            if vector is not None:
                other_vector = self._guidance_vector(other_id)
                sim = float(vector @ other_vector) if other_vector is not None else 0.0
            else:
                sim = lexical_similarity(text, other.guidance_text(decision_guide=False))
            if sim >= self.policy.duplicate_threshold:
                return other
        return None

    def _guidance_vector(self, unit_id: str) -> np.ndarray | None:
        for key in self.store.keys(unit_id):
            if key.kind == "guidance" and key.vector:
                return _unit_vector(key.vector)
        return None

    def _near_duplicates(self, a: str, b: str) -> bool:
        va, vb = self._guidance_vector(a), self._guidance_vector(b)
        if va is not None and vb is not None:
            return float(va @ vb) >= self.policy.duplicate_threshold
        ua, ub = self.store.get_unit(a), self.store.get_unit(b)
        if ua is None or ub is None or ua.form != ub.form:
            return False
        sim = lexical_similarity(
            ua.guidance_text(decision_guide=False), ub.guidance_text(decision_guide=False)
        )
        return sim >= self.policy.duplicate_threshold

    def _paired(self, unit: ExperienceUnit) -> Comparison:
        """The unit alone against no guidance, supplied through the same selection (keyed
        conditions, judge) and adapter as in use; tasks where it would not be supplied are
        skipped."""

        if self.runner is None:  # nothing to run: no pairs, so the verdict is no_tasks
            return Comparison("paired")
        return compare(
            "paired",
            self.runner,
            check_tasks(self.policy.paired_tasks),
            lambda t: self._supplied(unit, t),
            lambda t: None,
            repeats=self.policy.check_repeats,
        )

    def _supplied(self, unit: ExperienceUnit, t: CheckTask) -> SituatedGuidance | None:
        """The unit alone, as selection and the adapter would supply it for the task, or
        ``None`` when they would not supply it."""
        query = Query(task=t.task)
        selection = Selector(self.store, **self.selector_options).select(
            [Candidate(unit=unit, score=1.0, source="check")], t.context, query
        )
        if unit.id not in {s.unit.id for s in selection.items}:
            return None
        return self.adapter.adapt(selection, query, t.context)

    def _collection(self, unit: ExperienceUnit) -> Comparison:
        runner = self.runner
        if runner is None:
            return Comparison("collection")
        def with_unit(t: CheckTask) -> SituatedGuidance | None:
            guidance = self._consult(t, include=[unit.id])
            return guidance if unit.id in guidance.unit_ids() else None

        try:
            with self.store.transaction():  # trial indexing, always rolled back
                if self.store.get_unit(unit.id) is None:
                    self.store.put_unit(unit)
                index_unit(self.store, self.embedder, unit)
                result = compare(
                    "collection",
                    runner,
                    check_tasks(self.policy.collection_tasks),
                    with_unit,
                    lambda t: self._consult(t, exclude=[unit.id]),
                    repeats=self.policy.check_repeats,
                )
                raise _Discard(result)
        except _Discard as discarded:
            return discarded.args[0]

    def _consult(self, task: CheckTask, include=(), exclude=()) -> SituatedGuidance:
        query = Query(task=task.task)
        retriever = Retriever(
            self.store, self.embedder, include=include, exclude=exclude, **self.retriever_options
        )
        selection = Selector(self.store, **self.selector_options).select(
            retriever.retrieve(query), task.context, query
        )
        return self.adapter.adapt(selection, query, task.context)

    # --- refinement -----------------------------------------------------------------------

    def _review_failures(self, plan: MaintenancePlan) -> None:
        touched = {d.unit_id for d in plan.decisions}
        for event in self.store.list_usage():
            if event.reviewed or event.outcome != "failure" or not event.applied:
                continue
            plan.reviewed_usage.append(event.id)
            trajectory = (
                self.store.get_trajectory(event.trajectory_id) if event.trajectory_id else None
            )
            for unit_id in event.applied:
                unit = self.store.get_unit(unit_id)
                if unit is None or unit.status != "admitted" or unit_id in touched:
                    continue
                touched.add(unit_id)
                decision = self._refinement(unit, trajectory)
                if decision is not None:
                    plan.decisions.append(decision)

    def _refinement(self, unit: ExperienceUnit, trajectory) -> MaintenanceDecision | None:
        def flag(reason: str, name: str) -> MaintenanceDecision:
            return MaintenanceDecision(
                operation="flag", unit_id=unit.id, reason=reason, patch={"flag": name}
            )

        failed = flag("applied in a failed episode; needs review", "review:failed_after_use")
        protected = unit.origin == "human_authored" and self.policy.protect_authored
        if self.llm is None or trajectory is None or protected:
            return failed
        prompt = _REFINE_PROMPT.format(
            guidance=unit.guidance_text(),
            when=unit.conditions.when,
            conditions="; ".join(c.statement for c in unit.conditions.items) or "-",
            trajectory=trajectory.render(),
        )
        prompt += f"\n\n{language_help(self.language)}"
        out = complete_json(self.llm, prompt, _RefineOut)
        if out is None or out.verdict == "unclear":
            return failed
        if out.verdict == "unrelated":
            return None
        # The contradicting segment must exist, like any evidence; without a usable span the
        # whole episode is cited.
        span = out.span if out.span and trajectory.span_exists(out.span) else None
        if span is None and trajectory.steps:
            span = (0, len(trajectory.steps) - 1)
        patch = {
            "when": out.when,
            "add_conditions": [c.model_dump() for c in out.add_conditions],
            "revised_text": out.revised_text,
            "revised_steps": out.revised_steps,
            "revised_title": out.revised_title,
            "revised_analysis": out.revised_analysis,
            "revised_decision_guide": out.revised_decision_guide,
            "evidence": EvidenceRef(
                trajectory_id=trajectory.id, step_span=span, role="contradicts"
            ).model_dump(mode="json"),
        }
        revised = _refined(unit, patch)
        accepted, level, why = self._validate_revision(unit, revised, trajectory)
        reason = out.reason or "contradicted by a failed episode"
        if not accepted:
            return flag(f"{reason}; revision not kept: {why}", "review:revision_rejected")
        return MaintenanceDecision(
            operation="refine",
            unit_id=unit.id,
            check_level=level,
            reason=f"{reason}; {why}",
            patch=patch,
        )

    def _validate_revision(
        self, original: ExperienceUnit, revised: ExperienceUnit, failed
    ) -> tuple[bool, CheckLevel, str]:
        """A revision must still be grounded and supported by the evidence it keeps, and,
        with a runner, must not do confidently worse than the original on the failed task and
        the paired tasks (the uses the original was admitted for)."""
        problems = support_problems(self.store, revised)
        if problems:
            return False, "support", "; ".join(problems)
        why = "revision keeps its cited evidence"
        if self.llm is not None and self.policy.judge_support and revised.evidence:
            supported, judged = judge_support(self.llm, self.store, revised)
            if not supported:
                return False, "support", judged
            why = judged
        if self.runner is None:
            return True, "support", why
        tasks = [CheckTask(failed.task), *check_tasks(self.policy.paired_tasks)]
        nothing = SituatedGuidance(decision="none", reason="not supplied")

        def revised_arm(t: CheckTask) -> SituatedGuidance | None:
            guided = self._supplied(revised, t)
            if guided is None and self._supplied(original, t) is None:
                return None  # neither version is in play: the task says nothing
            return guided or nothing

        result = compare(
            "paired",
            self.runner,
            tasks,
            revised_arm,
            lambda t: self._supplied(original, t) or nothing,
            repeats=self.policy.check_repeats,
        )
        _, upper = result.bounds(self.policy.confidence_z)
        description = result.describe().replace("with,", "revised,").replace(
            "without", "original"
        )
        if result.n and upper < 0:
            return False, "paired", f"{description}: worse than the original"
        return True, "paired" if result.n else "support", f"{why}; {description}"

    # --- consolidation and retirement -----------------------------------------------------

    def _consolidation(self, plan: MaintenancePlan) -> None:
        touched = {d.unit_id for d in plan.decisions} | {d.target_id for d in plan.decisions}
        for unit in self.store.list_units(status="admitted"):
            for rel in self.store.relations(unit.id, types=["similar_to"], direction="both"):
                other_id = rel.dst if rel.src == unit.id else rel.src
                other = self.store.get_unit(other_id)
                if other is None or other.status != "admitted":
                    continue
                if {unit.id, other.id} & touched or not _same_conditions(unit, other):
                    continue
                # A merge keeps only the survivor's text, so the guidance must still be a
                # near-duplicate now, not merely when the edge was drawn.
                if not self._near_duplicates(unit.id, other.id):
                    continue
                survivor, loser = sorted(
                    (unit, other),
                    key=lambda u: (u.origin != "human_authored", -u.reliability.mean, u.created_at),
                )
                plan.decisions.append(
                    MaintenanceDecision(
                        operation="merge",
                        unit_id=loser.id,
                        check_level="support",
                        reason=f"same guidance and conditions as {survivor.id}",
                        target_id=survivor.id,
                    )
                )
                touched |= {loser.id, survivor.id}

    def _regions(self, plan: MaintenancePlan) -> None:
        p = self.policy
        replace = p.consolidate_regions and self.llm is not None and self.runner is not None
        for region in regions.find_regions(self, _touched(plan), self._near_duplicates):
            why = ""
            if replace:
                proposal, why = regions.propose(self, region)
                if proposal is not None:
                    plan.decisions.append(regions.decision(proposal))
                    continue
                plan.notes.append(f"region {region.id} not replaced: {why}")
            if p.nominate_regions:
                regions.nominate(self, plan, region, f"replacement not kept: {why}" if why else "")

    def consolidate_region(
        self, unit_ids: Sequence[str], *, dry_run: bool = False
    ) -> MaintenancePlan:
        """Propose and check a joint replacement for these admitted units, and apply it unless
        ``dry_run`` or it fails its checks (``notes`` say why). Needs a model; a runner adds
        the collection check."""
        with meter() as metered:
            units = [self.store.get_unit(i) for i in unit_ids]
            family = units[0].task_family if units and units[0] else None
            region = regions.Region.of(list(unit_ids), family, "requested")
            proposal, why = regions.propose(self, region)
            plan = MaintenancePlan()
            if proposal is None:
                plan.notes.append(f"region {region.id} not replaced: {why}")
            else:
                plan.decisions.append(regions.decision(proposal))
                if not dry_run:
                    plan = self.apply(plan)
        return plan.model_copy(update={"cost": metered.cost})

    def rollback_region(self, region_id: str, reason: str = "region rolled back") -> None:
        regions.rollback(self, region_id, reason)

    def _apply_consolidate_region(self, d: MaintenanceDecision) -> None:
        regions.apply(self, d)

    def _retirement(self, plan: MaintenancePlan) -> None:
        """Retire on low reliability, or on observed gain that is confidently no better than
        ``max_retire_gain``; a paired check through the runner confirms it when configured.
        A low success rate alone only flags the unit: its tasks may simply be hard."""
        p = self.policy
        touched = _touched(plan)
        events = self.store.list_usage()
        symptoms = _Symptoms(self.store)
        for unit in self.store.list_units(status="admitted"):
            if unit.id in touched:
                continue
            r = unit.reliability
            if r.observations >= p.min_observations and r.mean < p.retire_below:
                reason = f"reliability {r.mean:.2f} after {r.observations:g} observations"
                plan.decisions.append(self._retire_decision(unit, r.check_level, reason))
                symptoms.drop(unit.id)
                continue
            gain = utility_gain(self.store, unit.id, events=events)
            plan.gains[unit.id] = self._gain_record(gain)
            executors = sorted(
                {e.executor for e in events if e.executor and unit.id in (e.applied or [])}
            )
            if executors:
                plan.gains[unit.id]["executors"] = {
                    name: self._gain_record(
                        utility_gain(self.store, unit.id, executor=name, events=events)
                    )
                    for name in executors
                }
            if self._no_gain(gain):
                hold = self._coverage_hold(unit, symptoms) if p.protect_coverage else None
                if hold is not None:
                    if (hold.patch or {}).get("flag") not in unit.flags:
                        plan.decisions.append(hold)
                    continue
                decision = self._confirm_retirement(unit, f"no added benefit: {gain.describe()}")
                if decision is not None:
                    plan.decisions.append(decision)
                    if decision.operation == "retire":
                        # Two units that each seem to cover the other cannot both go.
                        symptoms.drop(unit.id)
                continue
            u = utility(self.store, unit.id)
            flag = "review:low_success_rate"
            if (
                u.observations >= p.min_applied
                and u.mean < p.nominate_below
                and flag not in unit.flags
            ):
                plan.decisions.append(
                    MaintenanceDecision(
                        operation="flag",
                        unit_id=unit.id,
                        reason=f"success rate {u.mean:.2f} when applied; {gain.describe()}",
                        patch={"flag": flag},
                    )
                )

    def _gain_record(self, gain) -> dict[str, Any]:
        p = self.policy
        return {
            "gain": gain.gain,
            "stderr": gain.stderr if gain.gain is not None else None,
            "applied": gain.applied,
            "baseline": gain.baseline,
            "sufficient": gain.gain is not None
            and gain.applied >= p.min_applied
            and gain.baseline >= p.min_baseline,
        }

    def _coverage_hold(
        self, unit: ExperienceUnit, symptoms: _Symptoms
    ) -> MaintenanceDecision | None:
        """What future tasks would lose without the unit, beyond its observed gain."""
        required_by = sorted(
            rel.src
            for rel in self.store.relations(unit.id, types=["requires"], direction="in")
            if (dep := self.store.get_unit(rel.src)) is not None and dep.status == "admitted"
        )
        if required_by:
            flag, why = "review:required_by_admitted", f"required by {', '.join(required_by)}"
        else:
            sole = symptoms.sole_cover(unit.id)
            if not sole:
                return None
            flag, why = "review:sole_recovery", f"only admitted unit keyed to: {sole}"
        return MaintenanceDecision(
            operation="flag",
            unit_id=unit.id,
            reason=f"no observed gain, kept for coverage: {why}",
            patch={"flag": flag},
        )

    def _no_gain(self, gain) -> bool:
        p = self.policy
        _, upper = gain.bounds(p.confidence_z)
        return (
            gain.applied >= p.min_applied
            and gain.baseline >= p.min_baseline
            and upper <= p.max_retire_gain
        )

    def _confirm_retirement(self, unit: ExperienceUnit, reason: str) -> MaintenanceDecision | None:
        """Observed gain is observational: the agent chose what to apply. With a runner, a
        paired check decides; a check that finds a gain keeps the unit."""
        if self.runner is None or not self.policy.paired_tasks:
            return self._retire_decision(unit, "none", f"{reason} (observed in use)")
        result = self._paired(unit)
        verdict = result.verdict(self.policy.confidence_z, self.policy.min_gain)
        if verdict == "fail":
            return self._retire_decision(unit, "paired", f"{reason}; {result.describe()}")
        if verdict == "pass":
            return None
        flag = "review:no_observed_gain"
        if flag in unit.flags:
            return None
        return MaintenanceDecision(
            operation="flag",
            unit_id=unit.id,
            reason=f"{reason}; {result.describe()}",
            patch={"flag": flag},
        )

    @staticmethod
    def _retire_decision(unit: ExperienceUnit, level: CheckLevel, reason: str):
        return MaintenanceDecision(
            operation="retire", unit_id=unit.id, check_level=level, reason=reason
        )

    # --- applying decisions ---------------------------------------------------------------

    def _write(
        self, unit: ExperienceUnit, operation: str, level: CheckLevel, reason: str
    ) -> ExperienceUnit:
        if self.store.get_unit(unit.id) is None:
            return self.store.put_unit(unit, operation=operation, check_level=level, reason=reason)
        return self.store.update_unit(unit, operation=operation, check_level=level, reason=reason)

    def _current(self, decision: MaintenanceDecision) -> ExperienceUnit:
        unit = self.store.get_unit(decision.unit_id) or decision.unit
        if unit is None:
            raise KeyError(f"no unit {decision.unit_id}")
        return unit

    def _unit(self, unit_id: str | None) -> ExperienceUnit:
        """A unit a decision acts on. Decisions are applied right after planning, so it
        exists; a plan applied after its unit was purged fails here, not halfway through."""
        unit = self.store.get_unit(unit_id) if unit_id else None
        if unit is None:
            raise KeyError(f"no unit {unit_id}")
        return unit

    def _set_status(self, d: MaintenanceDecision, status: str, operation: str) -> ExperienceUnit:
        unit = self._current(d)
        reliability = unit.reliability.model_copy(update={"check_level": d.check_level})
        updated = unit.model_copy(update={"status": status, "reliability": reliability})
        return self._write(updated, operation, d.check_level, d.reason)

    def _apply_admit(self, d: MaintenanceDecision, keys: list[IndexKey] | None = None) -> None:
        unit = self._set_status(d, "admitted", "admit")
        if keys is not None:
            self.store.put_keys(unit.id, keys)
        else:
            index_unit(self.store, self.embedder, unit)
        link_provenance(self.store, unit)
        link_similar(self.store, unit)
        link_variants(self.store, unit)

    def _apply_defer(self, d: MaintenanceDecision) -> None:
        self._set_status(d, "deferred", "defer")

    def _apply_reject(self, d: MaintenanceDecision) -> None:
        self._set_status(d, "rejected", "reject")

    def _apply_absorb(self, d: MaintenanceDecision) -> None:
        unit = self._current(d)
        target = self._unit(d.target_id)
        updated = self._write(
            _absorb(target, unit),
            "absorb",
            d.check_level,
            f"absorbed {unit.id}{_promoted(target, unit)}",
        )
        if updated.status == "admitted" and len(updated.evidence) != len(target.evidence):
            index_unit(self.store, self.embedder, updated)
            link_provenance(self.store, updated)
        self._set_status(d, "rejected", "reject")
        self.store.delete_keys(unit.id)
        self.store.add_relation(
            Relation(type="merged_into", src=unit.id, dst=target.id, check="similarity")
        )

    def _apply_merge(self, d: MaintenanceDecision) -> None:
        loser = self._unit(d.unit_id)
        survivor = self._unit(d.target_id)
        updated = self._write(
            _absorb(survivor, loser),
            "merge",
            d.check_level,
            f"merged {loser.id}{_promoted(survivor, loser)}",
        )
        if updated.status == "admitted" and len(updated.evidence) != len(survivor.evidence):
            index_unit(self.store, self.embedder, updated)
            link_provenance(self.store, updated)
        self._set_status(d, "retired", "merge")
        self.store.delete_keys(loser.id)
        self.store.add_relation(
            Relation(type="merged_into", src=loser.id, dst=survivor.id, check="similarity")
        )

    def _apply_refine(self, d: MaintenanceDecision) -> None:
        unit = self._unit(d.unit_id)
        refined = self._write(_refined(unit, d.patch or {}), "refine", d.check_level, d.reason)
        self._reindex(refined)
        self._flag_dependents(unit.id, f"review:depends_on_revised:{unit.id}")

    def _reindex(self, unit: ExperienceUnit) -> None:
        """New keys, and similarity edges recomputed from them: an edge measured against the
        old text no longer says the two units are alike, and consolidation merges along it."""
        index_unit(self.store, self.embedder, unit)
        for rel in self.store.relations(
            unit.id, types=["similar_to", "variant_of"], direction="both"
        ):
            if rel.check == "similarity":
                self.store.remove_relation(rel.id)
        if unit.status == "admitted":
            link_similar(self.store, unit)
            link_variants(self.store, unit)

    def _apply_drop_evidence(self, d: MaintenanceDecision) -> None:
        unit = self._unit(d.unit_id)
        trajectory_id = (d.patch or {})["trajectory_id"]
        kept = [
            e
            for e in unit.evidence
            if not (e.trajectory_id == trajectory_id and e.role == "supports")
        ]
        reliability = unit.reliability.model_copy(
            update={"alpha": max(1.0, unit.reliability.alpha - 1.0)}
        )
        flag = f"review:source_withdrawn:{trajectory_id}"
        updated = unit.model_copy(
            update={
                "evidence": kept,
                "reliability": reliability,
                "flags": unit.flags if flag in unit.flags else [*unit.flags, flag],
            }
        )
        self._write(updated, "drop_evidence", d.check_level, d.reason)
        for rel in self.store.relations(unit.id, types=["derived_from"]):
            if rel.dst == trajectory_id:
                self.store.remove_relation(rel.id)
        self._flag_dependents(unit.id, f"review:depends_on_revised:{unit.id}")

    def _apply_retire(self, d: MaintenanceDecision) -> None:
        unit = self._unit(d.unit_id)
        self._write(
            unit.model_copy(update={"status": "retired"}), "retire", d.check_level, d.reason
        )
        self.store.delete_keys(unit.id)
        self._flag_dependents(unit.id, f"review:depends_on_retired:{unit.id}")

    def _apply_flag(self, d: MaintenanceDecision) -> None:
        self._add_flag(d.unit_id, (d.patch or {}).get("flag", "review"), d.reason)

    def _add_flag(self, unit_id: str, flag: str, reason: str) -> None:
        unit = self.store.get_unit(unit_id)
        if unit is not None and flag not in unit.flags:
            self._write(
                unit.model_copy(update={"flags": [*unit.flags, flag]}), "flag", "none", reason
            )

    def _flag_dependents(self, unit_id: str, flag: str) -> None:
        """Units built on a revised or retired unit may carry its error forward."""
        for rel in self.store.relations(unit_id, types=_DEPENDENT_TYPES, direction="in"):
            self._add_flag(rel.src, flag, f"depends on {unit_id}")


def _touched(plan: MaintenancePlan) -> set[str]:
    """Units a planned decision already changes; later stages leave them alone."""
    ids = {d.unit_id for d in plan.decisions} | {d.target_id for d in plan.decisions if d.target_id}
    for d in plan.decisions:
        if d.operation == "consolidate_region":
            ids |= set((d.patch or {})["region"]["unit_ids"])
    return ids


class _Symptoms:
    """Which admitted units are keyed to each error symptom; read once per sweep, on demand."""

    def __init__(self, store: GraphStore) -> None:
        self.store = store
        self._by_symptom: dict[str, set[str]] | None = None

    def _index(self) -> dict[str, set[str]]:
        if self._by_symptom is None:
            by_symptom: dict[str, set[str]] = {}
            for u in self.store.list_units(status="admitted"):
                for key in self.store.keys(u.id):
                    if key.kind == "symptom":
                        by_symptom.setdefault(_normal(key.text), set()).add(u.id)
            self._by_symptom = by_symptom
        return self._by_symptom

    def sole_cover(self, unit_id: str) -> str | None:
        by_symptom = self._index()
        for key in self.store.keys(unit_id):
            if key.kind == "symptom" and by_symptom.get(_normal(key.text)) == {unit_id}:
                return key.text
        return None

    def drop(self, unit_id: str) -> None:
        """The unit is about to retire: it no longer covers anything."""
        for units in self._index().values():
            units.discard(unit_id)


def _normal(text: str) -> str:
    return " ".join(text.lower().split())


def _absorb(target: ExperienceUnit, source: ExperienceUnit) -> ExperienceUnit:
    """Add the source's new evidence to the target; each newly cited trajectory counts once."""
    seen = {(e.trajectory_id, e.step_span, e.role) for e in target.evidence}
    new = [e for e in source.evidence if (e.trajectory_id, e.step_span, e.role) not in seen]
    known = {e.trajectory_id for e in target.evidence}
    fresh = {e.trajectory_id for e in new if e.role == "supports"} - known
    reliability = target.reliability.model_copy(
        update={"alpha": target.reliability.alpha + len(fresh)}
    )
    carried = [i for i in [source.id, *source.lineage] if i not in target.lineage]
    producers = sorted({*target.producers, *source.producers})
    return target.model_copy(
        update={
            "evidence": [*target.evidence, *new],
            "reliability": reliability,
            "lineage": [*target.lineage, *carried],
            "producers": producers,
            # Experience found in two projects is no longer one project's: it becomes general.
            "project": target.project if target.project == source.project else None,
        }
    )


def _promoted(target: ExperienceUnit, source: ExperienceUnit) -> str:
    """The history note for a merge across projects."""
    if target.project == source.project:
        return ""
    return "; promoted to general: merged across projects"


def _precedent_of(unit: ExperienceUnit) -> str | None:
    return unit.guidance.trajectory_id if isinstance(unit.guidance, Precedent) else None


def _refined(unit: ExperienceUnit, patch: dict[str, Any]) -> ExperienceUnit:
    """The unit with narrowed conditions or revised guidance and the contradicting evidence."""
    items = list(unit.conditions.items) + [Condition(**c) for c in patch.get("add_conditions", [])]
    guidance = unit.guidance
    if patch.get("revised_text") and isinstance(guidance, Lesson):
        # The analysis and decision_guide are kept unless the revision replaces them too.
        guidance = guidance.model_copy(
            update={
                "text": patch["revised_text"],
                "analysis": patch.get("revised_analysis") or guidance.analysis,
                "decision_guide": (
                    patch.get("revised_decision_guide")
                    or patch.get("revised_reasoning")
                    or guidance.decision_guide
                ),
            }
        )
    elif isinstance(guidance, Procedure) and (
        patch.get("revised_steps") or patch.get("revised_text")
    ):
        guidance = guidance.model_copy(
            update={
                "steps": patch.get("revised_steps") or guidance.steps,
                "description": patch.get("revised_text") or guidance.description,
                "analysis": patch.get("revised_analysis") or guidance.analysis,
                "decision_guide": (
                    patch.get("revised_decision_guide")
                    or patch.get("revised_reasoning")
                    or guidance.decision_guide
                ),
            }
        )
    title = unit.title
    if guidance is not unit.guidance:
        title = " ".join((patch.get("revised_title") or "").split()) or (
            # A title read off the old text follows the new one; a written one is kept.
            default_title(guidance) if title == default_title(unit.guidance) else title
        )
    return unit.model_copy(
        update={
            "title": title,
            "guidance": guidance,
            "conditions": Conditions(when=patch.get("when") or unit.conditions.when, items=items),
            "evidence": [*unit.evidence, EvidenceRef(**patch["evidence"])],
            "reliability": unit.reliability.observe(supports=False),
        }
    )


_PUNCT = re.compile(r"[^\w\s]")


def _normalize(text: str) -> str:
    return " ".join(_PUNCT.sub(" ", text.lower()).split())


def _same_conditions(a: ExperienceUnit, b: ExperienceUnit, threshold: float = 0.85) -> bool:
    def items(u: ExperienceUnit) -> set[tuple[str, str, bool]]:
        return {
            (c.kind, c.key or _normalize(c.statement), c.excludes)
            for c in u.conditions.items
        }

    if items(a) != items(b):
        return False
    if _normalize(a.conditions.when) == _normalize(b.conditions.when):
        return True
    return lexical_similarity(a.conditions.when, b.conditions.when) >= threshold


def _unit_vector(values) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    norm = np.linalg.norm(v)
    return v / norm if norm else v


def _from_document(unit: ExperienceUnit) -> bool:
    return (unit.source or "").startswith(("doc:", "skill:"))
