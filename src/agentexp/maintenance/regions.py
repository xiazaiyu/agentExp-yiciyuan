"""Region-level consolidation (survey section 6.2.2).

Pairwise merging keeps unit boundaries: it removes duplicates but leaves complementary
guidance spread over several units. A region is a group of admitted units of one task family,
connected by similarity or structural relations (``similar_to``, ``variant_of``,
``specializes``, ``part_of``), that is large enough, or whose units were refined often
enough, that their common structure is worth stating once.

Regions are only nominated by default. Replacing one is a rewrite of retained experience, so a
proposal from the model must pass checks that do not rely on the model's own account:

- every condition of every original unit has a stated fate (preserved, changed, omitted); a
  condition said to be preserved must appear in the unit it went to, a changed one needs a
  note, and so does an omitted essential one;
- every original unit's evidence goes to at least one new unit, which cites it as derived;
- the new units pass the candidate checks and are no longer than the originals together;
- coverage: on every distinct request where an original was supplied, retrieval and
  selection over the replaced repository supply a new unit;
- with a runner, the replacement does not do confidently worse than the original region on
  those requests (a collection check under the same delivery path).

Applying a replacement admits the new units and retires the originals as one operation, kept
as a region record; ``rollback_region`` undoes it as a whole.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel

from agentexp.formation.base import ConditionOut
from agentexp.formation.checks import check_candidate
from agentexp.llm.base import LLMError, complete_json
from agentexp.maintenance.checks import compare, support_problems
from agentexp.maintenance.policy import CheckTask, MaintenanceDecision, MaintenancePlan
from agentexp.model import (
    CheckLevel,
    Conditions,
    EvidenceRef,
    ExperienceUnit,
    Lesson,
    Procedure,
    Relation,
    RelationType,
    Reliability,
    utcnow,
)
from agentexp.organization import index_unit, link_provenance, link_similar, link_variants
from agentexp.utilization.adaptation import SituatedGuidance
from agentexp.utilization.context import Context

if TYPE_CHECKING:
    from agentexp.maintenance.maintainer import Maintainer

REGION_TYPES: list[RelationType] = ["similar_to", "variant_of", "specializes", "part_of"]


class Region(BaseModel):
    id: str
    unit_ids: list[str]
    task_family: str | None = None
    reason: str = ""

    @classmethod
    def of(cls, unit_ids: list[str], task_family: str | None, reason: str) -> Region:
        ids = sorted(unit_ids)
        digest = hashlib.sha256(",".join(ids).encode()).hexdigest()[:10]
        return cls(id=f"region_{digest}", unit_ids=ids, task_family=task_family, reason=reason)


class ConditionFate(BaseModel):
    source: str
    """The original unit the condition belonged to."""
    statement: str
    fate: Literal["preserved", "changed", "omitted"]
    into: int | None = None
    """Index of the new unit that carries it."""
    note: str = ""


class _NewUnit(BaseModel):
    form: Literal["lesson", "procedure"] = "lesson"
    title: str = ""
    name: str = ""
    text: str = ""
    steps: list[str] = []
    params: dict[str, str] = {}
    preconditions: list[str] = []
    termination: str | None = None
    analysis: str = ""
    decision_guide: str = ""
    when: str
    conditions: list[ConditionOut] = []


class _RegionOut(BaseModel):
    units: list[_NewUnit]
    conditions: list[ConditionFate] = []
    sources: dict[str, list[int]] = {}


class RegionProposal(BaseModel):
    region: Region
    units: list[ExperienceUnit]
    conditions: list[ConditionFate]
    sources: dict[str, list[int]]
    covered: list[str]
    check_level: CheckLevel
    check: str


_PROMPT = """These experience units of one task family overlap. Restate them as fewer units:
usually one unit with the shared guidance, plus a unit for each exception or recovery that does
not hold in general. Keep every prerequisite, parameter, and recovery step that changes what
the agent does; do not drop a case because it is rare. Where the originals explain why
(analysis) or how to decide (decision_guide), carry that explanation into the new unit, merged and
without repetition; do not add explanation the originals do not give.

Units:
{units}

{help}

{title_help}

Return JSON with:
- "units": the new units, each {{"form": "lesson" | "procedure", "title", "text" (directive for a
  lesson, or description for a procedure), "name", "steps", "params", "preconditions",
  "termination", "analysis", "decision_guide", "when", "conditions":
  [{{"kind", "statement", "essential", "key", "excludes"}}]}}; keep procedures as procedures
  (with steps, params, preconditions, and termination) rather than flattening them into lessons;
- "conditions": for EVERY condition of EVERY original unit, {{"source": unit id, "statement":
  the original statement, "fate": "preserved" | "changed" | "omitted", "into": index of the
  new unit or null, "note": why, required unless preserved}};
- "sources": for every original unit id, the indexes of the new units that carry its
  guidance."""


def find_regions(
    m: Maintainer, touched: set[str], near_duplicates: Callable[[str, str], bool]
) -> list[Region]:
    p = m.policy
    units = {
        u.id: u
        for u in m.store.list_units(status="admitted")
        if u.id not in touched and not (u.origin == "human_authored" and p.protect_authored)
    }
    seen: set[str] = set()
    regions: list[Region] = []
    for start in sorted(units):
        if start in seen:
            continue
        component, frontier = {start}, [start]
        while frontier:
            current = frontier.pop()
            for rel in m.store.relations(current, types=REGION_TYPES, direction="both"):
                other = rel.dst if rel.src == current else rel.src
                if other in units and other not in component:
                    component.add(other)
                    frontier.append(other)
        seen |= component
        by_family: dict[str | None, list[str]] = {}
        for uid in component:
            by_family.setdefault(units[uid].task_family, []).append(uid)
        for family, ids in by_family.items():
            if len(ids) < 2:
                continue
            refined = [i for i in ids if _refinements(m, i) >= p.region_refinements]
            if len(ids) < p.region_min_units and not refined:
                continue
            if all(near_duplicates(a, b) for i, a in enumerate(ids) for b in ids[i + 1 :]):
                continue  # pairwise merging handles exact overlap
            reason = (
                f"{len(ids)} related units"
                + (f"; refined repeatedly: {', '.join(sorted(refined))}" if refined else "")
            )
            regions.append(Region.of(ids, family, reason))
    return regions


def _refinements(m: Maintainer, unit_id: str) -> int:
    return sum(1 for h in m.store.history(unit_id) if h.operation == "refine")


def nominate(m: Maintainer, plan: MaintenancePlan, region: Region, why: str = "") -> None:
    flag = f"review:region:{region.id}"
    for uid in region.unit_ids:
        unit = m.store.get_unit(uid)
        if unit is not None and flag not in unit.flags:
            plan.decisions.append(
                MaintenanceDecision(
                    operation="flag",
                    unit_id=uid,
                    reason=f"region {region.id}: {region.reason}" + (f"; {why}" if why else ""),
                    patch={"flag": flag},
                )
            )


def decision(proposal: RegionProposal) -> MaintenanceDecision:
    return MaintenanceDecision(
        operation="consolidate_region",
        unit_id=proposal.region.unit_ids[0],
        check_level=proposal.check_level,
        reason=f"region {proposal.region.id}: {proposal.check}",
        patch=proposal.model_dump(mode="json"),
    )


def propose(m: Maintainer, region: Region) -> tuple[RegionProposal | None, str]:
    """A checked replacement for the region, or ``None`` and why there is none."""
    if m.llm is None:
        return None, "no model to propose a replacement"
    found = [m.store.get_unit(i) for i in region.unit_ids]
    originals = [u for u in found if u is not None and u.status == "admitted"]
    if len(originals) != len(found):
        return None, "region is no longer all admitted"
    from agentexp.formation.base import CONDITION_KEY_HELP, TITLE_HELP, language_help

    prompt = _PROMPT.format(
        units=_render(originals), help=CONDITION_KEY_HELP, title_help=TITLE_HELP
    )
    try:
        out = complete_json(
            m.llm,
            f"{prompt}\n\n{language_help(m.language)}",
            _RegionOut,
        )
    except LLMError:
        out = None
    if out is None or not out.units:
        return None, "the model gave no usable replacement"
    problem = _check_mapping(originals, out)
    if problem:
        return None, problem
    units = _build(m, region, originals, out)
    for unit in units:
        trajectories = {
            e.trajectory_id: t
            for e in unit.evidence
            if (t := m.store.get_trajectory(e.trajectory_id)) is not None
        }
        problems = check_candidate(unit, trajectories) + support_problems(m.store, unit)
        if problems:
            return None, "; ".join(problems)
    if sum(len(u.guidance_text()) for u in units) > sum(
        len(u.guidance_text()) for u in originals
    ):
        return None, "the replacement is longer than the units it replaces"
    tasks = _uses(m, region)
    if not tasks:
        return None, "no recorded use of the region to check coverage against"
    before = {_key(t): m._consult(t) for t in tasks}
    after, missed = _trial(m, region, units, tasks)
    if missed:
        return None, f"coverage: no new unit supplied for {'; '.join(missed[:3])}"
    level: CheckLevel = "support"
    check = f"covers all {len(tasks)} recorded requests"
    if m.runner is not None:
        result = compare(
            "collection",
            m.runner,
            tasks,
            lambda t: after[_key(t)],
            lambda t: before[_key(t)],
            repeats=m.policy.check_repeats,
        )
        _, upper = result.bounds(m.policy.confidence_z)
        described = result.describe().replace("with,", "replacement,").replace(
            "without", "original"
        )
        if result.n and upper < 0:
            return None, f"{described}: worse than the original region"
        if result.n:
            level, check = "collection", f"{check}; {described}"
    return (
        RegionProposal(
            region=region,
            units=units,
            conditions=out.conditions,
            sources=out.sources,
            covered=[t.task for t in tasks],
            check_level=level,
            check=check,
        ),
        check,
    )


def _render(units: list[ExperienceUnit]) -> str:
    lines = []
    for u in units:
        conditions = "; ".join(
            f"{c.describe()}{' (essential)' if c.essential else ''}" for c in u.conditions.items
        )
        lines.append(
            f"- id {u.id}\n  guidance: {u.guidance_text()}\n  when: {u.conditions.when}\n"
            f"  conditions: {conditions or '-'}"
        )
    return "\n".join(lines)


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def _check_mapping(originals: list[ExperienceUnit], out: _RegionOut) -> str | None:
    """The fate of every original condition is stated, and checked against the new units
    rather than taken from the model's account."""
    fates = {(f.source, _norm(f.statement)): f for f in out.conditions}
    n = len(out.units)
    for u in originals:
        for c in u.conditions.items:
            fate = fates.get((u.id, _norm(c.statement)))
            if fate is None:
                return f"no stated fate for condition {c.statement!r} of {u.id}"
            if fate.fate == "omitted":
                if c.essential and not fate.note.strip():
                    return f"essential condition {c.statement!r} omitted without a reason"
                continue
            if fate.into is None or not 0 <= fate.into < n:
                return f"condition {c.statement!r} goes to no new unit"
            if fate.fate == "changed" and not fate.note.strip():
                return f"condition {c.statement!r} changed without a note"
            if fate.fate == "preserved":
                target = out.units[fate.into]
                kept = {_norm(x.statement) for x in target.conditions} | {
                    x.key for x in target.conditions if x.key
                }
                if _norm(c.statement) not in kept and (c.key is None or c.key not in kept):
                    return f"condition {c.statement!r} said to be preserved but absent"
        indexes = out.sources.get(u.id) or []
        if not indexes or any(not 0 <= i < n for i in indexes):
            return f"the guidance of {u.id} goes to no new unit"
    return None


def _common_project(units: list[ExperienceUnit]) -> str | None:
    projects = {u.project for u in units}
    return projects.pop() if len(projects) == 1 else None


def _build(
    m: Maintainer, region: Region, originals: list[ExperienceUnit], out: _RegionOut
) -> list[ExperienceUnit]:
    units = []
    for index, new in enumerate(out.units):
        sources = [u for u in originals if index in out.sources.get(u.id, [])]
        evidence: list[EvidenceRef] = []
        seen = set()
        for u in sources:
            for e in u.evidence:
                if e.role != "supports" or (e.trajectory_id, e.step_span) in seen:
                    continue
                seen.add((e.trajectory_id, e.step_span))
                evidence.append(e.model_copy(update={"derived": True}))
        trajectories = {e.trajectory_id for e in evidence}
        lineage = [i for u in sources for i in (u.id, *u.lineage)]
        if new.form == "procedure" or new.steps:
            carrier: Lesson | Procedure = Procedure(
                name=new.name or new.title or "consolidated_procedure",
                description=new.text,
                steps=new.steps,
                params=new.params,
                preconditions=new.preconditions,
                termination=new.termination,
                analysis=new.analysis,
                decision_guide=new.decision_guide,
            )
        else:
            carrier = Lesson(
                text=new.text, analysis=new.analysis, decision_guide=new.decision_guide
            )
        units.append(
            ExperienceUnit(
                title=new.title,
                guidance=carrier,
                conditions=Conditions(
                    when=new.when, items=[c.to_condition() for c in new.conditions]
                ),
                evidence=evidence,
                reliability=Reliability(alpha=1.0 + len(trajectories)),
                formed_by="region_consolidation",
                task_family=region.task_family,
                # One project's units stay in it; units of several projects yield general ones.
                project=_common_project(sources or originals),
                lineage=list(dict.fromkeys(lineage)),
                producers=sorted({p for u in sources for p in u.producers}),
                mechanism_id=m.store.mechanism_id,
            )
        )
    return units


def _key(t: CheckTask) -> tuple:
    return (t.task, t.context.executor)


def _uses(m: Maintainer, region: Region) -> list[CheckTask]:
    """Distinct recent requests on which a unit of the region was supplied."""
    members = set(region.unit_ids)
    tasks: dict[tuple, CheckTask] = {}
    for event in reversed(m.store.list_usage()):
        if members & set(event.supplied):
            t = CheckTask(event.task, Context(executor=event.executor))
            tasks.setdefault(_key(t), t)
        if len(tasks) >= m.policy.region_max_tasks:
            break
    return list(tasks.values())


class _Trial(Exception):
    pass


def _trial(
    m: Maintainer, region: Region, units: list[ExperienceUnit], tasks: list[CheckTask]
) -> tuple[dict[tuple, SituatedGuidance], list[str]]:
    """Consult the repository with the replacement in place, then roll it back."""
    new_ids = {u.id for u in units}
    try:
        with m.store.transaction():
            for uid in region.unit_ids:
                old = m._unit(uid)
                m.store.put_unit(old.model_copy(update={"status": "retired"}))
                m.store.delete_keys(uid)
            for unit in units:
                admitted = unit.model_copy(update={"status": "admitted"})
                m.store.put_unit(admitted)
                index_unit(m.store, m.embedder, admitted)
            after = {_key(t): m._consult(t) for t in tasks}
            raise _Trial(after)
    except _Trial as trial:
        after = trial.args[0]
    missed = [t.task for t in tasks if not new_ids & set(after[_key(t)].unit_ids())]
    return after, missed


def apply(m: Maintainer, d: MaintenanceDecision) -> None:
    proposal = RegionProposal.model_validate(d.patch)
    region = proposal.region
    reason = f"consolidated region {region.id}"
    new_ids = []
    for unit in proposal.units:
        admitted = unit.model_copy(
            update={
                "status": "admitted",
                "reliability": unit.reliability.model_copy(
                    update={"check_level": proposal.check_level}
                ),
            }
        )
        written = m._write(admitted, "consolidate_region", proposal.check_level, reason)
        index_unit(m.store, m.embedder, written)
        link_provenance(m.store, written)
        link_similar(m.store, written)
        link_variants(m.store, written)
        new_ids.append(written.id)
    for uid in region.unit_ids:
        old = m._unit(uid)
        flag = f"consolidated_into:{region.id}"
        m._write(
            old.model_copy(update={"status": "retired", "flags": [*old.flags, flag]}),
            "consolidate_region",
            proposal.check_level,
            reason,
        )
        m.store.delete_keys(uid)
        for index in proposal.sources.get(uid, []):
            m.store.add_relation(
                Relation(type="specializes", src=uid, dst=new_ids[index], check="declared")
            )
            m.store.add_relation(
                Relation(type="supersedes", src=new_ids[index], dst=uid, check="declared")
            )
    record = {
        "region": region.model_dump(),
        "units": new_ids,
        "conditions": [c.model_dump() for c in proposal.conditions],
        "check": proposal.check,
        "status": "applied",
        "at": utcnow().isoformat(),
        "mechanism_id": m.store.mechanism_id,
    }
    m.store.set_meta(f"region:{region.id}", json.dumps(record))


def get_record(m: Maintainer, region_id: str) -> dict[str, Any] | None:
    raw = m.store.get_meta(f"region:{region_id}")
    return json.loads(raw) if raw else None


def rollback(m: Maintainer, region_id: str, reason: str) -> None:
    """Undo a region replacement as a whole: the new units retire and the originals return,
    as they were, in one transaction."""
    record = get_record(m, region_id)
    if record is None or record["status"] != "applied":
        raise ValueError(f"no applied region {region_id}")
    flag = f"consolidated_into:{region_id}"
    purged = [uid for uid in record["region"]["unit_ids"] if m.store.get_unit(uid) is None]
    if purged:
        raise ValueError(f"cannot restore region {region_id}: purged {', '.join(purged)}")
    with m.store.transaction():
        for uid in record["units"]:
            unit = m.store.get_unit(uid)
            if unit is not None and unit.status == "admitted":
                m._write(
                    unit.model_copy(update={"status": "retired"}), "rollback_region", "none", reason
                )
                m.store.delete_keys(uid)
        for uid in record["region"]["unit_ids"]:
            unit = m._unit(uid)
            restored = unit.model_copy(
                update={"status": "admitted", "flags": [f for f in unit.flags if f != flag]}
            )
            m._reindex(m._write(restored, "rollback_region", "none", reason))
        record |= {"status": "rolled_back", "rolled_back_at": utcnow().isoformat()}
        m.store.set_meta(f"region:{region_id}", json.dumps(record))
