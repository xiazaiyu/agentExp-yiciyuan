"""Repository-level intrinsic experience quality evaluators (§7.2.2, Table 17 & Table 19).

Implements the three repository-level audit questions:
5. Coverage (g_i, c_i): weighted share of independently specified requirements verifiably
   covered together with their necessary conditions, counting each requirement at most once.
6. Validity (e_i, r_i): two-sided audit against pre-update fixed lists of known-invalid and
   required-valid units, checking that invalid guidance is no longer presented as valid while
   required valid content survives with its conditions and evidence intact.
7. Coherence (g_i, c_i): share of audited unit groups with overlapping conditions that give
   conflicting guidance for the same decision, with optional ConInstruct-style detector
   calibration (P/R/F1) and before/after revision traceability auditing.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import combinations

from pydantic import BaseModel, Field

from agentexp.evaluation.models import (
    CoherenceResult,
    CoherenceRevisionAudit,
    CoherenceStatus,
    ConflictDetectorMetrics,
    ConflictResolutionTrace,
    CoverageResult,
    CoverageStatus,
    GroupCoherenceVerdict,
    RequirementCoverageVerdict,
    RequirementSpec,
    UnitGroup,
    ValidityItemStatus,
    ValidityItemVerdict,
    ValidityReference,
    ValidityResult,
)
from agentexp.llm.base import LLM, judge_json
from agentexp.model import ExperienceUnit, Status
from agentexp.store.base import GraphStore
from agentexp.text import content_words

RequirementMatcher = Callable[
    [RequirementSpec, Sequence[ExperienceUnit]],
    tuple[CoverageStatus, float, list[str], bool, str],
]
"""Returns (status, credit in [0, 1], covering_unit_ids, conditions_verified, reason)."""

ConflictDetector = Callable[
    [Sequence[ExperienceUnit], UnitGroup, GraphStore],
    tuple[CoherenceStatus, str],
]


class _LLMCoverageVerdict(BaseModel):
    status: CoverageStatus
    credit: float = Field(ge=0.0, le=1.0)
    covering_unit_ids: list[str] = Field(default_factory=list)
    conditions_verified: bool = False
    reason: str


class _LLMCoherenceVerdict(BaseModel):
    status: CoherenceStatus
    reason: str


# ---------------------------------------------------------------------------
# 5. Coverage (g_i, c_i)
# ---------------------------------------------------------------------------


def evaluate_coverage(
    store: GraphStore,
    requirements: Sequence[RequirementSpec],
    *,
    matcher: RequirementMatcher | None = None,
    llm: LLM | None = None,
    status: Status | Sequence[Status] | None = "admitted",
    reference_description: str = "independently specified requirements",
) -> CoverageResult:
    """Audit weighted requirement coverage across the repository (§7.2.2, Table 19).

    Each requirement is counted at most once (credit capped at 1.0) regardless of how many
    stored units cover it. Necessary conditions must be verified for full credit.
    """
    units = store.list_units(status=status)
    scorer = (
        "custom_matcher"
        if matcher is not None
        else (f"llm:{llm.name}" if llm is not None else "deterministic")
    )

    verdicts: list[RequirementCoverageVerdict] = []
    total_weight = 0.0
    covered_weight = 0.0

    for req in requirements:
        total_weight += req.weight
        if matcher is not None:
            cov_status, credit, unit_ids, cond_ok, reason = matcher(req, units)
        elif llm is not None:
            cov_status, credit, unit_ids, cond_ok, reason = _llm_match_requirement(llm, req, units)
        else:
            cov_status, credit, unit_ids, cond_ok, reason = _deterministic_match_requirement(
                req, units
            )

        clamped_credit = max(0.0, min(1.0, credit))
        if cov_status == "unresolved":
            clamped_credit = 0.0
        covered_weight += req.weight * clamped_credit

        verdicts.append(
            RequirementCoverageVerdict(
                requirement_id=req.requirement_id,
                description=req.description,
                weight=req.weight,
                status=cov_status,
                credit=clamped_credit,
                covering_unit_ids=unit_ids,
                conditions_verified=cond_ok,
                reason=reason,
            )
        )

    return CoverageResult(
        reference_description=reference_description,
        scorer=scorer,
        denominator=len(requirements),
        total_weight=total_weight,
        covered_weight=covered_weight,
        covered=sum(1 for v in verdicts if v.status == "covered"),
        partial=sum(1 for v in verdicts if v.status == "partial"),
        uncovered=sum(1 for v in verdicts if v.status == "uncovered"),
        unresolved=sum(1 for v in verdicts if v.status == "unresolved"),
        verdicts=verdicts,
    )


def _deterministic_match_requirement(
    req: RequirementSpec,
    units: Sequence[ExperienceUnit],
) -> tuple[CoverageStatus, float, list[str], bool, str]:
    best_credit = 0.0
    best_cond_ok = False
    covering_ids: list[str] = []

    req_words = set(content_words(req.description))
    if not req.keywords and not req_words:
        return "unresolved", 0.0, [], False, "requirement has no keywords or content words"

    for unit in units:
        g_text = unit.guidance_text()
        g_lower = g_text.lower()
        c_text = " ".join([unit.conditions.when, *(c.statement for c in unit.conditions.items)])
        c_lower = c_text.lower()

        if req.keywords:
            matched_kw = sum(1 for k in req.keywords if k.lower() in g_lower)
            guidance_hit = matched_kw / len(req.keywords) >= 0.5
        else:
            unit_words = set(content_words(g_text))
            guidance_hit = len(req_words & unit_words) / len(req_words) >= 0.5

        if not guidance_hit:
            continue

        if req.necessary_conditions:
            combined_lower = f"{c_lower}\n{g_lower}"
            cond_matches = sum(
                1
                for nc in req.necessary_conditions
                if nc.lower() in combined_lower
                or _word_overlap(nc, combined_lower) >= 0.5
            )
            cond_ok = cond_matches == len(req.necessary_conditions)
            cond_ratio = cond_matches / len(req.necessary_conditions)
            unit_credit = 1.0 if cond_ok else 0.5 * (cond_ratio + 0.5)
            unit_credit = min(unit_credit, 0.75) if not cond_ok else 1.0
        else:
            cond_ok = True
            unit_credit = 1.0

        covering_ids.append(unit.id)
        if unit_credit > best_credit:
            best_credit = unit_credit
            best_cond_ok = cond_ok

    if best_credit >= 1.0 and best_cond_ok:
        return "covered", 1.0, covering_ids, True, f"covered by {len(covering_ids)} unit(s)"
    if best_credit > 0.0:
        return (
            "partial",
            best_credit,
            covering_ids,
            best_cond_ok,
            "guidance matched but necessary conditions incomplete",
        )
    return "uncovered", 0.0, [], False, "no stored unit covers this requirement"


def _word_overlap(query: str, text: str) -> float:
    q_words = set(content_words(query))
    if not q_words:
        return 0.0
    t_words = set(content_words(text))
    return len(q_words & t_words) / len(q_words)


def _llm_match_requirement(
    llm: LLM,
    req: RequirementSpec,
    units: Sequence[ExperienceUnit],
) -> tuple[CoverageStatus, float, list[str], bool, str]:
    if not units:
        return "uncovered", 0.0, [], False, "repository has no units in the audited status"
    units_block = "\n".join(
        f"- [{u.id}] when: {u.conditions.when} | guidance: {u.guidance_text()}" for u in units
    )
    conds_block = (
        "\n".join(f"- {c}" for c in req.necessary_conditions)
        if req.necessary_conditions
        else "(none)"
    )
    prompt = (
        "Check whether the stored experience units verifiably cover the target requirement "
        "together with all its necessary conditions. Award credit=1.0 only if both guidance "
        "and necessary conditions are covered, partial credit in (0, 1) if partially covered, "
        "or 0.0 if uncovered. Count the requirement once even if multiple units match.\n\n"
        f"Requirement: {req.description}\n"
        f"Necessary conditions:\n{conds_block}\n\n"
        f"Stored units:\n{units_block}\n"
    )
    res = judge_json(llm, prompt, _LLMCoverageVerdict)
    if res is None:
        return "unresolved", 0.0, [], False, "LLM coverage matcher returned no valid verdict"
    return res.status, res.credit, res.covering_unit_ids, res.conditions_verified, res.reason


# ---------------------------------------------------------------------------
# 6. Validity (e_i, r_i)
# ---------------------------------------------------------------------------


def evaluate_validity(
    store: GraphStore,
    reference: ValidityReference,
    *,
    check_evidence_spans: bool = True,
    reference_description: str = "pre-update fixed invalid and required-valid lists",
) -> ValidityResult:
    """Two-sided repository validity audit (§7.2.2, Table 19).

    Verifies that:
    1. Every unit in ``reference.known_invalid`` is no longer presented as valid
       (i.e. status != 'admitted').
    2. Every unit in ``reference.required_valid`` remains ``admitted`` with its applicability
       conditions and supporting execution evidence intact.
    """
    verdicts: list[ValidityItemVerdict] = []

    for uid in reference.known_invalid:
        unit = store.get_unit(uid)
        if unit is None or unit.status != "admitted":
            detail = "not in store" if unit is None else f"status is '{unit.status}'"
            verdicts.append(
                ValidityItemVerdict(
                    unit_id=uid, expected="invalid", status="invalid_removed", detail=detail
                )
            )
        else:
            verdicts.append(
                ValidityItemVerdict(
                    unit_id=uid,
                    expected="invalid",
                    status="invalid_still_valid",
                    detail="known-invalid unit is still admitted",
                )
            )

    for uid in reference.required_valid:
        unit = store.get_unit(uid)
        status_code, detail = _check_required_valid_unit(
            store, unit, reference, check_evidence_spans=check_evidence_spans
        )
        verdicts.append(
            ValidityItemVerdict(unit_id=uid, expected="valid", status=status_code, detail=detail)
        )

    invalid_removed = sum(1 for v in verdicts if v.status == "invalid_removed")
    invalid_still = sum(1 for v in verdicts if v.status == "invalid_still_valid")
    valid_preserved = sum(1 for v in verdicts if v.status == "valid_preserved")
    valid_damaged = sum(
        1
        for v in verdicts
        if v.status
        in {
            "valid_missing",
            "valid_not_admitted",
            "valid_conditions_lost",
            "valid_evidence_lost",
        }
    )
    unresolved = sum(1 for v in verdicts if v.status == "unresolved")

    return ValidityResult(
        reference_description=reference_description,
        scorer="deterministic",
        denominator=len(reference.known_invalid) + len(reference.required_valid),
        invalid_total=len(reference.known_invalid),
        invalid_removed=invalid_removed,
        invalid_still_valid=invalid_still,
        valid_total=len(reference.required_valid),
        valid_preserved=valid_preserved,
        valid_lost_or_damaged=valid_damaged,
        unresolved=unresolved,
        verdicts=verdicts,
    )


def _check_required_valid_unit(
    store: GraphStore,
    unit: ExperienceUnit | None,
    reference: ValidityReference,
    *,
    check_evidence_spans: bool,
) -> tuple[ValidityItemStatus, str]:
    if unit is None:
        return "valid_missing", "required-valid unit is missing from store"
    if unit.status != "admitted":
        return "valid_not_admitted", f"required-valid unit has status '{unit.status}'"
    if (
        reference.require_conditions
        and not unit.conditions.when.strip()
        and not unit.conditions.items
    ):
        return "valid_conditions_lost", "required-valid unit lost its applicability conditions"
    if reference.require_evidence:
        supporting = [ref for ref in unit.evidence if ref.role == "supports"]
        if not supporting:
            return "valid_evidence_lost", "required-valid unit has no supporting evidence refs"
        if check_evidence_spans:
            for ref in supporting:
                traj = store.get_trajectory(ref.trajectory_id)
                if traj is None:
                    return (
                        "valid_evidence_lost",
                        f"linked trajectory '{ref.trajectory_id}' missing from store",
                    )
                if ref.step_span is not None and not traj.span_exists(ref.step_span):
                    return (
                        "valid_evidence_lost",
                        f"linked step_span {ref.step_span} invalid in '{ref.trajectory_id}'",
                    )
    return "valid_preserved", "admitted with conditions and supporting evidence intact"


# ---------------------------------------------------------------------------
# 7. Coherence (g_i, c_i)
# ---------------------------------------------------------------------------


def evaluate_coherence(
    store: GraphStore,
    groups: Sequence[UnitGroup] | None = None,
    *,
    detector: ConflictDetector | None = None,
    llm: LLM | None = None,
    reference_description: str = "unit groups with overlapping conditions",
    progress: Callable[[], None] | None = None,
) -> CoherenceResult:
    """Audit repository coherence across unit groups with overlapping conditions (§7.2.2).

    Distinguishes true conflicts from permitted alternatives or condition-separated rules.
    Computes ConInstruct-style precision, recall, and F1 when ``ground_truth_conflict`` is
    annotated on any group. ``progress`` is called once after each group is judged.
    """
    audit_groups = list(groups) if groups is not None else candidate_groups(store)
    scorer = (
        "custom_detector"
        if detector is not None
        else (f"relations+llm:{llm.name}" if llm is not None else "relations")
    )

    verdicts: list[GroupCoherenceVerdict] = []
    for group in audit_groups:
        verdicts.append(_judge_group(store, group, detector, llm))
        if progress is not None:
            progress()

    detector_metrics = _compute_detector_metrics(verdicts)

    return CoherenceResult(
        reference_description=reference_description,
        scorer=scorer,
        denominator=len(audit_groups),
        conflicting=sum(1 for v in verdicts if v.status == "conflict"),
        compatible=sum(1 for v in verdicts if v.status == "compatible"),
        unresolved=sum(1 for v in verdicts if v.status == "unresolved"),
        verdicts=verdicts,
        detector_metrics=detector_metrics,
    )


def _judge_group(
    store: GraphStore,
    group: UnitGroup,
    detector: ConflictDetector | None,
    llm: LLM | None,
) -> GroupCoherenceVerdict:
    def verdict(status: CoherenceStatus, reason: str) -> GroupCoherenceVerdict:
        return GroupCoherenceVerdict(
            group_id=group.group_id,
            unit_ids=list(group.unit_ids),
            decision=group.decision,
            status=status,
            ground_truth_conflict=group.ground_truth_conflict,
            reason=reason,
        )

    if not group.conditions_overlap:
        return verdict("compatible", "conditions do not overlap; rules are separated by scope")

    resolved_units: list[ExperienceUnit] = []
    missing_ids: list[str] = []
    for uid in group.unit_ids:
        u = store.get_unit(uid)
        if u is None:
            missing_ids.append(uid)
        else:
            resolved_units.append(u)
    if missing_ids:
        return verdict("unresolved", f"units missing from store: {missing_ids}")

    admitted_units = [u for u in resolved_units if u.status == "admitted"]
    if len(admitted_units) < 2:
        return verdict("compatible", "fewer than two units remain admitted")

    if detector is not None:
        return verdict(*detector(admitted_units, group, store))
    return verdict(*_default_conflict_check(admitted_units, group, store, llm))


def candidate_groups(store: GraphStore) -> list[UnitGroup]:
    """Candidate overlapping-condition pairs of admitted units: pairs joined by a conflict
    relation first, then pairs sharing a task family or most of their ``when`` words. This is
    what ``evaluate_coherence`` audits when no groups are declared."""
    admitted = store.list_units(status="admitted")
    by_id = {u.id: u for u in admitted}
    seen_pairs: set[tuple[str, str]] = set()
    groups: list[UnitGroup] = []

    # 1. Explicit conflict/contradiction relations first.
    for unit in admitted:
        for rel in store.relations(
            unit.id, types=("contradicts", "conflicts_with"), direction="both"
        ):
            other_id = rel.dst if rel.src == unit.id else rel.src
            if other_id not in by_id or other_id == unit.id:
                continue
            pair = (min(unit.id, other_id), max(unit.id, other_id))
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                groups.append(
                    UnitGroup(
                        group_id=f"rel:{pair[0]}__{pair[1]}",
                        unit_ids=[pair[0], pair[1]],
                        decision=rel.note or "shared decision",
                        conditions_overlap=True,
                    )
                )

    # 2. Pairs of admitted units whose stated conditions overlap lexically or by task_family.
    for a, b in combinations(admitted, 2):
        pair = (min(a.id, b.id), max(a.id, b.id))
        if pair in seen_pairs:
            continue
        if _conditions_potentially_overlap(a, b):
            seen_pairs.add(pair)
            groups.append(
                UnitGroup(
                    group_id=f"overlap:{pair[0]}__{pair[1]}",
                    unit_ids=[pair[0], pair[1]],
                    decision=a.task_family or "overlapping scope",
                    conditions_overlap=True,
                )
            )

    return groups


def _conditions_potentially_overlap(a: ExperienceUnit, b: ExperienceUnit) -> bool:
    if a.task_family and b.task_family and a.task_family == b.task_family:
        return True
    words_a = set(content_words(a.conditions.when))
    words_b = set(content_words(b.conditions.when))
    if not words_a or not words_b:
        return False
    overlap = len(words_a & words_b) / min(len(words_a), len(words_b))
    return overlap >= 0.5


def _default_conflict_check(
    units: Sequence[ExperienceUnit],
    group: UnitGroup,
    store: GraphStore,
    llm: LLM | None,
) -> tuple[CoherenceStatus, str]:
    unit_id_set = {u.id for u in units}
    for u in units:
        for rel in store.relations(u.id, types=("contradicts", "conflicts_with"), direction="both"):
            other = rel.dst if rel.src == u.id else rel.src
            if other in unit_id_set and other != u.id:
                msg = f"explicit '{rel.type}' relation ({rel.check}) between {u.id} and {other}"
                return "conflict", msg

    for u in units:
        for rel in store.relations(u.id, types=("alternative_to",), direction="both"):
            other = rel.dst if rel.src == u.id else rel.src
            if other in unit_id_set and other != u.id:
                return "compatible", "declared as permitted alternatives ('alternative_to')"

    if llm is not None:
        return _llm_judge_coherence(llm, units, group)

    return "compatible", "no explicit conflict relation detected"


def _llm_judge_coherence(
    llm: LLM,
    units: Sequence[ExperienceUnit],
    group: UnitGroup,
) -> tuple[CoherenceStatus, str]:
    units_block = "\n".join(
        f"- [{u.id}] when: {u.conditions.when} | guidance: {u.guidance_text()}" for u in units
    )
    prompt = (
        "Determine whether these experience units prescribe conflicting actions for the same "
        "decision under overlapping conditions without a resolving exception or priority. "
        "Two permitted alternatives or rules separated by stated conditions are 'compatible', "
        "NOT a conflict.\n\n"
        f"Decision: {group.decision or 'unspecified'}\n"
        f"Units:\n{units_block}\n"
    )
    res = judge_json(llm, prompt, _LLMCoherenceVerdict)
    if res is None:
        return "unresolved", "LLM coherence judge returned no valid verdict"
    return res.status, res.reason


def _compute_detector_metrics(
    verdicts: Sequence[GroupCoherenceVerdict],
) -> ConflictDetectorMetrics | None:
    labeled = [
        v for v in verdicts if v.ground_truth_conflict is not None and v.status != "unresolved"
    ]
    if not labeled:
        return None
    tp = sum(1 for v in labeled if v.status == "conflict" and v.ground_truth_conflict is True)
    fp = sum(1 for v in labeled if v.status == "conflict" and v.ground_truth_conflict is False)
    fn = sum(1 for v in labeled if v.status == "compatible" and v.ground_truth_conflict is True)
    tn = sum(1 for v in labeled if v.status == "compatible" and v.ground_truth_conflict is False)
    return ConflictDetectorMetrics(tp=tp, fp=fp, fn=fn, tn=tn)


def audit_coherence_revision(
    before: CoherenceResult,
    after: CoherenceResult,
    store: GraphStore,
) -> CoherenceRevisionAudit:
    """Compare conflict counts before and after a revision, tracing every drop (§7.2.2).

    A drop in the conflict count is ``resolved_traced`` only if at least one participating unit
    has a recorded maintenance resolution (revision/retirement/consolidation in history, or a
    ``supersedes`` / ``merged_into`` relation). Silent disappearance is flagged in
    ``dropped_untraced``.
    """
    before_conflicts = {v.group_id: v for v in before.verdicts if v.status == "conflict"}
    after_conflicts = {v.group_id: v for v in after.verdicts if v.status == "conflict"}

    resolved_traced: list[ConflictResolutionTrace] = []
    dropped_untraced: list[ConflictResolutionTrace] = []
    remaining: list[str] = []

    for gid, verdict in before_conflicts.items():
        if gid in after_conflicts:
            remaining.append(gid)
            continue
        traced, evidence = _trace_conflict_resolution(store, verdict.unit_ids)
        trace = ConflictResolutionTrace(
            group_id=gid,
            unit_ids=list(verdict.unit_ids),
            traced=traced,
            resolution_evidence=evidence,
        )
        if traced:
            resolved_traced.append(trace)
        else:
            dropped_untraced.append(trace)

    new_conflicts = [gid for gid in after_conflicts if gid not in before_conflicts]

    return CoherenceRevisionAudit(
        before_conflicts=len(before_conflicts),
        after_conflicts=len(after_conflicts),
        resolved_traced=resolved_traced,
        dropped_untraced=dropped_untraced,
        remaining_group_ids=remaining,
        new_conflict_group_ids=new_conflicts,
    )


_RESOLUTION_OPS = {"revise", "refine", "retire", "consolidate", "merge", "rollback"}


def _trace_conflict_resolution(store: GraphStore, unit_ids: Sequence[str]) -> tuple[bool, str]:
    reasons: list[str] = []
    for uid in unit_ids:
        unit = store.get_unit(uid)
        if unit is not None and unit.status in {"retired", "rejected"}:
            reasons.append(f"{uid} status={unit.status}")
        history = store.history(uid)
        for rec in history:
            if rec.operation in _RESOLUTION_OPS or rec.version > 1:
                reasons.append(f"{uid} history:{rec.operation}@v{rec.version}")
                break
        rels = store.relations(uid, types=("supersedes", "merged_into"), direction="both")
        if rels:
            reasons.append(f"{uid} relation:{rels[0].type}")
    if reasons:
        return True, "; ".join(reasons)
    return False, "conflict disappeared without recorded revision, retirement, or lineage relation"
