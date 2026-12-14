"""Unit-level intrinsic experience quality evaluators (§7.2.1, Table 17 & Table 19).

Implements the four unit-level audit questions:
1. Correctness (g_i): per-claim verification against task requirements / reference outputs /
   action models, counting failures only when prerequisites held and guidance was followed.
2. Evidential support (e_i): claim-by-claim check against linked source trajectories,
   stratified into observations vs. inferred explanations/guidance.
3. Actionability (g_i): coverage of pre-declared required decisions using the unit's guidance
   plus permitted supporting sources, with optional ACES-style rubric scoring.
4. Applicability (c_i): over-inclusion and under-inclusion on independently labeled (and
   optionally paired) contexts, reporting unresolved and unlabeled cases separately.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field

from agentexp.evaluation.models import (
    ActionabilityResult,
    ActionabilitySpec,
    ActionModelIssue,
    ApplicabilityResult,
    AuditedClaim,
    ClaimCorrectnessVerdict,
    ClaimSupportVerdict,
    ContextApplicabilityVerdict,
    CorrectnessClaimSpec,
    CorrectnessResult,
    CorrectnessVerdictKind,
    DecisionStatus,
    DecisionVerdict,
    EvidentialSupportResult,
    LabeledContext,
    RequiredDecision,
    RubricCriterionScore,
    ScopeDecision,
    SupportBreakdown,
    SupportStatus,
)
from agentexp.llm.base import LLM, judge_json
from agentexp.model import ExperienceUnit
from agentexp.store.base import GraphStore
from agentexp.text import content_words
from agentexp.utilization.selection import ApplicabilityChecker

ClaimRunner = Callable[[ExperienceUnit, Any], Any]
SupportVerifier = Callable[
    [AuditedClaim, ExperienceUnit, list[tuple[str, str]]], tuple[SupportStatus, str]
]
DecisionChecker = Callable[
    [RequiredDecision, ExperienceUnit, ActionabilitySpec], tuple[DecisionStatus, str | None, str]
]
RubricScorer = Callable[[ExperienceUnit, ActionabilitySpec], list[RubricCriterionScore]]
ScopeJudge = Callable[[ExperienceUnit, LabeledContext], tuple[ScopeDecision, str]]


# ---------------------------------------------------------------------------
# Internal schemas for fixed-prompt LLM evaluation (§7.1 scorer consistency)
# ---------------------------------------------------------------------------


class _LLMCorrectnessVerdict(BaseModel):
    status: Literal["passed", "failed", "unresolved"]
    reason: str


class _LLMSupportVerdict(BaseModel):
    status: SupportStatus
    reason: str


class _LLMDecisionVerdict(BaseModel):
    status: DecisionStatus
    source: str | None = None
    reason: str


class _LLMAcesItem(BaseModel):
    criterion: str
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    reason: str


class _LLMAcesRubric(BaseModel):
    items: list[_LLMAcesItem]


class _LLMScopeVerdict(BaseModel):
    decision: ScopeDecision
    reason: str


# ---------------------------------------------------------------------------
# 1. Correctness (g_i)
# ---------------------------------------------------------------------------


def evaluate_correctness(
    unit: ExperienceUnit,
    claims: Sequence[CorrectnessClaimSpec],
    *,
    runner: ClaimRunner | None = None,
    llm: LLM | None = None,
    reference_description: str = "independent claim tests",
) -> CorrectnessResult:
    """Audit unit-level correctness (§7.2.1), counting results *per audited claim*.

    A test failure counts against a claim only when ``prerequisites_held`` and
    ``guidance_followed`` are both True.
    """
    verdicts: list[ClaimCorrectnessVerdict] = []
    scorer = f"llm:{llm.name}" if (llm is not None and runner is None) else "deterministic"

    for claim in claims:
        if not claim.tests:
            if llm is not None:
                verdict = _llm_judge_claim_correctness(llm, unit, claim, reference_description)
                verdicts.append(verdict)
            else:
                verdicts.append(
                    ClaimCorrectnessVerdict(
                        claim_id=claim.claim_id,
                        text=claim.text,
                        status="untested",
                        reason="no tests provided for claim",
                    )
                )
            continue

        applicable = 0
        passed = 0
        failed = 0
        unresolved_tests = 0
        issues: list[ActionModelIssue] = []
        notes: list[str] = []

        for test in claim.tests:
            if not test.prerequisites_held or not test.guidance_followed:
                # Per §7.2.1: a failure does not refute a claim unless prerequisites held and
                # guidance was followed.
                continue
            applicable += 1
            if test.action_issue != "none":
                failed += 1
                issues.append(test.action_issue)
                notes.append(f"{test.case_id}: {test.action_issue}")
                continue

            actual = runner(unit, test.input_data) if runner is not None else test.observed_output
            if test.verifier is not None:
                ok = bool(test.verifier(actual))
            elif test.expected_output is not None:
                if actual is None:
                    unresolved_tests += 1
                    notes.append(f"{test.case_id}: no observed output")
                    continue
                ok = actual == test.expected_output
            else:
                unresolved_tests += 1
                notes.append(f"{test.case_id}: no verifier or expected output")
                continue

            if ok:
                passed += 1
            else:
                failed += 1
                issues.append("invalid_output")
                notes.append(f"{test.case_id}: output contradicted reference")

        status: CorrectnessVerdictKind
        if applicable == 0:
            status = "unresolved"
            reason = "no test had prerequisites held and guidance followed"
        elif failed > 0:
            status = "failed"
            reason = "; ".join(notes)
        elif unresolved_tests > 0:
            status = "unresolved"
            reason = "; ".join(notes)
        else:
            status = "passed"
            reason = f"all {passed}/{applicable} applicable tests passed"

        verdicts.append(
            ClaimCorrectnessVerdict(
                claim_id=claim.claim_id,
                text=claim.text,
                status=status,
                tests_total=len(claim.tests),
                tests_applicable=applicable,
                tests_passed=passed,
                tests_failed=failed,
                action_issues=issues,
                reason=reason,
            )
        )

    return CorrectnessResult(
        unit_id=unit.id,
        reference_description=reference_description,
        scorer=scorer,
        denominator=len(claims),
        passed=sum(1 for v in verdicts if v.status == "passed"),
        failed=sum(1 for v in verdicts if v.status == "failed"),
        unresolved=sum(1 for v in verdicts if v.status == "unresolved"),
        untested=sum(1 for v in verdicts if v.status == "untested"),
        verdicts=verdicts,
    )


def _llm_judge_claim_correctness(
    llm: LLM,
    unit: ExperienceUnit,
    claim: CorrectnessClaimSpec,
    reference_description: str,
) -> ClaimCorrectnessVerdict:
    prompt = (
        "Evaluate whether the following claim from an agent experience unit holds under its "
        "stated applicability conditions against the declared reference. "
        "Return 'unresolved' if the reference does not determine the claim.\n\n"
        f"Reference: {reference_description}\n"
        f"Applicability conditions: {unit.conditions.when}\n"
        f"Unit guidance: {unit.guidance_text()}\n"
        f"Claim to audit: {claim.text}\n"
    )
    res = judge_json(llm, prompt, _LLMCorrectnessVerdict)
    if res is None:
        return ClaimCorrectnessVerdict(
            claim_id=claim.claim_id,
            text=claim.text,
            status="unresolved",
            reason="LLM correctness judge returned no valid verdict",
        )
    return ClaimCorrectnessVerdict(
        claim_id=claim.claim_id,
        text=claim.text,
        status=res.status,
        reason=res.reason,
    )


# ---------------------------------------------------------------------------
# 2. Evidential Support (e_i)
# ---------------------------------------------------------------------------


def evaluate_evidential_support(
    unit: ExperienceUnit,
    claims: Sequence[AuditedClaim],
    store: GraphStore,
    *,
    verifier: SupportVerifier | None = None,
    llm: LLM | None = None,
    reference_description: str = "linked source trajectories",
) -> EvidentialSupportResult:
    """Audit how far the unit's execution evidence e_i supports each claim (§7.2.1, Table 19).

    Reports supported, contradicted, and uncheckable shares separately for ``observation``
    claims and ``inferred`` claims (explanations and provisional guidance).
    """
    evidence_segments: list[tuple[str, str]] = []
    evidence_traj_ids: list[str] = []
    missing_trajectories: list[str] = []
    invalid_spans: list[str] = []

    for ref in unit.evidence:
        traj = store.get_trajectory(ref.trajectory_id)
        if traj is None:
            if ref.trajectory_id not in missing_trajectories:
                missing_trajectories.append(ref.trajectory_id)
            continue
        if ref.step_span is not None and not traj.span_exists(ref.step_span):
            invalid_spans.append(f"{ref.trajectory_id}:{ref.step_span}")
            continue
        evidence_segments.append((ref.role, traj.render(ref.step_span)))
        if ref.trajectory_id not in evidence_traj_ids:
            evidence_traj_ids.append(ref.trajectory_id)

    scorer = (
        "custom_verifier"
        if verifier is not None
        else (f"llm:{llm.name}" if llm is not None else "deterministic")
    )

    verdicts: list[ClaimSupportVerdict] = []
    for claim in claims:
        if verifier is not None:
            status, reason = verifier(claim, unit, evidence_segments)
        elif not evidence_segments:
            status, reason = "uncheckable", "no valid linked trajectory segments in store"
        elif llm is not None:
            status, reason = _llm_judge_support(llm, unit, claim, evidence_segments)
        else:
            status, reason = _deterministic_support_check(claim, evidence_segments)

        verdicts.append(
            ClaimSupportVerdict(
                claim_id=claim.claim_id,
                text=claim.text,
                kind=claim.kind,
                status=status,
                evidence_trajectory_ids=list(evidence_traj_ids),
                reason=reason,
            )
        )

    obs_verdicts = [v for v in verdicts if v.kind == "observation"]
    inf_verdicts = [v for v in verdicts if v.kind == "inferred"]

    return EvidentialSupportResult(
        unit_id=unit.id,
        reference_description=reference_description,
        scorer=scorer,
        denominator=len(claims),
        observations=_build_support_breakdown(obs_verdicts),
        inferred=_build_support_breakdown(inf_verdicts),
        missing_trajectories=missing_trajectories,
        invalid_spans=invalid_spans,
        verdicts=verdicts,
    )


def _build_support_breakdown(verdicts: Sequence[ClaimSupportVerdict]) -> SupportBreakdown:
    return SupportBreakdown(
        total=len(verdicts),
        supported=sum(1 for v in verdicts if v.status == "supported"),
        contradicted=sum(1 for v in verdicts if v.status == "contradicted"),
        uncheckable=sum(1 for v in verdicts if v.status == "uncheckable"),
    )


def _deterministic_support_check(
    claim: AuditedClaim,
    evidence_segments: Sequence[tuple[str, str]],
) -> tuple[SupportStatus, str]:
    supporting_text = "\n".join(text for role, text in evidence_segments if role == "supports")
    contradicting_text = "\n".join(
        text for role, text in evidence_segments if role == "contradicts"
    )

    # Honest-Lying style target-object check when explicit target entities are declared.
    if claim.target_entities:
        sup_lower = supporting_text.lower()
        con_lower = contradicting_text.lower()
        in_sup = [e for e in claim.target_entities if e.lower() in sup_lower]
        in_con = [e for e in claim.target_entities if e.lower() in con_lower]
        if len(in_sup) == len(claim.target_entities) and not in_con:
            return "supported", f"all target entities found in supporting evidence: {in_sup}"
        if in_con and len(in_con) >= len(in_sup):
            return "contradicted", f"target entities appear in contradicting evidence: {in_con}"
        return (
            "uncheckable",
            f"missing target entities in supporting evidence: "
            f"{[e for e in claim.target_entities if e not in in_sup]}",
        )

    claim_words = set(content_words(claim.text))
    if not claim_words:
        return "uncheckable", "claim has no content words to match"

    sup_words = set(content_words(supporting_text))
    con_words = set(content_words(contradicting_text))
    sup_overlap = len(claim_words & sup_words) / len(claim_words)
    con_overlap = len(claim_words & con_words) / len(claim_words)

    if con_overlap >= 0.5 and con_overlap >= sup_overlap:
        return "contradicted", f"lexical overlap with contradicting evidence ({con_overlap:.2f})"
    if sup_overlap >= 0.5:
        return "supported", f"lexical overlap with supporting evidence ({sup_overlap:.2f})"
    return (
        "uncheckable",
        f"insufficient lexical evidence in linked trajectories (support={sup_overlap:.2f})",
    )


def _llm_judge_support(
    llm: LLM,
    unit: ExperienceUnit,
    claim: AuditedClaim,
    evidence_segments: Sequence[tuple[str, str]],
) -> tuple[SupportStatus, str]:
    rendered = "\n\n".join(f"[{role}]\n{seg}" for role, seg in evidence_segments)
    prompt = (
        "Determine whether the linked trajectory segments support, contradict, or cannot check "
        "the audited claim. Do NOT count an untested claim as contradicted; mark it "
        "'uncheckable'.\n\n"
        f"Claim kind: {claim.kind}\n"
        f"Claim: {claim.text}\n"
        f"Unit applicability: {unit.conditions.when}\n\n"
        f"Trajectory evidence:\n{rendered}\n"
    )
    res = judge_json(llm, prompt, _LLMSupportVerdict)
    if res is None:
        return "uncheckable", "LLM support judge returned no valid verdict"
    return res.status, res.reason


# ---------------------------------------------------------------------------
# 3. Actionability (g_i)
# ---------------------------------------------------------------------------

_ACES_CRITERIA = (
    "clarity",
    "documented_inputs_and_outcomes",
    "workflow_completeness",
    "failure_responses",
)


def evaluate_actionability(
    unit: ExperienceUnit,
    spec: ActionabilitySpec,
    *,
    decision_checker: DecisionChecker | None = None,
    rubric_scorer: RubricScorer | None = None,
    llm: LLM | None = None,
    include_aces_rubric: bool = False,
    reference_description: str = "pre-declared required decisions",
) -> ActionabilityResult:
    """Audit whether the unit plus permitted supporting sources answers every required decision.

    Fixes executor, tools, and permitted supporting sources in ``spec`` before inspecting the
    unit (§7.2.1). Optionally computes ACES-style instruction rubric scores.
    """
    scorer = (
        "custom_checker"
        if decision_checker is not None
        else (f"llm:{llm.name}" if llm is not None else "deterministic")
    )

    verdicts: list[DecisionVerdict] = []
    for decision in spec.decisions:
        if decision_checker is not None:
            status, source, reason = decision_checker(decision, unit, spec)
        elif llm is not None:
            status, source, reason = _llm_judge_decision(llm, decision, unit, spec)
        else:
            status, source, reason = _deterministic_decision_check(decision, unit, spec)

        verdicts.append(
            DecisionVerdict(
                decision_id=decision.decision_id,
                description=decision.description,
                status=status,
                source=source,
                reason=reason,
            )
        )

    rubric_scores: list[RubricCriterionScore] = []
    if rubric_scorer is not None:
        rubric_scores = rubric_scorer(unit, spec)
    elif include_aces_rubric and llm is not None:
        rubric_scores = _llm_aces_rubric(llm, unit, spec)

    return ActionabilityResult(
        unit_id=unit.id,
        reference_description=reference_description,
        scorer=scorer,
        executor=spec.executor,
        denominator=len(spec.decisions),
        answered=sum(1 for v in verdicts if v.status == "answered"),
        missing=sum(1 for v in verdicts if v.status == "missing"),
        unresolved=sum(1 for v in verdicts if v.status == "unresolved"),
        verdicts=verdicts,
        rubric_scores=rubric_scores,
    )


def _deterministic_decision_check(
    decision: RequiredDecision,
    unit: ExperienceUnit,
    spec: ActionabilitySpec,
) -> tuple[DecisionStatus, str | None, str]:
    guidance_text = unit.guidance_text()
    guidance_lower = guidance_text.lower()

    if decision.keywords:
        markers = [k.lower() for k in decision.keywords]
        if any(m in guidance_lower for m in markers):
            return "answered", "guidance", "decision markers found in unit guidance"
        for src_name, src_text in spec.permitted_sources.items():
            if any(m in src_text.lower() for m in markers):
                return (
                    "answered",
                    f"permitted_source:{src_name}",
                    f"decision markers found in permitted source '{src_name}'",
                )
        return "missing", None, "none of the declared decision markers found"

    desc_words = set(content_words(decision.description))
    if not desc_words:
        return "unresolved", None, "decision description has no content words"

    if len(desc_words & set(content_words(guidance_text))) / len(desc_words) >= 0.5:
        return "answered", "guidance", "decision addressed in unit guidance"
    for src_name, src_text in spec.permitted_sources.items():
        if len(desc_words & set(content_words(src_text))) / len(desc_words) >= 0.5:
            return (
                "answered",
                f"permitted_source:{src_name}",
                f"decision addressed in permitted source '{src_name}'",
            )
    return "missing", None, "decision not addressed in guidance or permitted sources"


def _llm_judge_decision(
    llm: LLM,
    decision: RequiredDecision,
    unit: ExperienceUnit,
    spec: ActionabilitySpec,
) -> tuple[DecisionStatus, str | None, str]:
    sources_block = (
        "\n".join(f"- {name}: {text}" for name, text in spec.permitted_sources.items())
        or "(none)"
    )
    prompt = (
        "Determine whether the experience unit together with the permitted supporting sources "
        "supplies enough information to answer the required decision for the specified executor "
        "and tools.\n\n"
        f"Executor: {spec.executor or 'unspecified'}\n"
        f"Tools: {', '.join(spec.tools) if spec.tools else '(none)'}\n"
        f"Required decision: {decision.description}\n\n"
        f"Experience guidance:\n{unit.guidance_text()}\n\n"
        f"Permitted supporting sources:\n{sources_block}\n"
    )
    res = judge_json(llm, prompt, _LLMDecisionVerdict)
    if res is None:
        return "unresolved", None, "LLM actionability judge returned no valid verdict"
    return res.status, res.source, res.reason


def _llm_aces_rubric(
    llm: LLM,
    unit: ExperienceUnit,
    spec: ActionabilitySpec,
) -> list[RubricCriterionScore]:
    prompt = (
        "Score the experience unit's instructions on each ACES criterion: "
        f"{', '.join(_ACES_CRITERIA)}. "
        "Provide a pass/fail boolean and a 0.0-1.0 score for each criterion.\n\n"
        f"Executor: {spec.executor or 'unspecified'}\n"
        f"Applicability: {unit.conditions.when}\n"
        f"Guidance:\n{unit.guidance_text()}\n"
    )
    res = judge_json(llm, prompt, _LLMAcesRubric)
    if res is None:
        return []
    return [
        RubricCriterionScore(
            criterion=item.criterion,
            passed=item.passed,
            score=item.score,
            reason=item.reason,
        )
        for item in res.items
    ]


# ---------------------------------------------------------------------------
# 4. Applicability (c_i)
# ---------------------------------------------------------------------------


def evaluate_applicability(
    unit: ExperienceUnit,
    contexts: Sequence[LabeledContext],
    *,
    checker: ApplicabilityChecker | None = None,
    scope_judge: ScopeJudge | None = None,
    llm: LLM | None = None,
    reference_description: str = "independently labeled contexts",
) -> ApplicabilityResult:
    """Audit over-inclusion and under-inclusion of stated scope c_i (§7.2.1, Table 19).

    Evaluates ``unit.conditions`` on each context, tracking wrongly admitted (over-inclusion),
    wrongly excluded (under-inclusion), unresolved, and unlabeled contexts separately, plus
    paired-context consistency for ``surface_variant`` and ``decisive_flip`` pairs.
    """
    app_checker = checker or ApplicabilityChecker()
    scorer = (
        "custom_judge"
        if scope_judge is not None
        else (f"checker+llm:{llm.name}" if llm is not None else "applicability_checker")
    )

    verdicts: list[ContextApplicabilityVerdict] = []
    for item in contexts:
        if scope_judge is not None:
            decision, reason = scope_judge(unit, item)
        else:
            decision, reason = _check_unit_scope(unit, item, app_checker, llm)

        verdicts.append(
            ContextApplicabilityVerdict(
                context_id=item.context_id,
                reference_applies=item.reference_applies,
                scope_decision=decision,
                pair_id=item.pair_id,
                pair_kind=item.pair_kind,
                reason=reason,
            )
        )

    ref_applicable = sum(1 for v in verdicts if v.reference_applies is True)
    ref_inapplicable = sum(1 for v in verdicts if v.reference_applies is False)
    unlabeled = sum(1 for v in verdicts if v.reference_applies is None)
    unresolved = sum(1 for v in verdicts if v.scope_decision == "unresolved")

    correctly_admitted = sum(
        1 for v in verdicts if v.reference_applies is True and v.scope_decision == "admitted"
    )
    correctly_excluded = sum(
        1 for v in verdicts if v.reference_applies is False and v.scope_decision == "excluded"
    )
    wrongly_admitted = sum(
        1 for v in verdicts if v.reference_applies is False and v.scope_decision == "admitted"
    )
    wrongly_excluded = sum(
        1 for v in verdicts if v.reference_applies is True and v.scope_decision == "excluded"
    )

    # Paired-context evaluation (Table 19): decisive_flip and surface_variant pairs.
    by_pair: dict[str, list[ContextApplicabilityVerdict]] = defaultdict(list)
    for v in verdicts:
        if v.pair_id is not None:
            by_pair[v.pair_id].append(v)

    decisive_pairs = 0
    decisive_passed = 0
    surface_pairs = 0
    surface_passed = 0

    for group in by_pair.values():
        if len(group) < 2:
            continue
        kinds = {v.pair_kind for v in group if v.pair_kind is not None}
        if "decisive_flip" in kinds:
            decisive_pairs += 1
            if _pair_matches_reference(group):
                decisive_passed += 1
        elif "surface_variant" in kinds:
            surface_pairs += 1
            if _pair_matches_reference(group):
                surface_passed += 1

    return ApplicabilityResult(
        unit_id=unit.id,
        reference_description=reference_description,
        scorer=scorer,
        denominator=len(contexts),
        reference_applicable=ref_applicable,
        reference_inapplicable=ref_inapplicable,
        correctly_admitted=correctly_admitted,
        correctly_excluded=correctly_excluded,
        wrongly_admitted=wrongly_admitted,
        wrongly_excluded=wrongly_excluded,
        unresolved=unresolved,
        unlabeled=unlabeled,
        decisive_flip_pairs=decisive_pairs,
        decisive_flip_passed=decisive_passed,
        surface_variant_pairs=surface_pairs,
        surface_variant_passed=surface_passed,
        verdicts=verdicts,
    )


def _pair_matches_reference(group: Sequence[ContextApplicabilityVerdict]) -> bool:
    for v in group:
        if v.reference_applies is None or v.scope_decision == "unresolved":
            return False
        expected: ScopeDecision = "admitted" if v.reference_applies else "excluded"
        if v.scope_decision != expected:
            return False
    return True


def _check_unit_scope(
    unit: ExperienceUnit,
    item: LabeledContext,
    checker: ApplicabilityChecker,
    llm: LLM | None,
) -> tuple[ScopeDecision, str]:
    checks = checker.check(unit, item.context)
    essential = [c for c in checks if c.condition.essential]
    contradicted = [c for c in essential if c.status == "contradicted"]
    if contradicted:
        stmts = ", ".join(c.condition.statement for c in contradicted)
        return "excluded", f"contradicted essential conditions: {stmts}"

    unresolved_essential = [c for c in essential if c.status == "unresolved"]
    if llm is not None and (unresolved_essential or not essential):
        return _llm_judge_scope(llm, unit, item, checks)

    if essential and not unresolved_essential:
        return "admitted", "all essential keyed conditions supported"

    return "unresolved", "no machine-checkable essential conditions settled applicability"


def _llm_judge_scope(
    llm: LLM,
    unit: ExperienceUnit,
    item: LabeledContext,
    checks: Sequence[Any],
) -> tuple[ScopeDecision, str]:
    cond_lines = [
        f"- ({c.condition.kind}, status={c.status}): {c.condition.statement}" for c in checks
    ]
    prompt = (
        "Decide whether the experience unit's stated applicability scope admits or excludes "
        "the given target context. Judge ONLY against the unit's stated conditions, not "
        "whether the guidance would be helpful. Return 'unresolved' if the context lacks "
        "information to tell.\n\n"
        f"Unit applies when: {unit.conditions.when}\n"
        f"Condition items:\n{chr(10).join(cond_lines) if cond_lines else '(none)'}\n\n"
        f"Target task: {item.task}\n"
        f"Target context: tools={item.context.tools}, permissions={item.context.permissions}, "
        f"executor={item.context.executor}, facts={item.context.facts}\n"
    )
    res = judge_json(llm, prompt, _LLMScopeVerdict)
    if res is None:
        return "unresolved", "LLM scope judge returned no valid verdict"
    return res.decision, res.reason
