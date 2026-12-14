"""Data models for Section 7.2 (Table 17 & Table 19) intrinsic experience quality audits.

Every audit question compares stored experience against a pre-declared, independent reference,
records its counting unit and denominator, reports unresolved/uncheckable cases alongside rates,
and is reported separately rather than collapsed into a single composite score.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from agentexp.utilization.context import Context


class _EvalModel(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)


# ---------------------------------------------------------------------------
# 1. Correctness (g_i) — Unit-level
# ---------------------------------------------------------------------------

CorrectnessVerdictKind = Literal["passed", "failed", "unresolved", "untested"]
ActionModelIssue = Literal["none", "illegal_step", "goal_missed", "invalid_output"]


class ClaimTestCase(_EvalModel):
    """One test case against an independent reference (output oracle or action model).

    Per §7.2.1, a failure refutes a claim *only* when its prerequisites held, the guidance was
    followed, and the result contradicted the claimed effect.
    """

    case_id: str
    input_data: Any = None
    expected_output: Any = None
    prerequisites_held: bool = True
    guidance_followed: bool = True
    verifier: Callable[[Any], bool] | None = None
    observed_output: Any = None
    action_issue: ActionModelIssue = "none"
    note: str = ""


class CorrectnessClaimSpec(_EvalModel):
    """One auditable claim extracted from or checked against a unit's guidance g_i."""

    claim_id: str
    text: str
    tests: list[ClaimTestCase] = Field(default_factory=list)


class ClaimCorrectnessVerdict(_EvalModel):
    claim_id: str
    text: str
    status: CorrectnessVerdictKind
    tests_total: int = 0
    tests_applicable: int = 0
    tests_passed: int = 0
    tests_failed: int = 0
    action_issues: list[ActionModelIssue] = Field(default_factory=list)
    reason: str = ""


class CorrectnessResult(_EvalModel):
    """Unit-level correctness result, counted per audited claim (never per test input)."""

    unit_id: str
    question: Literal["correctness"] = "correctness"
    components: tuple[str, ...] = ("g",)
    counting_unit: Literal["claim"] = "claim"
    reference_description: str = ""
    scorer: str = "deterministic"
    denominator: int = 0
    passed: int = 0
    failed: int = 0
    unresolved: int = 0
    untested: int = 0
    verdicts: list[ClaimCorrectnessVerdict] = Field(default_factory=list)

    @property
    def passed_rate(self) -> float | None:
        return self.passed / self.denominator if self.denominator else None

    @property
    def failed_rate(self) -> float | None:
        return self.failed / self.denominator if self.denominator else None

    @property
    def unresolved_rate(self) -> float | None:
        return self.unresolved / self.denominator if self.denominator else None

    @property
    def untested_rate(self) -> float | None:
        return self.untested / self.denominator if self.denominator else None


# ---------------------------------------------------------------------------
# 2. Evidential Support (e_i) — Unit-level
# ---------------------------------------------------------------------------

ClaimKind = Literal["observation", "inferred"]
SupportStatus = Literal["supported", "contradicted", "uncheckable"]


class AuditedClaim(_EvalModel):
    """One claim audited against the unit's linked source trajectories e_i.

    ``kind`` separates observed outcomes ("observation") from inferred explanations and
    provisional guidance ("inferred"), so supported observations cannot conceal unsupported
    inferences (§7.2.1, Table 19).
    """

    claim_id: str
    text: str
    kind: ClaimKind
    target_entities: list[str] = Field(default_factory=list)
    """Optional target entities expected in source evidence (Honest-Lying style)."""


class ClaimSupportVerdict(_EvalModel):
    claim_id: str
    text: str
    kind: ClaimKind
    status: SupportStatus
    evidence_trajectory_ids: list[str] = Field(default_factory=list)
    reason: str = ""


class SupportBreakdown(_EvalModel):
    total: int = 0
    supported: int = 0
    contradicted: int = 0
    uncheckable: int = 0

    @property
    def supported_rate(self) -> float | None:
        return self.supported / self.total if self.total else None

    @property
    def contradicted_rate(self) -> float | None:
        return self.contradicted / self.total if self.total else None

    @property
    def uncheckable_rate(self) -> float | None:
        return self.uncheckable / self.total if self.total else None


class EvidentialSupportResult(_EvalModel):
    """Unit-level evidential support result, stratified by observation vs inferred claims."""

    unit_id: str
    question: Literal["evidential_support"] = "evidential_support"
    components: tuple[str, ...] = ("e",)
    counting_unit: Literal["claim"] = "claim"
    reference_description: str = ""
    scorer: str = "deterministic"
    denominator: int = 0
    observations: SupportBreakdown = Field(default_factory=SupportBreakdown)
    inferred: SupportBreakdown = Field(default_factory=SupportBreakdown)
    missing_trajectories: list[str] = Field(default_factory=list)
    invalid_spans: list[str] = Field(default_factory=list)
    verdicts: list[ClaimSupportVerdict] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 3. Actionability (g_i) — Unit-level
# ---------------------------------------------------------------------------

DecisionStatus = Literal["answered", "missing", "unresolved"]


class RequiredDecision(_EvalModel):
    """One decision an applicable context requires, declared *before* inspecting experience."""

    decision_id: str
    description: str
    keywords: list[str] = Field(default_factory=list)
    """Optional deterministic markers indicating this decision is addressed."""


class ActionabilitySpec(_EvalModel):
    """Pre-declared actionability reference fixing executor, tools, and permitted sources."""

    executor: str | None = None
    tools: list[str] = Field(default_factory=list)
    permitted_sources: dict[str, str] = Field(default_factory=dict)
    decisions: list[RequiredDecision] = Field(default_factory=list)


class DecisionVerdict(_EvalModel):
    decision_id: str
    description: str
    status: DecisionStatus
    source: str | None = None
    reason: str = ""


class RubricCriterionScore(_EvalModel):
    """ACES-style per-criterion instruction quality score (optional companion to decision audit)."""

    criterion: str
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    reason: str = ""


class ActionabilityResult(_EvalModel):
    """Unit-level actionability result over pre-declared required decisions."""

    unit_id: str
    question: Literal["actionability"] = "actionability"
    components: tuple[str, ...] = ("g",)
    counting_unit: Literal["decision"] = "decision"
    reference_description: str = ""
    scorer: str = "deterministic"
    executor: str | None = None
    denominator: int = 0
    answered: int = 0
    missing: int = 0
    unresolved: int = 0
    verdicts: list[DecisionVerdict] = Field(default_factory=list)
    rubric_scores: list[RubricCriterionScore] = Field(default_factory=list)

    @property
    def answered_rate(self) -> float | None:
        return self.answered / self.denominator if self.denominator else None

    @property
    def missing_rate(self) -> float | None:
        return self.missing / self.denominator if self.denominator else None

    @property
    def unresolved_rate(self) -> float | None:
        return self.unresolved / self.denominator if self.denominator else None


# ---------------------------------------------------------------------------
# 4. Applicability (c_i) — Unit-level
# ---------------------------------------------------------------------------

PairKind = Literal["surface_variant", "decisive_flip"]
ScopeDecision = Literal["admitted", "excluded", "unresolved"]


class LabeledContext(_EvalModel):
    """A context independently labeled against task requirements before scoring the unit."""

    context_id: str
    task: str
    context: Context = Field(default_factory=Context)
    reference_applies: bool | None = None
    """Ground-truth applicability from independent requirements; None means unlabeled."""
    pair_id: str | None = None
    pair_kind: PairKind | None = None
    note: str = ""


class ContextApplicabilityVerdict(_EvalModel):
    context_id: str
    reference_applies: bool | None
    scope_decision: ScopeDecision
    pair_id: str | None = None
    pair_kind: PairKind | None = None
    reason: str = ""


class ApplicabilityResult(_EvalModel):
    """Unit-level applicability result measuring over-inclusion and under-inclusion (§7.2.1)."""

    unit_id: str
    question: Literal["applicability"] = "applicability"
    components: tuple[str, ...] = ("c",)
    counting_unit: Literal["context"] = "context"
    reference_description: str = ""
    scorer: str = "deterministic"
    denominator: int = 0
    reference_applicable: int = 0
    reference_inapplicable: int = 0
    correctly_admitted: int = 0
    correctly_excluded: int = 0
    wrongly_admitted: int = 0
    wrongly_excluded: int = 0
    unresolved: int = 0
    unlabeled: int = 0
    decisive_flip_pairs: int = 0
    decisive_flip_passed: int = 0
    surface_variant_pairs: int = 0
    surface_variant_passed: int = 0
    verdicts: list[ContextApplicabilityVerdict] = Field(default_factory=list)

    @property
    def wrongly_admitted_rate(self) -> float | None:
        """Over-inclusion: share of reference-inapplicable contexts admitted by stated scope."""
        return (
            self.wrongly_admitted / self.reference_inapplicable
            if self.reference_inapplicable
            else None
        )

    @property
    def wrongly_excluded_rate(self) -> float | None:
        """Under-inclusion: share of reference-applicable contexts excluded by stated scope."""
        return (
            self.wrongly_excluded / self.reference_applicable
            if self.reference_applicable
            else None
        )

    @property
    def unresolved_rate(self) -> float | None:
        return self.unresolved / self.denominator if self.denominator else None

    @property
    def decisive_flip_accuracy(self) -> float | None:
        return (
            self.decisive_flip_passed / self.decisive_flip_pairs
            if self.decisive_flip_pairs
            else None
        )

    @property
    def surface_invariance_rate(self) -> float | None:
        return (
            self.surface_variant_passed / self.surface_variant_pairs
            if self.surface_variant_pairs
            else None
        )


# ---------------------------------------------------------------------------
# 5. Coverage (g_i, c_i) — Repository-level
# ---------------------------------------------------------------------------

CoverageStatus = Literal["covered", "partial", "uncovered", "unresolved"]


class RequirementSpec(_EvalModel):
    """One independently specified target requirement with importance weight & conditions."""

    requirement_id: str
    description: str
    weight: float = Field(default=1.0, gt=0.0)
    necessary_conditions: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    """Optional deterministic markers for matching guidance when no custom matcher/LLM is used."""


class RequirementCoverageVerdict(_EvalModel):
    requirement_id: str
    description: str
    weight: float
    status: CoverageStatus
    credit: float = Field(default=0.0, ge=0.0, le=1.0)
    covering_unit_ids: list[str] = Field(default_factory=list)
    conditions_verified: bool = False
    reason: str = ""


class CoverageResult(_EvalModel):
    """Repository-level weighted coverage; each requirement is counted at most once (§7.2.2)."""

    question: Literal["coverage"] = "coverage"
    components: tuple[str, ...] = ("g", "c")
    counting_unit: Literal["requirement"] = "requirement"
    reference_description: str = ""
    scorer: str = "deterministic"
    denominator: int = 0
    total_weight: float = 0.0
    covered_weight: float = 0.0
    covered: int = 0
    partial: int = 0
    uncovered: int = 0
    unresolved: int = 0
    verdicts: list[RequirementCoverageVerdict] = Field(default_factory=list)

    @property
    def weighted_coverage(self) -> float | None:
        return self.covered_weight / self.total_weight if self.total_weight > 0 else None


# ---------------------------------------------------------------------------
# 6. Validity (e_i, r_i) — Repository-level
# ---------------------------------------------------------------------------

ValidityItemStatus = Literal[
    "invalid_removed",
    "invalid_still_valid",
    "valid_preserved",
    "valid_missing",
    "valid_not_admitted",
    "valid_conditions_lost",
    "valid_evidence_lost",
    "unresolved",
]


class ValidityReference(_EvalModel):
    """Two lists fixed *before* an update to enforce two-sided validity auditing (§7.2.2)."""

    known_invalid: list[str] = Field(default_factory=list)
    """Unit IDs that must no longer be presented as valid (status != 'admitted')."""
    required_valid: list[str] = Field(default_factory=list)
    """Unit IDs that must remain admitted with their conditions and evidence intact."""
    require_conditions: bool = True
    require_evidence: bool = True


class ValidityItemVerdict(_EvalModel):
    unit_id: str
    expected: Literal["invalid", "valid"]
    status: ValidityItemStatus
    detail: str = ""


class ValidityResult(_EvalModel):
    """Repository-level two-sided validity audit against pre-update fixed lists."""

    question: Literal["validity"] = "validity"
    components: tuple[str, ...] = ("e", "r")
    counting_unit: Literal["unit"] = "unit"
    reference_description: str = ""
    scorer: str = "deterministic"
    denominator: int = 0
    invalid_total: int = 0
    invalid_removed: int = 0
    invalid_still_valid: int = 0
    valid_total: int = 0
    valid_preserved: int = 0
    valid_lost_or_damaged: int = 0
    unresolved: int = 0
    verdicts: list[ValidityItemVerdict] = Field(default_factory=list)

    @property
    def invalid_removed_rate(self) -> float | None:
        return self.invalid_removed / self.invalid_total if self.invalid_total else None

    @property
    def invalid_leak_rate(self) -> float | None:
        return self.invalid_still_valid / self.invalid_total if self.invalid_total else None

    @property
    def valid_preserved_rate(self) -> float | None:
        return self.valid_preserved / self.valid_total if self.valid_total else None

    @property
    def selective_repair_success(self) -> bool:
        """True iff all known-invalid units are removed AND all required-valid units survive."""
        return (
            self.invalid_still_valid == 0
            and self.valid_lost_or_damaged == 0
            and self.unresolved == 0
            and self.denominator > 0
        )


# ---------------------------------------------------------------------------
# 7. Coherence (g_i, c_i) — Repository-level
# ---------------------------------------------------------------------------

CoherenceStatus = Literal["conflict", "compatible", "unresolved"]


class UnitGroup(_EvalModel):
    """A group of units with overlapping conditions targeting the same decision."""

    group_id: str
    unit_ids: list[str]
    decision: str = ""
    conditions_overlap: bool = True
    ground_truth_conflict: bool | None = None
    """Optional human-verified label for detector calibration (ConInstruct P/R/F1)."""


class GroupCoherenceVerdict(_EvalModel):
    group_id: str
    unit_ids: list[str]
    decision: str
    status: CoherenceStatus
    ground_truth_conflict: bool | None = None
    reason: str = ""


class ConflictDetectorMetrics(_EvalModel):
    """ConInstruct-style precision, recall, and F1 on ground-truth labeled groups."""

    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    @property
    def precision(self) -> float | None:
        denom = self.tp + self.fp
        return self.tp / denom if denom else None

    @property
    def recall(self) -> float | None:
        denom = self.tp + self.fn
        return self.tp / denom if denom else None

    @property
    def f1(self) -> float | None:
        p, r = self.precision, self.recall
        if p is None or r is None or (p + r) == 0:
            return None
        return 2 * p * r / (p + r)


class ConflictResolutionTrace(_EvalModel):
    group_id: str
    unit_ids: list[str]
    traced: bool
    resolution_evidence: str = ""


class CoherenceRevisionAudit(_EvalModel):
    """Compares conflict groups before and after revision to catch untraced drops (§7.2.2)."""

    before_conflicts: int = 0
    after_conflicts: int = 0
    resolved_traced: list[ConflictResolutionTrace] = Field(default_factory=list)
    dropped_untraced: list[ConflictResolutionTrace] = Field(default_factory=list)
    remaining_group_ids: list[str] = Field(default_factory=list)
    new_conflict_group_ids: list[str] = Field(default_factory=list)


class CoherenceResult(_EvalModel):
    """Repository-level coherence result over unit groups with overlapping conditions."""

    question: Literal["coherence"] = "coherence"
    components: tuple[str, ...] = ("g", "c")
    counting_unit: Literal["unit_group"] = "unit_group"
    reference_description: str = ""
    scorer: str = "deterministic"
    denominator: int = 0
    conflicting: int = 0
    compatible: int = 0
    unresolved: int = 0
    verdicts: list[GroupCoherenceVerdict] = Field(default_factory=list)
    detector_metrics: ConflictDetectorMetrics | None = None

    @property
    def conflict_rate(self) -> float | None:
        return self.conflicting / self.denominator if self.denominator else None

    @property
    def unresolved_rate(self) -> float | None:
        return self.unresolved / self.denominator if self.denominator else None


# ---------------------------------------------------------------------------
# The declared reference, one entry per audited question
# ---------------------------------------------------------------------------


class QualityReference(BaseModel):
    """The references the audit compares experience against, declared beforehand and
    independently of the units: unit-level ones keyed by unit id. A question without a
    reference is not audited, and the report says so. Readable from JSON (a test's
    ``verifier`` can only be given in Python)."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    correctness: dict[str, list[CorrectnessClaimSpec]] = Field(default_factory=dict)
    evidential_support: dict[str, list[AuditedClaim]] = Field(default_factory=dict)
    actionability: dict[str, ActionabilitySpec] = Field(default_factory=dict)
    applicability: dict[str, list[LabeledContext]] = Field(default_factory=dict)
    coverage: list[RequirementSpec] | None = None
    validity: ValidityReference | None = None
    coherence: list[UnitGroup] | None = None
    """Groups to check for conflicts; omitted, candidate pairs are found in the library when
    coherence is asked for."""

    def unit_ids(self) -> set[str]:
        """The units the unit-level references name."""
        return {
            *self.correctness,
            *self.evidential_support,
            *self.actionability,
            *self.applicability,
        }


# ---------------------------------------------------------------------------
# Combined Report (strictly separate per question, no single aggregate score)
# ---------------------------------------------------------------------------


class IntrinsicQualityReport(_EvalModel):
    """Structured report holding each of the 7 Table 17 audit questions separately.

    Per §7.2, no single composite quality score is computed because a strength on one question
    could conceal a defect on another.
    """

    correctness: dict[str, CorrectnessResult] = Field(default_factory=dict)
    evidential_support: dict[str, EvidentialSupportResult] = Field(default_factory=dict)
    actionability: dict[str, ActionabilityResult] = Field(default_factory=dict)
    applicability: dict[str, ApplicabilityResult] = Field(default_factory=dict)
    coverage: CoverageResult | None = None
    validity: ValidityResult | None = None
    coherence: CoherenceResult | None = None
    coherence_revision: CoherenceRevisionAudit | None = None
    coherence_candidates: int | None = None
    """How many candidate groups were found when none were declared; more than were judged
    when the judging was capped."""

    def to_markdown(self) -> str:
        """Render a human-readable summary keeping all 7 audit questions separate."""
        lines = ["# Intrinsic Experience Quality Audit Report (Table 17)", ""]
        if self.correctness:
            lines.append("## 1. Correctness (g_i) — Unit-level")
            for uid, r in self.correctness.items():
                lines.append(
                    f"- `{uid}` (n={r.denominator} claims): "
                    f"passed={r.passed} ({_fmt_pct(r.passed_rate)}), "
                    f"failed={r.failed} ({_fmt_pct(r.failed_rate)}), "
                    f"unresolved={r.unresolved}, untested={r.untested}"
                )
            lines.append("")
        if self.evidential_support:
            lines.append("## 2. Evidential Support (e_i) — Unit-level")
            for uid, r in self.evidential_support.items():
                obs, inf = r.observations, r.inferred
                lines.append(
                    f"- `{uid}` (n={r.denominator} claims): "
                    f"observations[sup={obs.supported}/{obs.total}, "
                    f"con={obs.contradicted}/{obs.total}, "
                    f"unchk={obs.uncheckable}/{obs.total}] | "
                    f"inferred[sup={inf.supported}/{inf.total}, "
                    f"con={inf.contradicted}/{inf.total}, "
                    f"unchk={inf.uncheckable}/{inf.total}]"
                )
            lines.append("")
        if self.actionability:
            lines.append("## 3. Actionability (g_i) — Unit-level")
            for uid, r in self.actionability.items():
                lines.append(
                    f"- `{uid}` (n={r.denominator} decisions): "
                    f"answered={r.answered} ({_fmt_pct(r.answered_rate)}), "
                    f"missing={r.missing} ({_fmt_pct(r.missing_rate)}), "
                    f"unresolved={r.unresolved}"
                )
            lines.append("")
        if self.applicability:
            lines.append("## 4. Applicability (c_i) — Unit-level")
            for uid, r in self.applicability.items():
                lines.append(
                    f"- `{uid}` (n={r.denominator} contexts): "
                    f"over-inclusion={r.wrongly_admitted}/{r.reference_inapplicable} "
                    f"({_fmt_pct(r.wrongly_admitted_rate)}), "
                    f"under-inclusion={r.wrongly_excluded}/{r.reference_applicable} "
                    f"({_fmt_pct(r.wrongly_excluded_rate)}), "
                    f"unresolved={r.unresolved}, unlabeled={r.unlabeled}"
                )
            lines.append("")
        if self.coverage is not None:
            r = self.coverage
            lines.append("## 5. Coverage (g_i, c_i) — Repository-level")
            lines.append(
                f"- weighted_coverage={_fmt_pct(r.weighted_coverage)} "
                f"({r.covered_weight:.2f}/{r.total_weight:.2f} weight, "
                f"n={r.denominator} requirements: covered={r.covered}, partial={r.partial}, "
                f"uncovered={r.uncovered}, unresolved={r.unresolved})"
            )
            lines.append("")
        if self.validity is not None:
            r = self.validity
            lines.append("## 6. Validity (e_i, r_i) — Repository-level")
            lines.append(
                f"- invalid_removed={r.invalid_removed}/{r.invalid_total} "
                f"({_fmt_pct(r.invalid_removed_rate)}), "
                f"valid_preserved={r.valid_preserved}/{r.valid_total} "
                f"({_fmt_pct(r.valid_preserved_rate)}), "
                f"selective_repair_success={r.selective_repair_success}, "
                f"unresolved={r.unresolved}"
            )
            lines.append("")
        if self.coherence is not None:
            r = self.coherence
            lines.append("## 7. Coherence (g_i, c_i) — Repository-level")
            msg = (
                f"- conflict_rate={_fmt_pct(r.conflict_rate)} "
                f"({r.conflicting}/{r.denominator} groups, "
                f"compatible={r.compatible}, unresolved={r.unresolved})"
            )
            if r.detector_metrics is not None:
                m = r.detector_metrics
                msg += (
                    f" | detector P={_fmt_pct(m.precision)}, "
                    f"R={_fmt_pct(m.recall)}, F1={_fmt_pct(m.f1)}"
                )
            lines.append(msg)
            if self.coherence_revision is not None:
                rev = self.coherence_revision
                lines.append(
                    f"- revision audit: before={rev.before_conflicts}, "
                    f"after={rev.after_conflicts}, "
                    f"traced_resolutions={len(rev.resolved_traced)}, "
                    f"untraced_drops={len(rev.dropped_untraced)}"
                )
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"


def _fmt_pct(value: float | None) -> str:
    return "N/A" if value is None else f"{value * 100:.1f}%"
