"""Facade orchestrating all seven Section 7.2 / Table 17 intrinsic experience quality audits."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from agentexp.evaluation.models import (
    ActionabilityResult,
    ActionabilitySpec,
    ApplicabilityResult,
    AuditedClaim,
    CoherenceResult,
    CoherenceRevisionAudit,
    CorrectnessClaimSpec,
    CorrectnessResult,
    CoverageResult,
    EvidentialSupportResult,
    IntrinsicQualityReport,
    LabeledContext,
    QualityReference,
    RequirementSpec,
    UnitGroup,
    ValidityReference,
    ValidityResult,
)
from agentexp.evaluation.repo_quality import (
    ConflictDetector,
    RequirementMatcher,
    audit_coherence_revision,
    candidate_groups,
    evaluate_coherence,
    evaluate_coverage,
    evaluate_validity,
)
from agentexp.evaluation.unit_quality import (
    ClaimRunner,
    DecisionChecker,
    RubricScorer,
    ScopeJudge,
    SupportVerifier,
    evaluate_actionability,
    evaluate_applicability,
    evaluate_correctness,
    evaluate_evidential_support,
)
from agentexp.llm.base import LLM
from agentexp.model import ExperienceUnit, Status
from agentexp.store.base import GraphStore
from agentexp.utilization.selection import ApplicabilityChecker

if TYPE_CHECKING:
    from agentexp.library import ExperienceLibrary


class IntrinsicQualityEvaluator:
    """Runs any subset or all seven Table 17 intrinsic quality audits over a store or library.

    Each audit question is evaluated against its pre-declared independent reference and reported
    separately in ``IntrinsicQualityReport`` (never collapsed into a single composite score).
    """

    def __init__(self, store: GraphStore, *, llm: LLM | None = None) -> None:
        self.store = store
        self.llm = llm

    @classmethod
    def from_library(
        cls, library: ExperienceLibrary, *, llm: LLM | None = None
    ) -> IntrinsicQualityEvaluator:
        return cls(library.store, llm=llm if llm is not None else library.llm)

    def _require_unit(self, unit_or_id: ExperienceUnit | str) -> ExperienceUnit:
        if isinstance(unit_or_id, ExperienceUnit):
            return unit_or_id
        unit = self.store.get_unit(unit_or_id)
        if unit is None:
            raise KeyError(f"no experience unit with id {unit_or_id!r}")
        return unit

    # --- Unit-level audits (§7.2.1) ---------------------------------------------------------

    def correctness(
        self,
        unit: ExperienceUnit | str,
        claims: Sequence[CorrectnessClaimSpec],
        *,
        runner: ClaimRunner | None = None,
        reference_description: str = "independent claim tests",
    ) -> CorrectnessResult:
        return evaluate_correctness(
            self._require_unit(unit),
            claims,
            runner=runner,
            llm=self.llm,
            reference_description=reference_description,
        )

    def evidential_support(
        self,
        unit: ExperienceUnit | str,
        claims: Sequence[AuditedClaim],
        *,
        verifier: SupportVerifier | None = None,
        reference_description: str = "linked source trajectories",
    ) -> EvidentialSupportResult:
        return evaluate_evidential_support(
            self._require_unit(unit),
            claims,
            self.store,
            verifier=verifier,
            llm=self.llm,
            reference_description=reference_description,
        )

    def actionability(
        self,
        unit: ExperienceUnit | str,
        spec: ActionabilitySpec,
        *,
        decision_checker: DecisionChecker | None = None,
        rubric_scorer: RubricScorer | None = None,
        include_aces_rubric: bool = False,
        reference_description: str = "pre-declared required decisions",
    ) -> ActionabilityResult:
        return evaluate_actionability(
            self._require_unit(unit),
            spec,
            decision_checker=decision_checker,
            rubric_scorer=rubric_scorer,
            llm=self.llm,
            include_aces_rubric=include_aces_rubric,
            reference_description=reference_description,
        )

    def applicability(
        self,
        unit: ExperienceUnit | str,
        contexts: Sequence[LabeledContext],
        *,
        checker: ApplicabilityChecker | None = None,
        scope_judge: ScopeJudge | None = None,
        reference_description: str = "independently labeled contexts",
    ) -> ApplicabilityResult:
        return evaluate_applicability(
            self._require_unit(unit),
            contexts,
            checker=checker,
            scope_judge=scope_judge,
            llm=self.llm,
            reference_description=reference_description,
        )

    # --- Repository-level audits (§7.2.2) ---------------------------------------------------

    def coverage(
        self,
        requirements: Sequence[RequirementSpec],
        *,
        matcher: RequirementMatcher | None = None,
        status: Status | Sequence[Status] | None = "admitted",
        reference_description: str = "independently specified requirements",
    ) -> CoverageResult:
        return evaluate_coverage(
            self.store,
            requirements,
            matcher=matcher,
            llm=self.llm,
            status=status,
            reference_description=reference_description,
        )

    def validity(
        self,
        reference: ValidityReference,
        *,
        check_evidence_spans: bool = True,
        reference_description: str = "pre-update fixed invalid and required-valid lists",
    ) -> ValidityResult:
        return evaluate_validity(
            self.store,
            reference,
            check_evidence_spans=check_evidence_spans,
            reference_description=reference_description,
        )

    def coherence(
        self,
        groups: Sequence[UnitGroup] | None = None,
        *,
        detector: ConflictDetector | None = None,
        reference_description: str = "unit groups with overlapping conditions",
        progress: Callable[[], None] | None = None,
    ) -> CoherenceResult:
        return evaluate_coherence(
            self.store,
            groups,
            detector=detector,
            llm=self.llm,
            reference_description=reference_description,
            progress=progress,
        )

    def coherence_revision(
        self, before: CoherenceResult, after: CoherenceResult
    ) -> CoherenceRevisionAudit:
        return audit_coherence_revision(before, after, self.store)

    # --- Combined runner --------------------------------------------------------------------

    def evaluate(
        self,
        reference: QualityReference,
        *,
        coherence: bool = False,
        include_aces_rubric: bool = False,
        max_groups: int | None = None,
        before_coherence: CoherenceResult | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> IntrinsicQualityReport:
        """Audit every question ``reference`` declares, each on its own. Coherence is audited
        over the declared groups, or, with ``coherence`` and none declared, over candidate
        pairs found in the library (at most ``max_groups`` of them). ``before_coherence``
        adds a revision audit against an earlier coherence result. ``progress(done, total)``
        is called after each unit, repository question, and coherence group."""
        groups = reference.coherence
        candidates = None
        if groups is None and coherence:
            groups = candidate_groups(self.store)
            candidates = len(groups)
            if max_groups is not None:
                groups = groups[:max_groups]
        total = sum(
            len(specs)
            for specs in (
                reference.correctness,
                reference.evidential_support,
                reference.actionability,
                reference.applicability,
            )
        )
        total += (reference.coverage is not None) + (reference.validity is not None)
        total += len(groups or [])
        done = 0

        def step() -> None:
            nonlocal done
            done += 1
            if progress is not None:
                progress(done, total)

        report = IntrinsicQualityReport(coherence_candidates=candidates)
        for uid, claims in reference.correctness.items():
            report.correctness[uid] = self.correctness(uid, claims)
            step()
        for uid, supports in reference.evidential_support.items():
            report.evidential_support[uid] = self.evidential_support(uid, supports)
            step()
        for uid, spec in reference.actionability.items():
            report.actionability[uid] = self.actionability(
                uid, spec, include_aces_rubric=include_aces_rubric
            )
            step()
        for uid, contexts in reference.applicability.items():
            report.applicability[uid] = self.applicability(uid, contexts)
            step()
        if reference.coverage is not None:
            report.coverage = self.coverage(reference.coverage)
            step()
        if reference.validity is not None:
            report.validity = self.validity(reference.validity)
            step()
        if groups is not None:
            report.coherence = self.coherence(groups, progress=step)
            # A revision audit compares like with like: the same scorer.
            if before_coherence is not None and before_coherence.scorer == report.coherence.scorer:
                report.coherence_revision = self.coherence_revision(
                    before_coherence, report.coherence
                )
        return report
