"""Quality assessment: one entry over the three ways the library reads experience quality.

- the **review** (``review.py``): a model reads each unit next to the evidence it cites and
  scores it on the §7.2 questions it can read without a reference, plus reasoning and
  generality. Stored as records apart from the units.
- the **diagnostics** (``diagnostics.py``): deterministic structural checks, long / bound /
  unreachable.
- the **audit** (``intrinsic.py``, survey §7.2): each question against a reference declared
  beforehand and independently of the units.

They are reported side by side, never combined into one score: a strength on one could hide a
defect on another, and a 1-5 reading is not a rate over a reference. Assessing never changes a
unit; the only thing it writes is review records.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from agentexp.cost import meter
from agentexp.evaluation.diagnostics import Finding, diagnose
from agentexp.evaluation.intrinsic import IntrinsicQualityEvaluator
from agentexp.evaluation.models import CoherenceResult, IntrinsicQualityReport, QualityReference
from agentexp.evaluation.review import (
    REVIEWABLE,
    ReviewRun,
    current_reviews,
    review_units,
    summarize,
)
from agentexp.formation.base import DEFAULT_LANGUAGE
from agentexp.llm.base import LLM, Embedder
from agentexp.model import Cost, ExperienceUnit, Review, Status
from agentexp.store.base import GraphStore

ReviewMode = Literal["none", "missing", "all"]
"""Which units to review with the model: none, those without a current review, or all."""

Progress = Callable[[str, int, int], None]
"""``progress(stage, done, total)`` with stage ``review`` or ``audit``."""


@dataclass
class QualityReport:
    """The units assessed, their current reviews (and what this call reviewed), the
    structural findings, and the audit against the declared reference, if one was given."""

    units: list[ExperienceUnit]
    reviews: dict[str, Review] = field(default_factory=dict)
    review_run: ReviewRun | None = None
    findings: list[Finding] = field(default_factory=list)
    audit: IntrinsicQualityReport | None = None
    cost: Cost = field(default_factory=Cost)

    def review_summary(self, *, lowest: int = 3) -> dict[str, Any]:
        return summarize(self.units, self.reviews, lowest=lowest)


def assess(
    store: GraphStore,
    *,
    llm: LLM | None = None,
    embedder: Embedder | None = None,
    retriever_options: dict[str, Any] | None = None,
    units: Sequence[ExperienceUnit | str] | None = None,
    status: Status | list[Status] | None = None,
    review: ReviewMode = "none",
    diagnostics: bool = True,
    queries: Sequence[str] = (),
    reference: QualityReference | None = None,
    coherence: bool = False,
    judge: bool = False,
    aces: bool = False,
    max_groups: int | None = None,
    before_coherence: CoherenceResult | None = None,
    progress: Progress | None = None,
    language: str = DEFAULT_LANGUAGE,
) -> QualityReport:
    """Assess ``units`` (by default every unit in ``status``, itself defaulting to candidate,
    deferred, and admitted).

    ``review`` asks the model to review units (one call each; needs ``llm``). Diagnostics run
    over the admitted units, with ``queries`` as a representative request set for the
    unreachable check. ``reference`` is audited question by question; ``coherence`` also
    checks candidate pairs found in the library when the reference declares no groups.
    ``judge`` lets the model settle audit items the deterministic checks leave open, and
    ``aces`` adds the ACES rubric to actionability; both need ``llm``."""
    if (review != "none" or judge) and llm is None:
        raise ValueError("reviewing and judging need an LLM")
    if reference is not None:
        unknown = sorted(i for i in reference.unit_ids() if store.get_unit(i) is None)
        if unknown:
            raise ValueError(f"the reference names no such unit: {', '.join(unknown)}")
    if units is None:
        pool = store.list_units(status=REVIEWABLE if status is None else status)
        pool.sort(key=lambda u: u.created_at)
    else:
        pool = [
            u
            for u in (store.get_unit(x) if isinstance(x, str) else x for x in units)
            if u is not None
        ]
    report = QualityReport(units=pool)
    with meter() as metered:
        if review != "none":
            assert llm is not None
            report.review_run = review_units(
                store,
                llm,
                pool,
                redo=review == "all",
                language=language,
                progress=(lambda d, t: progress("review", d, t)) if progress else None,
            )
        report.reviews = current_reviews(store, pool)
        if diagnostics:
            report.findings = diagnose(
                store, embedder, queries=queries, retriever_options=retriever_options
            )
        if reference is not None or coherence:
            evaluator = IntrinsicQualityEvaluator(store, llm=llm if judge else None)
            report.audit = evaluator.evaluate(
                reference or QualityReference(),
                coherence=coherence,
                include_aces_rubric=aces and judge,
                max_groups=max_groups,
                before_coherence=before_coherence,
                progress=(lambda d, t: progress("audit", d, t)) if progress else None,
            )
    report.cost = metered.cost
    return report
