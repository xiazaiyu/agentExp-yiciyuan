"""Issues: the units that most need a maintainer's attention, with what is wrong with each.

The review, the diagnostics, and the library's own records each see a different kind of
problem. This module gathers them per unit, so a person can go through low-quality experience
one unit at a time, rather than read each source on its own. Each problem keeps its source and
its own wording; severity only orders the list, it is no score of the unit.

- ``low_score``: the review's mean is below ``low_score`` (high);
- ``weak_criterion``: one criterion scored at most ``weak_criterion``, with the reviewer's
  comment (medium);
- ``failed_use``: the unit was applied in consultations that failed and that maintenance has
  not reviewed yet (high);
- ``low_reliability``: enough observations and a reliability mean below ``low_reliability``
  (medium);
- ``flagged``: maintenance marked the unit for review (a ``review:`` flag) (medium);
- ``long``, ``bound``, ``unreachable``: the structural diagnostics (``bound`` and
  ``unreachable`` medium, ``long`` low).

Units without a current review are counted in the health summary but not listed as issues: no
review is no evidence of a problem. Nothing is written.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from agentexp.evaluation.diagnostics import Finding
from agentexp.model import ExperienceUnit, Review, UsageEvent

IssueKind = Literal[
    "low_score",
    "weak_criterion",
    "failed_use",
    "low_reliability",
    "flagged",
    "long",
    "bound",
    "unreachable",
]
Severity = Literal["high", "medium", "low"]

SEVERITY: dict[IssueKind, Severity] = {
    "low_score": "high",
    "failed_use": "high",
    "weak_criterion": "medium",
    "low_reliability": "medium",
    "flagged": "medium",
    "bound": "medium",
    "unreachable": "medium",
    "long": "low",
}
_RANK: dict[Severity, int] = {"high": 0, "medium": 1, "low": 2}


@dataclass(frozen=True)
class Issue:
    kind: IssueKind
    detail: str
    criterion: str | None = None
    """For ``weak_criterion``: which criterion."""
    count: int = 1
    """For ``failed_use``: how many failed consultations applied the unit."""

    @property
    def severity(self) -> Severity:
        return SEVERITY[self.kind]


@dataclass
class UnitIssues:
    unit: ExperienceUnit
    review: Review | None
    issues: list[Issue] = field(default_factory=list)

    @property
    def severity(self) -> Severity:
        return min((i.severity for i in self.issues), key=_RANK.__getitem__)


def find_issues(
    units: Sequence[ExperienceUnit],
    reviews: dict[str, Review],
    findings: Iterable[Finding] = (),
    usage: Iterable[UsageEvent] = (),
    *,
    low_score: float = 3.0,
    weak_criterion: int = 2,
    low_reliability: float = 0.4,
    min_observations: int = 3,
) -> list[UnitIssues]:
    """The units of ``units`` with at least one issue, most severe first (then lowest review
    score, then id). ``findings`` and ``usage`` about other units are ignored."""
    wanted = {u.id for u in units}
    by_unit: dict[str, list[Issue]] = {u.id: [] for u in units}
    for f in findings:
        if f.unit_id in wanted:
            by_unit[f.unit_id].append(Issue(f.kind, f.detail))
    failures: dict[str, list[str]] = {}
    for ev in usage:
        if ev.reviewed or ev.outcome != "failure":
            continue
        for uid in ev.applied or []:
            if uid in wanted:
                failures.setdefault(uid, []).append(ev.task)
    for u in units:
        found = by_unit[u.id]
        review = reviews.get(u.id)
        if review is not None:
            if review.score < low_score:
                found.insert(0, Issue("low_score", f"{review.score:.1f}/5"))
            for c in review.criteria:
                if c.score <= weak_criterion:
                    found.append(
                        Issue("weak_criterion", f"{c.score}/5: {c.comment}", c.criterion)
                    )
        if u.id in failures:
            tasks = failures[u.id]
            found.append(Issue("failed_use", "; ".join(tasks[:3]), count=len(tasks)))
        r = u.reliability
        if r.observations >= min_observations and r.mean < low_reliability:
            found.append(
                Issue("low_reliability", f"{r.mean:.2f} over {r.observations:g} observations")
            )
        found += [Issue("flagged", f) for f in u.flags if f.startswith("review:")]
    out = [UnitIssues(u, reviews.get(u.id), by_unit[u.id]) for u in units if by_unit[u.id]]
    out.sort(
        key=lambda x: (
            _RANK[x.severity],
            x.review.score if x.review is not None else 6.0,
            x.unit.id,
        )
    )
    return out


def health(
    units: Sequence[ExperienceUnit], reviews: dict[str, Review], issues: Sequence[UnitIssues]
) -> dict[str, Any]:
    """The library at a glance: how many units, how many are reviewed, how many have issues
    by severity and by kind, how many reviewed units have none (``healthy``), and how many
    have none but no review either (``unchecked``)."""
    severity = {"high": 0, "medium": 0, "low": 0}
    kinds: dict[str, int] = {k: 0 for k in SEVERITY}
    for x in issues:
        severity[x.severity] += 1
        for kind in {i.kind for i in x.issues}:
            kinds[kind] += 1
    listed = {x.unit.id for x in issues}
    clean = [u for u in units if u.id not in listed]
    return {
        "units": len(units),
        "reviewed": sum(1 for u in units if u.id in reviews),
        "with_issues": len(issues),
        "healthy": sum(1 for u in clean if u.id in reviews),
        "unchecked": sum(1 for u in clean if u.id not in reviews),
        "severity": severity,
        "kinds": kinds,
    }
