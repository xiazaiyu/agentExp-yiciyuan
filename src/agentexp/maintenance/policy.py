"""Maintenance policy and the plan that maintenance proposes before applying it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel

from agentexp.model import CheckLevel, Cost, ExperienceUnit
from agentexp.utilization.context import Context

Operation = Literal[
    "admit",
    "defer",
    "reject",
    "absorb",
    "merge",
    "refine",
    "retire",
    "flag",
    "drop_evidence",
    "consolidate_region",
]

@dataclass
class CheckTask:
    """A task for a paired or collection check, with the context it would be run in.

    Selection checks a unit's conditions against ``context`` (and a judge against ``task``),
    so a check runs the unit only where the library would actually supply it."""

    task: str
    context: Context = field(default_factory=Context)


def check_tasks(tasks: list[str | CheckTask]) -> list[CheckTask]:
    return [t if isinstance(t, CheckTask) else CheckTask(t) for t in tasks]


@dataclass
class MaintenancePolicy:
    # admission
    duplicate_threshold: float = 0.92
    defer_self_labeled: bool = False
    admit_authored: bool = True
    trust_packs: bool = False
    """Units from a pack carry another library's claims about authorship and evidence, which
    this library cannot check. Unless trusted, they are admitted only on a paired or
    collection check and otherwise wait as deferred."""
    judge_support: bool = False
    """With an LLM, ask whether the cited trajectory segments support each candidate."""
    paired_tasks: list[str | CheckTask] = field(default_factory=list)
    """Tasks on which a candidate is compared with and without its guidance (needs a runner).
    Tasks on which selection would not supply the candidate are skipped."""
    collection_tasks: list[str | CheckTask] = field(default_factory=list)
    """Tasks on which the library is compared with and without the candidate (needs a runner).
    Tasks on which the library would not supply the candidate are skipped."""
    check_repeats: int = 1
    """Runs of each arm per task; agents are stochastic, and one run per arm says little."""
    min_gain: float = 0.0
    confidence_z: float = 1.0
    """Width of the interval around an estimated gain, in standard errors. A check passes when
    the lower bound exceeds ``min_gain``, fails when the upper bound does not, and otherwise
    leaves the candidate deferred. Retirement on observed gain uses the upper bound."""
    # refinement
    review_failures: bool = True
    protect_authored: bool = True
    """Never rewrite a human-authored unit; flag it for its authors instead."""
    # consolidation
    consolidate: bool = True
    # organization
    judge_relations: bool = False
    """With an LLM, ask how each newly admitted unit relates to its nearest admitted units
    (``requires``, ``conflicts_with``, ``alternative_to``); one call per unit."""
    # retirement
    retire_below: float = 0.3
    min_observations: float = 5
    min_applied: int = 5
    """Episodes that applied the unit before its observed gain can retire it."""
    min_baseline: int = 5
    """Comparable episodes without the unit before its observed gain can retire it."""
    max_retire_gain: float = 0.0
    """Retire when the upper bound of the observed gain is at or below this."""
    nominate_regions: bool = True
    """Flag regions worth consolidating jointly (``review:region:<id>``): related admitted
    units of one task family, at least ``region_min_units`` of them, or at least two when one
    was refined ``region_refinements`` times. Nomination changes no guidance."""
    region_min_units: int = 3
    region_refinements: int = 3
    consolidate_regions: bool = False
    """Replace nominated regions in a sweep, with a model and a runner configured; each
    replacement must pass the region checks (see ``agentexp.maintenance.regions``)."""
    region_max_tasks: int = 20
    """Recorded requests a region replacement is checked against for coverage."""
    protect_coverage: bool = True
    """Before retiring a unit for lack of observed gain, keep it (flagged for review) when an
    admitted unit requires it, or when it is the only admitted unit keyed to one of its error
    symptoms: a rarely needed recovery can still prevent a costly failure, and a unit that
    seems redundant may hold the one prerequisite the others lack. Retirement for low
    reliability (wrong guidance) is not held."""
    nominate_below: float = 0.2
    """A success rate this low among episodes that applied the unit flags it for review. It
    does not retire it: the rate mixes the unit's contribution with how hard its tasks were."""


Stage = Literal["admission", "consolidation", "refinement", "retirement"]


class MaintenanceDecision(BaseModel):
    operation: Operation
    stage: Stage | None = None
    unit_id: str
    check_level: CheckLevel = "none"
    reason: str = ""
    target_id: str | None = None
    unit: ExperienceUnit | None = None
    patch: dict[str, Any] | None = None


class MaintenancePlan(BaseModel):
    decisions: list[MaintenanceDecision] = []
    reviewed_usage: list[str] = []
    notes: list[str] = []
    """Why nominated work was not done (for example a region replacement that failed its
    checks)."""
    gains: dict[str, dict[str, Any]] = {}
    """Observed gain per admitted unit from a sweep; applying the plan caches it for
    selection, which ranks by it (downweighting) once it rests on enough episodes."""
    applied: bool = False
    cost: Cost = Cost()
    """What planning (and applying, once applied) spent, agent runs for checks included."""

    def summary(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for d in self.decisions:
            counts[d.operation] = counts.get(d.operation, 0) + 1
        return counts
