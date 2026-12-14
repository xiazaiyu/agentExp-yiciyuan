"""Usage statistics. Utility, unlike reliability, depends on the executor and task, so it is
estimated from usage events rather than stored on the unit.

Two estimates are kept apart. ``utility()`` is the success rate of episodes in which the unit
was applied; it ranks candidates but cannot say whether the unit was needed, because it
mixes the unit's contribution with how hard its tasks were. ``utility_gain()`` compares
those episodes with episodes of the same task family in which the unit was not applied, and
is what maintenance uses to decide that a unit no longer pays off. Both are observational:
the agent chose what to apply, so a paired comparison through a runner remains the stronger
evidence."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field

from agentexp.model import UsageEvent
from agentexp.store.base import GraphStore


@dataclass(frozen=True)
class UtilityEstimate:
    """Beta(alpha, beta) over episodes in which the unit was applied: success vs failure."""

    alpha: float = 1.0
    beta: float = 1.0

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def observations(self) -> float:
        return self.alpha + self.beta - 2.0


@dataclass(frozen=True)
class StratumGain:
    task_family: str | None
    applied: int
    applied_successes: int
    baseline: int
    baseline_successes: int


@dataclass(frozen=True)
class UtilityGain:
    """Success rate with the unit applied minus the rate without it, within task families.

    Each family's rates are Beta(1, 1) posterior means; families are weighted by the number of
    episodes that applied the unit. Families with no baseline episode cannot be compared and
    are left out, so ``applied`` counts only compared episodes. ``gain`` is ``None`` when no
    family can be compared."""

    gain: float | None = None
    stderr: float = math.inf
    applied: int = 0
    baseline: int = 0
    strata: list[StratumGain] = field(default_factory=list)

    def bounds(self, z: float) -> tuple[float, float]:
        if self.gain is None:
            return -math.inf, math.inf
        return self.gain - z * self.stderr, self.gain + z * self.stderr

    def describe(self) -> str:
        if self.gain is None:
            return "no comparable episodes without the unit"
        return (
            f"gain {self.gain:+.2f} ± {self.stderr:.2f} over {self.applied} applied and "
            f"{self.baseline} baseline episodes"
        )


@dataclass
class _EpisodeRecord:
    family: str | None
    outcome: str
    applied: set[str] = field(default_factory=set)
    considered: set[str] = field(default_factory=set)
    error_triggered: bool = False


def _episode_records(
    events: Iterable[UsageEvent],
    executor: str | None,
    task_family: str | None = None,
) -> dict[str, _EpisodeRecord]:
    """One record per episode: task family, outcome, applied units, units considered (retrieved,
    selected, supplied, or applied), and whether any consultation fired on an error trigger.

    Several consultations of one episode share its outcome; counting each would weigh a
    long episode as many. Events without an episode id stand for themselves. Only success
    and failure count."""
    episodes: dict[str, _EpisodeRecord] = {}
    for event in events:
        if event.outcome not in ("success", "failure"):
            continue
        if executor is not None and event.executor != executor:
            continue
        if task_family is not None and event.task_family != task_family:
            continue
        key = event.episode_id or event.id
        rec = episodes.get(key)
        if rec is None:
            rec = _EpisodeRecord(family=event.task_family, outcome=event.outcome)
            episodes[key] = rec
        elif rec.family is None and event.task_family is not None:
            rec.family = event.task_family
        rec.outcome = event.outcome
        applied = set(event.applied or [])
        rec.applied |= applied
        rec.considered |= set(event.retrieved) | set(event.selected) | set(event.supplied) | applied
        if "error" in (event.trigger or "").lower():
            rec.error_triggered = True
    return episodes


def utility(
    store: GraphStore,
    unit_id: str,
    *,
    executor: str | None = None,
    task_family: str | None = None,
) -> UtilityEstimate:
    """Only applied units with a known outcome count: retrieval or supply alone is not use."""
    successes = failures = 0
    episodes = _episode_records(store.usage_for(unit_id), executor, task_family)
    for rec in episodes.values():
        if unit_id not in rec.applied:
            continue
        if rec.outcome == "success":
            successes += 1
        else:
            failures += 1
    return UtilityEstimate(alpha=1.0 + successes, beta=1.0 + failures)


def utility_gain(
    store: GraphStore,
    unit_id: str,
    *,
    executor: str | None = None,
    events: Iterable[UsageEvent] | None = None,
) -> UtilityGain:
    """Compare episodes that applied the unit with comparable baseline episodes that did not.

    Stratifying by ``(task_family, error_triggered)`` keeps error-recovery units (consulted
    only after an error) from being compared against smooth error-free runs, and when
    ``task_family`` is unset (``None``), only counterfactual episodes in which ``unit_id`` was
    at least retrieved/considered enter the baseline rather than unrelated tasks across the
    whole repository."""
    counts: dict[tuple[str | None, bool], list[int]] = {}
    events = store.list_usage() if events is None else events
    for rec in _episode_records(events, executor).values():
        if rec.family is None and unit_id not in rec.considered:
            continue
        key = (rec.family, rec.error_triggered)
        c = counts.setdefault(key, [0, 0, 0, 0])
        offset = 0 if unit_id in rec.applied else 2
        c[offset] += 1
        c[offset + 1] += rec.outcome == "success"

    strata = [
        StratumGain(
            f"{family or '(retrieved)'}:error" if err else family,
            n_w,
            s_w,
            n_o,
            s_o,
        )
        for (family, err), (n_w, s_w, n_o, s_o) in counts.items()
        if n_w and n_o
    ]
    if not strata:
        return UtilityGain()

    total = sum(s.applied for s in strata)
    gain = variance = 0.0
    for s in strata:
        weight = s.applied / total
        p_w, v_w = _beta(s.applied_successes, s.applied)
        p_o, v_o = _beta(s.baseline_successes, s.baseline)
        gain += weight * (p_w - p_o)
        variance += weight**2 * (v_w + v_o)
    return UtilityGain(
        gain=gain,
        stderr=math.sqrt(variance),
        applied=total,
        baseline=sum(s.baseline for s in strata),
        strata=strata,
    )


def _beta(successes: int, n: int) -> tuple[float, float]:
    """Mean and variance of the Beta(1 + successes, 1 + failures) posterior."""
    a, b = 1.0 + successes, 1.0 + n - successes
    return a / (a + b), a * b / ((a + b) ** 2 * (a + b + 1))


def usage_counts(store: GraphStore, unit_id: str) -> dict[str, int]:
    counts = {"retrieved": 0, "selected": 0, "supplied": 0, "applied": 0}
    for event in store.usage_for(unit_id):
        counts["retrieved"] += unit_id in event.retrieved
        counts["selected"] += unit_id in event.selected
        counts["supplied"] += unit_id in event.supplied
        counts["applied"] += unit_id in (event.applied or [])
    return counts

