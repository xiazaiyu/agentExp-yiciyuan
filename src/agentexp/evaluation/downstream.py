"""Downstream evaluation (survey sections 7.4 and 7.5): does experience change which tasks an
agent solves, at what cost, and do updates keep adding capability?

Every protocol runs each condition on its own fork of the library, so no condition sees
another's consultations or updates, and nothing an evaluation does reaches the library under
test. The agent only reads experience: it receives a library (or ``None`` for the
no-experience control) and returns a trajectory. Updating conditions form and maintain from
that trajectory *after* it is scored, so a task is always scored before the agent learns from
it, and audit runs never feed back into learning.

Protocols:

- ``compare_access`` (7.4.1-7.4.2): a frozen repository against no access, with task-level
  gains and harms, a matched budget for the control, and preparation versus per-use cost.
  Supports the claim of fixed experience reuse.
- ``stream_comparison`` (7.5.2): an updating copy against a copy frozen at the start, along one
  task stream, by window and within task families, with regressions. Compatible with, not
  proof of, feedback-driven sustained improvement.
- ``checkpoint_audit`` (7.5.1): learning configurations from one shared start, audited on a
  shared task set at common checkpoints with updates off; acquisition, retention, and
  regressions per checkpoint.
- ``mechanism_contrast`` (7.5.4): from a checkpoint audit of two mechanisms, immediate use,
  learning gains, their difference in differences, and the area under the learning curve per
  unit of cost.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel

from agentexp.cost import meter
from agentexp.mechanism import formed_under
from agentexp.model import Cost, Feedback, Trajectory, new_id
from agentexp.utilization.context import Context

if TYPE_CHECKING:
    from agentexp.library import ExperienceLibrary

FeedbackAccess = Literal["trajectory", "verifier"]


# --- tasks, agents, runs ------------------------------------------------------------------


@dataclass
class EvalTask:
    """A task for evaluation. ``verify`` scores a run independently of the agent's own
    outcome label; without it the trajectory's outcome is the score."""

    task: str
    family: str | None = None
    context: Context = field(default_factory=Context)
    verify: Callable[[Trajectory], bool] | None = None
    id: str = field(default_factory=lambda: new_id("task"))


EvalAgent = Callable[[EvalTask, "ExperienceLibrary | None"], Trajectory]
"""Runs the agent on a task with read-only access to a library (``None``: no experience). It
may consult (``utilize``, or an episode in ``frozen`` mode) but must not form, maintain, or
otherwise change the library; the protocols check this."""


class Run(BaseModel):
    task_id: str
    family: str | None = None
    condition: str
    repeat: int = 0
    success: bool
    attempts: int = 1
    steps: int = 0
    cost: Cost = Cost()


class RepositoryState(BaseModel):
    """What a library held at a point in an evaluation, for the record a claim needs."""

    units: dict[str, int] = {}
    history_records: int = 0
    mechanism: str | None = None
    """The learning mechanism the library runs."""
    formed_under: dict[str, int] = {}
    """Units by the mechanism they were formed under (``unknown`` for imported ones)."""

    @classmethod
    def of(cls, library: ExperienceLibrary) -> RepositoryState:
        units = library.store.list_units()
        counts: dict[str, int] = {}
        for u in units:
            counts[u.status] = counts.get(u.status, 0) + 1
        return cls(
            units=counts,
            history_records=sum(len(library.store.history(u.id)) for u in units),
            mechanism=library.mechanism.id,
            formed_under=formed_under(units),
        )


def _fingerprint(library: ExperienceLibrary | None) -> tuple:
    """The repository's contents. Consultations and the trajectories a frozen episode stores
    are records of use, not changes to experience, and do not count."""
    if library is None:
        return ()
    return tuple(sorted((u.id, u.version, u.status) for u in library.store.list_units()))


def _attempt(
    agent: EvalAgent, task: EvalTask, library: ExperienceLibrary | None
) -> tuple[Trajectory, bool, Cost]:
    before = _fingerprint(library)
    with meter() as metered:
        trajectory = agent(task, library)
    if _fingerprint(library) != before:
        raise RuntimeError(
            f"the agent changed the library while running {task.id}; evaluated runs must only "
            "read experience (use utilize() or an episode in frozen mode)"
        )
    success = task.verify(trajectory) if task.verify else trajectory.outcome == "success"
    return trajectory, success, metered.cost


def _run(
    agent: EvalAgent,
    task: EvalTask,
    library: ExperienceLibrary | None,
    condition: str,
    repeat: int = 0,
    attempts: int = 1,
) -> tuple[Run, Trajectory]:
    """Up to ``attempts`` tries; the run succeeds if any does, and pays for all it made."""
    total = Cost()
    made = 0
    while True:
        trajectory, success, cost = _attempt(agent, task, library)
        made += 1
        total = total + cost
        if success or made >= max(1, attempts):
            break
    run = Run(
        task_id=task.id,
        family=task.family,
        condition=condition,
        repeat=repeat,
        success=success,
        attempts=made,
        steps=len(trajectory.steps),
        cost=total,
    )
    return run, trajectory


def _learn(
    library: ExperienceLibrary,
    task: EvalTask,
    trajectory: Trajectory,
    success: bool,
    feedback: FeedbackAccess,
) -> Cost:
    """Form and maintain from a scored trajectory, as a closed-loop episode would."""
    updates: dict = {}
    if trajectory.task_family is None and task.family is not None:
        updates["task_family"] = task.family
    if feedback == "verifier":
        updates["outcome"] = "success" if success else "failure"
        updates["feedback"] = [
            *trajectory.feedback,
            Feedback(source="verifier", value=float(success), text="evaluation verdict"),
        ]
    trajectory = trajectory.model_copy(update=updates) if updates else trajectory
    with meter() as metered:
        formed = library.form(trajectory)
        library.maintain(formed.units, sweep=library._sweep_due())
    return metered.cost


# --- statistics ---------------------------------------------------------------------------


class Difference(BaseModel):
    """Mean of paired differences (a - b) with its standard error; ``inf`` below two pairs."""

    a: float
    b: float
    difference: float
    stderr: float
    n: int

    @classmethod
    def paired(cls, a: Sequence[bool], b: Sequence[bool]) -> Difference:
        n = len(a)
        if n == 0:
            return cls(a=0.0, b=0.0, difference=0.0, stderr=math.inf, n=0)
        diffs = [int(x) - int(y) for x, y in zip(a, b, strict=True)]
        mean = sum(diffs) / n
        stderr = math.inf
        if n > 1:
            stderr = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1) / n)
        return cls(a=sum(a) / n, b=sum(b) / n, difference=mean, stderr=stderr, n=n)


def _total(runs: Sequence[Run]) -> Cost:
    return sum((r.cost for r in runs), Cost())


# --- 7.4: fixed experience reuse ------------------------------------------------------------


class Transitions(BaseModel):
    """Tasks split by whether each condition solved them (in most of its repeats). Gains and
    harms cancel in a mean; the split shows both."""

    both: list[str] = []
    only_with: list[str] = []
    only_without: list[str] = []
    neither: list[str] = []


class AccessReport(BaseModel):
    runs: list[Run]
    success: Difference
    """With access (a) against without (b), paired by task and repeat."""
    transitions: Transitions
    cost_with: Cost
    cost_without: Cost
    preparation: Cost
    """Formation and maintenance the library had spent before the comparison: a one-time cost
    to set against recurring use, over a stated number of uses."""
    baseline_attempts: int

    def preparation_per_use(self, uses: int) -> Cost:
        """Preparation spread over ``uses`` later consultations. State the number used."""
        if uses <= 0:
            raise ValueError("uses must be positive")
        return Cost.model_validate(
            {
                name: (value / uses if isinstance(value, float) else value // uses)
                for name, value in self.preparation.model_dump().items()
            }
        )


def compare_access(
    agent: EvalAgent,
    library: ExperienceLibrary,
    tasks: Sequence[EvalTask],
    *,
    repeats: int = 1,
    baseline_attempts: int = 1,
) -> AccessReport:
    """The same agent, tasks, and conditions with and without a frozen repository.

    The no-experience control may get ``baseline_attempts`` tries per task, the budget the
    experience spends elsewhere; report its cost next to the gain either way."""
    frozen = library.fork()
    preparation = sum(
        (c for kind, c in library.costs().items() if kind != "consultation"), Cost()
    )
    runs: list[Run] = []
    try:
        for repeat in range(max(1, repeats)):
            for task in tasks:
                arms = [("with", frozen, 1), ("without", None, baseline_attempts)]
                for name, lib, attempts in arms if repeat % 2 == 0 else arms[::-1]:
                    runs.append(_run(agent, task, lib, name, repeat, attempts)[0])
    finally:
        frozen.close()
    with_runs = [r for r in runs if r.condition == "with"]
    without_runs = [r for r in runs if r.condition == "without"]
    key = lambda r: (r.repeat, r.task_id)  # noqa: E731
    with_runs.sort(key=key)
    without_runs.sort(key=key)
    return AccessReport(
        runs=runs,
        success=Difference.paired(
            [r.success for r in with_runs], [r.success for r in without_runs]
        ),
        transitions=_transitions(tasks, with_runs, without_runs),
        cost_with=_total(with_runs),
        cost_without=_total(without_runs),
        preparation=preparation,
        baseline_attempts=baseline_attempts,
    )


def _solved(runs: Sequence[Run]) -> set[str]:
    by_task: dict[str, list[bool]] = {}
    for r in runs:
        by_task.setdefault(r.task_id, []).append(r.success)
    return {t for t, results in by_task.items() if sum(results) * 2 > len(results)}


def _transitions(
    tasks: Sequence[EvalTask], a: Sequence[Run], b: Sequence[Run]
) -> Transitions:
    sa, sb = _solved(a), _solved(b)
    split = Transitions()
    for t in tasks:
        bucket = {
            (True, True): split.both,
            (True, False): split.only_with,
            (False, True): split.only_without,
            (False, False): split.neither,
        }[(t.id in sa, t.id in sb)]
        bucket.append(t.id)
    return split


# --- 7.5.2: updating against frozen along a stream -----------------------------------------


class Window(BaseModel):
    index: int
    tasks: list[str]
    rates: dict[str, float]
    difference: Difference
    """Updating (a) against frozen (b) on this window's tasks."""
    by_family: dict[str, Difference]
    state: RepositoryState
    """The updating copy at the end of the window."""


class StreamReport(BaseModel):
    runs: list[Run]
    windows: list[Window]
    overall: Difference
    regressions: list[str]
    """Tasks the frozen copy solved and the updating copy did not."""
    update_cost: Cost
    run_cost: dict[str, Cost]
    feedback: FeedbackAccess


def stream_comparison(
    agent: EvalAgent,
    library: ExperienceLibrary,
    stream: Sequence[EvalTask],
    *,
    window: int = 10,
    no_experience: bool = False,
    feedback: FeedbackAccess = "trajectory",
) -> StreamReport:
    """Each task is attempted by an updating copy and by a copy frozen at the start (and,
    with ``no_experience``, by the agent without a library) before the updating copy learns
    from it. Declare the stream and windows before running; randomized task order keeps
    windows comparable, and within-family differences remove shifts in the family mix.

    ``feedback`` sets what the learner sees: the trajectory as the agent returned it, or the
    evaluation verdict added as verifier feedback."""
    updating, frozen = library.fork(), library.fork()
    conditions: list[tuple[str, ExperienceLibrary | None]] = [
        ("updating", updating),
        ("frozen", frozen),
    ]
    if no_experience:
        conditions.append(("none", None))
    runs: list[Run] = []
    windows: list[Window] = []
    update_cost = Cost()
    size = max(1, window)
    try:
        for start in range(0, len(stream), size):
            chunk = stream[start : start + size]
            for task in chunk:
                learned_from: tuple[Trajectory, bool] | None = None
                for name, lib in conditions:
                    run, trajectory = _run(agent, task, lib, name)
                    runs.append(run)
                    if name == "updating":
                        learned_from = (trajectory, run.success)
                update_cost = update_cost + _learn(updating, task, *learned_from, feedback)
            windows.append(_window(len(windows), chunk, runs, conditions, updating))
    finally:
        updating.close()
        frozen.close()
    upd = [r for r in runs if r.condition == "updating"]
    frz = [r for r in runs if r.condition == "frozen"]
    return StreamReport(
        runs=runs,
        windows=windows,
        overall=Difference.paired([r.success for r in upd], [r.success for r in frz]),
        regressions=[
            a.task_id for a, b in zip(upd, frz, strict=True) if b.success and not a.success
        ],
        update_cost=update_cost,
        run_cost={name: _total([r for r in runs if r.condition == name]) for name, _ in conditions},
        feedback=feedback,
    )


def _window(index, chunk, runs, conditions, updating) -> Window:
    ids = {t.id for t in chunk}
    in_window = [r for r in runs if r.task_id in ids]
    by = {name: [r for r in in_window if r.condition == name] for name, _ in conditions}
    rates = {name: (sum(r.success for r in rs) / len(rs) if rs else 0.0) for name, rs in by.items()}
    families: dict[str, Difference] = {}
    for family in sorted({t.family for t in chunk if t.family is not None}):
        u = [r.success for r in by["updating"] if r.family == family]
        f = [r.success for r in by["frozen"] if r.family == family]
        families[family] = Difference.paired(u, f)
    return Window(
        index=index,
        tasks=[t.id for t in chunk],
        rates=rates,
        difference=Difference.paired(
            [r.success for r in by["updating"]], [r.success for r in by["frozen"]]
        ),
        by_family=families,
        state=RepositoryState.of(updating),
    )


# --- 7.5.1 and 7.5.4: frozen-checkpoint audits ---------------------------------------------


@dataclass
class LearningConfig:
    """One learning configuration in a checkpoint audit. All start from the same library.

    ``configure`` returns the library this configuration learns with, from a fork of the
    shared start: ``lambda lib: lib.fork(formers=..., provenance=Provenance(...))`` sets a
    mechanism. Its version and provenance are read from the library's mechanism registry,
    not declared here, so the report names the mechanism that actually ran."""

    name: str
    experience: bool = True
    updates: bool = True
    configure: Callable[[ExperienceLibrary], ExperienceLibrary] | None = None


NO_EXPERIENCE = LearningConfig("no_experience", experience=False, updates=False)
FIXED_REPOSITORY = LearningConfig("fixed_repository", updates=False)
REPOSITORY_UPDATES = LearningConfig("repository_updates")


class Checkpoint(BaseModel):
    config: str
    after: int
    """Stream tasks seen before this audit."""
    success: float
    solved: list[str]
    acquired: list[str]
    """Solved now, not at the previous checkpoint."""
    retained: list[str]
    """Solved at the previous checkpoint and still solved."""
    regressed: list[str]
    """Solved at the previous checkpoint, not now."""
    cost: Cost
    """Stream runs and updates up to this checkpoint; audits are not counted."""
    state: RepositoryState | None = None


class AuditReport(BaseModel):
    configs: dict[str, dict[str, Any]]
    """Per configuration: experience and updates on or off, and for those with a library
    the mechanism id, its parent, its provenance, and the parts of the spec it changes
    relative to the shared start."""
    checkpoints: list[Checkpoint]
    stream_runs: list[Run]
    audit_runs: list[Run]
    feedback: FeedbackAccess

    def curve(self, config: str) -> list[Checkpoint]:
        return [c for c in self.checkpoints if c.config == config]


def checkpoint_audit(
    agent: EvalAgent,
    library: ExperienceLibrary,
    stream: Sequence[EvalTask],
    audit: Sequence[EvalTask],
    *,
    checkpoints: Sequence[int],
    configs: Sequence[LearningConfig] = (NO_EXPERIENCE, FIXED_REPOSITORY, REPOSITORY_UPDATES),
    repeats: int = 1,
    feedback: FeedbackAccess = "trajectory",
) -> AuditReport:
    """Run every configuration over the same stream from the same start, pausing at each
    checkpoint (a count of stream tasks seen; include 0 for a pre-acquisition audit) to run
    the shared audit tasks on a throwaway fork with updates off. Audit outcomes never reach
    learning. Keep audit tasks out of the stream: a held-out audit measures transfer, not
    recall."""
    names = [c.name for c in configs]
    if len(set(names)) != len(names):
        raise ValueError("configuration names must be distinct")
    marks = sorted(set(checkpoints))
    if not marks or marks[0] < 0 or marks[-1] > len(stream):
        raise ValueError("checkpoints must lie between 0 and the stream length")

    libs: dict[str, ExperienceLibrary | None] = {}
    opened: list[ExperienceLibrary] = []  # every copy made here, closed at the end
    try:
        for c in configs:
            if not c.experience:
                libs[c.name] = None
                continue
            start = library.fork()
            opened.append(start)
            configured = c.configure(start) if c.configure else start
            libs[c.name] = configured
            if configured.store is not start.store:  # configured onto a copy of its own
                opened.append(configured)
        return _checkpoints(
            agent, library, stream, audit, marks, configs, libs, repeats, feedback
        )
    finally:
        for lib in opened:
            lib.close()


def _checkpoints(
    agent: EvalAgent,
    library: ExperienceLibrary,
    stream: Sequence[EvalTask],
    audit: Sequence[EvalTask],
    marks: list[int],
    configs: Sequence[LearningConfig],
    libs: dict[str, ExperienceLibrary | None],
    repeats: int,
    feedback: FeedbackAccess,
) -> AuditReport:

    stream_runs: list[Run] = []
    audit_runs: list[Run] = []
    results: list[Checkpoint] = []
    spent = {c.name: Cost() for c in configs}
    previous: dict[str, set[str]] = {}

    def audit_all(after: int) -> None:
        for c in configs:
            lib = libs[c.name]
            snapshot = lib.fork() if lib is not None else None  # updates stay off
            try:
                runs = [
                    _run(agent, task, snapshot, c.name, repeat)[0]
                    for repeat in range(max(1, repeats))
                    for task in audit
                ]
            finally:
                if snapshot is not None:
                    snapshot.close()
            audit_runs.extend(runs)
            solved = _solved(runs)
            before = previous.get(c.name)
            results.append(
                Checkpoint(
                    config=c.name,
                    after=after,
                    success=sum(r.success for r in runs) / len(runs) if runs else 0.0,
                    solved=sorted(solved),
                    acquired=sorted(solved - before) if before is not None else [],
                    retained=sorted(solved & before) if before is not None else [],
                    regressed=sorted(before - solved) if before is not None else [],
                    cost=spent[c.name],
                    state=RepositoryState.of(lib) if lib is not None else None,
                )
            )
            previous[c.name] = solved

    if marks[0] == 0:
        audit_all(0)
    for i, task in enumerate(stream, start=1):
        for c in configs:
            lib = libs[c.name]
            run, trajectory = _run(agent, task, lib, c.name)
            stream_runs.append(run)
            spent[c.name] = spent[c.name] + run.cost
            if lib is not None and c.updates:
                spent[c.name] = spent[c.name] + _learn(lib, task, trajectory, run.success, feedback)
        if i in marks:
            audit_all(i)

    return AuditReport(
        configs={c.name: _describe_config(c, libs[c.name], library) for c in configs},
        checkpoints=results,
        stream_runs=stream_runs,
        audit_runs=audit_runs,
        feedback=feedback,
    )


def _describe_config(
    config: LearningConfig, lib: ExperienceLibrary | None, start: ExperienceLibrary
) -> dict[str, Any]:
    described: dict[str, Any] = {"experience": config.experience, "updates": config.updates}
    if lib is not None:
        record = lib.mechanism
        described |= {
            "mechanism": record.id,
            "parent": record.parent_id,
            "changes": record.changes(start.mechanism),
            **record.provenance.model_dump(),
        }
    return described


class MechanismContrast(BaseModel):
    """Two mechanisms from a shared start (7.5.4). ``immediate`` compares their use of the
    shared repository before acquisition; ``gain_*`` is each one's change from its own
    starting score; ``difference_in_differences`` is revised gain minus original gain. Final
    scores and gains can rank the mechanisms differently; report both."""

    original: str
    revised: str
    pre: dict[str, float]
    post: dict[str, float]
    immediate: float
    gain_original: float
    gain_revised: float
    difference_in_differences: float
    area: dict[str, float]
    """Area under each checkpoint curve (success over stream tasks seen)."""
    cost: dict[str, float]
    area_per_cost: dict[str, float]
    cost_measure: str
    mechanisms: dict[str, str]
    """Each configuration's mechanism id."""
    changes: list[str]
    """Parts of the mechanism spec the revision changes (``formers``, ``policy``, ``code``,
    ...)."""
    produced_by: str
    """Who produced the revision. Only ``agent`` supports the claim that the agent improved
    its own learning; otherwise this is a comparison of two mechanisms."""
    carried_forward: dict[str, bool]
    """Whether every unit formed along the stream was formed under the configuration's own
    mechanism, so the revision kept shaping later rounds."""
    formed: dict[str, dict[str, int]]
    """Units formed along the stream, by the mechanism they were formed under."""


def mechanism_contrast(
    report: AuditReport,
    original: str,
    revised: str,
    *,
    cost_measure: str = "seconds",
) -> MechanismContrast:
    """Needs a checkpoint at 0 (the pre-acquisition audit) and at least one after it.
    ``cost_measure`` names the ``Cost`` field the area is divided by (``seconds``,
    ``llm_calls``, ``tokens``, ...)."""
    curves = {name: report.curve(name) for name in (original, revised)}
    ids: dict[str, str] = {}
    for name, curve in curves.items():
        if len(curve) < 2 or curve[0].after != 0:
            raise ValueError(f"{name}: needs a checkpoint at 0 and one after it")
        state = curve[0].state
        if state is None or state.mechanism is None:
            raise ValueError(f"{name}: a configuration without experience has no mechanism")
        ids[name] = state.mechanism
    if ids[original] == ids[revised]:
        raise ValueError(
            "both configurations run the same mechanism; their difference comes from the "
            "repository, not the learning mechanism"
        )
    formed = {n: _formed_along(c) for n, c in curves.items()}
    pre = {n: c[0].success for n, c in curves.items()}
    post = {n: c[-1].success for n, c in curves.items()}
    area = {n: _area(c) for n, c in curves.items()}
    cost = {n: float(getattr(c[-1].cost, cost_measure)) for n, c in curves.items()}
    gain_o, gain_r = post[original] - pre[original], post[revised] - pre[revised]
    return MechanismContrast(
        original=original,
        revised=revised,
        pre=pre,
        post=post,
        immediate=pre[revised] - pre[original],
        gain_original=gain_o,
        gain_revised=gain_r,
        difference_in_differences=gain_r - gain_o,
        area=area,
        cost=cost,
        area_per_cost={n: (area[n] / cost[n] if cost[n] else math.inf) for n in curves},
        cost_measure=cost_measure,
        mechanisms=ids,
        changes=list(report.configs[revised].get("changes", [])),
        produced_by=str(report.configs[revised].get("produced_by", "")),
        carried_forward={n: set(formed[n]) <= {ids[n]} for n in curves},
        formed=formed,
    )


def _formed_along(curve: Sequence[Checkpoint]) -> dict[str, int]:
    first, last = curve[0].state, curve[-1].state
    if first is None or last is None:  # no library, so nothing formed
        return {}
    grown = {
        k: n - first.formed_under.get(k, 0) for k, n in last.formed_under.items()
    }
    return {k: n for k, n in grown.items() if n > 0}


def _area(curve: Sequence[Checkpoint]) -> float:
    pairs = zip(curve, curve[1:], strict=False)
    return sum((b.after - a.after) * (a.success + b.success) / 2 for a, b in pairs)
