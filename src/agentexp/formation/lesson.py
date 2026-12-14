"""Semantic-level experience: abstract lessons from one trajectory (reflection), from a pair with
opposite outcomes (comparison), or from a group of related trajectories (generalization)."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel

from agentexp.formation.base import (
    CONDITION_KEY_HELP,
    DECISION_GUIDE_HELP,
    DEFAULT_LANGUAGE,
    ConditionOut,
    FormationContext,
    FormationResult,
    ReasonedOut,
    Spans,
    existing_help,
    language_help,
    outcome_types,
)
from agentexp.llm.base import LLM, complete_json
from agentexp.model import (
    Conditions,
    EvidenceRef,
    ExperienceType,
    ExperienceUnit,
    Granularity,
    Lesson,
    Reliability,
    StepSpan,
    Trajectory,
)

_RULES = """Each lesson must:
- be about one problem or decision, complete on its own: "text" says what to do, avoid, or
  check, in one or two sentences readable without these trajectories;
- state when it applies, scoped no wider than the evidence supports (one success does not show
  that every similar failure has the same cause);
- cite the supporting step spans [start, end] (0-based, inclusive).
{decision_guide_help}
{key_help}
Return at most {n} lessons, one per distinct problem. If nothing reusable can be learned, return
an empty list."""


def _rules(n: int, language: str) -> str:
    """The lesson rules, requiring analysis and optional grounded decision_guide."""
    rules = _RULES.format(
        key_help=CONDITION_KEY_HELP, decision_guide_help=DECISION_GUIDE_HELP, n=n
    )
    return f"{rules}\n\n{language_help(language)}"


class _LessonOut(ReasonedOut):
    text: str
    when: str
    conditions: list[ConditionOut] = []
    evidence_spans: Spans = []
    types: list[ExperienceType] = []
    granularity: Granularity = "task"


class _LessonsOut(BaseModel):
    lessons: list[_LessonOut]


class _Cite(BaseModel):
    trajectory: str
    span: StepSpan


class _MultiLessonOut(ReasonedOut):
    text: str
    when: str
    conditions: list[ConditionOut] = []
    evidence: list[_Cite] = []
    types: list[ExperienceType] = []
    granularity: Granularity = "task"


class _MultiLessonsOut(BaseModel):
    lessons: list[_MultiLessonOut]


def _lesson_unit(
    out: _LessonOut | _MultiLessonOut,
    evidence: list[EvidenceRef],
    types: list[ExperienceType],
    trajectory: Trajectory,
    formed_by: str,
) -> ExperienceUnit:
    return ExperienceUnit(
        title=out.title,
        guidance=Lesson(text=out.text, analysis=out.analysis, decision_guide=out.decision_guide),
        conditions=Conditions(when=out.when, items=[c.to_condition() for c in out.conditions]),
        evidence=evidence,
        reliability=Reliability(label_source=trajectory.label_source()),
        types=out.types or types,
        granularity=out.granularity,
        application="decision",
        formed_by=formed_by,
        task_family=trajectory.task_family,
    )


class ReflectiveLessonFormer:
    """Reflects on one trajectory and its feedback (Reflexion-style, but retained across
    episodes). Needs an LLM."""

    name = "reflective"

    def __init__(
        self, llm: LLM, max_lessons: int = 3, *, language: str = DEFAULT_LANGUAGE
    ) -> None:
        self.llm = llm
        self.language = language
        self.max_lessons = max_lessons

    def form(self, trajectory: Trajectory, context: FormationContext) -> FormationResult:
        prompt = (
            "Form reusable experience for an LLM agent from this task trajectory.\n\n"
            f"{trajectory.render()}\n\n"
            + existing_help(context.existing)
            + _rules(self.max_lessons, self.language)
        )
        out = complete_json(self.llm, prompt, _LessonsOut)
        if out is None:
            return FormationResult(errors=[f"{self.name}: no valid lessons returned"])
        units = [
            _lesson_unit(
                lesson,
                [
                    EvidenceRef(trajectory_id=trajectory.id, step_span=span, derived=True)
                    for span in lesson.evidence_spans
                ],
                outcome_types(trajectory),
                trajectory,
                self.name,
            )
            for lesson in out.lessons[: self.max_lessons]
        ]
        return FormationResult(units=units)


class ContrastiveLessonFormer:
    """Compares the trajectory with an earlier attempt at a comparable task that ended the other
    way (ExpeL/AutoGuide-style). Does nothing when no such attempt is available."""

    name = "contrastive"

    def __init__(
        self, llm: LLM, max_lessons: int = 2, *, language: str = DEFAULT_LANGUAGE
    ) -> None:
        self.llm = llm
        self.language = language
        self.max_lessons = max_lessons

    def form(self, trajectory: Trajectory, context: FormationContext) -> FormationResult:
        other = _opposite(trajectory, context.history)
        if other is None:
            return FormationResult()
        labels = {"A": trajectory, "B": other}
        prompt = (
            "Two attempts at comparable tasks ended differently. Find what distinguished them "
            'and state it as lessons. Cite evidence as {"trajectory": "A" or "B", '
            '"span": [start, end]}.\n\n'
            f"Attempt A ({trajectory.outcome}):\n{trajectory.render()}\n\n"
            f"Attempt B ({other.outcome}):\n{other.render()}\n\n"
            + existing_help(context.existing)
            + "Make sure the difference you name is not explained by a different environment or "
            "task difficulty.\n" + _rules(self.max_lessons, self.language)
        )
        return _multi(
            self.llm, prompt, labels, trajectory, self.name, ["comparative"], self.max_lessons
        )


class GeneralizingLessonFormer:
    """Abstracts lessons shared by a group of related trajectories (same task family). Does
    nothing until ``min_group`` trajectories are available."""

    name = "generalizing"

    def __init__(
        self,
        llm: LLM,
        min_group: int = 3,
        max_lessons: int = 3,
        *,
        language: str = DEFAULT_LANGUAGE,
    ) -> None:
        self.llm = llm
        self.language = language
        self.min_group = min_group
        self.max_lessons = max_lessons

    def form(self, trajectory: Trajectory, context: FormationContext) -> FormationResult:
        group = [trajectory] + [
            t
            for t in context.history
            if t.id != trajectory.id
            and trajectory.task_family is not None
            and t.task_family == trajectory.task_family
        ]
        if len(group) < self.min_group:
            return FormationResult()
        labels = {f"T{i + 1}": t for i, t in enumerate(group)}
        body = "\n\n".join(f"{label} ({t.outcome}):\n{t.render()}" for label, t in labels.items())
        prompt = (
            "These trajectories come from related tasks. State lessons that several of them "
            'support. Cite evidence as {"trajectory": "T1", "span": [start, end]}, citing '
            "every trajectory that supports a lesson.\n\n"
            f"{body}\n\n"
            + existing_help(context.existing)
            + _rules(self.max_lessons, self.language)
        )
        return _multi(self.llm, prompt, labels, trajectory, self.name, [], self.max_lessons)


def _multi(
    llm: LLM,
    prompt: str,
    labels: dict[str, Trajectory],
    trajectory: Trajectory,
    formed_by: str,
    types: list[ExperienceType],
    max_lessons: int,
) -> FormationResult:
    out = complete_json(llm, prompt, _MultiLessonsOut)
    if out is None:
        return FormationResult(errors=[f"{formed_by}: no valid lessons returned"])
    units = []
    for lesson in out.lessons[:max_lessons]:
        evidence = [
            EvidenceRef(trajectory_id=labels[label].id, step_span=c.span, derived=True)
            for c in lesson.evidence
            # Labels are written by the model: "a" or " T1" still name a trajectory.
            if (label := c.trajectory.strip().upper()) in labels
        ]
        units.append(_lesson_unit(lesson, evidence, types, trajectory, formed_by))
    return FormationResult(units=units)


def _opposite(trajectory: Trajectory, history: Sequence[Trajectory]) -> Trajectory | None:
    """The latest attempt that ended the other way: at the same goal if one is recorded
    (same ``attempt_group``), else in the same task family. Without either, nothing says two
    trajectories are comparable, and a contrast between unrelated tasks would credit the
    outcome to whatever differs between them."""
    wanted = {"success": "failure", "failure": "success"}.get(trajectory.outcome)
    if wanted is None:
        return None
    others = [t for t in history if t.id != trajectory.id and t.outcome == wanted]
    for same in (
        lambda t: trajectory.attempt_group is not None
        and t.attempt_group == trajectory.attempt_group,
        lambda t: trajectory.task_family is not None and t.task_family == trajectory.task_family,
    ):
        matches = [t for t in others if same(t)]
        if matches:
            return matches[-1]
    return None
