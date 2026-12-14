"""Procedural-level experience: turn a successful trajectory into reusable steps."""

from __future__ import annotations

from collections.abc import Callable

from agentexp.formation.base import (
    CONDITION_KEY_HELP,
    DECISION_GUIDE_HELP,
    DEFAULT_LANGUAGE,
    ConditionOut,
    FormationContext,
    FormationResult,
    ReasonedOut,
    existing_help,
    language_help,
    modifies_environment,
    write_permission,
)
from agentexp.llm.base import LLM, complete_json
from agentexp.model import (
    Condition,
    Conditions,
    EvidenceRef,
    ExperienceUnit,
    Procedure,
    Reliability,
    StepSpan,
    Trajectory,
)

Verifier = Callable[[ExperienceUnit], Trajectory]
"""Replays a candidate procedure and returns the resulting trajectory."""


class _ProcedureOut(ReasonedOut):
    name: str = ""
    description: str = ""
    steps: list[str] = []
    params: dict[str, str] = {}
    preconditions: list[str] = []
    termination: str | None = None
    when: str = ""
    conditions: list[ConditionOut] = []
    evidence_span: StepSpan | None = None


_PROMPT = """Turn this successful trajectory into a reusable procedure for comparable tasks.

{trajectory}

Keep only the steps that the outcome depended on. Replace task-specific values with named
parameters written as {{param}} and describe each parameter. State preconditions, when to stop,
and the conditions under which the procedure applies. evidence_span is the [start, end] step
range (0-based, inclusive) that the procedure is drawn from. If the trajectory contains no
reusable multi-step workflow (or existing experience already covers it), return {{"name": "",
"steps": []}}.

{existing}{decision_guide_help} For a procedure, the analysis says what the workflow is for and
what goes wrong without it.

{key_help}"""


class ProcedureFormer:
    """Without an LLM, keeps the trajectory's actions in order as steps. With an LLM, extracts a
    parameterized workflow (AWM-style). An optional ``verifier`` replays the candidate; a failed
    replay rejects it, and the replay trajectory becomes evidence either way."""

    name = "procedure"

    def __init__(
        self,
        llm: LLM | None = None,
        verifier: Verifier | None = None,
        *,
        language: str = DEFAULT_LANGUAGE,
    ) -> None:
        self.llm = llm
        self.language = language
        self.verifier = verifier

    def form(self, trajectory: Trajectory, context: FormationContext) -> FormationResult:
        if trajectory.outcome != "success" or not trajectory.steps:
            return FormationResult()
        if self.llm is not None:
            unit, error = self._from_llm(trajectory, context)
            if error:
                return FormationResult(errors=[error])
        else:
            unit = self._heuristic(trajectory)
        if unit is None:
            return FormationResult()
        result = FormationResult(units=[unit])
        if self.verifier is not None:
            replay = self.verifier(unit)
            ok = replay.outcome == "success"
            unit.evidence.append(
                EvidenceRef(trajectory_id=replay.id, role="supports" if ok else "contradicts")
            )
            unit.reliability = unit.reliability.observe(supports=ok)
            result.trajectories.append(replay)
            if not ok:
                result.units, result.rejected = [], [(unit, "verification replay failed")]
        return result

    def _heuristic(self, trajectory: Trajectory) -> ExperienceUnit | None:
        steps: list[str] = []
        for step in trajectory.steps:
            if step.action and (not steps or steps[-1] != step.action):
                steps.append(step.action)
        # One action is not a workflow: a single-turn answer would become "1. answer".
        if len(set(steps)) < 2:
            return None
        span = (0, len(trajectory.steps) - 1)
        zh = self.language == "zh"
        conditions = [
            Condition(
                kind="tool",
                statement=f"可以使用 {t} 工具" if zh else f"the {t} tool is available",
                key=f"tool:{t}",
            )
            for t in trajectory.executor.tools
        ]
        # Following the steps repeats their changes, so permission to make them is essential.
        if any(modifies_environment(s) for s in steps):
            conditions.append(write_permission(True, self.language))
        return ExperienceUnit(
            guidance=Procedure(
                name=trajectory.task,
                description="按顺序完成该任务的步骤。"
                if zh
                else "Steps that completed this task, in order.",
                steps=steps,
            ),
            conditions=Conditions(
                when=f"类似的任务：{trajectory.task}" if zh else f"Tasks like: {trajectory.task}",
                items=conditions,
            ),
            evidence=[EvidenceRef(trajectory_id=trajectory.id, step_span=span)],
            reliability=Reliability(label_source=trajectory.label_source()),
            types=["success"],
            application="procedure_reuse",
            formed_by=self.name,
            task_family=trajectory.task_family,
        )

    def _from_llm(
        self, trajectory: Trajectory, context: FormationContext
    ) -> tuple[ExperienceUnit | None, str | None]:
        if self.llm is None:
            return None, None
        prompt = _PROMPT.format(
            trajectory=trajectory.render(),
            existing=existing_help(context.existing),
            key_help=CONDITION_KEY_HELP,
            decision_guide_help=DECISION_GUIDE_HELP,
        )
        prompt += f"\n\n{language_help(self.language)}"
        out = complete_json(self.llm, prompt, _ProcedureOut)
        if out is None:
            return None, f"{self.name}: no valid procedure returned"
        if not out.steps or not out.name.strip() or out.evidence_span is None:
            return None, None
        return (
            ExperienceUnit(
                title=out.title,
                guidance=Procedure(
                    name=out.name,
                    description=out.description,
                    steps=out.steps,
                    params=out.params,
                    preconditions=out.preconditions,
                    termination=out.termination,
                    analysis=out.analysis,
                    decision_guide=out.decision_guide,
                ),
                conditions=Conditions(
                    when=out.when, items=[c.to_condition() for c in out.conditions]
                ),
                evidence=[
                    EvidenceRef(
                        trajectory_id=trajectory.id, step_span=out.evidence_span, derived=True
                    )
                ],
                reliability=Reliability(label_source=trajectory.label_source()),
                types=["success"],
                application="procedure_reuse",
                formed_by=self.name,
                task_family=trajectory.task_family,
            ),
            None,
        )
