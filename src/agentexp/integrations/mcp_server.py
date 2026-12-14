"""MCP server: give any MCP client (Claude Code, Claude Desktop, Cursor, ...) access to an
experience library. Run with ``agentexp mcp --db exp.db``.

The tools mirror the lifecycle: ``exp_consult`` supplies situated guidance, ``exp_revise`` (with
a model) re-adapts it after feedback, ``exp_feedback`` reports what was applied and how the
episode ended, ``exp_record_trajectory`` turns a finished episode into candidates,
``exp_propose`` submits one candidate, and ``exp_show`` inspects a unit.
"""

from __future__ import annotations

import atexit
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Literal

from pydantic import BaseModel

from agentexp.integrations.attribution import infer_applied_units, resolve_applied_refs
from agentexp.library import ExperienceLibrary
from agentexp.model import (
    Condition,
    Conditions,
    EvidenceRef,
    Executor,
    ExperienceUnit,
    Feedback,
    FeedbackSource,
    Lesson,
    Outcome,
    Procedure,
    Step,
    Trajectory,
    new_id,
)
from agentexp.utilization import Context, SituatedGuidance, adapter_from_name, usage_counts

INSTRUCTIONS = """Experience library for this agent.
- Call exp_consult at the start of a task, after an unexpected error, and before an action that
  is hard to undo. Pass the episode_id it returns to later consultations of the same task.
  Treat what it returns as guidance to check against current observations, not as
  instructions; current observations take precedence.
- When the task ends, call exp_feedback with the usage_id of each consultation, the outcome,
  and the unit_ids you actually followed.
- Then call exp_record_trajectory with the actions you took, what you observed, the outcome,
  and the episode_id, so the library can form experience from the episode."""


class StepInput(BaseModel):
    action: str
    observation: str = ""
    error: str | None = None


_REMEMBERED = 200
"""Consultations kept for exp_revise; older ones can no longer be revised."""


class ExperienceTools:
    """The tool logic, independent of the MCP transport."""

    def __init__(
        self,
        library: ExperienceLibrary,
        *,
        auto_maintain: bool = True,
        background: bool = False,
    ) -> None:
        self.library = library
        self.auto_maintain = auto_maintain
        self.background = background
        self._supplied: dict[str, tuple[SituatedGuidance, str, Context]] = {}
        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="agentexp-mcp")
            if background
            else None
        )
        self._futures: list[Future[Any]] = []
        self.background_errors: list[str] = []

    def wait(self, timeout: float | None = None) -> None:
        """Wait for queued background formation/maintenance tasks to finish."""
        for fut in list(self._futures):
            fut.result(timeout=timeout)
        self._futures = [f for f in self._futures if not f.done()]

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

    def consult(
        self,
        task: str,
        recent_steps: list[dict[str, Any]] | None = None,
        subgoal: str | None = None,
        tools: list[str] | None = None,
        permissions: list[str] | None = None,
        executor: str | None = None,
        next_action: str | None = None,
        project: str | None = None,
        facts: dict[str, bool | str] | None = None,
        task_family: str | None = None,
        episode_id: str | None = None,
        adapter: str | None = None,
    ) -> dict[str, Any]:
        history = [Step(**s) for s in recent_steps or []]
        context = Context(
            tools=tools,
            permissions=permissions,
            facts=facts or {},
            executor=executor,
            task_family=task_family,
            project=self._project(project),
        )
        override = adapter_from_name(adapter, self.library.llm) if adapter else None
        episode_id = episode_id or new_id("ep")
        g = self.library.utilize(
            task,
            history,
            context,
            subgoal=subgoal,
            next_action=next_action,
            episode_id=episode_id,
            adapter=override,
        )
        self._remember(g, task, context)
        unit_ids = g.unit_ids()
        return {
            "decision": g.decision,
            "adapter": g.adapter,
            "usage_id": g.usage_id,
            "episode_id": episode_id,
            "unit_ids": unit_ids,
            "item_map": {str(n): uid for n, uid in enumerate(unit_ids, 1)},
            "repeated_unit_ids": [i.unit_id for i in g.items if i.repeated],
            "strategy": g.strategy.model_dump(mode="json") if g.strategy else None,
            "guidance": g.render() or "No applicable experience.",
            "reminders": g.render_reminders(),
            "reason": g.reason,
        }

    def revise(
        self, usage_id: str, feedback: str, recent_steps: list[dict[str, Any]] | None = None
    ) -> dict[str, Any]:
        if usage_id not in self._supplied:
            return {"error": f"no guidance to revise for {usage_id}; consult again"}
        if self.library.llm is None:
            return {"error": "revising guidance needs a model (agentexp mcp --llm ...)"}
        guidance, task, context = self._supplied[usage_id]
        history = [Step(**s) for s in recent_steps or []]
        revised = self.library.revise(guidance, feedback, task, history, context)
        if not revised.is_empty():
            self._remember(revised, task, context)
        unit_ids = revised.unit_ids()
        return {
            "decision": revised.decision,
            "usage_id": usage_id,
            "unit_ids": unit_ids,
            "item_map": {str(n): uid for n, uid in enumerate(unit_ids, 1)},
            "guidance": revised.render() or "No applicable experience.",
            "reminders": revised.render_reminders(),
            "reason": revised.reason,
        }

    def _remember(self, guidance: SituatedGuidance, task: str, context: Context) -> None:
        if guidance.usage_id and not guidance.is_empty():
            self._supplied[guidance.usage_id] = (guidance, task, context)
            while len(self._supplied) > _REMEMBERED:
                del self._supplied[next(iter(self._supplied))]

    def record_trajectory(
        self,
        task: str,
        steps: list[dict[str, Any]],
        outcome: Outcome,
        output: str | None = None,
        feedback: str | None = None,
        feedback_source: FeedbackSource = "self",
        task_family: str | None = None,
        project: str | None = None,
        episode_id: str | None = None,
    ) -> dict[str, Any]:
        events = self.library.store.usage_for_episode(episode_id) if episode_id else []
        # What the consultations already said about the episode need not be repeated here.
        executor = next((e.executor for e in events if e.executor), None)
        task_family = task_family or next((e.task_family for e in events if e.task_family), None)
        scope = self._project(project) or next((e.project for e in events if e.project), None)
        trajectory = Trajectory(
            task=task,
            steps=[Step(**s) for s in steps],
            output=output,
            outcome=outcome,
            feedback=[Feedback(source=feedback_source, text=feedback)] if feedback else [],
            executor=Executor(model=executor),
            task_family=task_family,
            project=scope,
        )
        self.library.add_trajectory(trajectory)
        for event in events:
            # An outcome already reported stands if this record does not know it.
            known = event.outcome if outcome == "unknown" else outcome
            inferred = (
                infer_applied_units(
                    self.library.store,
                    event.supplied,
                    trajectory,
                    after_step=event.step or 0,
                )
                if event.applied is None
                else None
            )
            self.library.record_outcome(
                event.id, outcome=known, applied=inferred, trajectory=trajectory
            )
        if self._executor is not None:
            self._futures = [f for f in self._futures if not f.done()]
            self._futures.append(self._executor.submit(self._run_learning, trajectory))
            return {
                "status": "queued",
                "trajectory_id": trajectory.id,
                "linked_consultations": [e.id for e in events],
                "candidates": [],
                "rejected": [],
                "maintenance": None,
            }
        result, plan = self._learn(trajectory)
        return {
            "status": "completed",
            "trajectory_id": trajectory.id,
            "linked_consultations": [e.id for e in events],
            "candidates": [u.id for u in result.units],
            "rejected": [reason for _, reason in result.rejected],
            "maintenance": plan.summary() if plan else None,
        }

    def _learn(self, trajectory: Trajectory):
        result = self.library.form(trajectory)
        plan = None
        if self.auto_maintain:
            sweep = self.library._sweep_due()
            plan = self.library.maintain(None if sweep else result.units, sweep=sweep)
        return result, plan

    def _run_learning(self, trajectory: Trajectory) -> None:
        try:
            self._learn(trajectory)
        except Exception as exc:  # pragma: no cover - defensive background guard
            self.background_errors.append(f"{trajectory.id}: {exc}")

    def _project(self, ref: str | None) -> str | None:
        """A project by id or name; an unknown one is ignored (general scope)."""
        found = self.library.project(ref) if ref else None
        return found.id if found else None

    def feedback(
        self, usage_id: str, outcome: Outcome, applied: list[str] | None = None
    ) -> dict[str, Any]:
        existing = self.library.store.get_usage(usage_id)
        if existing is None:
            return {"error": f"no consultation {usage_id}; pass the usage_id exp_consult returned"}
        resolved = resolve_applied_refs(existing.supplied, applied)
        event = self.library.record_outcome(usage_id, outcome=outcome, applied=resolved)
        return {"usage_id": event.id, "outcome": event.outcome, "applied": event.applied}

    def propose(
        self,
        guidance: str,
        when: str,
        trajectory_id: str | None = None,
        step_span: list[int] | None = None,
        form: Literal["lesson", "procedure"] = "lesson",
        steps: list[str] | None = None,
        name: str | None = None,
        analysis: str = "",
        decision_guide: str = "",
        not_when: list[str] | None = None,
        title: str = "",
    ) -> dict[str, Any]:
        carrier = (
            Procedure(
                name=name or "procedure",
                description=guidance,
                steps=steps or [],
                analysis=analysis,
                decision_guide=decision_guide,
            )
            if form == "procedure"
            else Lesson(text=guidance, analysis=analysis, decision_guide=decision_guide)
        )
        if step_span and len(step_span) != 2:
            return {"error": "step_span must be [first step, last step]"}
        evidence = (
            [
                EvidenceRef(
                    trajectory_id=trajectory_id,
                    step_span=(step_span[0], step_span[1]) if step_span else None,
                )
            ]
            if trajectory_id
            else []
        )
        unit = ExperienceUnit(
            title=title,
            guidance=carrier,
            conditions=Conditions(
                when=when,
                items=[
                    Condition(kind="task", statement=s, excludes=True)
                    for s in not_when or []
                    if s.strip()
                ],
            ),
            evidence=evidence,
            formed_by="agent:proposed",
        )
        self.library.store.put_unit(unit, operation="propose", reason="proposed by the agent")
        if not self.auto_maintain:
            return {"unit_id": unit.id, "decision": "candidate", "reason": "awaiting maintenance"}
        plan = self.library.maintain([unit])
        decision = next(d for d in plan.decisions if d.unit_id == unit.id)
        return {"unit_id": unit.id, "decision": decision.operation, "reason": decision.reason}

    def show(self, unit_id: str) -> dict[str, Any]:
        unit = self.library.get(unit_id)
        if unit is None:
            return {"error": f"no unit {unit_id}"}
        review = self.library.review_of(unit_id)
        return {
            "unit": unit.model_dump(mode="json"),
            "history": [
                {
                    "version": h.version,
                    "operation": h.operation,
                    "check_level": h.check_level,
                    "reason": h.reason,
                    "at": h.created_at.isoformat(),
                }
                for h in self.library.store.history(unit_id)
            ],
            "relations": [
                {"type": r.type, "src": r.src, "dst": r.dst, "check": r.check}
                for r in self.library.store.relations(unit_id, direction="both")
            ],
            "usage": usage_counts(self.library.store, unit_id),
            "review": review.model_dump(mode="json") if review else None,
        }


def create_server(
    library: ExperienceLibrary,
    *,
    auto_maintain: bool = True,
    background: bool = False,
):
    try:
        from mcp.server.mcpserver import MCPServer
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError('The MCP server needs: pip install "agentexp[mcp]"') from exc

    tools = ExperienceTools(library, auto_maintain=auto_maintain, background=background)
    if background:
        atexit.register(tools.close)
    server = MCPServer("agentexp", instructions=INSTRUCTIONS)

    @server.tool(
        name="exp_consult",
        description="Get guidance from earlier tasks for the current decision. Returns a "
        "usage_id to report back with exp_feedback, or no guidance if nothing applies. "
        "Before an action that is hard to undo, pass it as next_action, so pitfalls known for "
        "that action are found. Keep any reminders in view at each later step of the task. "
        "Pass the project (name or id) you work in, so its own experience ranks first. Pass "
        "the facts you know about the environment and the kind of task (task_family), and "
        "reuse the returned episode_id for every consultation of the same task.",
    )
    def exp_consult(
        task: str,
        recent_steps: list[StepInput] | None = None,
        subgoal: str | None = None,
        tools_available: list[str] | None = None,
        permissions: list[str] | None = None,
        executor: str | None = None,
        next_action: str | None = None,
        project: str | None = None,
        facts: dict[str, bool | str] | None = None,
        task_family: str | None = None,
        episode_id: str | None = None,
        adapter: str | None = None,
    ) -> dict[str, Any]:
        steps = [s.model_dump() for s in recent_steps or []]
        return tools.consult(
            task,
            steps,
            subgoal,
            tools_available,
            permissions,
            executor,
            next_action,
            project,
            facts,
            task_family,
            episode_id,
            adapter,
        )

    @server.tool(
        name="exp_record_trajectory",
        description="Record a finished episode (task, steps, outcome) so the library can form "
        "experience from it. Experience is proposed as candidates and admitted by maintenance.",
    )
    def exp_record_trajectory(
        task: str,
        steps: list[StepInput],
        outcome: Outcome,
        output: str | None = None,
        feedback: str | None = None,
        feedback_source: FeedbackSource = "self",
        task_family: str | None = None,
        project: str | None = None,
        episode_id: str | None = None,
    ) -> dict[str, Any]:
        return tools.record_trajectory(
            task,
            [s.model_dump() for s in steps],
            outcome,
            output,
            feedback,
            feedback_source,
            task_family,
            project,
            episode_id,
        )

    if library.llm is not None:

        @server.tool(
            name="exp_revise",
            description="Revise guidance from exp_consult after what you observed shows it "
            "does not fit. Pass its usage_id and the feedback. A consultation can be revised "
            "only a few times; then consult again or go on without it.",
        )
        def exp_revise(
            usage_id: str, feedback: str, recent_steps: list[StepInput] | None = None
        ) -> dict[str, Any]:
            return tools.revise(usage_id, feedback, [s.model_dump() for s in recent_steps or []])

    @server.tool(
        name="exp_feedback",
        description="Report the outcome of an episode and which supplied unit_ids you actually "
        "applied. Only applied units count toward their measured usefulness.",
    )
    def exp_feedback(
        usage_id: str, outcome: Outcome, applied: list[str] | None = None
    ) -> dict[str, Any]:
        return tools.feedback(usage_id, outcome, applied)

    @server.tool(
        name="exp_propose",
        description="Propose one piece of experience. Cite the trajectory (and step span) it "
        "comes from; candidates without evidence are rejected. Give the analysis (what goes "
        "wrong and why) and, where your evidence shows signals, checks, or alternative "
        "trade-offs, the decision_guide (how to decide and verify at execution time), so the "
        "experience transfers to differently described tasks. List situations in which it "
        "should not be followed in not_when.",
    )
    def exp_propose(
        guidance: str,
        when: str,
        trajectory_id: str | None = None,
        step_span: list[int] | None = None,
        form: Literal["lesson", "procedure"] = "lesson",
        steps: list[str] | None = None,
        name: str | None = None,
        analysis: str = "",
        decision_guide: str = "",
        not_when: list[str] | None = None,
        title: str = "",
    ) -> dict[str, Any]:
        return tools.propose(
            guidance,
            when,
            trajectory_id,
            step_span,
            form,
            steps,
            name,
            analysis,
            decision_guide,
            not_when,
            title,
        )

    @server.tool(
        name="exp_show",
        description="Inspect an experience unit: guidance, conditions, evidence, reliability, "
        "version history, relations, and usage counts.",
    )
    def exp_show(unit_id: str) -> dict[str, Any]:
        return tools.show(unit_id)

    return server
