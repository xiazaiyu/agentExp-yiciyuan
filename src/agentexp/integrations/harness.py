"""Agent harness middleware and reference multi-step ReAct loop.

``ExperienceHarness`` wraps tool execution around an ``ExperienceLibrary`` (or ``None`` for a
no-experience baseline) so multi-step agents automatically:
1. consult at task entry (``TaskStartTrigger``);
2. check ``BeforeIrreversibleTrigger`` ahead of destructive actions;
3. capture ground-truth ``Step(action, observation, thought, error)`` records from real tool
   calls and consult again on ``ErrorTrigger`` / ``LoopTrigger``;
4. attach objective ``verifier`` feedback and infer behaviorally applied units when explicit
   attribution was omitted."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field

from agentexp.evaluation.downstream import EvalAgent, EvalTask
from agentexp.integrations.attribution import infer_applied_units, resolve_applied_refs
from agentexp.integrations.claude_hooks import format_tool_action
from agentexp.io.trajectories import extract_error
from agentexp.library import Episode, ExperienceLibrary
from agentexp.llm.base import LLM, complete_json
from agentexp.model import (
    EpisodeEnd,
    Executor,
    Feedback,
    Outcome,
    Step,
    Trajectory,
)
from agentexp.utilization import (
    AnyTrigger,
    BeforeIrreversibleTrigger,
    Context,
    ErrorTrigger,
    LoopTrigger,
    SituatedGuidance,
    TaskStartTrigger,
    TriggerState,
)

ToolFn = Callable[..., Any]
VerifyFn = Callable[[list[Step], str | None], tuple[bool, str] | bool]


class HarnessSession:
    """One multi-step agent episode managed by ``ExperienceHarness``."""

    def __init__(
        self,
        task: str,
        tools: Mapping[str, ToolFn],
        *,
        library: ExperienceLibrary | None = None,
        mode: Literal["closed_loop", "frozen"] = "closed_loop",
        context: Context | None = None,
        task_family: str | None = None,
        attempt_group: str | None = None,
    ) -> None:
        self.task = task
        self.tools = dict(tools)
        self.library = library
        self.mode = mode
        base_ctx = context or Context()
        if base_ctx.tools is None and self.tools:
            base_ctx = base_ctx.model_copy(update={"tools": list(self.tools)})
        self.context = base_ctx
        self.task_family = task_family or base_ctx.task_family
        self.attempt_group = attempt_group
        self.steps: list[Step] = []
        self.active_guidance = SituatedGuidance(decision="none")
        self.latest_update: SituatedGuidance | None = None
        self._explicit_applied: list[str | int] | None = None
        self._pre_trigger = BeforeIrreversibleTrigger()
        self._post_trigger = AnyTrigger(ErrorTrigger(), LoopTrigger())
        self._episode: Episode | None = (
            library.episode(
                task,
                self.context,
                mode=mode,
                trigger=TaskStartTrigger(),
                task_family=self.task_family,
                attempt_group=attempt_group,
            )
            if library is not None
            else None
        )

    def start(self) -> SituatedGuidance:
        """Run the task-entry consultation and return situated guidance (empty if none)."""
        if self._episode is None:
            return self.active_guidance
        guidance = self._episode.maybe_consult()
        if not guidance.is_empty():
            self.active_guidance = guidance
        return guidance

    def prompt_guidance(self) -> str:
        return self.active_guidance.render()

    def prompt_reminders(self) -> str:
        return self.active_guidance.render_reminders()

    def mark_applied(self, refs: Sequence[str | int]) -> None:
        """Record explicit 1-based item numbers or unit ids relied on by the agent."""
        self._explicit_applied = [*(self._explicit_applied or []), *refs]

    def before_tool(
        self, name: str, arguments: Mapping[str, Any] | None = None
    ) -> SituatedGuidance:
        """Consult ``BeforeIrreversibleTrigger`` right before executing a tool."""
        if self._episode is None:
            return SituatedGuidance(decision="not_triggered")
        action = format_tool_action(name, arguments or {})
        guidance = self.library.utilize(  # type: ignore[union-attr]
            self.task,
            self.steps,
            self.context,
            next_action=action,
            trigger=self._pre_trigger,
            episode_id=self._episode.id,
            task_family=self.task_family,
        )
        if guidance.usage_id:
            self._episode.usage_ids.append(guidance.usage_id)
        if not guidance.is_empty():
            self.active_guidance = guidance
            self.latest_update = guidance
        return guidance

    def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        thought: str | None = None,
    ) -> tuple[Step, SituatedGuidance]:
        """Execute ``name(**arguments)``, record the ground-truth ``Step``, and consult on
        ``ErrorTrigger`` / ``LoopTrigger`` when an error or repeated loop is observed."""
        args = dict(arguments or {})
        self.latest_update = None
        pre = self.before_tool(name, args)
        action = format_tool_action(name, args)
        fn = self.tools.get(name)
        if fn is None:
            observation = ""
            error: str | None = f"UnknownToolError: unknown tool {name!r}"
        else:
            try:
                raw = fn(**args)
                observation = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
                error = extract_error(observation)
            except Exception as exc:
                observation = f"{type(exc).__name__}: {exc}"
                error = observation[:300]

        step = Step(action=action, observation=observation, thought=thought, error=error)
        self.steps.append(step)
        if self._episode is None:
            return step, SituatedGuidance(decision="none")

        self._episode.record(step)
        decision = self._post_trigger.decide(
            TriggerState(self.task, self.steps)
        )
        if not decision.consult:
            return step, pre
        subgoal = decision.reason if "loop:" in decision.reason else None
        post = self.library.utilize(  # type: ignore[union-attr]
            self.task,
            self.steps,
            self.context,
            subgoal=subgoal,
            episode_id=self._episode.id,
            task_family=self.task_family,
        )
        if post.usage_id:
            self._episode.usage_ids.append(post.usage_id)
        if not post.is_empty():
            self.active_guidance = post
            self.latest_update = post
            return step, post
        return step, pre

    def finish(
        self,
        output: str | None = None,
        *,
        outcome: Outcome | None = None,
        end: EpisodeEnd = "completed",
        verify: VerifyFn | None = None,
        feedback: Sequence[Feedback] = (),
    ) -> Trajectory:
        """Score, attribute applied units, and close the episode."""
        notes = list(feedback)
        if verify is not None:
            verdict = verify(self.steps, output)
            ok, reason = verdict if isinstance(verdict, tuple) else (bool(verdict), "")
            outcome = "success" if ok else "failure"
            notes.append(
                Feedback(
                    source="verifier",
                    value=1.0 if ok else 0.0,
                    text=reason or ("verified" if ok else "verification failed"),
                )
            )
        elif outcome is None:
            if self.steps and self.steps[-1].error or end == "budget_exhausted":
                outcome = "failure"
            else:
                outcome = "success"

        if self._episode is None:
            return Trajectory(
                task=self.task,
                steps=self.steps,
                output=output,
                feedback=notes,
                outcome=outcome,
                end=end,
                executor=Executor(model=self.context.executor, tools=self.context.tools or []),
                task_family=self.task_family,
                project=self.context.project,
                attempt_group=self.attempt_group,
            )

        assert self.library is not None
        # Resolve explicit references if provided; otherwise infer behaviorally per consultation.
        if self._explicit_applied is not None:
            all_supplied: list[str] = []
            for uid in self._episode.usage_ids:
                ev = self.library.store.get_usage(uid)
                if ev is not None:
                    for s in ev.supplied:
                        if s not in all_supplied:
                            all_supplied.append(s)
            resolved = resolve_applied_refs(all_supplied, self._explicit_applied)
            if resolved is not None:
                self._episode.mark_applied(resolved)
        else:
            probe = Trajectory(
                task=self.task,
                steps=self.steps,
                output=output,
                outcome=outcome,
            )
            inferred_all: set[str] = set()
            for uid in self._episode.usage_ids:
                ev = self.library.store.get_usage(uid)
                if ev is None:
                    continue
                found = infer_applied_units(
                    self.library.store, ev.supplied, probe, after_step=ev.step or 0
                )
                if found:
                    inferred_all.update(found)
            if inferred_all:
                self._episode.mark_applied(sorted(inferred_all))

        return self._episode.finish(outcome, feedback=notes, output=output, end=end)


class ExperienceHarness:
    """Factory that binds a tool map and default context to an ``ExperienceLibrary``."""

    def __init__(
        self,
        tools: Mapping[str, ToolFn],
        *,
        library: ExperienceLibrary | None = None,
        context: Context | None = None,
    ) -> None:
        self.tools = dict(tools)
        self.library = library
        self.context = context

    def session(
        self,
        task: str,
        *,
        library: ExperienceLibrary | None = None,
        mode: Literal["closed_loop", "frozen"] = "closed_loop",
        context: Context | None = None,
        task_family: str | None = None,
        attempt_group: str | None = None,
    ) -> HarnessSession:
        active_lib = self.library if library is None else library
        return HarnessSession(
            task,
            self.tools,
            library=active_lib,
            mode=mode,
            context=context or self.context,
            task_family=task_family,
            attempt_group=attempt_group,
        )


class _ReActStep(BaseModel):
    thought: str = ""
    tool: str | None = None
    args: dict[str, Any] = Field(default_factory=dict)
    answer: str | None = None
    applied: list[int | str] | None = None


_REACT_SYSTEM = """You are a tool-using ReAct agent. At each step, either call one available tool \
to inspect or change the workspace, or give your final "answer" once the task is verified.

Available tools:
{tools}"""


class ReActAgent:
    """Provider-neutral multi-step ReAct agent wired through ``ExperienceHarness``."""

    def __init__(
        self,
        llm: LLM,
        tools: Mapping[str, ToolFn],
        *,
        tool_descriptions: Mapping[str, str] | None = None,
        max_steps: int = 10,
        context: Context | None = None,
    ) -> None:
        self.llm = llm
        self.tools = dict(tools)
        self.tool_descriptions = dict(tool_descriptions or {})
        self.max_steps = max(1, max_steps)
        self.context = context

    def _system_prompt(self, session: HarnessSession) -> str:
        tool_lines = [
            f"- {name}: {self.tool_descriptions.get(name, fn.__doc__ or 'tool')}"
            for name, fn in self.tools.items()
        ]
        base = _REACT_SYSTEM.format(tools="\n".join(tool_lines) or "(none)")
        guidance = session.prompt_guidance()
        return f"{base}\n\n{guidance}" if guidance else base

    def _step_prompt(
        self,
        session: HarnessSession,
        mid_episode_notes: dict[int, str],
    ) -> str:
        lines = [f"Task: {session.task}"]
        if session.steps:
            lines.append("\nInteraction history:")
            for idx, step in enumerate(session.steps):
                if step.thought:
                    lines.append(f"[{idx}] thought: {step.thought}")
                lines.append(f"[{idx}] action: {step.action}")
                lines.append(f"[{idx}] observation: {step.observation}")
                if step.error and step.error not in step.observation:
                    lines.append(f"[{idx}] error: {step.error}")
                if idx in mid_episode_notes:
                    lines.append(f"[{idx}] situated guidance:\n{mid_episode_notes[idx]}")
        lines.append(
            '\nChoose the next step: set "tool" and "args" to run a tool, or leave "tool" null '
            'and set "answer" when finished (and list any 1-based experience item numbers you '
            'relied on in "applied").'
        )
        reminders = session.prompt_reminders()
        if reminders:
            lines.append(f"\n{reminders}")
        return "\n".join(lines)

    def run(
        self,
        task: str,
        *,
        library: ExperienceLibrary | None = None,
        mode: Literal["closed_loop", "frozen"] = "closed_loop",
        context: Context | None = None,
        task_family: str | None = None,
        attempt_group: str | None = None,
        verify: VerifyFn | None = None,
    ) -> Trajectory:
        ctx = context or self.context or Context(executor=getattr(self.llm, "name", None))
        session = HarnessSession(
            task,
            self.tools,
            library=library,
            mode=mode,
            context=ctx,
            task_family=task_family,
            attempt_group=attempt_group,
        )
        session.start()
        mid_notes: dict[int, str] = {}

        for _ in range(self.max_steps):
            decision = complete_json(
                self.llm,
                self._step_prompt(session, mid_notes),
                _ReActStep,
                system=self._system_prompt(session),
            )
            if decision is None:
                return session.finish(
                    None, outcome="failure", end="terminated", verify=verify
                )
            if decision.applied is not None:
                session.mark_applied(decision.applied)
            if not decision.tool:
                return session.finish(decision.answer or "", verify=verify)

            _, updated = session.call_tool(
                decision.tool, decision.args, thought=decision.thought or None
            )
            if not updated.is_empty():
                mid_notes[len(session.steps) - 1] = updated.render()

        return session.finish(None, end="budget_exhausted", verify=verify)

    def as_eval_agent(
        self,
        *,
        tools_factory: Callable[[EvalTask], Mapping[str, ToolFn]] | None = None,
    ) -> EvalAgent:
        """Adapt this ``ReActAgent`` to ``evaluation.downstream.EvalAgent`` (read-only ``frozen``
        mode when a library is given, no experience when ``library is None``)."""

        def _eval(eval_task: EvalTask, library: ExperienceLibrary | None) -> Trajectory:
            active_tools = tools_factory(eval_task) if tools_factory is not None else self.tools
            agent = (
                ReActAgent(
                    self.llm,
                    active_tools,
                    tool_descriptions=self.tool_descriptions,
                    max_steps=self.max_steps,
                    context=self.context,
                )
                if tools_factory is not None
                else self
            )
            merged_ctx = eval_task.context
            if merged_ctx.executor is None:
                merged_ctx = merged_ctx.model_copy(
                    update={"executor": getattr(self.llm, "name", None)}
                )
            traj = agent.run(
                eval_task.task,
                library=library,
                mode="frozen",
                context=merged_ctx,
                task_family=eval_task.family,
            )
            if eval_task.verify is not None:
                ok = eval_task.verify(traj)
                traj = traj.model_copy(update={"outcome": "success" if ok else "failure"})
            return traj

        return _eval
