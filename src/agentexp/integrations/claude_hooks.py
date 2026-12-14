"""Claude Code lifecycle hooks adapter: zero-friction experience consultation and ground-truth
trajectory capture without relying on the agent to call bookkeeping tools voluntarily.

Claude Code invokes each hook event as a short-lived subprocess, passing JSON on stdin and
reading JSON from stdout. Active episode state is persisted in store metadata under
``hook_session:<session_id>`` so ``UserPromptSubmit`` -> ``PreToolUse`` -> ``PostToolUse`` ->
``Stop`` share one episode across subprocesses."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from agentexp.integrations.attribution import infer_applied_units
from agentexp.io.trajectories import extract_error
from agentexp.library import ExperienceLibrary
from agentexp.model import Executor, Feedback, FeedbackSource, Outcome, Step, Trajectory, new_id
from agentexp.utilization import (
    AnyTrigger,
    BeforeIrreversibleTrigger,
    Context,
    ErrorTrigger,
    LoopTrigger,
    SituatedGuidance,
    TriggerState,
)

_VERIFIER_RE = re.compile(
    r"\b(?:pytest|py\.test|unittest|cargo\s+test|npm\s+test|pnpm\s+test|yarn\s+test|"
    r"go\s+test|vitest|jest|ruff\s+check|mypy|pyright|tsc)\b",
    re.IGNORECASE,
)


def format_tool_action(tool_name: str, tool_input: Any) -> str:
    """Render a hook tool call concisely, matching ``io.trajectories`` conventions."""
    if isinstance(tool_input, Mapping):
        if tool_name.lower() in ("bash", "shell", "command"):
            cmd = tool_input.get("command") or tool_input.get("cmd")
            if isinstance(cmd, str) and cmd.strip():
                return f"run: {cmd.strip()}"
        return f"{tool_name}({json.dumps(dict(tool_input), ensure_ascii=False)})"
    if isinstance(tool_input, str) and tool_input.strip():
        return f"{tool_name}({tool_input.strip()})"
    return tool_name


def parse_tool_response(
    tool_response: Any, *, explicit_error: str | None = None, is_error: bool = False
) -> tuple[str, str | None]:
    """Extract ``(observation, error)`` from a hook's ``tool_response`` payload."""
    exit_code: int | None = None
    stderr = ""
    if isinstance(tool_response, str):
        observation = tool_response
    elif isinstance(tool_response, Mapping):
        raw_exit = tool_response.get("returncode")
        if raw_exit is None:
            raw_exit = tool_response.get("exit_code", tool_response.get("exitCode"))
        if isinstance(raw_exit, int):
            exit_code = raw_exit
        stdout = str(tool_response.get("stdout") or tool_response.get("output") or "")
        stderr = str(tool_response.get("stderr") or "")
        if stdout or stderr:
            observation = "\n".join(p for p in (stdout, stderr) if p)
        elif "content" in tool_response:
            observation = str(tool_response["content"] or "")
        else:
            observation = json.dumps(dict(tool_response), ensure_ascii=False)
        if tool_response.get("is_error") or tool_response.get("isError"):
            is_error = True
    elif isinstance(tool_response, list):
        parts = [
            str(b.get("text", "")) if isinstance(b, Mapping) else str(b) for b in tool_response
        ]
        observation = "\n".join(p for p in parts if p)
    elif tool_response is None:
        observation = ""
    else:
        observation = str(tool_response)

    error = explicit_error or extract_error(stderr) or extract_error(observation)
    if error is None and exit_code not in (None, 0):
        tail = (stderr.strip() or observation.strip()).splitlines()
        detail = tail[-1][:240] if tail else "non-zero exit"
        error = f"exit code {exit_code}: {detail}"
    if error is None and is_error:
        lines = observation.strip().splitlines()
        error = (lines[-1] if lines else "tool error")[:300]
    return observation, error


def verifier_verdict(
    tool_name: str, tool_input: Any, observation: str, error: str | None
) -> dict[str, str] | None:
    """When a shell tool ran a test/typecheck/lint command, return its objective verdict."""
    cmd = ""
    if isinstance(tool_input, Mapping):
        cmd = str(tool_input.get("command") or tool_input.get("cmd") or "")
    elif isinstance(tool_input, str):
        cmd = tool_input
    if tool_name.lower() not in ("bash", "shell", "command") and not cmd:
        return None
    if not _VERIFIER_RE.search(cmd):
        return None
    outcome: Outcome = "failure" if error else "success"
    summary = (error or observation.strip().splitlines()[-1] if observation.strip() else cmd)[:240]
    return {"outcome": outcome, "text": summary}


def resolve_project_for_cwd(
    library: ExperienceLibrary, cwd: str | None, project_ref: str | None = None
) -> str | None:
    """Resolve an explicit project name/id, or match ``cwd`` against registered project paths
    and names."""
    if project_ref:
        found = library.project(project_ref)
        if found is not None:
            return found.id
    if not cwd:
        return None
    try:
        workdir = Path(cwd).resolve()
    except OSError:
        return None
    projects = library.projects()
    for p in projects:
        if p.path:
            try:
                proj_path = Path(p.path).resolve()
                if workdir == proj_path or proj_path in workdir.parents:
                    return p.id
            except OSError:
                continue
    folder = workdir.name.lower()
    for p in projects:
        if p.name.lower() == folder:
            return p.id
    return None


def _render_hook_context(guidance: SituatedGuidance) -> str:
    body = guidance.render()
    if not body:
        return ""
    reminders = guidance.render_reminders()
    return f"{body}\n\n{reminders}" if reminders else body


def _hook_output(event_name: str, additional_context: str) -> dict[str, Any]:
    if not additional_context.strip():
        return {}
    return {
        "hookSpecificOutput": {
            "hookEventName": event_name,
            "additionalContext": additional_context,
        }
    }


class ClaudeHookHandler:
    """Stateful-via-SQLite handler for Claude Code hook events."""

    def __init__(
        self,
        library: ExperienceLibrary,
        *,
        project: str | None = None,
        executor: str = "claude-code",
        auto_maintain: bool = True,
        spawn_background: bool = False,
        db_path: str | None = None,
        llm_spec: str | None = None,
        embedder_spec: str = "auto",
    ) -> None:
        self.library = library
        self.project_override = project
        self.executor = executor
        self.auto_maintain = auto_maintain
        self.spawn_background = spawn_background
        self.db_path = db_path
        self.llm_spec = llm_spec
        self.embedder_spec = embedder_spec
        self._pre_trigger = BeforeIrreversibleTrigger()
        self._post_trigger = AnyTrigger(ErrorTrigger(), LoopTrigger())

    def handle(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        event_name = str(payload.get("hook_event_name") or payload.get("event") or "")
        session_id = str(payload.get("session_id") or "default")
        cwd = payload.get("cwd")
        cwd_str = str(cwd) if isinstance(cwd, str) else None

        if event_name == "UserPromptSubmit":
            return self._on_prompt(session_id, cwd_str, payload)
        if event_name == "PreToolUse":
            return self._on_pre_tool(session_id, cwd_str, payload)
        if event_name in ("PostToolUse", "PostToolUseFailure"):
            return self._on_post_tool(session_id, cwd_str, event_name, payload)
        if event_name == "Stop":
            return self._on_stop(session_id, payload)
        return {}

    def _meta_key(self, session_id: str) -> str:
        return f"hook_session:{session_id}"

    def _load_state(self, session_id: str) -> dict[str, Any] | None:
        raw = self.library.store.get_meta(self._meta_key(session_id))
        if not raw or raw == "null":
            return None
        try:
            data = json.loads(raw)
            return data if isinstance(data, dict) else None
        except ValueError:
            return None

    def _save_state(self, session_id: str, state: dict[str, Any] | None) -> None:
        self.library.store.set_meta(
            self._meta_key(session_id), json.dumps(state) if state is not None else "null"
        )

    def _context(self, state: Mapping[str, Any]) -> Context:
        tools = list(state.get("tools") or [])
        return Context(
            tools=tools or None,
            executor=self.executor,
            project=state.get("project"),
        )

    def _on_prompt(
        self, session_id: str, cwd: str | None, payload: Mapping[str, Any]
    ) -> dict[str, Any]:
        prompt = str(payload.get("prompt") or payload.get("task") or "").strip()
        if not prompt:
            return {}
        previous = self._load_state(session_id)
        if previous and previous.get("steps"):
            self._finalize(previous, output=None)

        project_id = resolve_project_for_cwd(self.library, cwd, self.project_override)
        episode_id = new_id("ep")
        state: dict[str, Any] = {
            "episode_id": episode_id,
            "task": prompt,
            "project": project_id,
            "tools": [],
            "steps": [],
            "usage_ids": [],
            "verifier": None,
        }
        guidance = self.library.utilize(
            prompt,
            [],
            self._context(state),
            episode_id=episode_id,
        )
        if guidance.usage_id:
            state["usage_ids"].append(guidance.usage_id)
        self._save_state(session_id, state)
        return _hook_output("UserPromptSubmit", _render_hook_context(guidance))

    def _on_pre_tool(
        self, session_id: str, cwd: str | None, payload: Mapping[str, Any]
    ) -> dict[str, Any]:
        state = self._load_state(session_id)
        if state is None:
            return {}
        tool_name = str(payload.get("tool_name") or "tool")
        action = format_tool_action(tool_name, payload.get("tool_input"))
        steps = [Step(**s) for s in state.get("steps") or []]
        decision = self._pre_trigger.decide(
            TriggerState(task=state["task"], history=steps, next_action=action)
        )
        if not decision.consult:
            return {}
        guidance = self.library.utilize(
            state["task"],
            steps,
            self._context(state),
            next_action=action,
            trigger=self._pre_trigger,
            episode_id=state["episode_id"],
        )
        if guidance.usage_id:
            state["usage_ids"].append(guidance.usage_id)
            self._save_state(session_id, state)
        return _hook_output("PreToolUse", _render_hook_context(guidance))

    def _on_post_tool(
        self,
        session_id: str,
        cwd: str | None,
        event_name: str,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        state = self._load_state(session_id)
        if state is None:
            project_id = resolve_project_for_cwd(self.library, cwd, self.project_override)
            state = {
                "episode_id": new_id("ep"),
                "task": "(session task)",
                "project": project_id,
                "tools": [],
                "steps": [],
                "usage_ids": [],
                "verifier": None,
            }
        tool_name = str(payload.get("tool_name") or "tool")
        tool_input = payload.get("tool_input")
        action = format_tool_action(tool_name, tool_input)
        explicit_err = str(payload["error"]) if payload.get("error") else None
        observation, error = parse_tool_response(
            payload.get("tool_response"),
            explicit_error=explicit_err,
            is_error=event_name == "PostToolUseFailure" or bool(payload.get("is_error")),
        )
        step = Step(action=action, observation=observation[:4000], error=error)
        state["steps"].append(step.model_dump())
        if tool_name not in state["tools"]:
            state["tools"].append(tool_name)

        verdict = verifier_verdict(tool_name, tool_input, observation, error)
        if verdict is not None:
            state["verifier"] = verdict

        steps = [Step(**s) for s in state["steps"]]
        decision = self._post_trigger.decide(TriggerState(task=state["task"], history=steps))
        out: dict[str, Any] = {}
        if decision.consult:
            subgoal = decision.reason if "loop:" in decision.reason else None
            guidance = self.library.utilize(
                state["task"],
                steps,
                self._context(state),
                subgoal=subgoal,
                trigger=self._post_trigger,
                episode_id=state["episode_id"],
            )
            if guidance.usage_id:
                state["usage_ids"].append(guidance.usage_id)
            out = _hook_output(event_name, _render_hook_context(guidance))
        self._save_state(session_id, state)
        return out

    def _on_stop(self, session_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        if payload.get("stop_hook_active"):
            return {}
        state = self._load_state(session_id)
        if state is None:
            return {}
        self._save_state(session_id, None)
        last_msg = str(payload.get("last_assistant_message") or "").strip() or None
        if not state.get("steps") and not last_msg:
            return {}
        traj_id = self._finalize(state, output=last_msg)
        return {"recorded_trajectory_id": traj_id} if traj_id else {}

    def _finalize(self, state: Mapping[str, Any], *, output: str | None) -> str | None:
        raw_steps = [Step(**s) for s in state.get("steps") or []]
        if not raw_steps and output:
            raw_steps = [Step(action="answer", observation=output)]
        if not raw_steps:
            return None

        verifier = state.get("verifier")
        outcome: Outcome
        source: FeedbackSource
        note: str
        if isinstance(verifier, Mapping) and verifier.get("outcome") in ("success", "failure"):
            outcome = verifier["outcome"]
            source = "verifier"
            note = str(verifier.get("text") or "")
        elif raw_steps[-1].error:
            outcome = "failure"
            source = "env"
            note = raw_steps[-1].error
        else:
            outcome = "success"
            source = "self"
            note = "completed without tool error"

        feedback = [
            Feedback(
                source=source,
                value=1.0 if outcome == "success" else 0.0,
                text=note,
            )
        ]
        trajectory = Trajectory(
            task=str(state.get("task") or "(session task)"),
            steps=raw_steps,
            output=output,
            outcome=outcome,
            feedback=feedback,
            executor=Executor(
                model=self.executor,
                agent="claude-code",
                tools=list(state.get("tools") or []),
            ),
            project=state.get("project"),
        )
        self.library.add_trajectory(trajectory)
        for uid in state.get("usage_ids") or []:
            ev = self.library.store.get_usage(uid)
            if ev is None:
                continue
            inferred = (
                infer_applied_units(
                    self.library.store, ev.supplied, trajectory, after_step=ev.step or 0
                )
                if ev.applied is None
                else None
            )
            self.library.record_outcome(
                uid, outcome=outcome, applied=inferred, trajectory=trajectory
            )

        if self.spawn_background and self.db_path and self.db_path != ":memory:":
            _spawn_detached_learning(
                self.db_path,
                trajectory.id,
                llm_spec=self.llm_spec,
                embedder_spec=self.embedder_spec,
                auto_maintain=self.auto_maintain,
            )
            return trajectory.id

        formed = self.library.form(trajectory)
        if self.auto_maintain:
            sweep = self.library._sweep_due()
            self.library.maintain(None if sweep else formed.units, sweep=sweep)
        return trajectory.id


def _spawn_detached_learning(
    db_path: str,
    trajectory_id: str,
    *,
    llm_spec: str | None,
    embedder_spec: str,
    auto_maintain: bool,
) -> None:
    cmd = [
        sys.executable,
        "-m",
        "agentexp.cli",
        "_learn-trajectory",
        trajectory_id,
        "--db",
        db_path,
        "--embedder",
        embedder_spec,
    ]
    if llm_spec:
        cmd += ["--llm", llm_spec]
    if not auto_maintain:
        cmd.append("--no-auto-maintain")
    kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(
            subprocess, "DETACHED_PROCESS", 0
        )
    else:
        kwargs["start_new_session"] = True
    subprocess.Popen(cmd, **kwargs)


def claude_hooks_settings(
    db: str,
    *,
    llm: str | None = None,
    embedder: str = "auto",
    project: str | None = None,
    background: bool = True,
) -> dict[str, Any]:
    """Generate a ready-to-merge Claude Code ``settings.json`` ``hooks`` configuration."""
    parts = ["agentexp", "hook", "--db", db]
    if llm:
        parts += ["--llm", llm]
    if embedder and embedder != "auto":
        parts += ["--embedder", embedder]
    if project:
        parts += ["--project", project]
    base_cmd = " ".join(shlex.quote(p) for p in parts)
    stop_cmd = f"{base_cmd} --background" if background else base_cmd

    def entry(command: str, matcher: str | None = None) -> list[dict[str, Any]]:
        item: dict[str, Any] = {"hooks": [{"type": "command", "command": command}]}
        if matcher is not None:
            item["matcher"] = matcher
        return [item]

    return {
        "hooks": {
            "UserPromptSubmit": entry(base_cmd),
            "PreToolUse": entry(base_cmd, matcher="Bash"),
            "PostToolUse": entry(base_cmd),
            "PostToolUseFailure": entry(base_cmd),
            "Stop": entry(stop_cmd),
        }
    }
