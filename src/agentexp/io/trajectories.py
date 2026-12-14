"""Turn chat transcripts with tool calls into trajectories T = (q, h, f)."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from typing import Any

from agentexp.model import Executor, Feedback, Outcome, Step, Trajectory

_ERROR_LINE = re.compile(
    r"^\s*(?:"
    r"[A-Za-z_][\w.]*(?:Error|Exception)\b.*"  # Python-style exceptions
    r"|(?:error|fatal|ERROR|FATAL|Error)\b\s*[:\]].*"  # error: / fatal:
    r"|.*\*\*\*.*\bError \d+.*"  # make
    r"|FAILED\b.*"  # test runners
    r")$"
)


def extract_error(text: str | None) -> str | None:
    """The most specific error line in a tool output, or ``None``.

    Tracebacks end with the exception, so the last matching line is kept.
    """
    if not text:
        return None
    matches = [line.strip() for line in text.splitlines() if _ERROR_LINE.match(line)]
    return matches[-1][:300] if matches else None


def from_openai_messages(
    messages: Iterable[Mapping[str, Any]],
    *,
    task: str | None = None,
    outcome: Outcome = "unknown",
    feedback: list[Feedback] | None = None,
    executor: Executor | None = None,
    **fields: Any,
) -> Trajectory:
    """Chat Completions format: assistant ``tool_calls`` become actions and ``tool`` messages
    their observations."""
    steps: list[Step] = []
    by_call: dict[str, int] = {}
    tools: list[str] = []
    first_user: str | None = None
    output: str | None = None
    for msg in messages:
        role, text = msg.get("role"), _text(msg.get("content"))
        if role == "user" and not first_user:  # skip an empty (e.g. image-only) message
            first_user = text or None
        elif role == "assistant":
            calls = msg.get("tool_calls") or []
            for i, call in enumerate(calls):
                fn = call.get("function", {})
                name = fn.get("name", "tool")
                by_call[call.get("id", "")] = len(steps)
                steps.append(
                    Step(
                        action=_action(name, fn.get("arguments")),
                        thought=(text or None) if i == 0 else None,
                    )
                )
                if name not in tools:
                    tools.append(name)
            if not calls and text:
                output = text
        elif role == "tool":
            index = by_call.get(msg.get("tool_call_id", ""))
            if index is not None:
                steps[index] = steps[index].model_copy(
                    update={"observation": text, "error": extract_error(text)}
                )
    return _trajectory(
        task or first_user, steps, output, outcome, feedback, executor, tools, fields
    )


def from_anthropic_messages(
    messages: Iterable[Mapping[str, Any]],
    *,
    task: str | None = None,
    outcome: Outcome = "unknown",
    feedback: list[Feedback] | None = None,
    executor: Executor | None = None,
    **fields: Any,
) -> Trajectory:
    """Messages API format: ``tool_use`` blocks become actions and ``tool_result`` blocks their
    observations; ``is_error`` marks a failed call."""
    steps: list[Step] = []
    by_call: dict[str, int] = {}
    tools: list[str] = []
    first_user: str | None = None
    output: str | None = None
    for msg in messages:
        role, content = msg.get("role"), msg.get("content")
        blocks = content if isinstance(content, list) else [{"type": "text", "text": content or ""}]
        if role == "user":
            texts = [b.get("text", "") for b in blocks if b.get("type") == "text"]
            if first_user is None and any(texts):
                first_user = "\n".join(t for t in texts if t)
            for block in blocks:
                if block.get("type") != "tool_result":
                    continue
                index = by_call.get(block.get("tool_use_id", ""))
                if index is None:
                    continue
                text = _text(block.get("content"))
                error = extract_error(text)
                if block.get("is_error") and not error:
                    error = (text.strip().splitlines() or ["tool error"])[0][:300]
                steps[index] = steps[index].model_copy(update={"observation": text, "error": error})
        elif role == "assistant":
            text = "\n".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
            uses = [b for b in blocks if b.get("type") == "tool_use"]
            for i, use in enumerate(uses):
                name = use.get("name", "tool")
                by_call[use.get("id", "")] = len(steps)
                steps.append(
                    Step(
                        action=_action(name, use.get("input")),
                        thought=(text or None) if i == 0 else None,
                    )
                )
                if name not in tools:
                    tools.append(name)
            if not uses and text:
                output = text
    return _trajectory(
        task or first_user, steps, output, outcome, feedback, executor, tools, fields
    )


def _trajectory(
    task: str | None,
    steps: list[Step],
    output: str | None,
    outcome: Outcome,
    feedback: list[Feedback] | None,
    executor: Executor | None,
    tools: list[str],
    fields: dict[str, Any],
) -> Trajectory:
    if executor is None:
        executor = Executor(tools=tools)
    elif not executor.tools:
        executor = executor.model_copy(update={"tools": tools})
    return Trajectory(
        task=task or "(unspecified task)",
        steps=steps,
        output=output,
        outcome=outcome,
        feedback=feedback or [],
        executor=executor,
        **fields,
    )


def _action(name: str, arguments: Any) -> str:
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return f"{name}({arguments})"
    # Unescaped, so non-ASCII arguments stay readable and searchable.
    return f"{name}({json.dumps(arguments if arguments is not None else {}, ensure_ascii=False)})"


def _text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for part in content:
        if isinstance(part, str):
            parts.append(part)
        elif isinstance(part, Mapping) and part.get("type") == "text":
            parts.append(part.get("text", ""))
    return "\n".join(parts)
