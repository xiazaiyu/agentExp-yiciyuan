"""Behavioral attribution helpers for agent harnesses, hooks, and MCP sessions.

When an agent finishes an episode without explicitly reporting which supplied units it relied on,
``infer_applied_units`` checks whether subsequent actions or output concretely carried out a
supplied unit's directive or steps (beyond words already present in the task prompt). Explicit
agent reports always take precedence."""

from __future__ import annotations

from collections.abc import Sequence

from agentexp.model import Lesson, Precedent, Procedure, Trajectory
from agentexp.store.base import GraphStore
from agentexp.text import content_words


def infer_applied_units(
    store: GraphStore,
    supplied_ids: Sequence[str],
    trajectory: Trajectory,
    *,
    after_step: int = 0,
) -> list[str] | None:
    """Subset of ``supplied_ids`` whose concrete directive terms appear in actions executed from
    ``after_step`` onward (or in ``trajectory.output``), or ``None`` when none can be grounded."""
    if not supplied_ids:
        return None
    later = trajectory.steps[max(0, after_step) :]
    action_blob = "\n".join(s.action for s in later if s.action)
    output_blob = trajectory.output or ""
    if not action_blob.strip() and not output_blob.strip():
        return None

    observed = set(content_words(f"{action_blob}\n{output_blob}"))
    if not observed:
        return None
    task_words = set(content_words(trajectory.task))

    inferred: list[str] = []
    for uid in supplied_ids:
        unit = store.get_unit(uid)
        if unit is None:
            continue
        g = unit.guidance
        if isinstance(g, Procedure):
            directive = "\n".join(g.steps) if g.steps else g.description
        elif isinstance(g, Lesson):
            directive = g.text
        elif isinstance(g, Precedent):
            directive = g.summary
        else:
            directive = unit.guidance_text(decision_guide=False)

        words = set(content_words(directive))
        distinctive = words - task_words
        if len(distinctive) < 2:
            distinctive = words
        if not distinctive:
            continue
        overlap = distinctive & observed
        if (
            len(overlap) >= 2
            or (len(distinctive) == 1 and len(overlap) == 1)
            or (len(overlap) / len(distinctive) >= 0.35)
        ):
            inferred.append(uid)

    return inferred or None


def resolve_applied_refs(
    supplied: Sequence[str], reported: Sequence[str | int] | None
) -> list[str] | None:
    """Resolve explicit ``applied`` references that may name either unit ids (``exp_...``) or
    1-based rendered item numbers (``"1"``, ``1``, ``"[1]"``)."""
    if reported is None:
        return None
    resolved: list[str] = []
    for raw in reported:
        token = str(raw).strip().strip("[]#")
        if token in supplied and token not in resolved:
            resolved.append(token)
            continue
        if token.isdigit():
            idx = int(token) - 1
            if 0 <= idx < len(supplied) and supplied[idx] not in resolved:
                resolved.append(supplied[idx])
    return resolved
