"""Index keys: the access points through which later requests find a unit.

A unit filed only under the task it was learned in is missed by a new task that has the same
problem under a different description, so each unit is keyed several ways: by its guidance,
by its applicability conditions, by the tasks behind its evidence, and by the symptoms
(error signatures) observable before the remedy is known.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from agentexp.io.documents import is_reading, passage_section
from agentexp.llm.base import Embedder, embed
from agentexp.model import ExperienceUnit, Precedent, StepSpan
from agentexp.store.base import GraphStore, IndexKey, KeyKind

MAX_TASK_KEY_CHARS = 240
_CODE_FENCE = re.compile(r"```.*?```", re.DOTALL)


def compact_task_key(task: str, max_chars: int = MAX_TASK_KEY_CHARS) -> str:
    """Keep concise tasks intact while trimming multi-paragraph prompts and embedded code fences
    so boilerplate in long issue descriptions does not pollute lexical/vector index keys."""
    raw = task.strip()
    if len(raw) <= max_chars and "```" not in raw:
        return raw
    cleaned = _CODE_FENCE.sub(" ", raw)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    head = " ".join((paragraphs[0] if paragraphs else raw).split())
    if len(head) <= max_chars:
        return head
    cut = head[:max_chars]
    space = cut.rfind(" ")
    return (cut[:space] if space > max_chars // 2 else cut).rstrip(" ,:;，、：；")


def index_key_texts(store: GraphStore, unit: ExperienceUnit) -> list[tuple[KeyKind, str]]:
    """``(kind, text)`` pairs for ``unit`` before embedding."""
    # Decision guides ("How to decide") and excluded situations are delivered but not keyed:
    # the first uses general trade-off words that match unrelated requests, the second names
    # exactly the requests the unit should not reach.
    texts: list[tuple[KeyKind, str]] = [("guidance", unit.guidance_text(decision_guide=False))]
    condition = "; ".join(
        [unit.conditions.when] + [c.statement for c in unit.conditions.items if not c.excludes]
    )
    texts.append(("condition", condition))

    cited: list[tuple[str, StepSpan | None]] = [
        (e.trajectory_id, e.step_span) for e in unit.evidence if e.role == "supports"
    ]
    if isinstance(unit.guidance, Precedent):
        cited.insert(0, (unit.guidance.trajectory_id, unit.guidance.step_span))
    tasks: list[str] = []
    if unit.task and unit.task.strip():
        tasks.append(unit.task.strip())
    symptoms: list[str] = []
    for trajectory_id, span in cited:
        trajectory = store.get_trajectory(trajectory_id)
        if trajectory is None:
            continue
        start, end = span if span else (0, len(trajectory.steps) - 1)
        if is_reading(trajectory):
            # A reading trajectory's task ("Read: <title>") is shared by everything learned
            # from the document, so it would file every unit under every mention of the title.
            # The sections of the cited passages say what this unit is about.
            for index in range(start, min(end, len(trajectory.steps) - 1) + 1):
                section = passage_section(trajectory, index)
                if section and section not in tasks:
                    tasks.append(section)
            continue
        compact = compact_task_key(trajectory.task)
        if compact and compact not in tasks:
            tasks.append(compact)
        for index, error in trajectory.errors():
            if start <= index <= end and error not in symptoms:
                symptoms.append(error)
    for t in tasks:
        texts.append(("task", t))
    for s in symptoms:
        texts.append(("symptom", s))
    tags = [t for t in unit.tags if ":" not in t]
    if unit.domain and unit.domain.strip():
        tags.append(unit.domain.strip())
    if tags:
        texts.append(("tag", " ".join(tags)))
    return texts


def index_keys(
    store: GraphStore, embedder: Embedder | None, unit: ExperienceUnit
) -> list[IndexKey]:
    """Keys for ``unit``. Without an embedder the keys carry no vectors and are matched by BM25
    only."""
    texts = index_key_texts(store, unit)
    vectors: list[list[float] | None] = (
        [*embed(embedder, [text for _, text in texts])]
        if embedder is not None
        else [None] * len(texts)
    )
    return [
        IndexKey(kind=kind, text=text, vector=vector)
        for (kind, text), vector in zip(texts, vectors, strict=True)
    ]


def index_keys_batch(
    store: GraphStore, embedder: Embedder | None, units: Sequence[ExperienceUnit]
) -> dict[str, list[IndexKey]]:
    """Build index keys for many units in one batched embedding call (deduplicating texts)."""
    per_unit = [(u.id, index_key_texts(store, u)) for u in units]
    if embedder is None:
        return {
            uid: [IndexKey(kind=kind, text=text, vector=None) for kind, text in texts]
            for uid, texts in per_unit
        }
    unique_texts = list(dict.fromkeys(text for _, texts in per_unit for _, text in texts))
    vec_map = (
        dict(zip(unique_texts, embed(embedder, unique_texts), strict=True))
        if unique_texts
        else {}
    )
    return {
        uid: [IndexKey(kind=kind, text=text, vector=vec_map[text]) for kind, text in texts]
        for uid, texts in per_unit
    }


def index_unit(store: GraphStore, embedder: Embedder | None, unit: ExperienceUnit) -> None:
    store.put_keys(unit.id, index_keys(store, embedder, unit))
