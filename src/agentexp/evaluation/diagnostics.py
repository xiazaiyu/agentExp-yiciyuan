"""Structural diagnostics of admitted units: problems that do not break anything but weaken
reuse, found by deterministic checks without a model or a reference.

- ``long``: guidance that crowds the delivery budget;
- ``bound``: guidance or conditions that copy a long run from the task they were learned in, or
  from a held-out query. A unit that names its source case was not abstracted from it, and one
  that copies an evaluation query has leaked that query into the library. A step list the
  procedure former records without an LLM is bound by construction: it is filed under its
  source task and transfers only to near-identical ones;
- ``unreachable``: a unit that no query of a representative set brings into the candidate pool.
  Disuse is a reason to check its index keys, not to retire it: retrieval may never have
  offered it.

Each finding bears on a question the review and the §7.2 audit also ask: ``long`` on
actionability within a delivery budget, ``bound`` on generality, ``unreachable`` on coverage
(guidance that is stored but never offered covers nothing). Findings are advisory; nothing is
written.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Literal

from agentexp.llm.base import Embedder
from agentexp.model import ExperienceUnit
from agentexp.store.base import GraphStore
from agentexp.text import STOPWORDS
from agentexp.utilization.context import Query
from agentexp.utilization.retrieval import Retriever

FindingKind = Literal["long", "bound", "unreachable"]

# One token per CJK character, one per word elsewhere. A word weighs two characters, so the
# default threshold of 8 is four shared words or eight shared CJK characters.
_TOKEN = re.compile(r"[぀-ヿ㐀-鿿豈-﫿가-힯]|[^\W_]+")


@dataclass(frozen=True)
class Finding:
    unit_id: str
    kind: FindingKind
    detail: str


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


def _weight(tokens: Sequence[str]) -> int:
    return sum(1 if len(t) == 1 and not t.isascii() else 2 for t in tokens)


def shared_run(text: str, other: str) -> tuple[str, int]:
    """The longest run of content tokens the two texts share, and its weight."""
    a, b = _tokens(text), _tokens(other)
    match = SequenceMatcher(None, a, b, autojunk=False).find_longest_match()
    run = a[match.a : match.a + match.size]
    joiner = "" if all(len(t) == 1 and not t.isascii() for t in run) else " "
    return joiner.join(run), _weight(run)


def _source_tasks(store: GraphStore, unit: ExperienceUnit) -> list[str]:
    tasks = []
    for ref in unit.evidence:
        trajectory = store.get_trajectory(ref.trajectory_id)
        if trajectory is not None and trajectory.task not in tasks:
            tasks.append(trajectory.task)
    return tasks


def diagnose(
    store: GraphStore,
    embedder: Embedder | None,
    *,
    queries: Sequence[str] = (),
    max_chars: int = 1200,
    bound_weight: int = 8,
    retriever_options: dict[str, Any] | None = None,
) -> list[Finding]:
    """Diagnose the admitted units. ``queries`` is a representative set of task requests, ideally
    held out from the trajectories the units were formed from; without it the ``unreachable``
    check and the query part of ``bound`` are skipped."""
    units = store.list_units(status="admitted")
    findings: list[Finding] = []
    for unit in units:
        text = unit.guidance_text()
        if len(text) > max_chars:
            findings.append(Finding(unit.id, "long", f"guidance has {len(text)} chars"))
        # A precedent is a kept trajectory: naming its case is the point of it.
        if unit.form == "trajectory":
            continue
        own = "\n".join([text, unit.conditions.when, *(c.statement for c in unit.conditions.items)])
        sources = [("its source task", t) for t in _source_tasks(store, unit)]
        sources += [(f"query {n}", q) for n, q in enumerate(queries, 1)]
        for label, other in sources:
            run, weight = shared_run(own, other)
            if weight >= bound_weight:
                findings.append(Finding(unit.id, "bound", f"copies {run!r} from {label}"))
                break
    if queries:
        retriever = Retriever(store, embedder, **(retriever_options or {}))
        reached = {c.unit.id for q in queries for c in retriever.retrieve(Query(task=q))}
        findings += [
            Finding(
                unit.id,
                "unreachable",
                f"never in the candidate pool over {len(queries)} queries; check its index keys",
            )
            for unit in units
            if unit.id not in reached
        ]
    return findings
