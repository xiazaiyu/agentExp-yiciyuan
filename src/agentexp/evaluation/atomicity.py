"""Standalone readability & atomicity evaluator (blind to source documents/evidence).

Unlike ``agentexp.evaluation.review.Reviewer``, which scores a unit alongside its cited source
passages, this evaluator tests whether a unit is genuinely atomic and self-contained when read
in isolation — exactly as a downstream agent sees it at retrieval and application time.

It inspects ONLY what the agent receives (guidance text, applicability ``when``, and conditions;
no source document, no paper title, no sibling units) and scores standalone atomicity on a 1-5
scale alongside structured diagnostics (dangling references, missing context, standalone
actionability).
"""

from __future__ import annotations

import re
import statistics
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from agentexp.cost import meter
from agentexp.formation.base import DEFAULT_LANGUAGE, language_name
from agentexp.llm.base import LLM, complete_json
from agentexp.model import Cost, ExperienceUnit, utcnow

ATOMICITY_RUBRIC = 1
"""Version of the standalone atomicity rubric."""

MAX_COMMENT = 600

_DANGLING_PATTERNS: dict[str, re.Pattern[str]] = {
    "method_pronoun": re.compile(
        r"(?:该方法|本方法|此方法|所提方法|对比方法|该框架|本框架|该模型|本模型|该系统|本系统|"
        r"本文|该文|本论文|原文|上述方法|上述框架|"
        r"\bthis method\b|\bthe proposed method\b|\bthis framework\b|"
        r"\bthis paper\b|\bour method\b)",
        re.IGNORECASE,
    ),
    "table_figure_ref": re.compile(
        r"(?:表中|图中|上表|下图|表格|表\s*\d|图\s*\d|如图|见表|"
        r"\bin table\s*\d|\bin figure\s*\d|\bthe table\b|\bthe figure\b)",
        re.IGNORECASE,
    ),
    "bare_baseline_ref": re.compile(
        r"(?:对比基线|优于基线|基线随|比基线|\bthe baseline\b)",
        re.IGNORECASE,
    ),
}


class AtomicityReview(BaseModel):
    """Standalone atomicity and self-contained readability score for one unit."""

    unit_id: str
    unit_version: int
    content_hash: str
    rubric: int = ATOMICITY_RUBRIC
    score: int = Field(ge=1, le=5)
    """1 (unintelligible without source) to 5 (fully atomic, self-contained, standalone usable)."""
    standalone_actionable: bool
    """Whether an agent seeing ONLY this unit can understand its task/mechanism and apply it."""
    dangling_references: list[str] = Field(default_factory=list)
    """Paper-internal pronouns, table/figure pointers, or undefined symbols/acronyms found."""
    missing_context: list[str] = Field(default_factory=list)
    """Essential background (task, mechanism, symbol definitions) missing for standalone use."""
    comment: str = ""
    evaluator: str | None = None
    evaluated_at: datetime = Field(default_factory=utcnow)


class _AtomicityOut(BaseModel):
    score: int = Field(ge=1, le=5)
    standalone_actionable: bool
    dangling_references: list[str] = Field(default_factory=list)
    missing_context: list[str] = Field(default_factory=list)
    comment: str


_SYSTEM_PROMPT = """You evaluate the **standalone readability and atomicity** of an experience unit
that will be retrieved and handed to an LLM agent in a future task.

CRITICAL: Pretend you are a downstream agent that has **NEVER read the source paper/document**
and **CANNOT see the paper title or any sibling experience units**. You only see the unit text
below. Judge whether this unit is self-contained and can work on its own.

Check specifically for:
1. **Task & mechanism clarity**: Does the guidance itself clearly state what problem/task and what
   functional mechanism it governs — without relying on unseen context?
2. **No dangling paper-internal references**: Does it avoid unresolved pointers like "this method"
   / "该方法" / "该框架" / "本文" / "in the table" / "表中" / "图中" / "the baseline" / "对比基线"
   when the referred method, table, or baseline is not explained inside the unit?
3. **Defined symbols & non-standard acronyms**: Are all mathematical/parameter symbols (e.g., k, h,
   α, T1/T2/T3) and paper-specific acronyms/metrics (e.g., IMR, JFR, DPP, PUT, FACT-AUDIT) defined
   in plain functional terms inside the unit? (Standard universal terms like LLM, LoRA, F1, API,
   RougeL, BM25 do not need definitions.)
4. **Atomic independence**: Can this unit act as an independent decision or procedure on its own,
   rather than being an orphaned hyperparameter/ablation/limitation caveat tied to an unexplained
   parent method? (Note: a non-essential scope condition stating which benchmark/model the evidence
   came from is normal provenance metadata; do not penalize a unit solely for having a scope line
   unless the main guidance itself depends on undefined paper entities.)

Score 1 to 5:
- 5: Fully atomic and self-contained. Task, mechanism, and all non-standard symbols/acronyms are
  explicitly clear in the unit itself; zero dangling references; an agent can retrieve and apply it
  independently without any source document.
- 4: Mostly self-contained and independently usable. Task and mechanism are clear; only minor
  secondary phrasing or a non-critical abbreviation/detail leans slightly on source context without
  blocking retrieval or action.
- 3: Partially context-dependent. General domain is guessable, but noticeable context gaps exist
  (e.g., undefined paper acronyms/metrics/symbols, or vague references like "this method"/"baseline"
  that obscure prerequisites or hinder retrieval).
- 2: Heavily context-dependent. Main guidance relies on dangling references ("this method", "in the
  table", undefined variable k/h) or is a fragmented ablation/limitation caveat detached from an
  unexplained parent method; cannot reliably work standalone.
- 1: Unintelligible standalone. Meaningless without reading the source paper or figure/table; pure
  contextual fragment that cannot act on its own.

Return ONLY valid JSON:
{"score": 1-5, "standalone_actionable": true|false, "dangling_references": ["..."],
 "missing_context": ["..."], "comment": "1-3 concise sentences"}."""

_USER_PROMPT = """Evaluate the standalone readability and atomicity of this experience unit
(you have NO access to its source paper or sibling units):

<unit form="{form}">
{header}{guidance}
When it applies: {when}
Conditions:
{conditions}
</unit>"""


def detect_dangling_markers(unit: ExperienceUnit) -> dict[str, list[str]]:
    """Deterministic regex scan for obvious paper-internal pointers in a unit's main text."""
    text = unit.guidance_text() + "\n" + (unit.conditions.when or "")
    hits: dict[str, list[str]] = {}
    for name, pat in _DANGLING_PATTERNS.items():
        found = sorted({m.group(0) for m in pat.finditer(text)})
        if found:
            hits[name] = found
    return hits


class AtomicityEvaluator:
    """Blind LLM evaluator for standalone readability & atomicity (one call per unit)."""

    name = "atomicity"

    def __init__(self, llm: LLM, *, language: str = DEFAULT_LANGUAGE) -> None:
        self.llm = llm
        self.language = language

    def _language_clause(self) -> str:
        if not self.language:
            return ""
        return (
            f"\n\nWrite `missing_context` and `comment` in {language_name(self.language)}. "
            "Keep quoted `dangling_references` verbatim as they appear in the unit."
        )

    def evaluate(self, unit: ExperienceUnit) -> AtomicityReview | None:
        system = _SYSTEM_PROMPT + self._language_clause()
        conditions = "\n".join(
            f"- [{c.kind}{', essential' if c.essential else ''}] {c.describe()}"
            for c in unit.conditions.items
        ) or "(none)"
        header_lines = []
        if unit.domain:
            header_lines.append(f"Domain: {unit.domain}")
        if unit.task:
            header_lines.append(f"Task: {unit.task}")
        header = ("\n".join(header_lines) + "\n") if header_lines else ""
        prompt = _USER_PROMPT.format(
            form=unit.form,
            header=header,
            guidance=unit.guidance_text(),
            when=unit.conditions.when or "(not stated)",
            conditions=conditions,
        )
        out = complete_json(self.llm, prompt, _AtomicityOut, system=system)
        if out is None:
            return None
        comment = out.comment.strip()
        if not comment:
            return None
        if len(comment) > MAX_COMMENT:
            comment = comment[: MAX_COMMENT - 3].rstrip() + "..."
        return AtomicityReview(
            unit_id=unit.id,
            unit_version=unit.version,
            content_hash=unit.content_hash(),
            rubric=ATOMICITY_RUBRIC,
            score=out.score,
            standalone_actionable=out.standalone_actionable,
            dangling_references=[s.strip() for s in out.dangling_references if s.strip()],
            missing_context=[s.strip() for s in out.missing_context if s.strip()],
            comment=comment,
            evaluator=self.llm.name,
            evaluated_at=utcnow(),
        )


@dataclass
class AtomicityRun:
    """Batch outcome of ``evaluate_atomicity_units``."""

    results: list[AtomicityReview] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    cost: Cost = field(default_factory=Cost)


def evaluate_atomicity_units(
    units: Sequence[ExperienceUnit],
    llm: LLM,
    *,
    language: str = DEFAULT_LANGUAGE,
    max_concurrency: int = 1,
    progress: Callable[[int, int], None] | None = None,
) -> AtomicityRun:
    """Evaluate standalone atomicity for ``units`` (concurrently when ``max_concurrency > 1``)."""
    run = AtomicityRun()
    if not units:
        return run
    evaluator = AtomicityEvaluator(llm, language=language)
    workers = max(1, int(max_concurrency))

    if workers == 1 or len(units) == 1:
        with meter() as metered:
            for done, unit in enumerate(units, 1):
                try:
                    res = evaluator.evaluate(unit)
                except Exception as exc:
                    run.errors.append(f"{evaluator.name}: {unit.id} failed: {exc}")
                else:
                    if res is None:
                        run.errors.append(f"{evaluator.name}: no valid result for {unit.id}")
                    else:
                        run.results.append(res)
                if progress is not None:
                    progress(done, len(units))
        run.cost = metered.cost
        return run

    def eval_one(
        unit: ExperienceUnit,
    ) -> tuple[ExperienceUnit, AtomicityReview | None, Cost, str | None]:
        with meter() as metered:
            try:
                res = evaluator.evaluate(unit)
            except Exception as exc:
                return unit, None, metered.cost, f"{evaluator.name}: {unit.id} failed: {exc}"
        return unit, res, metered.cost, None

    total_cost = Cost()
    done = 0
    with ThreadPoolExecutor(max_workers=min(workers, len(units))) as pool:
        futures = [pool.submit(eval_one, u) for u in units]
        for fut in as_completed(futures):
            unit, res, cost, err = fut.result()
            total_cost = total_cost + cost
            if err is not None:
                run.errors.append(err)
            elif res is None:
                run.errors.append(f"{evaluator.name}: no valid result for {unit.id}")
            else:
                run.results.append(res)
            done += 1
            if progress is not None:
                progress(done, len(units))
    run.cost = total_cost
    return run


def summarize_atomicity(
    units: Sequence[ExperienceUnit],
    results: Sequence[AtomicityReview],
) -> dict[str, Any]:
    """Aggregate standalone atomicity scores and deterministic marker rates."""
    scores = [r.score for r in results]
    dist = {str(k): sum(1 for s in scores if s == k) for k in range(1, 6)}
    n = len(results)
    markers = {name: 0 for name in _DANGLING_PATTERNS}
    any_marker = 0
    for u in units:
        hits = detect_dangling_markers(u)
        if hits:
            any_marker += 1
            for name in hits:
                markers[name] += 1
    u_n = max(1, len(units))
    return {
        "units": len(units),
        "evaluated": n,
        "mean": round(statistics.mean(scores), 3) if scores else None,
        "stdev": round(statistics.stdev(scores), 3) if len(scores) > 1 else None,
        "ge_4": sum(1 for s in scores if s >= 4),
        "ge_4_rate": round(sum(1 for s in scores if s >= 4) / n, 4) if n else None,
        "le_2": sum(1 for s in scores if s <= 2),
        "le_2_rate": round(sum(1 for s in scores if s <= 2) / n, 4) if n else None,
        "distribution": dist,
        "standalone_actionable_rate": round(
            sum(1 for r in results if r.standalone_actionable) / n, 4
        )
        if n
        else None,
        "has_dangling_ref_rate": round(
            sum(1 for r in results if r.dangling_references) / n, 4
        )
        if n
        else None,
        "has_missing_context_rate": round(
            sum(1 for r in results if r.missing_context) / n, 4
        )
        if n
        else None,
        "regex_dangling_rate": round(any_marker / u_n, 4),
        "regex_markers": {k: round(v / u_n, 4) for k, v in markers.items()},
    }
