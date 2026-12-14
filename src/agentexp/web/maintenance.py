"""Web UI maintenance endpoints for deduplication, conflict detection, refinement,
merging, retirement, and region distillation.

All mutating operations go through versioned store writes (history + rollback support)
and preview-before-apply flows.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from difflib import SequenceMatcher
from typing import Any, Literal

import numpy as np
from pydantic import AliasChoices, BaseModel, Field

from agentexp.evaluation.diagnostics import diagnose
from agentexp.evaluation.repo_quality import candidate_groups, evaluate_coherence
from agentexp.evaluation.review import current_reviews
from agentexp.formation.base import ConditionOut, language_help
from agentexp.llm.base import LLMError, complete_json, embed
from agentexp.maintenance import regions
from agentexp.maintenance.maintainer import (
    Maintainer,
    _absorb,
    _refined,
    _same_conditions,
    _unit_vector,
)
from agentexp.maintenance.policy import MaintenanceDecision, MaintenancePlan
from agentexp.model import (
    Condition,
    Conditions,
    EvidenceRef,
    ExperienceUnit,
    Lesson,
    Relation,
    Reliability,
    default_title,
)
from agentexp.organization import index_unit, link_provenance, link_similar
from agentexp.text import content_words

# --- Request schemas ------------------------------------------------------------------


class DedupScanIn(BaseModel):
    threshold: float = Field(default=0.85, ge=0.3, le=1.0)
    project: str | None = None
    library_id: str | None = None
    include_candidates: bool = True
    require_same_conditions: bool = False


class DedupPairIn(BaseModel):
    operation: Literal["absorb", "merge"]
    unit_id: str
    target_id: str


class DedupApplyIn(BaseModel):
    pairs: list[DedupPairIn] = Field(min_length=1, max_length=100)
    library_id: str | None = None


class ConflictScanIn(BaseModel):
    use_llm: bool = False
    max_groups: int = Field(default=30, ge=1, le=200)
    project: str | None = None
    library_id: str | None = None
    progress_id: str | None = Field(default=None, max_length=64)


class ConflictResolveIn(BaseModel):
    action: Literal["mark_conflict", "mark_alternative", "dismiss", "retire_unit"]
    unit_ids: list[str] = Field(min_length=1, max_length=2)
    retire_id: str | None = None
    library_id: str | None = None
    reason: str = ""


class RefineAutoIn(BaseModel):
    dry_run: bool = True
    library_id: str | None = None


class RefineUnitIn(BaseModel):
    unit_id: str
    library_id: str | None = None
    mode: Literal["propose", "apply"] = "propose"
    feedback: str = ""
    title: str | None = None
    text: str | None = None
    analysis: str | None = None
    decision_guide: str | None = Field(
        default=None, validation_alias=AliasChoices("decision_guide", "reasoning")
    )
    when: str | None = None
    conditions: list[dict[str, Any]] | None = None
    reason: str = ""


class MergePreviewIn(BaseModel):
    unit_ids: list[str] = Field(min_length=2, max_length=20)
    library_id: str | None = None
    mode: Literal["absorb", "llm"] = "absorb"
    survivor_id: str | None = None


class MergeApplyIn(BaseModel):
    unit_ids: list[str] = Field(min_length=2, max_length=20)
    library_id: str | None = None
    mode: Literal["absorb", "llm"] = "absorb"
    survivor_id: str | None = None
    # For mode="llm", the previewed/edited merged unit fields:
    title: str = ""
    text: str = ""
    analysis: str = ""
    decision_guide: str = Field(
        default="", validation_alias=AliasChoices("decision_guide", "reasoning")
    )
    when: str = ""
    conditions: list[dict[str, Any]] = Field(default_factory=list)
    reason: str = ""


class RetireScanIn(BaseModel):
    retire_below: float | None = Field(default=None, ge=0.0, le=1.0)
    min_observations: float | None = Field(default=None, ge=0.0, le=1000.0)
    min_applied: int | None = Field(default=None, ge=1, le=1000)
    protect_coverage: bool | None = None
    project: str | None = None
    library_id: str | None = None


class RetireApplyIn(BaseModel):
    unit_ids: list[str] = Field(min_length=1, max_length=100)
    library_id: str | None = None
    reason: str = "retired via maintenance UI"


class UnitActionIn(BaseModel):
    unit_id: str
    library_id: str | None = None
    reason: str = ""


class DistillUnitsIn(BaseModel):
    unit_ids: list[str] = Field(min_length=2, max_length=20)
    library_id: str | None = None


class DistillRollbackIn(BaseModel):
    region_id: str
    library_id: str | None = None
    reason: str = "rolled back via maintenance UI"


class AdmitBatchIn(BaseModel):
    project: str | None = None
    library_id: str | None = None
    include_deferred: bool = False
    batch_size: int = Field(default=50, ge=1, le=200)
    limit: int | None = Field(default=None, ge=1)
    progress_id: str | None = Field(default=None, max_length=64)


# --- LLM structured outputs -----------------------------------------------------------


class _ManualRefineOut(BaseModel):
    title: str = ""
    text: str
    analysis: str = ""
    decision_guide: str = ""
    when: str
    conditions: list[ConditionOut] = Field(default_factory=list)
    summary: str = ""


class _LLMMergeOut(BaseModel):
    title: str = ""
    text: str
    analysis: str = ""
    decision_guide: str = ""
    when: str
    conditions: list[ConditionOut] = Field(default_factory=list)
    summary: str = ""


_MANUAL_REFINE_PROMPT = """Refine the following experience unit to make it clearer, more accurate,
more generalizable, and properly scoped with conditions.

Current unit:
Title: {title}
Guidance: {text}
Analysis: {analysis}
Decision guide: {decision_guide}
Applies when: {when}
Conditions: {conditions}
Flags / Diagnostics: {flags}

User instructions / feedback:
{feedback}

Return JSON with:
- "title": concise title
- "text": the refined directive (actionable, without "Why"/"How to decide" prefixes)
- "analysis": why this works or fails (keep or improve from original)
- "decision_guide": how to decide and verify when applying (keep or improve; "" if none)
- "when": clear applicability statement
- "conditions": list of {{"kind", "statement", "essential", "key", "excludes"}}
- "summary": brief explanation of what was refined"""


_LLM_MERGE_PROMPT = """Merge the following related experience units into a single cohesive,
non-redundant experience unit. Preserve every essential condition, parameter, and nuance from
the source units without losing actionable detail.

Source units:
{units}

Return JSON with:
- "title": concise unified title
- "text": the merged directive (actionable, concise)
- "analysis": combined explanation of why (no repetition)
- "decision_guide": combined execution decision criteria (signals, branches, checks; "" if none)
- "when": unified applicability statement
- "conditions": list of {{"kind", "statement", "essential", "key", "excludes"}}
- "summary": brief note on how the units were combined"""


# --- Helpers --------------------------------------------------------------------------


def _in_project(units: list[ExperienceUnit], project: str | None) -> list[ExperienceUnit]:
    if not project:
        return units
    wanted = None if project == "general" else project
    return [u for u in units if u.project == wanted]


def _unit_brief(u: ExperienceUnit, review=None) -> dict[str, Any]:
    return {
        "id": u.id,
        "title": u.title,
        "form": u.form,
        "status": u.status,
        "origin": u.origin,
        "text": u.guidance_text(),
        "analysis": getattr(u.guidance, "analysis", "") if isinstance(u.guidance, Lesson) else "",
        "decision_guide": (
            getattr(u.guidance, "decision_guide", "") if isinstance(u.guidance, Lesson) else ""
        ),
        "when": u.conditions.when,
        "conditions": [c.model_dump() for c in u.conditions.items],
        "task_family": u.task_family,
        "project": u.project,
        "reliability": u.reliability.mean,
        "observations": u.reliability.observations,
        "check_level": u.reliability.check_level,
        "flags": list(u.flags),
        "version": u.version,
        "lineage": list(u.lineage),
        "evidence_count": len(u.evidence),
        "review": review.model_dump(mode="json") if review else None,
        "updated_at": u.updated_at.isoformat(),
    }


class _LexicalText:
    """Guidance text for lexical-only (BM25) deduplication: ``0.5 * token Jaccard + 0.5 *
    character sequence ratio``, with ``self`` as the second sequence. One side of a comparison,
    tokenized once: a scan compares each unit with every other, and segmenting (jieba for CJK)
    per pair dominated the cost."""

    __slots__ = ("words", "text", "_matcher")

    def __init__(self, text: str) -> None:
        self.words = frozenset(content_words(text))
        self.text = text.lower().strip()
        self._matcher: SequenceMatcher | None = None

    def jaccard(self, other: _LexicalText) -> float:
        if not (self.words and other.words):
            return 0.0
        return len(self.words & other.words) / len(self.words | other.words)

    def similarity(self, other: _LexicalText, floor: float = 0.0) -> float:
        """``0.5 * jaccard + 0.5 * sequence ratio``; below ``floor`` it may return any lower
        value, which lets a scan skip the sequence alignment using its cheap upper bounds."""
        half = 0.5 * self.jaccard(other)
        if half + 0.5 < floor:
            return half
        if self._matcher is None:  # b2j of this side is built once and reused
            self._matcher = SequenceMatcher(None, autojunk=True)
            self._matcher.set_seq2(self.text)
        m = self._matcher
        m.set_seq1(other.text)
        for bound in (m.real_quick_ratio, m.quick_ratio):
            if half + 0.5 * bound() < floor:
                return half
        return half + 0.5 * m.ratio()


_EMBED_BATCH = 10  # DashScope's per-request limit; smaller than OpenAI's


def _scan_vectors(
    maintainer: Maintainer, units: list[ExperienceUnit]
) -> np.ndarray | None:
    """Unit-normalized guidance vectors, one row per unit: the indexed vector where there is
    one, otherwise embedded (in batches). ``None`` when they do not share one dimension."""
    vectors: list[np.ndarray | None] = [maintainer._guidance_vector(u.id) for u in units]
    dims = Counter(v.shape[0] for v in vectors if v is not None)
    dim = dims.most_common(1)[0][0] if dims else None
    missing = [i for i, v in enumerate(vectors) if v is None or v.shape[0] != dim]
    assert maintainer.embedder is not None
    for start in range(0, len(missing), _EMBED_BATCH):
        chunk = missing[start : start + _EMBED_BATCH]
        embedded = embed(maintainer.embedder, [units[i].guidance_text() for i in chunk])
        for i, values in zip(chunk, embedded, strict=True):
            vectors[i] = _unit_vector(values)
    if not vectors:
        return np.zeros((0, 0))
    if len({v.shape[0] for v in vectors if v is not None}) != 1:
        return None
    return np.vstack(vectors)


def _similar_pairs(
    maintainer: Maintainer,
    rows: list[ExperienceUnit],
    cols: list[ExperienceUnit],
    threshold: float,
    *,
    triangle: bool,
) -> tuple[list[tuple[int, int, float]], Literal["vector", "lexical"]]:
    """``(row, col, similarity)`` for every pair of the same form at or above ``threshold``,
    highest first (ties in row, then column order). With ``triangle``, ``rows`` and ``cols``
    are the same list and only ``row < col`` is compared."""
    found: list[tuple[int, int, float]] = []
    if not rows or not cols:
        return found, "vector" if maintainer.embedder is not None else "lexical"
    forms = {f: n for n, f in enumerate({u.form for u in (*rows, *cols)})}
    same_form = np.equal.outer(
        np.array([forms[u.form] for u in rows]), np.array([forms[u.form] for u in cols])
    )
    if triangle:
        same_form &= np.triu(np.ones_like(same_form), k=1)
    if maintainer.embedder is not None:
        units = rows if triangle else rows + cols
        matrix = _scan_vectors(maintainer, units)
        if matrix is not None:
            r, c = (matrix, matrix) if triangle else (matrix[: len(rows)], matrix[len(rows) :])
            with np.errstate(invalid="ignore", over="ignore"):
                sims = np.clip(r @ c.T, 0.0, 1.0)
            ii, jj = np.nonzero(same_form & np.isfinite(sims) & (sims >= threshold))
            found = [(int(i), int(j), float(sims[i, j])) for i, j in zip(ii, jj, strict=True)]
            found.sort(key=lambda t: -t[2])
            return found, "vector"
    texts_r = [_LexicalText(u.guidance_text()) for u in rows]
    texts_c = texts_r if triangle else [_LexicalText(u.guidance_text()) for u in cols]
    for i, j in zip(*np.nonzero(same_form), strict=True):
        sim = texts_c[j].similarity(texts_r[i], floor=threshold)
        if sim >= threshold:
            found.append((int(i), int(j), sim))
    found.sort(key=lambda t: -t[2])
    return found, "lexical"


def _pick_survivor(a: ExperienceUnit, b: ExperienceUnit) -> tuple[ExperienceUnit, ExperienceUnit]:
    survivor, loser = sorted(
        (a, b),
        key=lambda u: (u.origin != "human_authored", -u.reliability.mean, u.created_at),
    )
    return survivor, loser


def _parse_conditions(raw: list[dict[str, Any]]) -> list[Condition]:
    out: list[Condition] = []
    for item in raw:
        stmt = str(item.get("statement") or "").strip()
        if not stmt:
            continue
        out.append(
            Condition(
                kind=item.get("kind") or "environment",
                statement=stmt,
                essential=bool(item.get("essential", False)),
                key=(item.get("key") or None),
                excludes=bool(item.get("excludes", False)),
            )
        )
    return out


# --- Route registration ---------------------------------------------------------------


def register_maintenance_routes(
    app,
    rt,
    lock,
    tracked: Callable[[str | None], Any],
    respond: Callable[[Any], Any],
) -> None:
    from fastapi import HTTPException

    from agentexp.web.settings import SettingsError

    def _lib(library_id: str | None = None):
        try:
            return rt.get_library(library_id)
        except KeyError as exc:
            raise HTTPException(404, f"no library {library_id}") from exc
        except SettingsError as exc:
            raise HTTPException(422, {"code": exc.code, "message": str(exc)}) from exc

    # ==================================================================================
    # 0. Batch Candidate Admission (候选经验批量入库)
    # ==================================================================================

    @app.post("/api/maintenance/admit")
    def admit_candidates(body: AdmitBatchIn):
        with tracked(body.progress_id) as report:
            statuses = ["candidate", "deferred"] if body.include_deferred else ["candidate"]
            with lock:
                lib = _lib(body.library_id)
                targets = _in_project(lib.units(status=statuses), body.project)
                if body.limit is not None:
                    targets = targets[: body.limit]
                target_ids = [u.id for u in targets]

            total = len(target_ids)
            summary: dict[str, int] = {}
            processed = 0
            error: str | None = None
            report("admit_batch", 0, total)

            for i in range(0, total, body.batch_size):
                chunk_ids = target_ids[i : i + body.batch_size]
                try:
                    with lock:
                        lib = _lib(body.library_id)
                        batch = [
                            u
                            for uid in chunk_ids
                            if (u := lib.get(uid)) is not None and u.status in statuses
                        ]
                        if batch:
                            plan = lib.maintain(batch, sweep=False)
                            for op, count in plan.summary().items():
                                summary[op] = summary.get(op, 0) + count
                except Exception as exc:  # provider/network errors: keep committed batches
                    error = str(exc)
                    break
                processed += len(chunk_ids)
                report("admit_batch", processed, total)

            with lock:
                remaining = len(
                    _in_project(_lib(body.library_id).units(status=statuses), body.project)
                )
            return respond(
                {
                    "total": total,
                    "processed": processed,
                    "remaining": remaining,
                    "summary": summary,
                    "error": error,
                }
            )

    # ==================================================================================
    # 1. Deduplication (经验去重)
    # ==================================================================================

    @app.post("/api/maintenance/dedup/scan")
    def dedup_scan(body: DedupScanIn):
        with lock:
            lib = _lib(body.library_id)
            m = lib.maintainer
            admitted = _in_project(lib.units(status="admitted"), body.project)
            candidates = (
                _in_project(lib.units(status=["candidate", "deferred"]), body.project)
                if body.include_candidates
                else []
            )
            pairs: list[dict[str, Any]] = []

            # (a) Candidate / deferred vs admitted -> absorb: the most similar admitted unit
            found, mode = _similar_pairs(m, candidates, admitted, body.threshold, triangle=False)
            best: dict[int, tuple[int, float]] = {}
            for i, j, sim in found:  # highest first, so the first passing target is the best
                if i in best:
                    continue
                if body.require_same_conditions and not _same_conditions(
                    candidates[i], admitted[j]
                ):
                    continue
                best[i] = (j, sim)
            for i in sorted(best):
                cand, (j, sim) = candidates[i], best[i]
                pairs.append(
                    {
                        "operation": "absorb",
                        "similarity": round(sim, 4),
                        "same_conditions": _same_conditions(cand, admitted[j]),
                        "loser": _unit_brief(cand),
                        "survivor": _unit_brief(admitted[j]),
                    }
                )

            # (b) Admitted vs admitted -> merge
            found, merge_mode = _similar_pairs(
                m, admitted, admitted, body.threshold, triangle=True
            )
            mode = merge_mode if admitted else mode
            for i, j, sim in found:
                a, b = admitted[i], admitted[j]
                same = _same_conditions(a, b)
                if body.require_same_conditions and not same:
                    continue
                survivor, loser = _pick_survivor(a, b)
                pairs.append(
                    {
                        "operation": "merge",
                        "similarity": round(sim, 4),
                        "same_conditions": same,
                        "loser": _unit_brief(loser),
                        "survivor": _unit_brief(survivor),
                    }
                )

            pairs.sort(key=lambda p: -p["similarity"])
            return respond(
                {
                    "mode": mode,
                    "threshold": body.threshold,
                    "scanned_admitted": len(admitted),
                    "scanned_candidates": len(candidates),
                    "pairs": pairs,
                }
            )

    @app.post("/api/maintenance/dedup/apply")
    def dedup_apply(body: DedupApplyIn):
        with lock:
            lib = _lib(body.library_id)
            m = lib.maintainer
            decisions: list[MaintenanceDecision] = []
            skipped: list[str] = []
            touched: set[str] = set()
            for item in body.pairs:
                if item.unit_id == item.target_id:
                    continue
                if item.unit_id in touched or item.target_id in touched:
                    skipped.append(f"{item.unit_id}->{item.target_id}: already touched in batch")
                    continue
                loser = lib.get(item.unit_id)
                survivor = lib.get(item.target_id)
                if loser is None or survivor is None:
                    skipped.append(f"{item.unit_id}->{item.target_id}: unit not found")
                    continue
                if survivor.status != "admitted":
                    skipped.append(f"{item.target_id}: survivor is not admitted")
                    continue
                if item.operation == "absorb" and loser.status not in ("candidate", "deferred"):
                    skipped.append(f"{item.unit_id}: not a candidate/deferred unit")
                    continue
                if item.operation == "merge" and loser.status != "admitted":
                    skipped.append(f"{item.unit_id}: not an admitted unit")
                    continue
                decisions.append(
                    MaintenanceDecision(
                        operation=item.operation,
                        stage="consolidation" if item.operation == "merge" else "admission",
                        unit_id=loser.id,
                        target_id=survivor.id,
                        check_level="support",
                        reason=f"deduplicated into {survivor.id} via web UI",
                        unit=loser,
                    )
                )
                touched.add(loser.id)
            plan = MaintenancePlan(decisions=decisions)
            if decisions:
                plan = m.apply(plan)
            return respond(
                {
                    "applied": plan.applied,
                    "summary": plan.summary(),
                    "count": len(decisions),
                    "skipped": skipped,
                }
            )

    # ==================================================================================
    # 2. Conflict Detection (冲突检测)
    # ==================================================================================

    @app.post("/api/maintenance/conflicts/scan")
    def conflicts_scan(body: ConflictScanIn):
        with tracked(body.progress_id) as report, lock:
            lib = _lib(body.library_id)
            llm = lib.llm or rt.llm
            if body.use_llm and llm is None:
                raise HTTPException(422, "LLM conflict detection needs a configured model")
            groups = candidate_groups(lib.store)
            if body.project:
                allowed = {u.id for u in _in_project(lib.units(status="admitted"), body.project)}
                groups = [g for g in groups if any(uid in allowed for uid in g.unit_ids)]
            total_candidates = len(groups)
            if body.use_llm and len(groups) > body.max_groups:
                groups = groups[: body.max_groups]

            done = 0

            def tick():
                nonlocal done
                done += 1
                report("conflicts", done, len(groups))

            report("conflicts", 0, len(groups))
            result = evaluate_coherence(
                lib.store,
                groups=groups,
                llm=llm if body.use_llm else None,
                progress=tick,
            )

            items: list[dict[str, Any]] = []
            for v in result.verdicts:
                units = [u for uid in v.unit_ids if (u := lib.get(uid)) is not None]
                if len(units) < 2:
                    continue
                # Find any existing conflict/alternative relation between them
                rel_types: list[str] = []
                for rel in lib.store.relations(
                    units[0].id,
                    types=("conflicts_with", "contradicts", "alternative_to"),
                    direction="both",
                ):
                    other = rel.dst if rel.src == units[0].id else rel.src
                    if other == units[1].id:
                        rel_types.append(rel.type)
                items.append(
                    {
                        "group_id": v.group_id,
                        "status": v.status,
                        "decision": v.decision,
                        "reason": v.reason,
                        "relations": sorted(set(rel_types)),
                        "units": [_unit_brief(u) for u in units],
                    }
                )
            # Show conflicts first, then unresolved, then compatible
            order = {"conflict": 0, "unresolved": 1, "compatible": 2}
            items.sort(key=lambda x: (order.get(x["status"], 3), x["group_id"]))
            return respond(
                {
                    "scorer": result.scorer,
                    "total_candidates": total_candidates,
                    "checked": len(groups),
                    "conflicting": result.conflicting,
                    "compatible": result.compatible,
                    "unresolved": result.unresolved,
                    "items": items,
                }
            )

    @app.post("/api/maintenance/conflicts/resolve")
    def conflicts_resolve(body: ConflictResolveIn):
        with lock:
            lib = _lib(body.library_id)
            if body.action == "retire_unit":
                target = body.retire_id or body.unit_ids[0]
                if lib.get(target) is None:
                    raise HTTPException(404, f"no unit {target}")
                unit = lib.retire(target, body.reason.strip() or "retired due to conflict")
                return respond({"action": body.action, "unit": _unit_brief(unit)})

            if len(body.unit_ids) < 2:
                raise HTTPException(422, "two unit_ids are required for relation actions")
            a, b = body.unit_ids[0], body.unit_ids[1]
            if lib.get(a) is None or lib.get(b) is None:
                raise HTTPException(404, "one or both units not found")

            def remove_between(types: tuple[str, ...]) -> int:
                removed = 0
                for rel in lib.store.relations(a, types=types, direction="both"):
                    other = rel.dst if rel.src == a else rel.src
                    if other == b:
                        lib.store.remove_relation(rel.id)
                        removed += 1
                return removed

            if body.action == "mark_conflict":
                remove_between(("alternative_to",))
                lib.relate(
                    a,
                    b,
                    "conflicts_with",
                    check="declared",
                    note=body.reason.strip() or "marked as conflict in web UI",
                )
                return respond({"action": body.action, "unit_ids": [a, b]})

            if body.action == "mark_alternative":
                remove_between(("conflicts_with", "contradicts"))
                lib.relate(
                    a,
                    b,
                    "alternative_to",
                    check="declared",
                    note=body.reason.strip() or "marked as alternative in web UI",
                )
                return respond({"action": body.action, "unit_ids": [a, b]})

            if body.action == "dismiss":
                removed = remove_between(("conflicts_with", "contradicts"))
                return respond({"action": body.action, "removed": removed, "unit_ids": [a, b]})

            raise HTTPException(422, f"unsupported action {body.action}")

    # ==================================================================================
    # 3. Refinement (经验精炼)
    # ==================================================================================

    @app.get("/api/maintenance/refine/candidates")
    def refine_candidates(project: str | None = None, library_id: str | None = None):
        with lock:
            lib = _lib(library_id)
            admitted = _in_project(lib.units(status="admitted"), project)
            reviews = current_reviews(lib.store, admitted)
            findings = diagnose(
                lib.store, lib.embedder, retriever_options=lib.retriever_options
            )
            diag_by_unit: dict[str, list[dict[str, str]]] = {}
            for f in findings:
                diag_by_unit.setdefault(f.unit_id, []).append(
                    {"kind": f.kind, "detail": f.detail}
                )

            # Unreviewed failure usage events
            failed_usage: dict[str, list[dict[str, Any]]] = {}
            for ev in lib.store.list_usage():
                if not ev.reviewed and ev.outcome == "failure" and ev.applied:
                    for uid in ev.applied:
                        failed_usage.setdefault(uid, []).append(
                            {
                                "usage_id": ev.id,
                                "task": ev.task,
                                "trajectory_id": ev.trajectory_id,
                            }
                        )

            items = []
            for u in admitted:
                rev = reviews.get(u.id)
                u_diags = diag_by_unit.get(u.id, [])
                u_fails = failed_usage.get(u.id, [])
                priority = 0
                if u_fails:
                    priority += 3
                if any(f.startswith("review:") for f in u.flags):
                    priority += 2
                if u_diags:
                    priority += 1
                if rev and rev.score < 3.5:
                    priority += 1
                items.append(
                    {
                        **_unit_brief(u, rev),
                        "priority": priority,
                        "diagnostics": u_diags,
                        "unreviewed_failures": u_fails,
                    }
                )
            items.sort(key=lambda x: (-x["priority"], x["reliability"], x["id"]))
            return respond(
                {
                    "unreviewed_failure_count": sum(len(v) for v in failed_usage.values()),
                    "units": items,
                }
            )

    @app.post("/api/maintenance/refine/auto")
    def refine_auto(body: RefineAutoIn):
        with lock:
            lib = _lib(body.library_id)
            m = lib.maintainer
            plan = MaintenancePlan()
            m._review_failures(plan)
            for d in plan.decisions:
                d.stage = "refinement"

            previews = []
            for d in plan.decisions:
                orig = lib.get(d.unit_id)
                entry: dict[str, Any] = {
                    "operation": d.operation,
                    "unit_id": d.unit_id,
                    "check_level": d.check_level,
                    "reason": d.reason,
                    "before": _unit_brief(orig) if orig else None,
                    "after": None,
                }
                if d.operation == "refine" and orig is not None and d.patch:
                    entry["after"] = _unit_brief(_refined(orig, d.patch))
                previews.append(entry)

            if not body.dry_run and (plan.decisions or plan.reviewed_usage):
                plan = m.apply(plan)

            return respond(
                {
                    "applied": plan.applied,
                    "reviewed_usage": len(plan.reviewed_usage),
                    "summary": plan.summary(),
                    "decisions": previews,
                }
            )

    @app.get("/api/maintenance/refine/unit/{unit_id}")
    def refine_unit_brief(unit_id: str, library_id: str | None = None):
        """One unit as the refinement editor shows it, for units outside the admitted list."""
        with lock:
            lib = _lib(library_id)
            u = lib.get(unit_id)
            if u is None:
                raise HTTPException(404, f"no unit {unit_id}")
            review = current_reviews(lib.store, [u]).get(u.id)
            return respond({"unit": _unit_brief(u, review)})

    @app.post("/api/maintenance/refine/unit")
    def refine_unit(body: RefineUnitIn):
        with lock:
            lib = _lib(body.library_id)
            u = lib.get(body.unit_id)
            if u is None:
                raise HTTPException(404, f"no unit {body.unit_id}")

            if body.mode == "propose":
                llm = lib.llm or rt.llm
                if llm is None:
                    raise HTTPException(422, "LLM refinement needs a configured model")
                prompt = _MANUAL_REFINE_PROMPT.format(
                    title=u.title or "-",
                    text=u.guidance_text(decision_guide=False, details=True),
                    analysis=u.guidance.analysis if isinstance(u.guidance, Lesson) else "",
                    decision_guide=(
                        u.guidance.decision_guide if isinstance(u.guidance, Lesson) else ""
                    ),
                    when=u.conditions.when,
                    conditions="; ".join(c.describe() for c in u.conditions.items) or "-",
                    flags=", ".join(u.flags) or "-",
                    feedback=body.feedback.strip()
                    or "Improve clarity, generality, and condition precision.",
                )
                prompt += f"\n\n{language_help(lib.language)}"
                try:
                    out = complete_json(llm, prompt, _ManualRefineOut)
                except LLMError as exc:
                    raise HTTPException(502, f"LLM call failed: {exc}") from exc
                if out is None or not out.text.strip():
                    raise HTTPException(502, "the model gave no usable refinement")
                return respond(
                    {
                        "before": _unit_brief(u),
                        "proposal": {
                            "title": out.title.strip() or u.title,
                            "text": out.text.strip(),
                            "analysis": out.analysis.strip(),
                            "decision_guide": out.decision_guide.strip(),
                            "when": out.when.strip() or u.conditions.when,
                            "conditions": [c.to_condition().model_dump() for c in out.conditions],
                            "summary": out.summary.strip(),
                        },
                    }
                )

            # mode == "apply"
            new_text = (body.text or "").strip()
            if not new_text:
                raise HTTPException(422, "refined guidance text cannot be empty")
            guidance = u.guidance
            if isinstance(guidance, Lesson):
                guidance = guidance.model_copy(
                    update={
                        "text": new_text,
                        "analysis": (
                            body.analysis.strip()
                            if body.analysis is not None
                            else guidance.analysis
                        ),
                        "decision_guide": (
                            body.decision_guide.strip()
                            if body.decision_guide is not None
                            else guidance.decision_guide
                        ),
                    }
                )
            else:
                guidance = Lesson(
                    text=new_text,
                    analysis=(body.analysis or "").strip(),
                    decision_guide=(body.decision_guide or "").strip(),
                )
            title = (body.title or "").strip() or default_title(guidance)
            when = (body.when or "").strip() or u.conditions.when
            cond_items = (
                _parse_conditions(body.conditions)
                if body.conditions is not None
                else list(u.conditions.items)
            )
            # Clear review flags after explicit refinement
            kept_flags = [f for f in u.flags if not f.startswith("review:")]
            updated = u.model_copy(
                update={
                    "title": title,
                    "guidance": guidance,
                    "conditions": Conditions(when=when, items=cond_items),
                    "flags": kept_flags,
                }
            )
            reason = body.reason.strip() or "refined via web UI"
            with lib.store.transaction():
                written = lib.store.update_unit(
                    updated, operation="refine", check_level="none", reason=reason
                )
                lib.maintainer._reindex(written)
                lib.maintainer._flag_dependents(u.id, f"review:depends_on_revised:{u.id}")
            return respond({"unit": _unit_brief(written)})

    # ==================================================================================
    # 4. Merge (经验合并)
    # ==================================================================================

    @app.post("/api/maintenance/merge/preview")
    def merge_preview(body: MergePreviewIn):
        with lock:
            lib = _lib(body.library_id)
            unique_ids = list(dict.fromkeys(body.unit_ids))
            if len(unique_ids) < 2:
                raise HTTPException(422, "select at least two distinct units")
            units = [lib.get(uid) for uid in unique_ids]
            if any(u is None for u in units):
                raise HTTPException(404, "one or more selected units not found")
            if any(u.status != "admitted" for u in units):
                raise HTTPException(422, "only admitted units can be merged")

            if body.mode == "absorb":
                survivor = (
                    next((u for u in units if u.id == body.survivor_id), None)
                    if body.survivor_id
                    else sorted(
                        units,
                        key=lambda u: (
                            u.origin != "human_authored", -u.reliability.mean, u.created_at
                        ),
                    )[0]
                )
                if survivor is None:
                    raise HTTPException(422, "survivor_id must be among unit_ids")
                losers = [u for u in units if u.id != survivor.id]
                merged = survivor
                for loser in losers:
                    merged = _absorb(merged, loser)
                return respond(
                    {
                        "mode": "absorb",
                        "survivor": _unit_brief(survivor),
                        "losers": [_unit_brief(u) for u in losers],
                        "result": _unit_brief(merged),
                    }
                )

            # mode == "llm"
            llm = lib.llm or rt.llm
            if llm is None:
                raise HTTPException(422, "LLM merge needs a configured model")
            rendered = "\n\n".join(
                f"[{u.id}] Title: {u.title or '-'}\n"
                f"When: {u.conditions.when}\n"
                f"Conditions: {'; '.join(c.describe() for c in u.conditions.items) or '-'}\n"
                f"Guidance: {u.guidance_text(decision_guide=True, details=True)}"
                for u in units
            )
            prompt = _LLM_MERGE_PROMPT.format(units=rendered) + f"\n\n{language_help(lib.language)}"
            try:
                out = complete_json(llm, prompt, _LLMMergeOut)
            except LLMError as exc:
                raise HTTPException(502, f"LLM call failed: {exc}") from exc
            if out is None or not out.text.strip():
                raise HTTPException(502, "the model gave no usable merged unit")
            return respond(
                {
                    "mode": "llm",
                    "sources": [_unit_brief(u) for u in units],
                    "proposal": {
                        "title": out.title.strip(),
                        "text": out.text.strip(),
                        "analysis": out.analysis.strip(),
                        "decision_guide": out.decision_guide.strip(),
                        "when": out.when.strip() or units[0].conditions.when,
                        "conditions": [c.to_condition().model_dump() for c in out.conditions],
                        "summary": out.summary.strip(),
                    },
                }
            )

    @app.post("/api/maintenance/merge/apply")
    def merge_apply(body: MergeApplyIn):
        with lock:
            lib = _lib(body.library_id)
            m = lib.maintainer
            unique_ids = list(dict.fromkeys(body.unit_ids))
            if len(unique_ids) < 2:
                raise HTTPException(422, "select at least two distinct units")
            units = [lib.get(uid) for uid in unique_ids]
            if any(u is None for u in units):
                raise HTTPException(404, "one or more selected units not found")
            if any(u.status != "admitted" for u in units):
                raise HTTPException(422, "only admitted units can be merged")

            if body.mode == "absorb":
                survivor = (
                    next((u for u in units if u.id == body.survivor_id), None)
                    if body.survivor_id
                    else sorted(
                        units,
                        key=lambda u: (
                            u.origin != "human_authored", -u.reliability.mean, u.created_at
                        ),
                    )[0]
                )
                if survivor is None:
                    raise HTTPException(422, "survivor_id must be among unit_ids")
                losers = [u for u in units if u.id != survivor.id]
                decisions = [
                    MaintenanceDecision(
                        operation="merge",
                        stage="consolidation",
                        unit_id=loser.id,
                        target_id=survivor.id,
                        check_level="support",
                        reason=body.reason.strip() or f"merged into {survivor.id} via web UI",
                    )
                    for loser in losers
                ]
                plan = m.apply(MaintenancePlan(decisions=decisions))
                updated_survivor = lib.get(survivor.id)
                return respond(
                    {
                        "mode": "absorb",
                        "applied": plan.applied,
                        "survivor": _unit_brief(updated_survivor),
                        "retired": [u.id for u in losers],
                    }
                )

            # mode == "llm"
            if not body.text.strip():
                raise HTTPException(422, "merged guidance text cannot be empty")
            evidence: list[EvidenceRef] = []
            seen_ev: set[tuple[str, Any, str]] = set()
            for u in units:
                for e in u.evidence:
                    key = (e.trajectory_id, e.step_span, e.role)
                    if key not in seen_ev:
                        seen_ev.add(key)
                        evidence.append(e.model_copy(update={"derived": True}))
            trajectories = {e.trajectory_id for e in evidence if e.role == "supports"}
            lineage = list(dict.fromkeys(i for u in units for i in (u.id, *u.lineage)))
            projects = {u.project for u in units}
            common_project = projects.pop() if len(projects) == 1 else None
            families = {u.task_family for u in units if u.task_family}
            common_family = families.pop() if len(families) == 1 else None
            guidance = Lesson(
                text=body.text.strip(),
                analysis=body.analysis.strip(),
                decision_guide=body.decision_guide.strip(),
            )
            new_unit = ExperienceUnit(
                title=body.title.strip() or default_title(guidance),
                guidance=guidance,
                conditions=Conditions(
                    when=body.when.strip() or units[0].conditions.when,
                    items=_parse_conditions(body.conditions),
                ),
                evidence=evidence,
                reliability=Reliability(alpha=1.0 + len(trajectories), check_level="support"),
                status="admitted",
                formed_by="llm_merge",
                task_family=common_family,
                project=common_project,
                lineage=lineage,
                producers=sorted({p for u in units for p in u.producers}),
                mechanism_id=lib.store.mechanism_id,
            )
            reason = body.reason.strip() or f"merged from {', '.join(unique_ids)} via web UI"
            with lib.store.transaction():
                written = m._write(new_unit, "merge", "support", reason)
                index_unit(lib.store, lib.embedder, written)
                link_provenance(lib.store, written)
                link_similar(lib.store, written)
                for old in units:
                    m._write(
                        old.model_copy(update={"status": "retired"}),
                        "merge",
                        "support",
                        f"merged into {written.id}",
                    )
                    lib.store.add_relation(
                        Relation(type="merged_into", src=old.id, dst=written.id, check="declared")
                    )
            return respond(
                {
                    "mode": "llm",
                    "applied": True,
                    "survivor": _unit_brief(written),
                    "retired": unique_ids,
                }
            )

    # ==================================================================================
    # 5. Retirement & Archive (经验淘汰)
    # ==================================================================================

    @app.post("/api/maintenance/retire/scan")
    def retire_scan(body: RetireScanIn):
        with lock:
            lib = _lib(body.library_id)
            base_policy = lib.maintainer.policy
            overrides: dict[str, Any] = {}
            if body.retire_below is not None:
                overrides["retire_below"] = body.retire_below
            if body.min_observations is not None:
                overrides["min_observations"] = body.min_observations
            if body.min_applied is not None:
                overrides["min_applied"] = body.min_applied
            if body.protect_coverage is not None:
                overrides["protect_coverage"] = body.protect_coverage
            policy = replace(base_policy, **overrides) if overrides else base_policy
            temp_m = Maintainer(
                lib.store,
                lib.embedder,
                llm=lib.llm,
                policy=policy,
                runner=lib.maintainer.runner,
                adapter=lib.maintainer.adapter,
                retriever_options=lib.retriever_options,
                selector_options=lib.selector_options,
                language=lib.language,
            )
            plan = MaintenancePlan()
            temp_m._retirement(plan)

            allowed_ids = (
                {u.id for u in _in_project(lib.units(status="admitted"), body.project)}
                if body.project
                else None
            )
            recommended = []
            held = []
            for d in plan.decisions:
                if allowed_ids is not None and d.unit_id not in allowed_ids:
                    continue
                u = lib.get(d.unit_id)
                if u is None:
                    continue
                item = {
                    "operation": d.operation,
                    "reason": d.reason,
                    "flag": (d.patch or {}).get("flag"),
                    "gain": plan.gains.get(u.id),
                    "unit": _unit_brief(u),
                }
                if d.operation == "retire":
                    recommended.append(item)
                else:
                    held.append(item)

            active = _in_project(lib.units(status="admitted"), body.project)
            active.sort(key=lambda u: (u.reliability.mean, -u.reliability.observations))
            archived = _in_project(lib.units(status=["retired", "rejected"]), body.project)
            archived.sort(key=lambda u: u.updated_at, reverse=True)

            return respond(
                {
                    "policy": {
                        "retire_below": policy.retire_below,
                        "min_observations": policy.min_observations,
                        "min_applied": policy.min_applied,
                        "protect_coverage": policy.protect_coverage,
                    },
                    "recommended": recommended,
                    "held": held,
                    "active": [_unit_brief(u) for u in active],
                    "archived": [_unit_brief(u) for u in archived],
                }
            )

    @app.post("/api/maintenance/retire/apply")
    def retire_apply(body: RetireApplyIn):
        with lock:
            lib = _lib(body.library_id)
            retired = []
            reason = body.reason.strip() or "retired via maintenance UI"
            for uid in dict.fromkeys(body.unit_ids):
                u = lib.get(uid)
                if u is None or u.status != "admitted":
                    continue
                done = lib.retire(uid, reason)
                retired.append(_unit_brief(done))
            return respond({"retired": retired, "count": len(retired)})

    @app.post("/api/maintenance/retire/restore")
    def retire_restore(body: UnitActionIn):
        with lock:
            lib = _lib(body.library_id)
            try:
                plan = lib.restore(body.unit_id, body.reason.strip() or "restored via web UI")
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            unit = lib.get(body.unit_id)
            return respond(
                {
                    "unit": _unit_brief(unit) if unit else None,
                    "decisions": [
                        {"operation": d.operation, "unit_id": d.unit_id, "reason": d.reason}
                        for d in plan.decisions
                    ],
                }
            )

    @app.post("/api/maintenance/retire/purge")
    def retire_purge(body: UnitActionIn):
        with lock:
            lib = _lib(body.library_id)
            try:
                record = lib.purge(body.unit_id, body.reason.strip() or "purged via web UI")
            except KeyError as exc:
                raise HTTPException(404, str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            return respond({"purged": body.unit_id, "version": record.version})

    # ==================================================================================
    # 6. Distillation / Region Consolidation (经验提炼)
    # ==================================================================================

    @app.get("/api/maintenance/distill/regions")
    def distill_regions(project: str | None = None, library_id: str | None = None):
        with lock:
            lib = _lib(library_id)
            m = lib.maintainer
            found = regions.find_regions(m, set(), m._near_duplicates)
            allowed = (
                {u.id for u in _in_project(lib.units(status="admitted"), project)}
                if project
                else None
            )
            candidates = []
            for reg in found:
                if allowed is not None and not any(uid in allowed for uid in reg.unit_ids):
                    continue
                units = [u for uid in reg.unit_ids if (u := lib.get(uid)) is not None]
                candidates.append(
                    {
                        "id": reg.id,
                        "task_family": reg.task_family,
                        "reason": reg.reason,
                        "unit_ids": reg.unit_ids,
                        "units": [_unit_brief(u) for u in units],
                    }
                )

            # Discover applied/rolled-back region records via unit flags
            region_ids: set[str] = set()
            for u in lib.units():
                for flag in u.flags:
                    if flag.startswith("consolidated_into:"):
                        region_ids.add(flag.split(":", 1)[1])
            history = []
            for rid in sorted(region_ids):
                rec = regions.get_record(m, rid)
                if rec:
                    history.append(
                        {
                            "region_id": rid,
                            "status": rec.get("status"),
                            "at": rec.get("at"),
                            "rolled_back_at": rec.get("rolled_back_at"),
                            "check": rec.get("check"),
                            "task_family": (rec.get("region") or {}).get("task_family"),
                            "original_ids": (rec.get("region") or {}).get("unit_ids", []),
                            "new_ids": rec.get("units", []),
                        }
                    )
            history.sort(key=lambda r: r.get("at") or "", reverse=True)

            admitted = _in_project(lib.units(status="admitted"), project)
            admitted.sort(key=lambda u: (u.task_family or "", u.id))
            return respond(
                {
                    "candidates": candidates,
                    "history": history,
                    "admitted": [_unit_brief(u) for u in admitted],
                }
            )

    def _distill_maintainer(lib):
        llm = lib.llm or rt.llm
        if llm is None:
            raise HTTPException(422, "distillation needs a configured model")
        if lib.maintainer.llm is llm:
            return lib.maintainer
        return Maintainer(
            lib.store,
            lib.embedder,
            llm=llm,
            policy=lib.maintainer.policy,
            runner=lib.maintainer.runner,
            adapter=lib.maintainer.adapter,
            retriever_options=lib.retriever_options,
            selector_options=lib.selector_options,
            language=lib.language,
        )

    @app.post("/api/maintenance/distill/propose")
    def distill_propose(body: DistillUnitsIn):
        with lock:
            lib = _lib(body.library_id)
            m = _distill_maintainer(lib)
            unique_ids = list(dict.fromkeys(body.unit_ids))
            if len(unique_ids) < 2:
                raise HTTPException(422, "select at least two distinct units")
            plan = m.consolidate_region(unique_ids, dry_run=True)
            lib._spend("maintenance", plan.cost)
            proposal = None
            if plan.decisions and plan.decisions[0].patch:
                patch = plan.decisions[0].patch
                proposal = {
                    "region": patch.get("region"),
                    "units": [
                        {
                            "title": u.get("title", ""),
                            "text": (u.get("guidance") or {}).get("text", ""),
                            "analysis": (u.get("guidance") or {}).get("analysis", ""),
                            "decision_guide": (
                                (u.get("guidance") or {}).get("decision_guide", "")
                                or (u.get("guidance") or {}).get("reasoning", "")
                            ),
                            "when": (u.get("conditions") or {}).get("when", ""),
                            "conditions": (u.get("conditions") or {}).get("items", []),
                        }
                        for u in patch.get("units", [])
                    ],
                    "conditions": patch.get("conditions", []),
                    "sources": patch.get("sources", {}),
                    "covered": patch.get("covered", []),
                    "check_level": patch.get("check_level"),
                    "check": patch.get("check"),
                }
            return respond(
                {
                    "ok": proposal is not None,
                    "proposal": proposal,
                    "notes": plan.notes,
                    "cost": plan.cost.model_dump(),
                }
            )

    @app.post("/api/maintenance/distill/apply")
    def distill_apply(body: DistillUnitsIn):
        with lock:
            lib = _lib(body.library_id)
            m = _distill_maintainer(lib)
            unique_ids = list(dict.fromkeys(body.unit_ids))
            if len(unique_ids) < 2:
                raise HTTPException(422, "select at least two distinct units")
            plan = m.consolidate_region(unique_ids, dry_run=False)
            lib._spend("maintenance", plan.cost)
            return respond(
                {
                    "applied": plan.applied,
                    "summary": plan.summary(),
                    "notes": plan.notes,
                    "cost": plan.cost.model_dump(),
                }
            )

    @app.post("/api/maintenance/distill/rollback")
    def distill_rollback(body: DistillRollbackIn):
        with lock:
            lib = _lib(body.library_id)
            try:
                lib.rollback_region(body.region_id, body.reason.strip() or "rolled back via web UI")
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            return respond({"rolled_back": body.region_id})
