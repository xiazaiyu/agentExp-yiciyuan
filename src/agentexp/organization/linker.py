"""Relations that organization can establish on its own. Each records how it was checked:
a source link is observed, an embedding neighbor is only similar."""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel

from agentexp.llm.base import LLM, Embedder, complete_json, embed
from agentexp.model import ExperienceUnit, Relation, RelationType
from agentexp.store.base import GraphStore
from agentexp.text import lexical_similarity

RRF_K = 60


def link_provenance(store: GraphStore, unit: ExperienceUnit) -> list[Relation]:
    """``derived_from`` links from a unit to the stored trajectories its evidence cites."""
    existing = {r.dst for r in store.relations(unit.id, types=["derived_from"])}
    added = []
    for ref in unit.evidence:
        if ref.role != "supports" or ref.trajectory_id in existing:
            continue
        if store.get_trajectory(ref.trajectory_id) is None:
            continue
        rel = Relation(
            type="derived_from",
            src=unit.id,
            dst=ref.trajectory_id,
            check="observed",
            evidence=[ref],
        )
        store.add_relation(rel)
        existing.add(ref.trajectory_id)
        added.append(rel)
    return added


def link_similar(
    store: GraphStore, unit: ExperienceUnit, threshold: float = 0.9, limit: int = 10
) -> list[Relation]:
    """``similar_to`` links to admitted units of the same form whose guidance nearly matches,
    using guidance vectors when available and content-word sequence similarity otherwise."""
    vector = _guidance_vector(store, unit.id)
    text = unit.guidance_text(decision_guide=False)
    # Similarity is symmetric: an edge either way already links the pair.
    existing = {
        r.dst if r.src == unit.id else r.src
        for r in store.relations(unit.id, types=["similar_to"], direction="both")
    }
    candidates = (
        store.search_vectors(vector.tolist(), limit=limit * 3)
        if vector is not None
        else store.search_lexical(text, limit=limit * 3)
    )
    added = []
    for other_id, _ in candidates:
        if other_id == unit.id or other_id in existing:
            continue
        other = store.get_unit(other_id)
        if other is None or other.status != "admitted" or other.form != unit.form:
            continue
        if vector is not None:
            other_vector = _guidance_vector(store, other_id)
            if other_vector is None:
                continue
            similarity = float(np.dot(vector, other_vector))
        else:
            similarity = lexical_similarity(text, other.guidance_text(decision_guide=False))
        if similarity >= threshold:
            rel = Relation(
                type="similar_to",
                src=unit.id,
                dst=other_id,
                weight=similarity,
                check="similarity",
            )
            store.add_relation(rel)
            added.append(rel)
            if len(added) >= limit:
                break
    return added


class _Judged(BaseModel):
    ref: str
    type: Literal[
        "requires",
        "required_by",
        "conflicts_with",
        "alternative_to",
        "specializes",
        "variant_of",
    ]
    why: str = ""


class _JudgedRelations(BaseModel):
    relations: list[_Judged]


_RELATE_PROMPT = """Decide how a new piece of stored experience relates to others in the same \
library. Report only relations that follow from the text; most pairs have none.

- requires: the new item cannot be followed correctly unless the other is followed too.
- required_by: the other item cannot be followed correctly unless the new item is followed too.
- conflicts_with: following both in the same situation is contradictory.
- alternative_to: either one handles the same situation, so one of them is enough.
- specializes: the new item handles a narrower sub-case or exception of the other item.
- variant_of: both items address different branches or environments of the same underlying problem.

## New item
{new}

## Others
{others}

Return {{"relations": [{{"ref": "N1", "type": "requires", "why": "..."}}]}}."""


def _described(unit: ExperienceUnit) -> str:
    text = unit.guidance_text(decision_guide=False, details=True)
    return f"Applies when: {unit.conditions.when}\n{text}"


def link_variants(
    store: GraphStore,
    unit: ExperienceUnit,
    *,
    when_threshold: float = 0.85,
    duplicate_threshold: float = 0.9,
    limit: int = 10,
) -> list[Relation]:
    """``variant_of`` links to admitted units of the same form that address the same trigger
    situation (shared error symptom or matching ``when``) under different sub-conditions or
    non-duplicate guidance, enabling automatic region discovery across complementary branches."""
    existing = {
        r.dst if r.src == unit.id else r.src
        for r in store.relations(
            unit.id,
            types=[
                "similar_to",
                "variant_of",
                "specializes",
                "merged_into",
                "alternative_to",
                "conflicts_with",
            ],
            direction="both",
        )
    }
    own_symptoms = _symptom_norms(store, unit.id)
    own_cond_sig = _condition_items_sig(unit)
    own_text = unit.guidance_text(decision_guide=False)
    search_text = "\n".join([unit.conditions.when, *own_symptoms])
    added: list[Relation] = []
    for other_id, _ in store.search_lexical(search_text, limit=limit * 3):
        if other_id == unit.id or other_id in existing:
            continue
        other = store.get_unit(other_id)
        if other is None or other.status != "admitted" or other.form != unit.form:
            continue
        if (
            unit.task_family is not None
            and other.task_family is not None
            and unit.task_family != other.task_family
        ):
            continue
        other_cond_sig = _condition_items_sig(other)
        g_sim = lexical_similarity(own_text, other.guidance_text(decision_guide=False))
        # Near-duplicates with identical conditions belong to ``similar_to``, not ``variant_of``.
        if g_sim >= duplicate_threshold and own_cond_sig == other_cond_sig:
            continue
        shared_symptom = bool(own_symptoms & _symptom_norms(store, other_id))
        when_sim = lexical_similarity(unit.conditions.when, other.conditions.when)
        same_trigger = shared_symptom or (
            when_sim >= when_threshold and own_cond_sig != other_cond_sig
        )
        if not same_trigger:
            continue
        rel = Relation(
            type="variant_of",
            src=unit.id,
            dst=other_id,
            weight=max(when_sim, 0.85 if shared_symptom else 0.0),
            check="similarity",
        )
        store.add_relation(rel)
        existing.add(other_id)
        added.append(rel)
        if len(added) >= limit:
            break
    return added


def link_judged(
    store: GraphStore,
    llm: LLM,
    unit: ExperienceUnit,
    limit: int = 5,
    *,
    embedder: Embedder | None = None,
) -> list[Relation]:
    """Structural and skill-graph links between an admitted unit and its nearest admitted
    neighbours (found by hybrid lexical + vector RRF when an embedder is configured), judged
    in one model call. A failed or malformed answer links nothing."""
    related = {
        r.dst if r.src == unit.id else r.src
        for r in store.relations(unit.id, direction="both")
    }
    query = f"{unit.conditions.when}\n{unit.guidance_text(decision_guide=False)}"
    ranked = _nearest_candidates(store, embedder, query, limit=limit * 4)
    others: dict[str, ExperienceUnit] = {}
    for other_id in ranked:
        other = store.get_unit(other_id)
        if other is None or other.id == unit.id or other.id in related:
            continue
        if other.status == "admitted":
            others[f"N{len(others) + 1}"] = other
        if len(others) >= limit:
            break
    if not others:
        return []
    prompt = _RELATE_PROMPT.format(
        new=_described(unit),
        others="\n\n".join(f"[{ref}] {_described(o)}" for ref, o in others.items()),
    )
    try:
        out = complete_json(llm, prompt, _JudgedRelations)
    except Exception:  # a provider error must not undo the maintenance already applied
        return []
    added = []
    for judged in out.relations if out else []:
        other = others.pop(judged.ref.strip().upper(), None)
        if other is None:
            continue
        if judged.type == "required_by":
            rel_type: RelationType = "requires"
            src, dst = other.id, unit.id
        else:
            rel_type = judged.type
            src, dst = unit.id, other.id
        rel = Relation(
            type=rel_type, src=src, dst=dst, check="llm_judged", note=judged.why
        )
        store.add_relation(rel)
        added.append(rel)
    return added


def _nearest_candidates(
    store: GraphStore, embedder: Embedder | None, query: str, *, limit: int
) -> list[str]:
    lexical = store.search_lexical(query, limit=limit)
    if embedder is None:
        return [uid for uid, _ in lexical]
    try:
        vector = embed(embedder, [query])[0]
    except Exception:
        return [uid for uid, _ in lexical]
    similar = store.search_vectors(vector, limit=limit)
    scores: dict[str, float] = {}
    for ranking in (lexical, similar):
        for rank, (uid, _) in enumerate(ranking):
            scores[uid] = scores.get(uid, 0.0) + 1.0 / (RRF_K + rank + 1)
    return [uid for uid, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)]


def _symptom_norms(store: GraphStore, unit_id: str) -> set[str]:
    return {
        " ".join(k.text.lower().split())
        for k in store.keys(unit_id)
        if k.kind == "symptom" and k.text.strip()
    }


def _condition_items_sig(unit: ExperienceUnit) -> frozenset[tuple[str, str, bool]]:
    return frozenset(
        (c.kind, c.key or " ".join(c.statement.lower().split()), c.excludes)
        for c in unit.conditions.items
    )


def _guidance_vector(store: GraphStore, unit_id: str) -> np.ndarray | None:
    for key in store.keys(unit_id):
        if key.kind == "guidance" and key.vector:
            v = np.asarray(key.vector, dtype=np.float64)
            norm = np.linalg.norm(v)
            return v / norm if norm else None
    return None
