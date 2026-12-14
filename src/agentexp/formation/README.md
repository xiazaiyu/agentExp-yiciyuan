# `agentexp.formation`

`Form(T_k, R_k, H_<k) -> E_k`: propose candidate experience units from a finished trajectory.
Spec: [design.md §6](../../../docs/design.md#6-formation).

Formation only proposes. Every unit it returns has `status="candidate"`; admission, and every
later status change, belongs to maintenance (invariant 1).

## Entry point

```python
from agentexp.formation import FormationContext, default_formers, form

result = form(
    trajectory,
    default_formers(llm),
    FormationContext(history=earlier_trajectories, existing=retained_units),
)
result.units        # candidates that passed check_candidate, with result.relations
result.rejected     # (unit, problem) pairs that did not
```

`ExperienceLibrary.form()` wraps this and stores the trajectory and candidates.

## Formers

| Former | Module | Level | Needs an LLM |
|---|---|---|---|
| `PrecedentFormer` | `precedent.py` | trajectory: the informative segment, to consult | no |
| `CorrectiveFormer` | `corrective.py` | failure precedent + corrective lesson, linked by `fixed_by` | no (LLM improves it) |
| `ProcedureFormer` | `procedure.py` | procedure: steps in order; with an LLM, a parameterized workflow; optional `Verifier` replay | no (LLM improves it) |
| `ReflectiveLessonFormer` | `lesson.py` | lesson from one trajectory and its feedback | yes |
| `ContrastiveLessonFormer` | `lesson.py` | lesson from a pair with opposite outcomes | yes |
| `GeneralizingLessonFormer` | `lesson.py` | lesson shared by `min_group` trajectories of a task family | yes |
| `DocumentFormer` | `document.py` | lessons and procedures from a reading trajectory (article, paper, skill) | yes |

`default_formers(llm, language=...)` returns `PrecedentFormer`, `CorrectiveFormer`, and
`ProcedureFormer` in offline mode (`llm=None`), and replaces `PrecedentFormer` with the three
lesson formers when an LLM is given (`ProcedureFormer` with an LLM never falls back to raw
heuristic step copying). `ExperienceLibrary.form()` populates `FormationContext.existing` with
relevant retained units so LLM formers propose delta knowledge rather than duplicates.
Experience is written in Chinese by default (`DEFAULT_LANGUAGE`).

## Relations

Formers may propose relations among their own candidates (`CorrectiveFormer`: `fixed_by`).
After the checks, `form()` adds an observed `implemented_by` from each lesson to each procedure
formed from the same run whose span covers every step the lesson cites
(`link_implementations`). Lessons citing other runs and units learned from a document are not
linked. Relations are kept only between candidates that passed.

## Checks

`checks.check_candidate` rejects a candidate whose evidence refs do not point to existing step
spans (invariant 4) or that states no applicability conditions (invariant 5). Correctness and
benefit are left to maintenance. `DocumentFormer` also drops a unit whose verbatim quote is not
in the passages it cites, and, for a document (not a skill), one that states no evidence scope;
the scope is kept as a non-essential `task` condition (`scope_condition`), and forward
prerequisites and reported limitations are kept as unkeyed conditions (`key=None`, omitting `key`
from the model schema for documents so open-domain papers never invent uncheckable keys). Both
documents and trajectory formers populate `decision_guide` (rendered as `How to decide:`) only
when the evidence supports runtime signals, verification checks, or if-then trade-offs, leaving
it `""` for single-path rules. Every unit it forms from a document carries the document's
publication time as `source_time`: the reading trajectory's, else a date the passages state (the
model reports it; kept only if its year is in the passages read), else none.

LLM formers validate structured output; malformed output yields nothing rather than a guess.

## Tests

`tests/test_formation.py`, `tests/test_documents.py`.
