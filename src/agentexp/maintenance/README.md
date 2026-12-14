# `agentexp.maintenance`

`Update(R_k, E_k, T_k) -> R_{k+1}`: admit candidates, consolidate repeated units, refine units
that new evidence contradicts, and retire units that no longer pay off. Spec:
[design.md §8](../../../docs/design.md#8-maintenance).

Maintenance is the only place a unit's status changes (invariant 1). Every update writes an
append-only history record and can be rolled back; retirement is soft (invariant 6). With
`protect_authored=True`, a `human_authored` unit may be retired but is never rewritten
(invariant 7).

## Plan, then apply

```python
from agentexp.maintenance import Maintainer, MaintenancePolicy

maintainer = Maintainer(
    store, embedder, llm=llm, policy=MaintenancePolicy(judge_support=True), runner=run
)
plan = maintainer.maintain(dry_run=True)   # decide only
plan.summary()                             # {"admit": 3, "defer": 1, ...}
maintainer.apply(plan)                     # write, in one transaction
```

`ExperienceLibrary.maintain()` and `agentexp maintain` wrap this. `plan()` always runs
admission and failure review over what is new; a `sweep` (default) also reconsiders deferred
candidates and runs consolidation and retirement over the whole repository.

Other entry points: `retire`, `rollback(unit_id, version)`, `restore` (a retired unit comes
back as a candidate and is re-admitted under current checks), `purge` (hard-deletes a retired
or rejected unit, leaving a tombstone), `invalidate`, `relabel`, `consolidate_region`,
`rollback_region`.

## Check levels (`checks.py`)

Each decision records the check behind it (`MaintenanceDecision.check_level`):

- **support**: content against recorded evidence (`support_problems`; with an LLM,
  `judge_support`). Does not measure benefit.
- **paired**: `compare()` runs the same tasks with and without the unit's guidance through a
  `Runner` (`(task, guidance | None) -> Trajectory`), `check_repeats` times per arm.
- **collection**: the same tasks with the library including and excluding the unit, since a
  unit that helps alone may add nothing alongside the units it would join.

A check passes when the lower bound of the gain (`confidence_z` standard errors) exceeds
`min_gain`, fails when the upper bound does not, and otherwise leaves the candidate deferred.

## Policy (`policy.py`)

`MaintenancePolicy` groups its fields by stage:

- **admission**: `duplicate_threshold`, `defer_self_labeled`, `admit_authored`, `trust_packs`
  (pack units are otherwise admitted only on a paired or collection check),
  `judge_support`, `paired_tasks`, `collection_tasks`.
- **refinement**: `review_failures`, `protect_authored`.
- **consolidation**: `consolidate`, `nominate_regions`, `consolidate_regions`,
  `region_min_units`, `region_refinements`, `region_max_tasks`.
- **organization**: `judge_relations` (model-judged `requires` / `required_by` / `conflicts_with` /
  `alternative_to` / `specializes` / `variant_of` over hybrid lexical+vector neighbours for newly admitted units; deterministic `variant_of` links run on admission via `link_variants`).
- **retirement**: `retire_below` (reliability), `min_applied`, `min_baseline`,
  `max_retire_gain` (observed gain), `protect_coverage`, `nominate_below`.

## Regions (`regions.py`)

Region-level consolidation (survey §6.2.2): related admitted units of one task family are
nominated (`review:region:<id>`) and, with `consolidate_regions`, a model and a runner,
replaced by a restatement that must pass checks independent of the model's own account:
every original condition has a stated fate, every original unit's evidence is cited by a new
unit, the new units pass the candidate checks and are no longer than the originals together,
every recorded request an original was supplied for still gets a new unit, and (with a
runner) the replacement does not do confidently worse. Procedures in a region are preserved as
procedures rather than flattened into lessons, and retiring or merging any unit removes its
active index keys. A replacement rolls back as a whole.

## Tests

`tests/test_maintenance.py`, `tests/test_regions.py`, `tests/test_retirement_tiers.py`,
`tests/test_repair.py`.
