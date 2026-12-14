# `agentexp.organization`

Index keys and typed relations over **one** typed property graph. Spec:
[design.md §4](../../../docs/design.md#4-organization-one-typed-property-graph).

Node kinds are `experience` and `trajectory`; index keys are access points attached to a unit,
not separate nodes. The survey's flat, tree, graph, and hierarchical-graph patterns are
retrieval strategies over this one graph (see `utilization/retrieval.py`), not separate
stores. Relation types are grouped in design.md §4: layered (`derived_from`,
`implemented_by`), record graph (`fixed_by`, `contradicts`, `similar_to`), content tree
(`part_of`, `specializes`, `variant_of`), skill graph (`requires`, `alternative_to`,
`conflicts_with`, `followed_by`), and maintenance lineage (`merged_into`, `supersedes`).

## Index keys (`keys.py`)

A unit filed only under the task it was learned in is missed by a new task with the same
problem under another description, so `index_keys(store, embedder, unit)` keys each unit
several ways:

- its guidance text;
- its applicability conditions;
- the tasks behind its evidence (compacted via `compact_task_key` when a source prompt exceeds 240 characters or contains code fences);
- the symptoms (normalized error signatures) observable before the remedy is known.

Without an embedder (`"bm25"`, a library's default) keys carry no vectors and are matched by BM25
only. `index_unit(store, embedder, unit)` computes and stores the keys.

A unit learned from a document is keyed by the sections of the passages it cites, not by the
reading trajectory's task (`Read: <title>`), which every unit from that document shares. A
unit's decision guide (`How to decide`) and exclusion conditions are delivered but never keyed.

## Relations (`linker.py`)

Each relation records how it was established:

| Function | Relations | How |
|---|---|---|
| `link_provenance` | `derived_from` (unit → trajectory) | observed: the trajectories its evidence cites |
| `link_similar` | `similar_to` | admitted units of the same form whose guidance nearly matches (by vector cosine with an embedder, or content-word sequence similarity without one) |
| `link_variants` | `variant_of` | admitted units of the same form sharing an observed symptom or trigger `when` under distinct sub-conditions (enabling automatic region discovery) |
| `link_judged` | `requires` (`required_by`), `conflicts_with`, `alternative_to`, `specializes`, `variant_of` | one model call per newly admitted unit against its nearest hybrid lexical+vector neighbours (`MaintenancePolicy.judge_relations`, `agentexp maintain --relate`) |

Selection acts on these: a unit is supplied with what it `requires` or not at all, one of two
`alternative_to` units is kept, and `conflicts_with` is flagged. `CorrectiveFormer` adds the observed
`fixed_by` link itself, `form()` adds the observed `implemented_by` from a lesson to the
procedure of the same run that carried it out (`formation.link_implementations`), and
maintenance adds the lineage relations.

## Tests

`tests/test_organization.py`.
