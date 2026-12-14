# `agentexp.store`

Storage for the one typed property graph: trajectories, experience units, relations, index
keys, usage events, reviews, projects, sessions, and library metadata. Spec:
[design.md §5](../../../docs/design.md#5-storage).

## `GraphStore` (`base.py`)

The protocol every backend implements:

| Group | Methods |
|---|---|
| Units | `put_unit`, `update_unit` (each writes a history record stamped with the store's `mechanism_id`), `get_unit`, `list_units`, `unit_facets` (`UnitFacets`: list/aggregate fields and the current review score, no unit parsed), `find_units` (filtered page, newest first, with the total), `history`, `purge_unit` (tombstone) |
| Trajectories | `put_trajectory`, `get_trajectory`, `list_trajectories`, `trajectory_count`, `trajectory_summaries` (`TrajectorySummary`, newest first, filtered by project / outcome / tags, no trajectory parsed), `trajectory_tags` (tags only) |
| Relations | `add_relation`, `remove_relation`, `relations` |
| Index keys | `put_keys`, `delete_keys`, `keys`, `search_lexical`, `search_vectors` |
| Usage | `put_usage`, `get_usage`, `usage_for`, `usage_for_episode`, `list_usage`, `usage_count` |
| Reviews | `put_review`, `reviews`, `latest_reviews` (each unit's latest review of a given content hash) |
| Projects, sessions | `put_project`, `get_project`, `list_projects`, `delete_project`, and the same for sessions |
| Other | `get_meta` / `set_meta`, `transaction()`, `revision()` (changes on any write, here or in another process; caches key on it), `clone(path)`, `close()` |

`IndexKey` is an access point for a unit: a task description, a condition, a symptom, or the
guidance text, with an optional vector.

## `SQLiteGraphStore` (`sqlite.py`)

The default, embedded backend; needs no external service.

- one SQLite file (`SQLiteGraphStore("exp.db")`), or `":memory:"` in tests;
- records stored as JSON payloads of the pydantic models in `agentexp.model`; `trajectories.tags` copies each trajectory's tags out of its payload (backfilled once in older files) so `trajectory_tags` parses no trajectory;
- `revision()` is `PRAGMA data_version` (other connections' commits) with the connection's `total_changes` (its own writes);
- `unit_index` / `review_index` (schema 7) hold the fields lists and aggregates read, apart from the payloads; triggers drop a unit's row whenever `units` is written (by any code version), and `_sync_unit_index` refills missing rows before the next facet read; `trajectory_index` is filled entirely by triggers in SQL (and on open for older files);
- FTS5 for lexical (BM25) search over index keys (with `kind` stored for `kind_weights` field routing), with CJK text segmented by `agentexp.text`;
- exact cosine search over key vectors with numpy (supporting `kind_weights`); the in-memory matrix is updated in place by this connection's own key writes and reloaded only when another process commits (`PRAGMA data_version`) or a transaction rolls back;
- thread-safe via a reentrant lock, with `BEGIN IMMEDIATE` and `busy_timeout` for multi-process WAL access, and nestable `transaction()` savepoints so maintenance applies a whole plan atomically;
- `clone()` copies the store, which `ExperienceLibrary.fork()` uses for evaluation.

Keep paths and file handling Windows-safe: CI runs on Windows too.

## Tests

`tests/test_store.py`.
