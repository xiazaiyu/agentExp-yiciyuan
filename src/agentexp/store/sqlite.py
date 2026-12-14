"""Embedded default backend: one SQLite file, FTS5 for lexical search, exact cosine search
over key vectors with numpy. Needs no external service."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC
from pathlib import Path
from typing import Any, get_args

import numpy as np

from agentexp.model import (
    CheckLevel,
    CriterionScore,
    ExperienceUnit,
    Form,
    HistoryRecord,
    Origin,
    Project,
    Relation,
    RelationType,
    Review,
    Session,
    Status,
    Trajectory,
    UsageEvent,
    utcnow,
)
from agentexp.store.base import Direction, IndexKey, KeyKind, TrajectorySummary, UnitFacets
from agentexp.text import content_words, segmenter_name

SCHEMA_VERSION = "7"

def recorded_embedder(path: str | Path) -> str | None:
    """The embedder a library file was indexed with (its ``embedder`` meta), read without
    creating, migrating, or writing the file; ``None`` for ``:memory:``, a file that does not
    exist yet, or one that records none."""
    if str(path) == ":memory:":
        return None
    file = Path(path).expanduser()
    if not file.is_file():
        return None
    try:
        conn = sqlite3.connect(f"{file.resolve().as_uri()}?mode=ro", uri=True)
    except sqlite3.Error:
        return None
    try:
        row = conn.execute("SELECT value FROM meta WHERE key = 'embedder'").fetchone()
    except sqlite3.Error:  # not a library file: no meta table
        return None
    finally:
        conn.close()
    return row[0] if row else None


_RUBRIC_1 = {"faithfulness": "evidential_support"}
"""Criteria renamed when the review rubric was aligned with the survey's §7.2 questions."""

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS units (
    id TEXT PRIMARY KEY, status TEXT, form TEXT, origin TEXT, version INTEGER, data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS units_status_form ON units (status, form);
CREATE TABLE IF NOT EXISTS trajectories (id TEXT PRIMARY KEY, data TEXT NOT NULL, tags TEXT);
CREATE TABLE IF NOT EXISTS relations (
    id TEXT PRIMARY KEY, type TEXT, src TEXT, dst TEXT, data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS relations_src ON relations (src, type);
CREATE INDEX IF NOT EXISTS relations_dst ON relations (dst, type);
CREATE TABLE IF NOT EXISTS history (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, unit_id TEXT, version INTEGER, data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS history_unit ON history (unit_id, seq);
CREATE TABLE IF NOT EXISTS keys (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, unit_id TEXT, kind TEXT, text TEXT, vector BLOB
);
CREATE INDEX IF NOT EXISTS keys_unit ON keys (unit_id);
CREATE VIRTUAL TABLE IF NOT EXISTS keys_fts USING fts5 (text, unit_id UNINDEXED, kind UNINDEXED);
CREATE TABLE IF NOT EXISTS usage (id TEXT PRIMARY KEY, episode_id TEXT, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS usage_units (
    usage_id TEXT, unit_id TEXT, PRIMARY KEY (usage_id, unit_id)
);
CREATE INDEX IF NOT EXISTS usage_units_unit ON usage_units (unit_id);
CREATE TABLE IF NOT EXISTS reviews (id TEXT PRIMARY KEY, unit_id TEXT, data TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS reviews_unit ON reviews (unit_id);
CREATE TABLE IF NOT EXISTS projects (id TEXT PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY, project TEXT, updated_at TEXT, data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS sessions_project ON sessions (project, updated_at);
CREATE TABLE IF NOT EXISTS unit_index (
    id TEXT PRIMARY KEY, status TEXT, form TEXT, origin TEXT, title TEXT, types TEXT,
    source TEXT, task_family TEXT, project TEXT, reliability REAL, updated_at TEXT,
    evidence TEXT, precedent TEXT, content_hash TEXT, search TEXT
);
CREATE INDEX IF NOT EXISTS unit_index_updated ON unit_index (updated_at);
CREATE TRIGGER IF NOT EXISTS unit_index_stale_on_insert AFTER INSERT ON units
    BEGIN DELETE FROM unit_index WHERE id = NEW.id; END;
CREATE TRIGGER IF NOT EXISTS unit_index_stale_on_update AFTER UPDATE ON units
    BEGIN DELETE FROM unit_index WHERE id = OLD.id; END;
CREATE TRIGGER IF NOT EXISTS unit_index_stale_on_delete AFTER DELETE ON units
    BEGIN DELETE FROM unit_index WHERE id = OLD.id; END;
CREATE TABLE IF NOT EXISTS review_index (
    id TEXT PRIMARY KEY, seq INTEGER, unit_id TEXT, content_hash TEXT, score REAL
);
CREATE INDEX IF NOT EXISTS review_index_unit ON review_index (unit_id, content_hash, seq);
CREATE TRIGGER IF NOT EXISTS review_index_on_insert AFTER INSERT ON reviews BEGIN
    INSERT OR REPLACE INTO review_index (id, seq, unit_id, content_hash, score) VALUES (
        NEW.id, NEW.rowid, NEW.unit_id, json_extract(NEW.data, '$.content_hash'),
        json_extract(NEW.data, '$.score'));
END;
CREATE TRIGGER IF NOT EXISTS review_index_on_delete AFTER DELETE ON reviews
    BEGIN DELETE FROM review_index WHERE id = OLD.id; END;
CREATE TABLE IF NOT EXISTS trajectory_index (
    id TEXT PRIMARY KEY, task TEXT, outcome TEXT, steps INTEGER, task_family TEXT,
    project TEXT, created_at TEXT, tags TEXT
);
CREATE TRIGGER IF NOT EXISTS trajectory_index_on_insert AFTER INSERT ON trajectories BEGIN
    INSERT OR REPLACE INTO trajectory_index SELECT NEW.id, {summary};
END;
CREATE TRIGGER IF NOT EXISTS trajectory_index_on_update AFTER UPDATE ON trajectories BEGIN
    DELETE FROM trajectory_index WHERE id = OLD.id;
    INSERT OR REPLACE INTO trajectory_index SELECT NEW.id, {summary};
END;
CREATE TRIGGER IF NOT EXISTS trajectory_index_on_delete AFTER DELETE ON trajectories
    BEGIN DELETE FROM trajectory_index WHERE id = OLD.id; END;
""".replace(
    "{summary}",
    "json_extract(NEW.data, '$.task'), json_extract(NEW.data, '$.outcome'), "
    "json_array_length(NEW.data, '$.steps'), json_extract(NEW.data, '$.task_family'), "
    "json_extract(NEW.data, '$.project'), json_extract(NEW.data, '$.created_at'), "
    "json_extract(NEW.data, '$.tags')",
)
"""``unit_index``, ``review_index``, and ``trajectory_index`` hold what lists and aggregates
read, apart from the JSON payloads so a scan stays small. The triggers keep them right
whoever writes, an older version of this code included: a written unit's row is dropped, and
refilled from the unit by ``_sync_unit_index`` before the next read; a review's or a
trajectory's row is filled in SQL."""


def _facet_row(unit: ExperienceUnit) -> tuple[Any, ...]:
    """A unit's ``unit_index`` row, in column order."""
    evidence = list(dict.fromkeys(e.trajectory_id for e in unit.evidence))
    precedent = unit.guidance.trajectory_id if unit.guidance.kind == "precedent" else None
    return (
        unit.id,
        unit.status,
        unit.form,
        unit.origin,
        unit.title,
        json.dumps(list(unit.types)),
        unit.source,
        unit.task_family,
        unit.project,
        unit.reliability.mean,
        unit.updated_at.astimezone(UTC).isoformat(timespec="microseconds"),
        json.dumps(evidence),
        precedent,
        unit.content_hash(),
        f"{unit.title}\n{unit.guidance_text()}".lower(),
    )


_INSERT_FACETS = f"INSERT OR REPLACE INTO unit_index VALUES ({','.join('?' * 15)})"


def _in_clause(column: str, values: Sequence[Any], params: list[Any]) -> str:
    """``column IN (...)``, with ``None`` among ``values`` matching NULL."""
    present = [v for v in values if v is not None]
    params.extend(present)
    parts = [f"{column} IN ({','.join('?' * len(present))})"] if present else []
    if len(present) != len(values):
        parts.append(f"{column} IS NULL")
    return f"({' OR '.join(parts) or '0'})"


class _VectorIndex:
    """Normalized key vectors in memory, kept in step with this connection's own writes.

    Rows are appended into buffers that double when full, and a unit's rows are marked dead
    when its keys are replaced or deleted, so a write costs only its own keys: rebuilding the
    whole matrix from the database after every write made admitting N units O(N²). Dead rows
    are dropped once they outnumber the live ones. Each row carries its unit's code and its
    key kind's code, so a search ranks units with array operations, not a loop over rows."""

    def __init__(self, rows: Sequence[tuple[str, str, bytes]]) -> None:
        vecs = [np.frombuffer(blob, dtype=np.float32) for _, _, blob in rows]
        keep = list(range(len(rows)))
        if len({v.shape[0] for v in vecs}) > 1:  # mixed embedders: keep the most recent dim
            keep = [i for i, v in enumerate(vecs) if v.shape[0] == vecs[-1].shape[0]]
        self.dim = vecs[keep[-1]].shape[0] if keep else 0
        self.unit_ids: list[str] = []
        self._code: dict[str, int] = {}
        self.rows: dict[str, list[int]] = {}
        self._allocate(max(len(keep), 16))
        self.size = len(keep)
        self.dead = 0
        for row, i in enumerate(keep):
            v = vecs[i]
            norm = float(np.linalg.norm(v))
            self.matrix[row] = v / norm if norm else v
            unit_id, kind = rows[i][0], rows[i][1]
            self.units[row] = self._unit_code(unit_id)
            self.kinds[row] = _KIND_CODE.get(kind, len(_KINDS))
            self.rows.setdefault(unit_id, []).append(row)

    def _allocate(self, capacity: int) -> None:
        self.matrix = np.zeros((capacity, self.dim), dtype=np.float32)
        self.units = np.zeros(capacity, dtype=np.int64)
        self.kinds = np.zeros(capacity, dtype=np.int8)
        self.alive = np.ones(capacity, dtype=bool)

    def _unit_code(self, unit_id: str) -> int:
        code = self._code.get(unit_id)
        if code is None:
            code = self._code[unit_id] = len(self.unit_ids)
            self.unit_ids.append(unit_id)
        return code

    def add(self, unit_id: str, kind: str, vector: np.ndarray) -> bool:
        """Append one key's vector; False when its dimension differs, so the caller rebuilds
        (the rebuild keeps the most recent dimension, as a fresh load would)."""
        if self.size == 0 and self.dead == 0 and vector.shape[0] != self.dim:
            self.dim = vector.shape[0]
            self._allocate(16)
        if vector.shape[0] != self.dim:
            return False
        if self.size == self.matrix.shape[0]:
            old = (self.matrix, self.units, self.kinds, self.alive)
            next_cap = self.size * 2 if self.size < 32768 else self.size + max(self.size // 4, 4096)
            self._allocate(next_cap)
            for new, previous in zip((self.matrix, self.units, self.kinds, self.alive), old,
                                     strict=True):
                new[: self.size] = previous[: self.size]
        row = self.size
        self.matrix[row] = _normalized(vector[None, :])[0]
        self.units[row] = self._unit_code(unit_id)
        self.kinds[row] = _KIND_CODE.get(kind, len(_KINDS))
        self.alive[row] = True
        self.rows.setdefault(unit_id, []).append(row)
        self.size += 1
        return True

    def remove(self, unit_id: str) -> None:
        for row in self.rows.pop(unit_id, []):
            self.alive[row] = False
            self.dead += 1
        if self.dead > max(1024, self.size - self.dead):
            self._compact()

    def _compact(self) -> None:
        keep = np.flatnonzero(self.alive[: self.size])
        old = (self.matrix, self.units, self.kinds)
        self._allocate(max(len(keep), 16))
        for new, previous in zip((self.matrix, self.units, self.kinds), old, strict=True):
            new[: len(keep)] = previous[keep]
        self.size = len(keep)
        self.dead = 0
        self.rows = {}
        for row, code in enumerate(self.units[: self.size].tolist()):
            self.rows.setdefault(self.unit_ids[code], []).append(row)

    def search(
        self,
        query: np.ndarray,
        limit: int,
        kind_weights: Mapping[KeyKind, float] | None,
    ) -> list[tuple[str, float]]:
        """Each unit's best weighted similarity over its live keys, highest first; ties keep
        the order of the units' first matching rows. A key whose kind weighs 0 is skipped."""
        n = self.size
        if n == 0 or self.dim != query.shape[0]:
            return []
        scores = (self.matrix[:n] @ query).astype(np.float64)
        valid = self.alive[:n].copy()
        if kind_weights is not None:
            table = np.array(
                [float(kind_weights.get(k, 1.0)) for k in _KINDS] + [1.0], dtype=np.float64
            )
            weights = table[self.kinds[:n]]
            valid &= weights > 0
            scores = np.where(scores > 0, scores * weights, scores)
        rows = np.flatnonzero(valid)
        if rows.size == 0:
            return []
        codes = self.units[rows]
        best = np.full(len(self.unit_ids), -np.inf, dtype=np.float64)
        np.maximum.at(best, codes, scores[rows])
        first = np.full(len(self.unit_ids), n, dtype=np.int64)
        np.minimum.at(first, codes, rows)
        present = np.flatnonzero(first < n)
        order = present[np.lexsort((first[present], -best[present]))][:limit]
        return [(self.unit_ids[c], float(best[c])) for c in order.tolist()]


_KINDS: tuple[str, ...] = get_args(KeyKind)
_KIND_CODE = {kind: code for code, kind in enumerate(_KINDS)}


def _normalized(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.where(norms == 0, np.float32(1.0), norms)).astype(np.float32)


class SQLiteGraphStore:
    """``SQLiteGraphStore("exp.db")`` for a file, ``SQLiteGraphStore(":memory:")`` for tests."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, isolation_level=None, check_same_thread=False)
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA busy_timeout = 5000")
        if self.path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
        self._depth = 0
        self.mechanism_id: str | None = None
        self._vector_cache: _VectorIndex | None = None
        self._vector_data_version: int | None = None
        self._conn.executescript(_SCHEMA)
        self._ensure_usage_episode_index()
        self._ensure_trajectory_tags()
        self._conn.execute(
            "INSERT OR IGNORE INTO meta (key, value) VALUES ('schema_version', ?)",
            (SCHEMA_VERSION,),
        )
        version = self.get_meta("schema_version")
        if version != SCHEMA_VERSION:
            self._migrate(version)
        self._fill_review_index()
        self._fill_trajectory_index()
        seg = segmenter_name()
        if self.get_meta("fts_segmenter") != seg:
            with self.transaction():
                has_keys = self._conn.execute("SELECT 1 FROM keys LIMIT 1").fetchone() is not None
                if has_keys:
                    self._rebuild_fts()
                self.set_meta("fts_segmenter", seg)

    def _ensure_usage_episode_index(self) -> None:
        cols = {row[1] for row in self._conn.execute("PRAGMA table_info(usage)").fetchall()}
        if "episode_id" not in cols:
            self._conn.execute("ALTER TABLE usage ADD COLUMN episode_id TEXT")
            self._conn.execute(
                "UPDATE usage SET episode_id = json_extract(data, '$.episode_id') "
                "WHERE episode_id IS NULL"
            )
        self._conn.execute("CREATE INDEX IF NOT EXISTS usage_episode ON usage (episode_id)")

    def _ensure_trajectory_tags(self) -> None:
        """``trajectories.tags`` copies each trajectory's tags (a JSON array) out of its payload,
        so counting reading runs needs no trajectory parsed; older files are backfilled once."""
        cols = {row[1] for row in self._conn.execute("PRAGMA table_info(trajectories)")}
        if "tags" not in cols:
            with self.transaction():
                self._conn.execute("ALTER TABLE trajectories ADD COLUMN tags TEXT")
                self._conn.execute("UPDATE trajectories SET tags = json_extract(data, '$.tags')")

    def _fill_trajectory_index(self) -> None:
        """Trajectories stored before ``trajectory_index`` existed get their rows."""
        missing = "SELECT 1 FROM trajectories WHERE id NOT IN (SELECT id FROM trajectory_index)"
        if self._conn.execute(f"{missing} LIMIT 1").fetchone() is None:
            return
        with self.transaction():
            self._conn.execute(
                """INSERT OR REPLACE INTO trajectory_index
                   SELECT id, json_extract(data, '$.task'), json_extract(data, '$.outcome'),
                          json_array_length(data, '$.steps'),
                          json_extract(data, '$.task_family'), json_extract(data, '$.project'),
                          json_extract(data, '$.created_at'), json_extract(data, '$.tags')
                   FROM trajectories WHERE id NOT IN (SELECT id FROM trajectory_index)"""
            )

    def _fill_review_index(self) -> None:
        """Reviews stored before ``review_index`` existed get their rows."""
        missing = "SELECT 1 FROM reviews WHERE id NOT IN (SELECT id FROM review_index) LIMIT 1"
        if self._conn.execute(missing).fetchone() is None:
            return
        with self.transaction():
            self._conn.execute(
                """INSERT OR REPLACE INTO review_index (id, seq, unit_id, content_hash, score)
                   SELECT id, rowid, unit_id, json_extract(data, '$.content_hash'),
                          json_extract(data, '$.score')
                   FROM reviews WHERE id NOT IN (SELECT id FROM review_index)"""
            )

    def _sync_unit_index(self) -> None:
        """Refill the ``unit_index`` rows of units written since their row was made (all of
        them, the first time a library from before schema 7 is read). Call under the lock."""
        stale = [
            r[0]
            for r in self._conn.execute(
                "SELECT id FROM units WHERE id NOT IN (SELECT id FROM unit_index)"
            ).fetchall()
        ]
        if not stale:
            return
        with self.transaction():
            for start in range(0, len(stale), 500):
                chunk = stale[start : start + 500]
                rows = self._conn.execute(
                    f"SELECT data FROM units WHERE id IN ({','.join('?' * len(chunk))})", chunk
                ).fetchall()
                self._conn.executemany(
                    _INSERT_FACETS,
                    [_facet_row(ExperienceUnit.model_validate_json(r[0])) for r in rows],
                )

    def _migrate(self, version: str | None) -> None:
        """Version 2 stores index keys in FTS5 as word-segmented text (see ``agentexp.text``);
        earlier libraries are re-tokenized from their stored key text. Version 3 keeps reviews
        as their own records; a review stored inside a unit moves to the ``reviews`` table.
        Version 4 adds projects and sessions; their tables are created with the schema, and
        units and trajectories stored before it have no project (general). Version 5 indexes
        ``usage.episode_id`` and removes stale index keys left on retired or rejected units.
        Version 6 adds ``kind`` to ``keys_fts`` for field-weighted lexical search. Version 7
        adds ``unit_index``, ``review_index``, and ``trajectory_index``: review and trajectory
        rows are filled on open, unit rows on first read."""
        before = int(version) if version and version.isdigit() else 1
        with self.transaction():
            if before < 3:
                self._move_inline_reviews()
            if before < 5:
                self._conn.execute(
                    "DELETE FROM keys WHERE unit_id IN "
                    "(SELECT id FROM units WHERE status IN ('retired', 'rejected'))"
                )
                self._vector_cache = None
            if before < 6:
                self._rebuild_fts()
            self.set_meta("schema_version", SCHEMA_VERSION)

    def _rebuild_fts(self) -> None:
        self._conn.execute("DROP TABLE IF EXISTS keys_fts")
        self._conn.execute(
            "CREATE VIRTUAL TABLE keys_fts USING fts5 (text, unit_id UNINDEXED, kind UNINDEXED)"
        )
        rows = self._conn.execute("SELECT unit_id, kind, text FROM keys ORDER BY seq").fetchall()
        for unit_id, kind, text in rows:
            self._conn.execute(
                "INSERT INTO keys_fts (text, unit_id, kind) VALUES (?, ?, ?)",
                (" ".join(content_words(text)), unit_id, kind),
            )

    def _move_inline_reviews(self) -> None:
        for (raw,) in self._conn.execute("SELECT data FROM units").fetchall():
            data = json.loads(raw)
            inline = data.get("review")
            if not inline:
                continue
            unit = ExperienceUnit.model_validate(data)
            criteria = [
                CriterionScore.model_validate(
                    {**c, "criterion": _RUBRIC_1.get(c["criterion"], c["criterion"])}
                )
                for c in inline.get("criteria", [])
            ]
            self.put_review(
                Review(
                    unit_id=unit.id,
                    unit_version=unit.version,
                    content_hash=unit.content_hash(),
                    rubric=1,
                    score=inline["score"],
                    criteria=criteria,
                    feedback=inline.get("feedback", ""),
                    reviewer=inline.get("reviewer"),
                    reviewed_at=inline.get("reviewed_at") or unit.updated_at,
                )
            )
            self._conn.execute(
                "UPDATE units SET data = ? WHERE id = ?", (unit.model_dump_json(), unit.id)
            )

    def clone(self, path: str | Path = ":memory:") -> SQLiteGraphStore:
        """An independent copy of the whole store, for an evaluation condition or a trial that
        must not touch this one."""
        with self._lock:
            if self._depth:
                raise RuntimeError("cannot clone inside a transaction")
            copy = SQLiteGraphStore(path)
            self._conn.backup(copy._conn)
            copy._vector_cache = None
            copy._vector_data_version = None
            return copy

    # --- transactions ---------------------------------------------------------------------

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Nestable and thread-safe. The outermost level runs ``BEGIN IMMEDIATE`` and commits;
        a nested level is a savepoint, so an error inside it discards only that level's
        changes before propagating."""
        with self._lock:
            depth = self._depth
            savepoint = f"sp_{depth}"
            self._conn.execute("BEGIN IMMEDIATE" if depth == 0 else f"SAVEPOINT {savepoint}")
            self._depth += 1
            try:
                yield
            except BaseException:
                self._depth = depth
                if depth == 0:
                    self._conn.execute("ROLLBACK")
                else:
                    self._conn.execute(f"ROLLBACK TO {savepoint}")
                    self._conn.execute(f"RELEASE {savepoint}")
                self._vector_cache = None
                self._vector_data_version = None
                raise
            else:
                self._depth = depth
                self._conn.execute("COMMIT" if depth == 0 else f"RELEASE {savepoint}")

    def revision(self) -> tuple[int, int]:
        """``PRAGMA data_version`` (bumped by other connections' commits) with this
        connection's ``total_changes`` (its own writes, rolled back ones included)."""
        with self._lock:
            data_version = self._conn.execute("PRAGMA data_version").fetchone()[0]
            return data_version, self._conn.total_changes

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def get_meta(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
            return row[0] if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self.transaction():
            self._conn.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?) "
                "ON CONFLICT (key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    # --- units ----------------------------------------------------------------------------

    def put_unit(
        self,
        unit: ExperienceUnit,
        *,
        operation: str = "insert",
        check_level: CheckLevel = "none",
        reason: str = "",
    ) -> ExperienceUnit:
        with self.transaction():
            self._conn.execute(
                """INSERT INTO units (id, status, form, origin, version, data)
                   VALUES (?, ?, ?, ?, ?, ?)
                   ON CONFLICT (id) DO UPDATE SET status = excluded.status,
                     form = excluded.form, origin = excluded.origin,
                     version = excluded.version, data = excluded.data""",
                (
                    unit.id,
                    unit.status,
                    unit.form,
                    unit.origin,
                    unit.version,
                    unit.model_dump_json(),
                ),
            )
            self._conn.execute(_INSERT_FACETS, _facet_row(unit))
            record = HistoryRecord(
                unit_id=unit.id,
                version=unit.version,
                operation=operation,
                check_level=check_level,
                reason=reason,
                snapshot=unit.model_dump(mode="json"),
                mechanism_id=self.mechanism_id,
            )
            self._conn.execute(
                "INSERT INTO history (unit_id, version, data) VALUES (?, ?, ?)",
                (unit.id, unit.version, record.model_dump_json()),
            )
        return unit

    def update_unit(
        self,
        unit: ExperienceUnit,
        *,
        operation: str,
        check_level: CheckLevel = "none",
        reason: str = "",
    ) -> ExperienceUnit:
        current = self.get_unit(unit.id)
        version = (current.version if current else unit.version - 1) + 1
        updated = unit.model_copy(update={"version": version, "updated_at": utcnow()})
        return self.put_unit(updated, operation=operation, check_level=check_level, reason=reason)

    def get_unit(self, unit_id: str) -> ExperienceUnit | None:
        with self._lock:
            row = self._conn.execute("SELECT data FROM units WHERE id = ?", (unit_id,)).fetchone()
            return ExperienceUnit.model_validate_json(row[0]) if row else None

    def list_units(
        self,
        *,
        status: Status | Sequence[Status] | None = None,
        form: Form | None = None,
        origin: Origin | None = None,
    ) -> list[ExperienceUnit]:
        clauses, params = [], []
        if status is not None:
            statuses = [status] if isinstance(status, str) else list(status)
            clauses.append(f"status IN ({','.join('?' * len(statuses))})")
            params.extend(statuses)
        if form is not None:
            clauses.append("form = ?")
            params.append(form)
        if origin is not None:
            clauses.append("origin = ?")
            params.append(origin)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT data FROM units {where} ORDER BY rowid", params
            ).fetchall()
        return [ExperienceUnit.model_validate_json(r[0]) for r in rows]

    def unit_counts(self) -> tuple[dict[str, int], dict[str, int]]:
        """Counts of units by status, and counts of admitted units by form."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT status, form, COUNT(*) FROM units GROUP BY status, form"
            ).fetchall()
        by_status: dict[str, int] = {}
        by_form: dict[str, int] = {}
        for status, form, count in rows:
            by_status[status] = by_status.get(status, 0) + count
            if status == "admitted":
                by_form[form] = by_form.get(form, 0) + count
        return by_status, by_form

    def unit_facets(
        self,
        *,
        status: Status | Sequence[Status] | None = None,
        projects: Sequence[str | None] | None = None,
    ) -> list[UnitFacets]:
        clauses, params = self._unit_filter(status=status, projects=projects)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            self._sync_unit_index()
            rows = self._conn.execute(
                f"""SELECT i.id, i.title, i.status, i.form, i.origin, i.types, i.source,
                       i.task_family, i.project, i.reliability, i.updated_at, i.evidence,
                       i.precedent,
                       (SELECT r.score FROM review_index r WHERE r.unit_id = i.id
                          AND r.content_hash = i.content_hash ORDER BY r.seq DESC LIMIT 1)
                    FROM unit_index i JOIN units u ON u.id = i.id {where}
                    ORDER BY u.rowid""",
                params,
            ).fetchall()
        return [
            UnitFacets(
                id=r[0], title=r[1], status=r[2], form=r[3], origin=r[4],
                types=json.loads(r[5]), source=r[6], task_family=r[7], project=r[8],
                reliability=r[9], updated_at=r[10], evidence_trajectories=json.loads(r[11]),
                precedent_trajectory=r[12], review=r[13],
            )
            for r in rows
        ]  # fmt: skip

    def find_units(
        self,
        *,
        status: Status | Sequence[Status] | None = None,
        form: Form | None = None,
        task_family: str | None = None,
        projects: Sequence[str | None] | None = None,
        text: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> tuple[list[ExperienceUnit], int]:
        clauses, params = self._unit_filter(status=status, projects=projects)
        if form is not None:
            clauses.append("i.form = ?")
            params.append(form)
        if task_family is not None:
            clauses.append("i.task_family = ?")
            params.append(task_family)
        if text:
            clauses.append("instr(i.search, ?) > 0")
            params.append(text.lower())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            self._sync_unit_index()
            total = self._conn.execute(
                f"SELECT COUNT(*) FROM unit_index i {where}", params
            ).fetchone()[0]
            rows = self._conn.execute(
                f"""SELECT u.data FROM unit_index i JOIN units u ON u.id = i.id {where}
                    ORDER BY i.updated_at DESC, u.rowid LIMIT ? OFFSET ?""",
                [*params, -1 if limit is None else limit, offset],
            ).fetchall()
        return [ExperienceUnit.model_validate_json(r[0]) for r in rows], total

    @staticmethod
    def _unit_filter(
        *,
        status: Status | Sequence[Status] | None,
        projects: Sequence[str | None] | None,
    ) -> tuple[list[str], list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            statuses = [status] if isinstance(status, str) else list(status)
            clauses.append(_in_clause("i.status", statuses, params))
        if projects is not None:
            clauses.append(_in_clause("i.project", list(projects), params))
        return clauses, params

    def history(self, unit_id: str) -> list[HistoryRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT data FROM history WHERE unit_id = ? ORDER BY seq", (unit_id,)
            ).fetchall()
        return [HistoryRecord.model_validate_json(r[0]) for r in rows]

    def purge_unit(self, unit_id: str, reason: str) -> HistoryRecord:
        """Erase a unit: its content, history snapshots, index keys, relations, reviews, and the
        text adapted from it in usage events. One tombstone history record remains."""
        unit = self.get_unit(unit_id)
        if unit is None:
            raise KeyError(f"no unit {unit_id}")
        last = max([h.version for h in self.history(unit_id)] + [unit.version])
        tombstone = HistoryRecord(
            unit_id=unit_id,
            version=last + 1,
            operation="purge",
            reason=reason,
            snapshot={},
            mechanism_id=self.mechanism_id,
        )
        with self.transaction():
            for event in self.usage_for(unit_id):

                def without(texts: dict[str, str]) -> dict[str, str]:
                    return {k: v for k, v in texts.items() if k != unit_id}

                revisions = [
                    r.model_copy(update={"supplied_text": without(r.supplied_text)})
                    for r in event.revisions
                ]
                erased = event.model_copy(
                    update={"supplied_text": without(event.supplied_text), "revisions": revisions}
                )
                if erased != event:
                    self.put_usage(erased)
            self._conn.execute("DELETE FROM units WHERE id = ?", (unit_id,))
            self._conn.execute("DELETE FROM history WHERE unit_id = ?", (unit_id,))
            self._conn.execute("DELETE FROM keys WHERE unit_id = ?", (unit_id,))
            self._conn.execute("DELETE FROM keys_fts WHERE unit_id = ?", (unit_id,))
            self._conn.execute("DELETE FROM relations WHERE src = ? OR dst = ?", (unit_id, unit_id))
            self._conn.execute("DELETE FROM reviews WHERE unit_id = ?", (unit_id,))
            self._conn.execute(
                "INSERT INTO history (unit_id, version, data) VALUES (?, ?, ?)",
                (unit_id, tombstone.version, tombstone.model_dump_json()),
            )
            self._index_keys(unit_id, [])
        return tombstone

    # --- trajectories ---------------------------------------------------------------------

    def put_trajectory(self, trajectory: Trajectory) -> None:
        with self.transaction():
            self._conn.execute(
                """INSERT INTO trajectories (id, data, tags) VALUES (?, ?, ?)
                   ON CONFLICT (id) DO UPDATE SET data = excluded.data, tags = excluded.tags""",
                (trajectory.id, trajectory.model_dump_json(), json.dumps(trajectory.tags)),
            )

    def get_trajectory(self, trajectory_id: str) -> Trajectory | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT data FROM trajectories WHERE id = ?", (trajectory_id,)
            ).fetchone()
        return Trajectory.model_validate_json(row[0]) if row else None

    def trajectory_count(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM trajectories").fetchone()[0]

    def trajectory_summaries(
        self,
        *,
        projects: Sequence[str | None] | None = None,
        outcome: str | None = None,
        without_tags: Sequence[str] = (),
    ) -> list[TrajectorySummary]:
        clauses: list[str] = []
        params: list[Any] = []
        if projects is not None:
            clauses.append(_in_clause("i.project", list(projects), params))
        if outcome is not None:
            clauses.append("i.outcome = ?")
            params.append(outcome)
        if without_tags:
            clauses.append(
                "NOT EXISTS (SELECT 1 FROM json_each(i.tags) "
                f"WHERE value IN ({','.join('?' * len(without_tags))}))"
            )
            params.extend(without_tags)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"""SELECT i.id, i.task, i.outcome, i.steps, i.task_family, i.project,
                       i.created_at, i.tags
                    FROM trajectory_index i JOIN trajectories t ON t.id = i.id {where}
                    ORDER BY t.rowid DESC""",
                params,
            ).fetchall()
        return [
            TrajectorySummary(
                id=r[0], task=r[1], outcome=r[2], steps=r[3] or 0, task_family=r[4],
                project=r[5], created_at=r[6], tags=json.loads(r[7]) if r[7] else [],
            )
            for r in rows
        ]  # fmt: skip

    def trajectory_tags(self, trajectory_ids: Iterable[str]) -> dict[str, list[str]]:
        ids = list(dict.fromkeys(trajectory_ids))
        found: dict[str, list[str]] = {}
        with self._lock:
            for start in range(0, len(ids), 500):
                chunk = ids[start : start + 500]
                # A row written by an older version without the column falls back to the payload.
                rows = self._conn.execute(
                    "SELECT id, COALESCE(tags, json_extract(data, '$.tags')) FROM trajectories "
                    f"WHERE id IN ({','.join('?' * len(chunk))})",
                    chunk,
                ).fetchall()
                for tid, tags in rows:
                    found[tid] = json.loads(tags) if tags else []
        return found

    def list_trajectories(self) -> list[Trajectory]:
        with self._lock:
            rows = self._conn.execute("SELECT data FROM trajectories ORDER BY rowid").fetchall()
        return [Trajectory.model_validate_json(r[0]) for r in rows]

    def recent_trajectories(
        self,
        *,
        limit: int = 20,
        before_id: str | None = None,
        predicate: Callable[[Trajectory], bool] | None = None,
    ) -> list[Trajectory]:
        """Up to ``limit`` most recent trajectories matching ``predicate`` (oldest first),
        scanning newest-first so large stores do not deserialize every historical run."""
        if limit <= 0:
            return []
        matched: list[Trajectory] = []
        with self._lock:
            pos_row = (
                self._conn.execute(
                    "SELECT rowid FROM trajectories WHERE id = ?", (before_id,)
                ).fetchone()
                if before_id is not None
                else None
            )
            if pos_row is not None:
                cursor = self._conn.execute(
                    "SELECT data FROM trajectories WHERE rowid < ? ORDER BY rowid DESC",
                    (pos_row[0],),
                )
            else:
                cursor = self._conn.execute("SELECT data FROM trajectories ORDER BY rowid DESC")
            for (raw,) in cursor:
                traj = Trajectory.model_validate_json(raw)
                if predicate is None or predicate(traj):
                    matched.append(traj)
                    if len(matched) >= limit:
                        break
        matched.reverse()
        return matched

    # --- relations ------------------------------------------------------------------------

    def add_relation(self, relation: Relation) -> None:
        with self.transaction():
            self._conn.execute(
                """INSERT INTO relations (id, type, src, dst, data) VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT (id) DO UPDATE SET data = excluded.data""",
                (
                    relation.id,
                    relation.type,
                    relation.src,
                    relation.dst,
                    relation.model_dump_json(),
                ),
            )

    def remove_relation(self, relation_id: str) -> None:
        with self.transaction():
            self._conn.execute("DELETE FROM relations WHERE id = ?", (relation_id,))

    def relations(
        self,
        node_id: str,
        *,
        types: Sequence[RelationType] | None = None,
        direction: Direction = "out",
    ) -> list[Relation]:
        ends = {"out": ["src"], "in": ["dst"], "both": ["src", "dst"]}[direction]
        where = " OR ".join(f"{end} = ?" for end in ends)
        params: list[str] = [node_id] * len(ends)
        sql = f"SELECT data FROM relations WHERE ({where})"
        if types:
            sql += f" AND type IN ({','.join('?' * len(types))})"
            params.extend(types)
        with self._lock:
            rows = self._conn.execute(sql + " ORDER BY rowid", params).fetchall()
        return [Relation.model_validate_json(r[0]) for r in rows]

    # --- index keys -----------------------------------------------------------------------

    def put_keys(self, unit_id: str, keys: Sequence[IndexKey]) -> None:
        with self.transaction():
            self._conn.execute("DELETE FROM keys WHERE unit_id = ?", (unit_id,))
            self._conn.execute("DELETE FROM keys_fts WHERE unit_id = ?", (unit_id,))
            vectors: list[tuple[str, np.ndarray]] = []
            for key in keys:
                blob = None
                if key.vector is not None:
                    array = np.asarray(key.vector, dtype=np.float32)
                    vectors.append((key.kind, array))
                    blob = array.tobytes()
                self._conn.execute(
                    "INSERT INTO keys (unit_id, kind, text, vector) VALUES (?, ?, ?, ?)",
                    (unit_id, key.kind, key.text, blob),
                )
                self._conn.execute(
                    "INSERT INTO keys_fts (text, unit_id, kind) VALUES (?, ?, ?)",
                    (" ".join(content_words(key.text)), unit_id, key.kind),
                )
            self._index_keys(unit_id, vectors)

    def delete_keys(self, unit_id: str) -> None:
        with self.transaction():
            self._conn.execute("DELETE FROM keys WHERE unit_id = ?", (unit_id,))
            self._conn.execute("DELETE FROM keys_fts WHERE unit_id = ?", (unit_id,))
            self._index_keys(unit_id, [])

    def keys(self, unit_id: str) -> list[IndexKey]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT kind, text, vector FROM keys WHERE unit_id = ? ORDER BY seq", (unit_id,)
            ).fetchall()
        return [
            IndexKey(
                kind=kind,
                text=text,
                vector=np.frombuffer(blob, dtype=np.float32).tolist() if blob else None,
            )
            for kind, text, blob in rows
        ]

    def search_lexical(
        self,
        text: str,
        *,
        limit: int = 20,
        kind_weights: Mapping[KeyKind, float] | None = None,
    ) -> list[tuple[str, float]]:
        tokens = list(dict.fromkeys(content_words(text)))
        if not tokens:
            return []
        query = " OR ".join('"' + t.replace('"', '""') + '"' for t in tokens)
        with self._lock:
            rows = self._conn.execute(
                """SELECT unit_id, kind, bm25(keys_fts) FROM keys_fts WHERE keys_fts MATCH ?
                   ORDER BY bm25(keys_fts) LIMIT ?""",
                (query, limit * 8),
            ).fetchall()
        best: dict[str, float] = {}
        for unit_id, kind, score in rows:
            weight = 1.0 if kind_weights is None else float(kind_weights.get(kind, 1.0))
            if weight <= 0:
                continue
            weighted = (-score) * weight
            best[unit_id] = max(best.get(unit_id, float("-inf")), weighted)
        return sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:limit]

    def search_vectors(
        self,
        vector: Sequence[float],
        *,
        limit: int = 20,
        kind_weights: Mapping[KeyKind, float] | None = None,
    ) -> list[tuple[str, float]]:
        query = np.asarray(vector, dtype=np.float32)
        norm = np.linalg.norm(query)
        if norm == 0:
            return []
        # Under the lock: a write updates the index in place.
        with self._lock:
            return self._vectors().search(query / norm, limit, kind_weights)

    def _vectors(self) -> _VectorIndex:
        """The vector index, loaded from the database when there is none or another
        connection has committed since (``PRAGMA data_version`` changes only for those);
        this connection's own writes update it in place (``_index_keys``)."""
        data_version = self._conn.execute("PRAGMA data_version").fetchone()[0]
        if self._vector_cache is None or self._vector_data_version != data_version:
            rows = self._conn.execute(
                "SELECT unit_id, kind, vector FROM keys WHERE vector IS NOT NULL ORDER BY seq"
            ).fetchall()
            self._vector_cache = _VectorIndex(rows)
            self._vector_data_version = data_version
        return self._vector_cache

    def _index_keys(self, unit_id: str, vectors: Sequence[tuple[str, np.ndarray]]) -> None:
        """Replace a unit's rows in a loaded vector index after writing its keys. Nothing is
        loaded when there is no index yet: the next search loads one."""
        index = self._vector_cache
        if index is None:
            return
        index.remove(unit_id)
        for kind, vector in vectors:
            if not index.add(unit_id, kind, vector):
                self._vector_cache = None
                return

    # --- reviews --------------------------------------------------------------------------

    def put_review(self, review: Review) -> None:
        with self.transaction():
            self._conn.execute(
                """INSERT INTO reviews (id, unit_id, data) VALUES (?, ?, ?)
                   ON CONFLICT (id) DO NOTHING""",
                (review.id, review.unit_id, review.model_dump_json()),
            )

    def reviews(self, unit_id: str | None = None) -> list[Review]:
        with self._lock:
            if unit_id is None:
                rows = self._conn.execute("SELECT data FROM reviews ORDER BY rowid").fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT data FROM reviews WHERE unit_id = ? ORDER BY rowid", (unit_id,)
                ).fetchall()
        return [Review.model_validate_json(r[0]) for r in rows]

    def latest_reviews(self, wanted: Mapping[str, str]) -> dict[str, Review]:
        ids = list(wanted)
        latest: dict[str, str] = {}
        with self._lock:
            for start in range(0, len(ids), 500):
                chunk = ids[start : start + 500]
                rows = self._conn.execute(
                    "SELECT unit_id, content_hash, id FROM review_index "
                    f"WHERE unit_id IN ({','.join('?' * len(chunk))}) ORDER BY seq",
                    chunk,
                ).fetchall()
                for unit_id, content_hash, review_id in rows:
                    if wanted[unit_id] == content_hash:
                        latest[unit_id] = review_id
            found: dict[str, Review] = {}
            chosen = list(latest.values())
            for start in range(0, len(chosen), 500):
                chunk = chosen[start : start + 500]
                for (raw,) in self._conn.execute(
                    f"SELECT data FROM reviews WHERE id IN ({','.join('?' * len(chunk))})", chunk
                ):
                    review = Review.model_validate_json(raw)
                    found[review.unit_id] = review
        return found

    # --- usage ----------------------------------------------------------------------------

    def put_usage(self, event: UsageEvent) -> None:
        unit_ids = set(event.retrieved) | set(event.selected) | set(event.supplied)
        unit_ids |= set(event.applied or [])
        with self.transaction():
            self._conn.execute(
                """INSERT INTO usage (id, episode_id, data) VALUES (?, ?, ?)
                   ON CONFLICT (id) DO UPDATE SET episode_id = excluded.episode_id,
                   data = excluded.data""",
                (event.id, event.episode_id, event.model_dump_json()),
            )
            self._conn.executemany(
                "INSERT OR IGNORE INTO usage_units (usage_id, unit_id) VALUES (?, ?)",
                [(event.id, uid) for uid in sorted(unit_ids)],
            )

    def get_usage(self, usage_id: str) -> UsageEvent | None:
        with self._lock:
            row = self._conn.execute("SELECT data FROM usage WHERE id = ?", (usage_id,)).fetchone()
        return UsageEvent.model_validate_json(row[0]) if row else None

    def usage_for(self, unit_id: str) -> list[UsageEvent]:
        with self._lock:
            rows = self._conn.execute(
                """SELECT u.data FROM usage u JOIN usage_units uu ON uu.usage_id = u.id
                   WHERE uu.unit_id = ? ORDER BY u.rowid""",
                (unit_id,),
            ).fetchall()
        return [UsageEvent.model_validate_json(r[0]) for r in rows]

    def usage_for_episode(self, episode_id: str) -> list[UsageEvent]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT data FROM usage WHERE episode_id = ? ORDER BY rowid",
                (episode_id,),
            ).fetchall()
        return [UsageEvent.model_validate_json(r[0]) for r in rows]

    def usage_count(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM usage").fetchone()[0]

    def list_usage(self) -> list[UsageEvent]:
        with self._lock:
            rows = self._conn.execute("SELECT data FROM usage ORDER BY rowid").fetchall()
        return [UsageEvent.model_validate_json(r[0]) for r in rows]

    # --- projects and sessions --------------------------------------------------------------

    def put_project(self, project: Project) -> None:
        with self.transaction():
            self._conn.execute(
                """INSERT INTO projects (id, data) VALUES (?, ?)
                   ON CONFLICT (id) DO UPDATE SET data = excluded.data""",
                (project.id, project.model_dump_json()),
            )

    def get_project(self, project_id: str) -> Project | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT data FROM projects WHERE id = ?", (project_id,)
            ).fetchone()
        return Project.model_validate_json(row[0]) if row else None

    def list_projects(self) -> list[Project]:
        with self._lock:
            rows = self._conn.execute("SELECT data FROM projects ORDER BY rowid").fetchall()
        return [Project.model_validate_json(r[0]) for r in rows]

    def delete_project(self, project_id: str) -> None:
        with self.transaction():
            self._conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))

    def put_session(self, session: Session) -> None:
        with self.transaction():
            self._conn.execute(
                """INSERT INTO sessions (id, project, updated_at, data) VALUES (?, ?, ?, ?)
                   ON CONFLICT (id) DO UPDATE SET project = excluded.project,
                   updated_at = excluded.updated_at, data = excluded.data""",
                (
                    session.id,
                    session.project,
                    session.updated_at.isoformat(),
                    session.model_dump_json(),
                ),
            )

    def get_session(self, session_id: str) -> Session | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT data FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
        return Session.model_validate_json(row[0]) if row else None

    def list_sessions(
        self, *, project: str | None = None, unscoped: bool = False
    ) -> list[Session]:
        with self._lock:
            if unscoped:
                rows = self._conn.execute(
                    "SELECT data FROM sessions WHERE project IS NULL ORDER BY updated_at DESC"
                ).fetchall()
            elif project is not None:
                rows = self._conn.execute(
                    "SELECT data FROM sessions WHERE project = ? ORDER BY updated_at DESC",
                    (project,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT data FROM sessions ORDER BY updated_at DESC"
                ).fetchall()
        return [Session.model_validate_json(r[0]) for r in rows]

    def delete_session(self, session_id: str) -> None:
        with self.transaction():
            self._conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
