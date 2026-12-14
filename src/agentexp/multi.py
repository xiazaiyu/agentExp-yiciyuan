"""Multi-library management and federated retrieval/selection across physical SQLite libraries.

Each experience library is an independent SQLite ``ExperienceLibrary`` file. ``LibraryManager``
manages the registered libraries, opens/creates them on demand via an opener callback, and
supports consulting one or more libraries in a single unified selection pass while preserving
per-library ``UsageEvent`` attribution and invariants.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from agentexp.cost import meter
from agentexp.library import ExperienceLibrary, Inspection, StageHook, _quiet
from agentexp.model import (
    ExperienceUnit,
    Outcome,
    Relation,
    RelationType,
    Trajectory,
    UsageEvent,
)
from agentexp.store.base import Direction, GraphStore
from agentexp.utilization import (
    Candidate,
    Context,
    Query,
    Selection,
    Selector,
    SituatedGuidance,
)

# Hybrid retrieval sums lexical (0.75) + vector (1.0) = 1.75; lexical-only has weight 1.0.
_HYBRID_MODALITY_SCALE = 1.75
_SLUG_RE = re.compile(r"[^\w-]+", re.UNICODE)


class LibraryConfig(BaseModel):
    """Persistent descriptor of one physical experience library."""

    id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=200)
    path: str = Field(min_length=1, max_length=1000)
    description: str = Field(default="", max_length=4000)


@dataclass
class FederatedInspection:
    """Result of consulting one or more experience libraries."""

    inspection: Inspection
    libraries: list[LibraryConfig] = field(default_factory=list)
    usage_ids: dict[str, str] = field(default_factory=dict)
    """``library_id -> usage_id`` recorded in each consulted library."""
    unit_libraries: dict[str, tuple[str, str]] = field(default_factory=dict)
    """``unit_id -> (library_id, library_name)`` for all retrieved/selected/supplied units."""

    @property
    def guidance(self) -> SituatedGuidance:
        return self.inspection.guidance

    @property
    def selection(self) -> Selection:
        return self.inspection.selection

    @property
    def candidates(self) -> list[Candidate]:
        return self.inspection.candidates

    @property
    def query(self) -> Query:
        return self.inspection.query


class FederatedStoreView:
    """Read/meta router implementing the ``GraphStore`` subset that ``Selector`` uses.

    Routes per-unit lookups (``get_unit``, ``relations``, ``gain:<unit_id>`` meta) to the
    library that owns the unit, and global selection counters (``selection:count``) to the
    primary store.
    """

    def __init__(
        self,
        primary_store: GraphStore,
        stores: dict[str, GraphStore],
        unit_owner: dict[str, str],
    ) -> None:
        self._primary = primary_store
        self._stores = stores
        self._unit_owner = unit_owner

    def _store_for(self, unit_id: str) -> GraphStore:
        lib_id = self._unit_owner.get(unit_id)
        if lib_id and lib_id in self._stores:
            return self._stores[lib_id]
        return self._primary

    def get_unit(self, unit_id: str) -> ExperienceUnit | None:
        lib_id = self._unit_owner.get(unit_id)
        if lib_id and lib_id in self._stores:
            return self._stores[lib_id].get_unit(unit_id)
        for store in self._stores.values():
            unit = store.get_unit(unit_id)
            if unit is not None:
                return unit
        return None

    def get_trajectory(self, trajectory_id: str) -> Trajectory | None:
        for store in self._stores.values():
            traj = store.get_trajectory(trajectory_id)
            if traj is not None:
                return traj
        return None

    def relations(
        self,
        node_id: str,
        *,
        types: Sequence[RelationType] | None = None,
        direction: Direction = "out",
    ) -> list[Relation]:
        return self._store_for(node_id).relations(node_id, types=types, direction=direction)

    def get_meta(self, key: str) -> str | None:
        if key.startswith("gain:"):
            uid = key.removeprefix("gain:")
            return self._store_for(uid).get_meta(key)
        return self._primary.get_meta(key)

    def set_meta(self, key: str, value: str) -> None:
        self._primary.set_meta(key, value)

    def transaction(self) -> AbstractContextManager[None]:
        return self._primary.transaction()


LibraryOpener = Callable[[str, bool], ExperienceLibrary]
"""Opens or creates an ``ExperienceLibrary`` for ``(path, reindex)``."""


def new_library_id(name: str, existing: set[str]) -> str:
    """Stable short id derived from ``name`` when ASCII-friendly, else ``lib_<hex>``."""
    ascii_slug = re.sub(r"[^a-z0-9_-]+", "-", name.strip().lower()).strip("-_")
    if ascii_slug and ascii_slug[0].isalnum() and len(ascii_slug) <= 32:
        candidate = ascii_slug
        if candidate not in existing:
            return candidate
        for i in range(2, 1000):
            numbered = f"{candidate}-{i}"
            if numbered not in existing:
                return numbered
    while True:
        candidate = f"lib_{uuid.uuid4().hex[:8]}"
        if candidate not in existing:
            return candidate


def _display_path(path: Path) -> str:
    """Format ``path`` relative to cwd in POSIX style when possible, else POSIX absolute."""
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def discover_library_files(directory: str | Path) -> list[Path]:
    """Return all ``*.db`` files directly inside ``directory``, sorted by filename."""
    root = Path(directory).expanduser()
    if not root.is_dir():
        return []
    return sorted(
        (p for p in root.iterdir() if p.is_file() and p.suffix.lower() == ".db"),
        key=lambda p: p.name.casefold(),
    )


def suggest_db_path(name: str, base_dir: Path, existing_paths: set[str]) -> str:
    """Suggest a Windows/POSIX-safe ``.db`` path under ``base_dir`` that does not collide."""
    raw = _SLUG_RE.sub("_", name.strip()).strip("_.")
    # Avoid Windows reserved filenames and overly long names.
    if not raw or raw.upper() in {"CON", "PRN", "AUX", "NUL"} or len(raw) > 48:
        raw = f"exp_{uuid.uuid4().hex[:8]}"
    resolved_existing = set()
    for p in existing_paths:
        if p == ":memory:":
            continue
        with suppress(OSError):
            resolved_existing.add(str(Path(p).expanduser().resolve()).casefold())
    for i in range(1, 1000):
        stem = raw if i == 1 else f"{raw}_{i}"
        candidate = base_dir / f"{stem}.db"
        key = str(candidate.resolve()).casefold()
        if key not in resolved_existing and not candidate.exists():
            try:
                return candidate.relative_to(Path.cwd()).as_posix()
            except ValueError:
                return candidate.as_posix()
    return (base_dir / f"exp_{uuid.uuid4().hex[:8]}.db").as_posix()


class LibraryManager:
    """Manages multiple physical ``ExperienceLibrary`` instances and federated consultation."""

    def __init__(
        self,
        configs: Sequence[LibraryConfig],
        *,
        default_id: str | None = None,
        opened: dict[str, ExperienceLibrary] | None = None,
        opener: LibraryOpener | None = None,
    ) -> None:
        if not configs:
            raise ValueError("at least one library must be configured")
        self._configs: dict[str, LibraryConfig] = {c.id: c for c in configs}
        self._libraries: dict[str, ExperienceLibrary] = dict(opened or {})
        self._opener = opener
        self.default_id = (
            default_id if default_id and default_id in self._configs else configs[0].id
        )

    @property
    def default_config(self) -> LibraryConfig:
        return self._configs[self.default_id]

    def list_configs(self) -> list[LibraryConfig]:
        return list(self._configs.values())

    def get_config(self, library_id: str | None = None) -> LibraryConfig:
        key = library_id or self.default_id
        cfg = self._configs.get(key)
        if cfg is None:
            raise KeyError(f"no library {key}")
        return cfg

    def get(self, library_id: str | None = None) -> ExperienceLibrary:
        key = library_id or self.default_id
        cfg = self.get_config(key)
        lib = self._libraries.get(key)
        if lib is not None:
            return lib
        if self._opener is None:
            raise RuntimeError(f"cannot open library {key!r} without an opener")
        lib = self._opener(cfg.path, False)
        self._libraries[key] = lib
        return lib

    def get_default(self) -> ExperienceLibrary:
        return self.get(self.default_id)

    def register(
        self,
        name: str,
        *,
        path: str | None = None,
        description: str = "",
        reindex: bool = False,
        base_dir: Path | None = None,
        library: ExperienceLibrary | None = None,
    ) -> tuple[LibraryConfig, ExperienceLibrary]:
        """Register a new or existing ``.db`` library and open it."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("a library needs a name")
        if any(c.name == clean_name for c in self._configs.values()):
            raise ValueError(f"a library named {clean_name!r} already exists")
        existing_paths = {c.path for c in self._configs.values()}
        auto_anchor: Path | None = None
        if path and path.strip():
            db_path = path.strip()
        else:
            anchor = base_dir
            if anchor is None:
                default_path = self.default_config.path
                if default_path and default_path != ":memory:":
                    anchor = Path(default_path).expanduser().resolve().parent
                else:
                    anchor = Path.cwd()
            auto_anchor = anchor
            db_path = (
                ":memory:"
                if self.default_config.path == ":memory:" and self._opener is None
                else suggest_db_path(clean_name, anchor, existing_paths)
            )
        if db_path != ":memory:":
            if auto_anchor is not None:
                auto_anchor.mkdir(parents=True, exist_ok=True)
            norm_new = str(Path(db_path).expanduser().resolve()).casefold()
            for existing in self._configs.values():
                if existing.path != ":memory:":
                    with suppress(OSError):
                        if str(Path(existing.path).expanduser().resolve()).casefold() == norm_new:
                            raise ValueError(
                                f"library file {db_path!r} is already registered as "
                                f"{existing.name!r}"
                            )
        lib_id = new_library_id(clean_name, set(self._configs))
        if library is None:
            if self._opener is None:
                raise RuntimeError("cannot open a new library without an opener")
            library = self._opener(db_path, reindex)
        cfg = LibraryConfig(
            id=lib_id, name=clean_name, path=db_path, description=description.strip()
        )
        self._configs[lib_id] = cfg
        self._libraries[lib_id] = library
        return cfg, library

    def discover_from_directory(self, directory: str | Path | None) -> list[LibraryConfig]:
        """Discover unregistered ``*.db`` files in ``directory`` and add them as candidates."""
        if not directory or not str(directory).strip():
            return []
        files = discover_library_files(directory)
        if not files:
            return []
        existing_paths: set[str] = set()
        for cfg in self._configs.values():
            if cfg.path != ":memory:":
                with suppress(OSError):
                    existing_paths.add(str(Path(cfg.path).expanduser().resolve()).casefold())
        existing_ids = set(self._configs)
        existing_names = {c.name for c in self._configs.values()}
        added: list[LibraryConfig] = []
        for file in files:
            try:
                norm = str(file.resolve()).casefold()
            except OSError:
                continue
            if norm in existing_paths:
                continue
            base_name = file.stem.strip() or "library"
            name = base_name
            idx = 2
            while name in existing_names:
                name = f"{base_name} ({idx})"
                idx += 1
            lib_id = new_library_id(name, existing_ids)
            cfg = LibraryConfig(id=lib_id, name=name, path=_display_path(file))
            self._configs[lib_id] = cfg
            existing_paths.add(norm)
            existing_ids.add(lib_id)
            existing_names.add(name)
            added.append(cfg)
        return added

    def update(
        self,
        library_id: str,
        *,
        name: str | None = None,
        description: str | None = None,
        is_default: bool | None = None,
    ) -> LibraryConfig:
        cfg = self.get_config(library_id)
        updates: dict[str, Any] = {}
        if name is not None:
            clean = name.strip()
            if not clean:
                raise ValueError("a library needs a name")
            if any(c.name == clean and c.id != library_id for c in self._configs.values()):
                raise ValueError(f"a library named {clean!r} already exists")
            updates["name"] = clean
        if description is not None:
            updates["description"] = description.strip()
        if updates:
            cfg = cfg.model_copy(update=updates)
            self._configs[library_id] = cfg
        if is_default:
            self.default_id = library_id
        return cfg

    def remove(self, library_id: str, *, delete_file: bool = False) -> LibraryConfig:
        cfg = self.get_config(library_id)
        if len(self._configs) <= 1:
            raise ValueError("cannot remove the last remaining library")
        if library_id == self.default_id:
            raise ValueError(
                "cannot remove the default library; set another library as default first"
            )
        lib = self._libraries.pop(library_id, None)
        if lib is not None:
            lib.close()
        del self._configs[library_id]
        if delete_file and cfg.path and cfg.path != ":memory:":
            p = Path(cfg.path).expanduser()
            for suffix in ("", "-wal", "-shm"):
                with suppress(OSError):
                    Path(f"{p}{suffix}").unlink(missing_ok=True)
        return cfg

    def close_all(self, *, except_ids: set[str] | None = None) -> None:
        keep = except_ids or set()
        for lib_id in list(self._libraries):
            if lib_id not in keep:
                lib = self._libraries.pop(lib_id)
                with suppress(Exception):
                    lib.close()

    # --- federated consultation & inspection ----------------------------------------------

    def _resolve_ids(self, library_ids: Sequence[str] | None) -> list[str]:
        if not library_ids:
            return [self.default_id]
        ordered = list(dict.fromkeys(library_ids))
        for lid in ordered:
            if lid not in self._configs:
                raise KeyError(f"no library {lid}")
        return ordered

    def consult_inspected(
        self,
        library_ids: Sequence[str] | None,
        task: str,
        context: Context | None = None,
        *,
        points: Sequence[str] = (),
    ) -> FederatedInspection:
        """Consult one or more libraries, returning unified selection/guidance and per-library
        usage ids."""
        selected_ids = self._resolve_ids(library_ids)
        context = context or Context()
        configs = [self._configs[lid] for lid in selected_ids]

        if len(selected_ids) == 1:
            lid = selected_ids[0]
            cfg = configs[0]
            lib = self.get(lid)
            insp = lib.consult_inspected(task, context=context, points=points)
            tagged = _tag_inspection(insp, lid, cfg.name)
            unit_libs = _unit_map(tagged, lid, cfg.name)
            usage_ids = {lid: tagged.guidance.usage_id} if tagged.guidance.usage_id else {}
            return FederatedInspection(
                inspection=tagged,
                libraries=configs,
                usage_ids=usage_ids,
                unit_libraries=unit_libs,
            )

        query = Query(task=task, points=[p.strip() for p in points if p.strip()])
        primary = self.get(selected_ids[0])
        libs = {lid: self.get(lid) for lid in selected_ids}
        with meter() as metered:
            candidates, selection, unit_libs = self._select_multi(
                selected_ids, libs, query, context, primary.selector_options
            )
            guidance = primary.adapter.adapt(selection, query, context)

        # Record one UsageEvent per consulted library containing only its own units.
        usage_ids: dict[str, str] = {}
        per_lib_cost = metered.cost
        for idx, lid in enumerate(selected_ids):
            lib = libs[lid]
            lib_retrieved = [
                uid for uid in selection.retrieved if unit_libs.get(uid, ("", ""))[0] == lid
            ]
            lib_selected = [s.unit.id for s in selection.items if s.library_id == lid]
            lib_items = [i for i in guidance.items if i.library_id == lid]
            event = UsageEvent(
                task=query.task,
                episode_id=None,
                step=0,
                executor=context.executor,
                task_family=context.task_family,
                project=context.project,
                trigger="manual",
                retrieved=lib_retrieved,
                selected=lib_selected,
                supplied=[i.unit_id for i in lib_items],
                versions={i.unit_id: i.version for i in lib_items},
                supplied_text={
                    i.unit_id: i.text for i in lib_items if i.adapted or i.condensed
                },
                cost=per_lib_cost if idx == 0 else None,
                mechanism_id=lib.mechanism.id,
                explored=selection.explored,
            )
            lib.store.put_usage(event)
            usage_ids[lid] = event.id

        first_usage = usage_ids.get(selected_ids[0])
        guidance = guidance.model_copy(update={"usage_id": first_usage})
        insp = Inspection(
            query=query, candidates=candidates, selection=selection, guidance=guidance
        )
        return FederatedInspection(
            inspection=insp,
            libraries=configs,
            usage_ids=usage_ids,
            unit_libraries=unit_libs,
        )

    def inspect_multi(
        self,
        library_ids: Sequence[str] | None,
        task: str,
        context: Context | None = None,
        *,
        points: Sequence[str] = (),
        on_stage: StageHook | None = None,
    ) -> FederatedInspection:
        """Federated retrieval + selection inspection without recording usage; ``points``
        and ``on_stage`` as in ``ExperienceLibrary.inspect``."""
        selected_ids = self._resolve_ids(library_ids)
        context = context or Context()
        configs = [self._configs[lid] for lid in selected_ids]
        note = on_stage or _quiet

        if len(selected_ids) == 1:
            lid = selected_ids[0]
            cfg = configs[0]
            lib = self.get(lid)
            insp = lib.inspect(task, context=context, points=points, on_stage=on_stage)
            tagged = _tag_inspection(insp, lid, cfg.name)
            return FederatedInspection(
                inspection=tagged,
                libraries=configs,
                usage_ids={},
                unit_libraries=_unit_map(tagged, lid, cfg.name),
            )

        query = Query(task=task, points=[p.strip() for p in points if p.strip()])
        note("query", query)
        primary = self.get(selected_ids[0])
        libs = {lid: self.get(lid) for lid in selected_ids}
        options = {**primary.selector_options, "explore_every": 0}
        candidates, selection, unit_libs = self._select_multi(
            selected_ids, libs, query, context, options, note
        )
        note("adapt", None)
        guidance = primary.adapter.adapt(selection, query, context)
        note("adapted", guidance)
        insp = Inspection(
            query=query, candidates=candidates, selection=selection, guidance=guidance
        )
        return FederatedInspection(
            inspection=insp,
            libraries=configs,
            usage_ids={},
            unit_libraries=unit_libs,
        )

    def record_outcome_multi(
        self,
        usage_ids: dict[str, str],
        *,
        outcome: Outcome | None = None,
        applied_by_library: dict[str, Sequence[str]] | None = None,
        trajectories_by_library: dict[str, Trajectory] | None = None,
    ) -> None:
        """Record episode outcome and applied units back to each consulted library."""
        for lid, usage_id in usage_ids.items():
            if lid not in self._configs or not usage_id:
                continue
            lib = self.get(lid)
            applied = None if applied_by_library is None else applied_by_library.get(lid, [])
            traj = None if trajectories_by_library is None else trajectories_by_library.get(lid)
            with suppress(KeyError):
                lib.record_outcome(usage_id, outcome=outcome, applied=applied, trajectory=traj)

    def _retrieve_pool(
        self,
        selected_ids: list[str],
        libs: dict[str, ExperienceLibrary],
        query: Query,
        context: Context,
        *,
        exclude_by_lib: dict[str, set[str]] | None = None,
        double_budget: bool = False,
    ) -> tuple[list[Candidate], dict[str, tuple[str, str]]]:
        merged: dict[str, Candidate] = {}
        unit_libs: dict[str, tuple[str, str]] = {}
        for lid in selected_ids:
            lib = libs[lid]
            cfg = self._configs[lid]
            retriever = lib._retriever(context.project)
            if exclude_by_lib and lid in exclude_by_lib:
                retriever.exclude |= exclude_by_lib[lid]
            if double_budget:
                retriever.search_budget *= 2
            scale = _HYBRID_MODALITY_SCALE if lib.embedder is not None else 1.0
            for cand in retriever.retrieve(query):
                raw = cand.raw_score if cand.raw_score is not None else cand.score
                norm_raw = raw / scale
                norm_score = cand.score / scale
                tagged = Candidate(
                    unit=cand.unit,
                    score=norm_score,
                    source=cand.source,
                    relevance=cand.relevance,
                    raw_score=norm_raw,
                    _retriever_score=norm_score,
                    library_id=lid,
                    library_name=cfg.name,
                )
                prev = merged.get(cand.unit.id)
                if prev is None or tagged.score > prev.score:
                    merged[cand.unit.id] = tagged
                    unit_libs[cand.unit.id] = (lid, cfg.name)
        pool = sorted(merged.values(), key=lambda c: c.score, reverse=True)
        return pool, unit_libs

    def _select_multi(
        self,
        selected_ids: list[str],
        libs: dict[str, ExperienceLibrary],
        query: Query,
        context: Context,
        options: dict[str, Any],
        note: StageHook | None = None,
    ) -> tuple[list[Candidate], Selection, dict[str, tuple[str, str]]]:
        note = note or _quiet
        stores = {lid: libs[lid].store for lid in selected_ids}
        primary_store = stores[selected_ids[0]]
        note("retrieve", None)
        candidates, unit_libs = self._retrieve_pool(selected_ids, libs, query, context)
        note("retrieved", candidates)
        unit_owner = {uid: pair[0] for uid, pair in unit_libs.items()}
        view = FederatedStoreView(primary_store, stores, unit_owner)
        note("select", None)
        selection = Selector(view, **options).select(candidates, context, query)
        note("selected", selection)
        if selection.decision != "renew_search":
            return candidates, selection, unit_libs

        exclude_by_lib: dict[str, set[str]] = {}
        for uid in selection.retrieved:
            owner = unit_owner.get(uid)
            if owner:
                exclude_by_lib.setdefault(owner, set()).add(uid)
        note("retrieve", "again")
        more, more_libs = self._retrieve_pool(
            selected_ids, libs, query, context, exclude_by_lib=exclude_by_lib, double_budget=True
        )
        note("retrieved", more)
        if not more:
            return candidates, selection.model_copy(update={"searches": 2}), unit_libs
        unit_libs.update(more_libs)
        unit_owner.update({uid: pair[0] for uid, pair in more_libs.items()})
        view = FederatedStoreView(primary_store, stores, unit_owner)
        note("select", "again")
        again = Selector(view, **{**options, "explore_every": 0}).select(more, context, query)
        note("selected", again)
        combined_selection = again.model_copy(
            update={
                "retrieved": selection.retrieved + again.retrieved,
                "excluded": selection.excluded + again.excluded,
                "conflicts": selection.conflicts + again.conflicts,
                "explored": selection.explored,
                "searches": 2,
            }
        )
        return candidates + more, combined_selection, unit_libs


def _tag_inspection(inspection: Inspection, library_id: str, library_name: str) -> Inspection:
    candidates = [
        Candidate(
            unit=c.unit,
            score=c.score,
            source=c.source,
            relevance=c.relevance,
            raw_score=c.raw_score,
            _retriever_score=c._retriever_score,
            library_id=c.library_id or library_id,
            library_name=c.library_name or library_name,
        )
        for c in inspection.candidates
    ]
    sel_items = [
        s.model_copy(
            update={
                "library_id": s.library_id or library_id,
                "library_name": s.library_name or library_name,
            }
        )
        for s in inspection.selection.items
    ]
    selection = inspection.selection.model_copy(update={"items": sel_items})
    guid_items = [
        i.model_copy(
            update={
                "library_id": i.library_id or library_id,
                "library_name": i.library_name or library_name,
            }
        )
        for i in inspection.guidance.items
    ]
    guidance = inspection.guidance.model_copy(update={"items": guid_items})
    return Inspection(
        query=inspection.query, candidates=candidates, selection=selection, guidance=guidance
    )


def _unit_map(
    inspection: Inspection, library_id: str, library_name: str
) -> dict[str, tuple[str, str]]:
    out: dict[str, tuple[str, str]] = {}
    for c in inspection.candidates:
        out[c.unit.id] = (c.library_id or library_id, c.library_name or library_name)
    for s in inspection.selection.items:
        out[s.unit.id] = (s.library_id or library_id, s.library_name or library_name)
    for i in inspection.guidance.items:
        out[i.unit_id] = (i.library_id or library_id, i.library_name or library_name)
    return out
