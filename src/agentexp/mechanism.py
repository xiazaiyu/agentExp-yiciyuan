"""The learning mechanism as a versioned, identifiable object (survey sections 2.5 and 7.5).

A claim that a learning mechanism improved needs to know which mechanism produced what: a
growing repository, or one fixed updater applied many times, can look like a changed
mechanism. Here the mechanism is the library's learnable configuration: its formers, the
maintenance policy, the adapter, the retrieval and selection options, the embedder, whether a
runner checks updates, and the code of the lifecycle modules (which holds the prompts). Its
``MechanismSpec`` is hashed into a short id. A library registers that id in its store when it
opens, stamps it on the units it forms, the history records it writes and the consultations
it serves, and keeps who produced each revision, from which trajectories, and how it was
selected.

Runtime handles do not count: an LLM client or embedder is identified by its name (and model,
when it has one), never by credentials, and a runner only by its presence."""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import inspect
import json
import sys
from collections.abc import Iterable
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from agentexp.llm.base import embedder_name
from agentexp.model import utcnow

if TYPE_CHECKING:
    from agentexp.library import ExperienceLibrary
    from agentexp.store.base import GraphStore

ProducedBy = Literal["human", "optimizer", "agent"]

_PACKAGE = Path(__file__).resolve().parent
_LIFECYCLE = ("formation", "maintenance", "organization", "utilization")
_HANDLES = ("llm", "embedder", "runner", "verifier")


class Provenance(BaseModel):
    """Who or what produced a mechanism revision. A revision designed by a person or an
    outside optimizer supports comparing two mechanisms, not the claim that the agent
    improved its own learning; that needs ``produced_by="agent"``."""

    produced_by: ProducedBy = "human"
    informed_by: list[str] = Field(default_factory=list)
    """Trajectory ids the revision was derived from."""
    selection: str = ""
    """How it was chosen (for example the contrast it won, on which tasks)."""
    note: str = ""


class MechanismRecord(BaseModel):
    id: str
    spec: dict[str, Any]
    parent_id: str | None = None
    """The mechanism that was active when this one was first registered."""
    provenance: Provenance = Field(default_factory=Provenance)
    created_at: datetime = Field(default_factory=utcnow)

    def changes(self, other: MechanismRecord) -> list[str]:
        """Top-level parts of the spec that differ from ``other`` (``formers``, ``policy``,
        ``code``, ...)."""
        keys = sorted(set(self.spec) | set(other.spec))
        return [k for k in keys if self.spec.get(k) != other.spec.get(k)]


def mechanism_spec(library: ExperienceLibrary | Any) -> dict[str, Any]:
    """The configuration of ``library``: a library, or its settings with the same attribute
    names (to compute a revision's id before building it)."""
    from agentexp.maintenance.policy import MaintenancePolicy

    return {
        "formers": [component(f) for f in library.formers],
        "adapter": component(library.adapter),
        "policy": plain(library.policy or MaintenancePolicy()),
        "retrieval": plain(library.retriever_options),
        "selection": plain(library.selector_options),
        "embedder": embedder_name(library.embedder),
        "llm": _handle(library.llm),
        "runner": library.runner is not None,
        "sweep_every": library.sweep_every,
        "language": library.language,
        "code": code_version(),
    }


def mechanism_id(spec: dict[str, Any]) -> str:
    raw = json.dumps(spec, sort_keys=True, separators=(",", ":"), default=str)
    return "mech_" + hashlib.sha256(raw.encode()).hexdigest()[:12]


def component(obj: Any) -> dict[str, Any]:
    """A configured object: its class, its simple settings, and its module's source hash
    (prompts live in the module). LLM clients and other runtime handles count by name."""
    cls = type(obj)
    params: dict[str, Any] = {}
    for name, value in sorted(vars(obj).items()) if hasattr(obj, "__dict__") else ():
        if name.startswith("_"):
            continue
        params[name] = _handle(value) if name in _HANDLES else plain(value)
    return {
        "class": f"{cls.__module__}.{cls.__qualname__}",
        "params": params,
        "source": _module_hash(cls.__module__),
    }


def plain(value: Any) -> Any:
    """A JSON-ready, order-independent rendering of a setting."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, BaseModel):
        return plain(value.model_dump(mode="json"))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (set, frozenset)):
        return sorted((plain(v) for v in value), key=lambda v: json.dumps(v, default=str))
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, type):
        return {"class": f"{value.__module__}.{value.__qualname__}"}
    if inspect.isroutine(value):
        name = getattr(value, "__qualname__", repr(value))
        return {"callable": name, "source": _source_hash(value)}
    return component(value)


@functools.cache
def _code_hashes() -> tuple[tuple[str, str], ...]:
    return tuple(_read_code_version().items())


def code_version() -> dict[str, str]:
    """Source hashes of the lifecycle packages (formation, organization, utilization,
    maintenance). Editing a prompt or a check in them makes a new mechanism. Computed once
    per process: the code a process runs does not change under it."""
    return dict(_code_hashes())


def _read_code_version() -> dict[str, str]:
    hashes = {}
    for package in _LIFECYCLE:
        files = sorted((_PACKAGE / package).glob("*.py"))
        joined = "\n".join(f"{f.name}\n{f.read_text(encoding='utf-8')}" for f in files)
        hashes[package] = _digest(joined)
    return hashes


def _handle(value: Any) -> Any:
    if value is None:
        return None
    if callable(value) and not hasattr(value, "name"):
        return {"callable": getattr(value, "__qualname__", type(value).__qualname__)}
    model = getattr(value, "model", None)
    return {
        "class": type(value).__qualname__,
        "name": getattr(value, "name", None),
        "model": model if isinstance(model, str) else None,
    }


@functools.cache
def _module_hash(module: str) -> str:
    mod = sys.modules.get(module)
    try:
        source = inspect.getsource(mod) if mod is not None else ""
    except (OSError, TypeError):
        source = ""
    return _digest(source) if source else ""


def _source_hash(obj: Any) -> str:
    try:
        return _digest(inspect.getsource(obj))
    except (OSError, TypeError):
        return ""


def _digest(source: str) -> str:
    return hashlib.sha256(source.replace("\r\n", "\n").encode()).hexdigest()[:12]


# --- the registry, kept in the store's metadata ----------------------------------------------


def register(
    store: GraphStore, spec: dict[str, Any], provenance: Provenance | None = None
) -> MechanismRecord:
    """Register the mechanism with this spec if it is new and make it the active one. A
    mechanism seen before keeps its first record; provenance given for it is ignored."""
    mid = mechanism_id(spec)
    active = store.get_meta("mechanism:active")
    record = get(store, mid)
    with store.transaction():
        if record is None:
            record = MechanismRecord(
                id=mid, spec=spec, parent_id=active, provenance=provenance or Provenance()
            )
            store.set_meta(f"mechanism:{mid}", record.model_dump_json())
        if active != mid:
            log = _log(store)
            log.append((mid, utcnow().isoformat()))
            store.set_meta("mechanism:log", json.dumps(log))
            store.set_meta("mechanism:active", mid)
    return record


def get(store: GraphStore, mid: str | None) -> MechanismRecord | None:
    raw = store.get_meta(f"mechanism:{mid}") if mid else None
    return MechanismRecord.model_validate_json(raw) if raw else None


def history(store: GraphStore) -> list[tuple[MechanismRecord, str]]:
    """Each activation in order: (mechanism, when it became active)."""
    return [(r, at) for mid, at in _log(store) if (r := get(store, mid)) is not None]


def lineage(store: GraphStore, mid: str) -> list[MechanismRecord]:
    """The mechanism and its ancestors, newest first."""
    chain: list[MechanismRecord] = []
    seen: set[str] = set()
    record = get(store, mid)
    while record is not None and record.id not in seen:
        chain.append(record)
        seen.add(record.id)
        record = get(store, record.parent_id)
    return chain


def _log(store: GraphStore) -> list[tuple[str, str]]:
    raw = store.get_meta("mechanism:log")
    return [tuple(x) for x in json.loads(raw)] if raw else []


def formed_under(units: Iterable[Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for u in units:
        key = u.mechanism_id or "unknown"
        counts[key] = counts.get(key, 0) + 1
    return counts
