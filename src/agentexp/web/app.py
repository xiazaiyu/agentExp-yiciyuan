"""The web UI's JSON API and static page.

One library and one model per process, for a single local user: library operations run
under one lock (the SQLite store holds a single connection). Comparisons run one shared web
search and consult the library, comparing web search alone against experience + web search;
experience is formed or changed only when the user asks to learn or maintain, and batch
evaluation and the quality audit run on a fork. Reviews are stored as their own records and
change no unit."""

from __future__ import annotations

import base64
import binascii
import json
import math
import queue
import random
import threading
import time
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from agentexp.evaluation.diagnostics import Finding, diagnose
from agentexp.evaluation.downstream import EvalTask, compare_access
from agentexp.evaluation.issues import UnitIssues, find_issues, health
from agentexp.evaluation.models import CoherenceResult, IntrinsicQualityReport, QualityReference
from agentexp.evaluation.quality import ReviewMode
from agentexp.evaluation.review import (
    COMPONENTS,
    CRITERIA,
    REVIEWABLE,
    SURVEY_QUESTIONS,
    current_reviews,
    summarize,
)
from agentexp.io.documents import (
    DOCUMENT_EXTENSIONS,
    DOCUMENT_TAG,
    Document,
    DocumentError,
    ReadLimitError,
    discover_documents,
    document_info,
    fetch_url,
    read_bytes,
    read_text,
)
from agentexp.io.skills import (
    SKILL_FILE,
    SkillBundle,
    fetch_skills,
    skill_document,
    skill_unit,
    skills_from_bytes,
    skills_from_path,
)
from agentexp.io.trajectories import from_anthropic_messages, from_openai_messages
from agentexp.library import ExperienceLibrary, Inspection
from agentexp.llm.base import LLM, LLMError, ModelCall, complete, embedder_name, watch_calls
from agentexp.maintenance.policy import MaintenancePlan
from agentexp.model import (
    Cost,
    ExperienceUnit,
    Feedback,
    Form,
    Project,
    Review,
    Session,
    Status,
    Trajectory,
    new_id,
    utcnow,
)
from agentexp.multi import FederatedInspection, LibraryConfig, LibraryManager
from agentexp.search import SearchResult, WebSearch, render_sources
from agentexp.store import UnitFacets
from agentexp.utilization import ADAPTER_NAMES, Context, SituatedGuidance
from agentexp.utilization.retrieval import scope_of
from agentexp.utilization.selection import Selector
from agentexp.web import seed
from agentexp.web.agent import Answer, Contrast, Lookup
from agentexp.web.maintenance import register_maintenance_routes
from agentexp.web.settings import (
    EMBEDDER_KEYS,
    LLM_DEFAULTS,
    LLM_KEYS,
    MAX_LLM_CONCURRENCY,
    MAX_READ_CALLS,
    MAX_READ_UNITS,
    SEARCH_KEYS,
    Factory,
    Runtime,
    SettingsError,
    UISettings,
    apply_keys,
    build_llm,
    build_search,
    config_path,
    env_path,
    key_status,
    open_library_for_settings,
    save_keys,
    save_settings,
    temporary_keys,
)

STATIC = Path(__file__).parent / "static"
# The page has no build step and no hashed file names: the browser revalidates every load.
NO_CACHE = {"Cache-Control": "no-cache"}
SESSION_TITLE_CHARS = 60
MAX_JOBS = 20
MAX_TEXT_CHARS = 2_000_000
MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_ARCHIVE_BYTES = 20 * 1024 * 1024  # uploaded skill archives


def _unbase64(data: str) -> bytes:
    try:
        return base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise DocumentError("the file was not sent as base64") from exc


# --- requests ---------------------------------------------------------------------------------


class NewLibraryIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    path: str | None = Field(default=None, max_length=1000)
    description: str = Field(default="", max_length=4000)
    reindex: bool = False


class LibraryPatchIn(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=4000)
    is_default: bool | None = None


class SeedIn(BaseModel):
    library_id: str | None = None


class CompareIn(BaseModel):
    task: str = Field(min_length=1)
    session_id: str | None = None
    """The session the turn joins; without one a new session is started (in ``project``).
    A session's own project overrides ``project``."""
    project: str | None = None
    """The project the request is made in; its experience ranks first."""
    library_ids: list[str] | None = None
    """One or more experience library ids to consult; omitted uses the session's or default."""
    staged: bool = False
    """Name the decisions the task turns on first and search experience by them, then check
    the answer with experience against it and revise (``AnswerAgent.analyze`` and
    ``answer_checked``). The answer with web search alone is unchanged."""


class ProjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=4000)
    path: str | None = Field(default=None, max_length=1000)


class ProjectPatch(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=4000)
    path: str | None = Field(default=None, max_length=1000)


class SessionIn(BaseModel):
    project: str | None = None
    libraries: list[str] = Field(default_factory=list)
    title: str = Field(default="", max_length=200)


class SessionPatch(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    project: str | None = None
    libraries: list[str] | None = None
    move: bool = False
    """Set ``project`` (``None`` moves the session outside any project)."""


class UnitProjectIn(BaseModel):
    project: str | None = None
    library_id: str | None = None
    reason: str = ""


class JudgeIn(BaseModel):
    compare_id: str
    session_id: str | None = None
    side: Literal["left", "right"]
    """``left``: web search only; ``right``: experience + web search."""
    success: bool | None = None
    feedback: str = ""
    auto: bool = False


class Tracked(BaseModel):
    """A request whose progress the page can poll while it runs."""

    progress_id: str | None = Field(default=None, max_length=64)
    """Chosen by the page; read at ``/api/progress/{progress_id}``."""


class ContrastIn(BaseModel):
    compare_id: str
    session_id: str | None = None


class LearnIn(Tracked):
    compare_id: str
    session_id: str | None = None
    maintain: bool = True
    task_family: str | None = None
    """Overrides the family given with the task; the page suggests one from the supplied
    units, since experience formed without a family is never compared with its kin."""
    library_id: str | None = None
    new_library: NewLibraryIn | None = None


class TrajectoryIn(BaseModel):
    format: Literal["trajectory", "openai", "anthropic"] = "trajectory"
    content: str
    task: str | None = None
    outcome: Literal["success", "failure", "partial", "unknown"] = "unknown"
    feedback: str = ""
    task_family: str | None = None
    project: str | None = None
    library_id: str | None = None
    new_library: NewLibraryIn | None = None
    maintain: bool = True


class FormStoredIn(Tracked):
    ids: list[str] = Field(min_length=1, max_length=50)
    """Stored trajectories to form experience from."""
    source_library_id: str | None = None
    library_id: str | None = None
    new_library: NewLibraryIn | None = None
    maintain: bool = True


class DocumentIn(Tracked):
    kind: Literal["text", "file", "url"] = "text"
    text: str = Field(default="", max_length=MAX_TEXT_CHARS)
    filename: str = ""
    data_base64: str = Field(default="", max_length=MAX_FILE_BYTES * 4 // 3 + 8)
    url: str = ""
    title: str = ""
    source: str = ""
    published: str = ""
    """When the document was published (YYYY[-MM[-DD]]); blank: from its metadata or text."""
    focus: str = ""
    task_family: str | None = None
    project: str | None = None
    library_id: str | None = None
    new_library: NewLibraryIn | None = None
    max_units: int | None = Field(default=None, ge=1, le=MAX_READ_UNITS)
    max_windows: int | None = Field(default=None, ge=1, le=MAX_READ_CALLS)
    """Not given: the reading limits of the settings."""
    review: bool = True
    maintain: bool = True

    def read(self) -> Document:
        title = self.title.strip() or None
        source = self.source.strip() or None
        published = self.published.strip() or None
        if self.kind == "url":
            if not self.url.strip():
                raise DocumentError("enter a URL")
            return fetch_url(self.url.strip(), title=title, published=published)
        if self.kind == "file":
            if not self.data_base64:
                raise DocumentError("choose a file")
            data = _unbase64(self.data_base64)
            return read_bytes(
                data,
                self.filename or "document.txt",
                title=title,
                source=source,
                published=published,
            )
        return read_text(self.text, title=title, source=source, published=published)


class DocumentBatchIn(BaseModel):
    path: str = Field(min_length=1, max_length=1000)
    recursive: bool = True
    extensions: list[str] | None = None
    focus: str = ""
    task_family: str | None = None
    project: str | None = None
    library_id: str | None = None
    new_library: NewLibraryIn | None = None
    max_units: int = Field(default=12, ge=1, le=30)
    max_windows: int = Field(default=20, ge=1, le=100)
    review: bool = True
    maintain: bool = True
    skip_existing: bool = False
    max_concurrency: int | None = Field(default=None, ge=1, le=MAX_LLM_CONCURRENCY)


class SkillLoadIn(BaseModel):
    kind: Literal["path", "file", "url"] = "path"
    path: str = ""
    filename: str = ""
    data_base64: str = Field(default="", max_length=MAX_ARCHIVE_BYTES * 4 // 3 + 8)
    url: str = ""

    def read(self) -> list[SkillBundle]:
        if self.kind == "url":
            if not self.url.strip():
                raise DocumentError("enter a URL")
            return fetch_skills(self.url)
        if self.kind == "file":
            if not self.data_base64:
                raise DocumentError("choose a file")
            return skills_from_bytes(_unbase64(self.data_base64), self.filename or SKILL_FILE)
        if not self.path.strip():
            raise DocumentError("enter a path")
        return skills_from_path(self.path.strip())


class SkillLearnIn(Tracked):
    files: dict[str, str]
    """A loaded skill, as ``/api/skills/load`` returned it."""
    location: str
    folder: str = "skill"
    references: bool = True
    whole: bool = False
    """Also store the whole skill as one authored procedure."""
    focus: str = ""
    task_family: str | None = None
    project: str | None = None
    library_id: str | None = None
    new_library: NewLibraryIn | None = None
    max_units: int | None = Field(default=None, ge=1, le=MAX_READ_UNITS)
    max_windows: int | None = Field(default=None, ge=1, le=MAX_READ_CALLS)
    """Not given: the reading limits of the settings."""
    review: bool = True
    maintain: bool = True

    def bundle(self) -> SkillBundle:
        if SKILL_FILE not in self.files:
            raise DocumentError(f"the skill has no {SKILL_FILE}")
        if sum(map(len, self.files.values())) > MAX_TEXT_CHARS:
            raise DocumentError("the skill is too large")
        return SkillBundle(self.files, self.location, self.folder)


class ReadingLimitsIn(BaseModel):
    max_units: int | None = Field(default=None, ge=1, le=MAX_READ_UNITS)
    max_windows: int | None = Field(default=None, ge=1, le=MAX_READ_CALLS)


class SettingsIn(BaseModel):
    settings: UISettings
    api_keys: dict[str, str] = Field(default_factory=dict)
    """Entered on the page; set in this process and saved to the ``.env`` file next to the
    settings (never to the settings file), and never returned."""
    reindex: bool = False


class MaintainIn(BaseModel):
    dry_run: bool = True
    sweep: bool = True
    library_id: str | None = None


class SearchIn(BaseModel):
    query: str = Field(min_length=1)
    project: str | None = None
    """The project the query is made in; its experience ranks first."""
    library_ids: list[str] | None = None
    library_id: str | None = None
    plan: bool = False
    """Ask the model first for the decisions the query turns on (``Query.points``), as a
    staged comparison does, and search by them too."""


class EvalTaskIn(BaseModel):
    task: str = Field(min_length=1)
    reference: str = ""
    family: str | None = None


class EvalIn(BaseModel):
    tasks: list[EvalTaskIn] = Field(min_length=1, max_length=50)
    repeats: int = Field(default=1, ge=1, le=5)
    library_ids: list[str] | None = None


class AssessIn(BaseModel):
    review: ReviewMode = "none"
    """Review with the model: none, units without a current review, or all (one call each)."""
    library_id: str | None = None
    unit_ids: list[str] = Field(default_factory=list)
    """Units to review; empty for every candidate, deferred, and admitted unit."""
    reference: dict[str, Any] = Field(default_factory=dict)
    """A ``QualityReference`` as JSON, for the audit. Validated in the endpoint: its models
    allow Python callables (test verifiers), which have no JSON schema."""
    coherence: bool = False
    judge: bool = False
    """Let the model settle open audit items (one call per item)."""
    aces: bool = False
    """Add the ACES rubric to each actionability audit (with ``judge``)."""
    max_groups: int = Field(default=50, ge=1, le=1000)
    """With ``judge``, at most this many discovered coherence groups are judged."""
    queries: list[str] = Field(default_factory=list, max_length=500)
    """Representative requests for the unreachable diagnostic."""


# --- the app --------------------------------------------------------------------------------


def create_app(
    library: ExperienceLibrary,
    llm: LLM,
    *,
    provider: str | None = None,
    settings: UISettings | None = None,
    factory: Factory | None = None,
    config_file: Path | None = None,
    search: WebSearch | None = None,
):
    """``settings`` describe how ``library`` and ``llm`` were made, and ``factory`` builds new
    ones from edited settings; without a factory the settings page is read-only. ``search``
    serves the shared web lookup required by ``/api/compare``."""
    try:
        from fastapi import FastAPI, HTTPException, Query
        from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
        from fastapi.staticfiles import StaticFiles
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError('The web UI needs: pip install "agentexp[ui]"') from exc

    app = FastAPI(title="AgentExp", docs_url="/api/docs", openapi_url="/api/openapi.json")
    lock = threading.RLock()
    def _open_library(db_path: str, reindex: bool) -> ExperienceLibrary:
        if factory is not None:
            return open_library_for_settings(db_path, rt.settings, rt.llm, reindex=reindex)
        # Embedded / test mode: open an independent library with the same configuration.
        return ExperienceLibrary.open(db_path, **rt.library._settings())

    initial_settings = settings or UISettings.describe(library, llm, provider).model_copy(
        update={"search_provider": search.name if search else "tavily"}
    )
    rt = Runtime(
        library,
        llm,
        provider,
        initial_settings,
        search,
        opener=_open_library,
    )
    jobs: OrderedDict[str, dict[str, Any]] = OrderedDict()
    running: dict[str, dict[str, Any]] = {}  # progress of requests still being served
    running_lock = threading.Lock()  # not ``lock``, which those requests hold while working

    @contextmanager
    def tracked(progress_id: str | None) -> Iterator[Callable[..., None]]:
        """A ``report(stage, done, total)`` for one request; a total of 0 means the stage
        cannot be counted. Forgotten when the request ends."""

        def report(stage: str, done: int = 0, total: int = 0) -> None:
            if progress_id:
                with running_lock:
                    running[progress_id] = {"stage": stage, "done": done, "total": total}

        report("wait")
        try:
            yield report
        finally:
            if progress_id:
                with running_lock:
                    running.pop(progress_id, None)

    def respond(data: Any) -> JSONResponse:
        return JSONResponse(_finite(data))

    def turn_of(compare_id: str, session_id: str | None) -> tuple[Session, dict[str, Any]]:
        """The stored session and the turn of a comparison; call under the lock."""
        if session_id:
            found = rt.library.store.get_session(session_id)
            candidates = [found] if found else []
        else:
            candidates = rt.library.store.list_sessions()
        for sess in candidates:
            for turn in sess.turns:
                if turn["id"] == compare_id:
                    return sess, turn
        raise HTTPException(404, f"no comparison {compare_id}")

    def save_session(sess: Session) -> None:
        sess.updated_at = utcnow()
        rt.library.store.put_session(sess)

    def project_ref(project: str | None) -> str | None:
        """A project id from the page: empty means none; an unknown id is refused."""
        if not project:
            return None
        if rt.library.store.get_project(project) is None:
            raise HTTPException(404, f"no project {project}")
        return project

    def persist_settings_soft() -> str | None:
        if factory is None:
            return None
        try:
            save_settings(rt.settings, config_file)
            return None
        except OSError as exc:
            return f"not saved: {exc}"

    def library_of(library_id: str | None = None) -> tuple[str, ExperienceLibrary, LibraryConfig]:
        """Resolve one registered library by id (or default); call under the lock."""
        try:
            cfg = rt.manager.get_config(library_id)
            lib = rt.manager.get(cfg.id)
        except KeyError as exc:
            raise HTTPException(404, f"no library {library_id}") from exc
        except SettingsError as exc:
            raise HTTPException(422, {"code": exc.code, "message": str(exc)}) from exc
        return cfg.id, lib, cfg

    def _library_base_dir() -> Path | None:
        raw = rt.settings.library_dir.strip()
        return Path(raw).expanduser() if raw else None

    def resolve_target_library(
        library_id: str | None, new_library: NewLibraryIn | None
    ) -> tuple[str, ExperienceLibrary, LibraryConfig]:
        """Resolve an existing library or create and register a new one; call under the lock."""
        if new_library is not None:
            try:
                cfg, lib = rt.manager.register(
                    new_library.name,
                    path=new_library.path,
                    description=new_library.description,
                    reindex=new_library.reindex,
                    base_dir=_library_base_dir(),
                )
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            except SettingsError as exc:
                raise HTTPException(422, {"code": exc.code, "message": str(exc)}) from exc
            rt.sync_settings_libraries()
            persist_settings_soft()
            return cfg.id, lib, cfg
        return library_of(library_id)

    def library_view(cfg: LibraryConfig) -> dict[str, Any]:
        info: dict[str, Any] = {
            **cfg.model_dump(),
            "is_default": cfg.id == rt.manager.default_id,
        }
        try:
            lib = rt.manager.get(cfg.id)
            st = lib.stats()
            info["embedder"] = embedder_name(lib.embedder)
            info["stats"] = st
            info["error"] = None
        except Exception as exc:
            info["embedder"] = None
            info["stats"] = {"units": {}, "admitted_by_form": {}, "trajectories": 0}
            info["error"] = str(exc)
        return info

    def _lib_summary(cfg: LibraryConfig) -> dict[str, str]:
        return {"id": cfg.id, "name": cfg.name, "path": cfg.path}

    @app.get("/api/libraries")
    def list_libraries() -> JSONResponse:
        with lock:
            return respond(
                {
                    "default_library": rt.manager.default_id,
                    "libraries": [library_view(c) for c in rt.manager.list_configs()],
                }
            )

    @app.post("/api/libraries")
    def create_library(body: NewLibraryIn) -> JSONResponse:
        with lock:
            try:
                cfg, _ = rt.manager.register(
                    body.name,
                    path=body.path,
                    description=body.description,
                    reindex=body.reindex,
                    base_dir=_library_base_dir(),
                )
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            except SettingsError as exc:
                raise HTTPException(422, {"code": exc.code, "message": str(exc)}) from exc
            rt.sync_settings_libraries()
            note = persist_settings_soft()
            return respond({**library_view(cfg), "note": note})

    @app.post("/api/libraries/scan")
    def scan_libraries() -> JSONResponse:
        with lock:
            added = rt.manager.discover_from_directory(rt.settings.library_dir)
            note = None
            if added:
                rt.sync_settings_libraries()
                note = persist_settings_soft()
            return respond(
                {
                    "added": [library_view(c) for c in added],
                    "default_library": rt.manager.default_id,
                    "libraries": [library_view(c) for c in rt.manager.list_configs()],
                    "note": note,
                }
            )

    @app.patch("/api/libraries/{library_id}")
    def update_library(library_id: str, body: LibraryPatchIn) -> JSONResponse:
        with lock:
            try:
                cfg = rt.manager.update(
                    library_id,
                    name=body.name,
                    description=body.description,
                    is_default=body.is_default,
                )
            except KeyError as exc:
                raise HTTPException(404, f"no library {library_id}") from exc
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            rt.sync_settings_libraries()
            note = persist_settings_soft()
            return respond({**library_view(cfg), "note": note})

    @app.delete("/api/libraries/{library_id}")
    def delete_library(library_id: str, delete_file: bool = False) -> JSONResponse:
        with lock:
            try:
                cfg = rt.manager.remove(library_id, delete_file=delete_file)
            except KeyError as exc:
                raise HTTPException(404, f"no library {library_id}") from exc
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            rt.sync_settings_libraries()
            note = persist_settings_soft()
            return respond({"deleted": cfg.id, "note": note})

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html", headers=NO_CACHE)

    def settings_view() -> dict[str, Any]:
        db = rt.settings.db
        resolved = Path(db).expanduser().resolve() if db and db != ":memory:" else None
        lib_dir = rt.settings.library_dir.strip()
        lib_dir_resolved = Path(lib_dir).expanduser().resolve() if lib_dir else None
        return {
            "settings": rt.settings.model_dump(),
            "editable": factory is not None,
            "config_path": str(config_path(config_file)),
            "db_resolved": str(resolved) if resolved else db,
            "db_exists": bool(resolved and resolved.exists()),
            "library_dir_resolved": str(lib_dir_resolved) if lib_dir_resolved else "",
            "library_dir_exists": bool(lib_dir_resolved and lib_dir_resolved.is_dir()),
            "keys": key_status(),
            "llm_providers": dict(LLM_KEYS),
            "llm_defaults": LLM_DEFAULTS,
            "embedder_providers": dict(EMBEDDER_KEYS),
            "search_providers": dict(SEARCH_KEYS),
            "adapters": list(ADAPTER_NAMES),
        }

    @app.get("/api/settings")
    def get_settings() -> JSONResponse:
        with lock:
            return respond(settings_view())

    @app.post("/api/settings")
    def put_settings(body: SettingsIn) -> JSONResponse:
        """Open the library and model the settings name, then serve them. Comparisons of the
        previous library are dropped; a running evaluation keeps its own copy."""
        if factory is None:
            raise HTTPException(403, "settings are read-only when the app is embedded")
        try:
            apply_keys(body.api_keys)
            searcher = build_search(body.settings)  # before the library: a bad key opens nothing
            library, llm = factory(body.settings, body.reindex)
        except SettingsError as exc:
            message = _scrub(str(exc), body.api_keys)
            raise HTTPException(422, {"code": exc.code, "message": message}) from exc
        settings = body.settings.opened()
        with lock:
            old_manager = rt.manager
            rt.__init__(
                library,
                llm,
                settings.llm_provider,
                settings,
                searcher,
                opener=_open_library,
            )
            settings = rt.settings
            old_manager.close_all()
        saved, keys_saved, notes = None, None, []
        try:
            saved = str(save_settings(settings, config_file))
        except OSError as exc:  # served anyway; the page says it was not saved
            notes.append(f"not saved: {exc}")
        try:
            written = save_keys(body.api_keys, env_path(config_file))
            keys_saved = str(written) if written else None
        except (OSError, UnicodeDecodeError) as exc:  # the keys still serve this run
            notes.append(f"keys not saved: {_scrub(str(exc), body.api_keys)}")
        with lock:
            return respond(
                {
                    **settings_view(),
                    "saved_to": saved,
                    "keys_saved_to": keys_saved,
                    "note": "; ".join(notes) or None,
                }
            )

    @app.post("/api/settings/reading")
    def put_reading_limits(body: ReadingLimitsIn) -> JSONResponse:
        """Change only the reading limits and save them; the library and model stay open."""
        if factory is None:
            raise HTTPException(403, "settings are read-only when the app is embedded")
        update = {
            f"reading_{name}": value
            for name, value in body.model_dump().items()
            if value is not None
        }
        with lock:
            rt.settings = rt.settings.model_copy(update=update)
            settings = rt.settings
        note = None
        try:
            save_settings(settings, config_file)
        except OSError as exc:  # applied anyway; the page says it was not saved
            note = f"not saved: {exc}"
        with lock:
            return respond({**settings_view(), "note": note})

    @app.post("/api/settings/test")
    def test_model(body: SettingsIn) -> JSONResponse:
        """One short call to the model the settings name, to check provider, model, and key."""
        try:
            with temporary_keys(body.api_keys):
                llm = build_llm(body.settings)
                started = time.perf_counter()
                try:
                    reply = complete(llm, "Reply with the single word OK.")
                except Exception as exc:  # provider errors: auth, network, unknown model
                    raw = str(exc) if isinstance(exc, LLMError) else f"{type(exc).__name__}: {exc}"
                    error = _scrub(raw, body.api_keys)
                    return respond({"ok": False, "error": error[:500]})
        except SettingsError as exc:
            message = _scrub(str(exc), body.api_keys)
            raise HTTPException(422, {"code": exc.code, "message": message}) from exc
        return respond(
            {"ok": True, "reply": reply.strip()[:200], "seconds": time.perf_counter() - started}
        )

    @app.get("/api/status")
    def status(library_id: str | None = None) -> JSONResponse:
        with lock:
            _, lib, cfg = library_of(library_id)
            return respond(
                {
                    "llm": {
                        "provider": rt.provider or getattr(rt.llm, "name", None),
                        "model": rt.agent.model,
                    },
                    "embedder": embedder_name(lib.embedder),
                    "search": rt.search.name if rt.search else None,
                    "mechanism": lib.mechanism.id,
                    "stats": lib.stats(),
                    "costs": {k: v.model_dump() for k, v in lib.costs().items()},
                    "library": _lib_summary(cfg),
                    "default_library": rt.manager.default_id,
                    "libraries": [library_view(c) for c in rt.manager.list_configs()],
                }
            )

    @app.get("/api/progress/{progress_id}")
    async def request_progress(progress_id: str) -> JSONResponse:
        """Where a running request is; ``stage`` is null before it starts and after it ends."""
        with running_lock:
            return respond(running.get(progress_id) or {"stage": None, "done": 0, "total": 0})

    @app.post("/api/seed")
    def load_examples(body: SeedIn | None = None) -> JSONResponse:
        with lock:
            _, lib, cfg = library_of(body.library_id if body else None)
            formed = rejected = 0
            for trajectory in seed.trajectories():
                if lib.store.get_trajectory(trajectory.id) is None:
                    result = lib.form(trajectory)
                    formed += len(result.units)
                    rejected += len(result.rejected)
            plan = lib.maintain()
            return respond(
                {
                    "formed": formed,
                    "rejected": rejected,
                    "target_library": _lib_summary(cfg),
                    **_plan(plan),
                }
            )

    @app.post("/api/compare")
    def compare(body: CompareIn) -> JSONResponse:
        with lock:
            if body.session_id:
                sess = rt.library.store.get_session(body.session_id)
                if sess is None:
                    raise HTTPException(404, f"no session {body.session_id}")
                project = sess.project
                sess_libs = list(sess.libraries)
            else:
                project = project_ref(body.project)
                sess_libs = []
            if body.library_ids is not None:
                if not body.library_ids:
                    raise HTTPException(422, "select at least one experience library")
                selected_ids = list(dict.fromkeys(body.library_ids))
            else:
                valid_sess_libs = [
                    lid for lid in sess_libs if lid in {c.id for c in rt.manager.list_configs()}
                ]
                selected_ids = valid_sess_libs or [rt.manager.default_id]
            for lid in selected_ids:
                library_of(lid)
            if rt.search is None:
                raise HTTPException(
                    422,
                    {
                        "code": "search_key",
                        "message": "web search is required; set TAVILY_API_KEY in Settings",
                    },
                )
            agent = rt.agent
            searcher, max_results = rt.search, rt.settings.search_max_results
        points: list[str] = []
        analysis_cost = Cost()
        if body.staged:
            with ThreadPoolExecutor(max_workers=2) as pool:
                lookup_fut = pool.submit(agent.lookup, searcher, body.task, max_results)
                analyze_fut = pool.submit(agent.analyze, body.task)
                lookup = lookup_fut.result()
                points, analysis_cost = analyze_fut.result()
        else:
            lookup = agent.lookup(searcher, body.task, max_results)
        if lookup.error:
            raise HTTPException(502, f"web search failed: {lookup.error}")
        rendered_sources = render_sources(lookup.results) or None
        context = Context(project=project)
        with lock:
            fed = rt.manager.consult_inspected(
                selected_ids, body.task, context=context, points=points
            )
            inspection = fed.inspection
            guidance = inspection.guidance
            primary_lib = rt.manager.get(selected_ids[0])
            first_usage = fed.usage_ids.get(selected_ids[0])
            event = primary_lib.store.get_usage(first_usage) if first_usage else None
            supplied_units = []
            for item in guidance.items:
                owner_id = item.library_id or selected_ids[0]
                u = rt.manager.get(owner_id).get(item.unit_id)
                if u is not None:
                    supplied_units.append(u)
            suggested = _common_family(supplied_units)
            excluded = []
            for uid, reason in inspection.selection.excluded:
                owner_id, owner_name = fed.unit_libraries.get(
                    uid, (selected_ids[0], fed.libraries[0].name)
                )
                excluded.append(
                    {
                        "unit_id": uid,
                        "library_id": owner_id,
                        "library_name": owner_name,
                        "reason": reason,
                        "text": _text_of(rt.manager.get(owner_id), uid),
                    }
                )
            trace = _trace(
                primary_lib,
                inspection,
                context,
                staged=body.staged,
                analysis_cost=analysis_cost,
                consult_cost=event.cost if event else None,
                fed=fed,
                manager=rt.manager,
            )
        rendered_guidance = guidance.render() or None
        with ThreadPoolExecutor(max_workers=2) as pool:
            left_fut = pool.submit(agent.answer, body.task, None, rendered_sources)
            right_fut = pool.submit(
                agent.answer_checked if body.staged else agent.answer,
                body.task,
                rendered_guidance,
                rendered_sources,
            )
            left = left_fut.result()
            right = right_fut.result()
        right.cost = right.cost + analysis_cost
        # The units the answer says it relied on; without its say, every supplied unit counts.
        applied = (
            None
            if right.applied is None
            else [
                guidance.items[n - 1].unit_id for n in right.applied if n <= len(guidance.items)
            ]
        )
        supplied_by_library: dict[str, list[str]] = {lid: [] for lid in selected_ids}
        for item in guidance.items:
            owner_id = item.library_id or selected_ids[0]
            supplied_by_library.setdefault(owner_id, []).append(item.unit_id)
        applied_by_library: dict[str, list[str]] | None = None
        if right.applied is not None:
            applied_by_library = {lid: [] for lid in selected_ids}
            for n in right.applied:
                if 1 <= n <= len(guidance.items):
                    item = guidance.items[n - 1]
                    owner_id = item.library_id or selected_ids[0]
                    applied_by_library.setdefault(owner_id, []).append(item.unit_id)
        trace["answer"] = {"applied": applied, "revised": right.revised, "error": right.error}
        compare_id = new_id("cmp")
        search_view = _lookup(lookup, getattr(searcher, "name", None))
        consulted_libs = [{"id": c.id, "name": c.name} for c in fed.libraries]
        data = {
            "id": compare_id,
            "task": body.task,
            "suggested_family": suggested,
            "libraries": consulted_libs,
            "search": search_view,
            "left": _answer(left),
            "right": {
                **_answer(right),
                "guidance": _guidance(guidance),
                "consult_cost": event.cost.model_dump() if event and event.cost else None,
                "staged": body.staged,
                "points": points,
                "revised": right.revised,
                "applied": applied,
                "libraries": consulted_libs,
                "funnel": {
                    "retrieved": len(inspection.selection.retrieved),
                    "selected": len(inspection.selection.items),
                    "supplied": len(guidance.items),
                    "excluded": excluded,
                },
                "trace": trace,
            },
        }
        answers = {"left": _answer(left), "right": _answer(right)}
        with lock:
            sess = rt.library.store.get_session(body.session_id) if body.session_id else None
            if sess is None:  # a new session, or one deleted while the models answered
                sess = Session(
                    id=body.session_id or new_id("sess"),
                    project=project,
                    libraries=selected_ids,
                    title=body.task.strip().splitlines()[0][:SESSION_TITLE_CHARS],
                )
            else:
                sess.libraries = selected_ids
            sess.turns.append(
                {
                    "id": compare_id,
                    "task": body.task,
                    "data": _finite(data),
                    "answers": answers,
                    "library_ids": selected_ids,
                    "usage_id": guidance.usage_id,
                    "usage_ids": fed.usage_ids,
                    "supplied": guidance.unit_ids(),
                    "supplied_by_library": supplied_by_library,
                    "applied": applied,
                    "applied_by_library": applied_by_library,
                    "judgements": {},
                    "verdicts": {side: {} for side in answers},
                    "learned": None,
                    "created_at": utcnow().isoformat(),
                }
            )
            save_session(sess)
        return respond(
            {
                **data,
                "session_id": sess.id,
                "project": sess.project,
                "library_ids": selected_ids,
            }
        )

    def record_judgement(
        s: dict[str, Any], side: str, success: bool, feedback: str, source: str
    ) -> None:
        """Set a turn's verdict on one side; call under the lock, then save the session."""
        s["judgements"][side] = {"success": success, "feedback": feedback, "source": source}
        # A person and the model may disagree on the same answer; learning then proceeds on
        # the latest verdict, but the page flags it so the units can wait for review.
        verdicts = s["verdicts"].setdefault(side, {})
        verdicts[source] = success
        s["judgements"][side]["conflict"] = len(set(verdicts.values())) > 1
        if side == "right":
            usage_ids = s.get("usage_ids")
            if usage_ids:
                applied_by_lib = s.get("applied_by_library")
                if applied_by_lib is None:
                    applied_by_lib = s.get("supplied_by_library")
                rt.manager.record_outcome_multi(
                    usage_ids,
                    outcome="success" if success else "failure",
                    applied_by_library=applied_by_lib,
                )
            elif s.get("usage_id"):
                applied = s.get("applied")
                rt.library.record_outcome(
                    s["usage_id"],
                    outcome="success" if success else "failure",
                    applied=s["supplied"] if applied is None else applied,
                )

    @app.post("/api/judge")
    def judge(body: JudgeIn) -> JSONResponse:
        with lock:
            _, s = turn_of(body.compare_id, body.session_id)
            if body.side not in s["answers"]:
                raise HTTPException(422, f"this comparison has no {body.side} answer")
            answer = _answer_of(s["answers"][body.side])
            task = s["task"]
            agent = rt.agent
        success, reason, source, cost = body.success, body.feedback, "human", Cost()
        if body.auto:
            verdict, cost = agent.judge(task, answer.output)
            if verdict is None:
                raise HTTPException(502, "the model gave no usable verdict")
            success, reason, source = verdict.success, verdict.reason, "model"
        if success is None:
            raise HTTPException(422, "give success or ask for an automatic verdict")
        with lock:
            sess, s = turn_of(body.compare_id, body.session_id)  # read again: it may have moved
            record_judgement(s, body.side, success, reason, source)
            payload = {"side": body.side, **s["judgements"][body.side], "cost": cost.model_dump()}
            save_session(sess)
        return respond(payload)

    @app.post("/api/contrast")
    def contrast(body: ContrastIn) -> JSONResponse:
        """The model compares the two answers blind (in random order) and says which is better.
        Its per-side verdicts become the model's judgements of each side that a person has not
        judged, so a turn can be learned from without judging by hand; a person's later verdict
        replaces them (and is flagged if it disagrees). After *Learn* the comparison is shown
        but changes no judgement."""
        with lock:
            _, s = turn_of(body.compare_id, body.session_id)
            answers = {side: _answer_of(s["answers"][side]) for side in ("left", "right")}
            lookup = _lookup_of((s.get("data") or {}).get("search"))
            task, agent = s["task"], rt.agent
        if any(a.error or not a.output.strip() for a in answers.values()):
            raise HTTPException(422, "both answers are needed to compare them")
        sources = render_sources(lookup.results) if lookup else ""
        result, cost = agent.contrast(
            task,
            answers["left"].output,
            answers["right"].output,
            sources or None,
            swap=random.random() < 0.5,
        )
        if result is None:
            raise HTTPException(502, "the model gave no usable comparison")
        with lock:
            sess, s = turn_of(body.compare_id, body.session_id)
            s["comparison"] = {**result.model_dump(), "cost": cost.model_dump()}
            if not s["learned"]:
                for side in ("left", "right"):
                    if (s["judgements"].get(side) or {}).get("source") == "human":
                        continue
                    verdict = getattr(result, side)
                    record_judgement(s, side, verdict.success, verdict.reason, "model")
            save_session(sess)
            return respond(
                {"comparison": s["comparison"], "judgements": s["judgements"]}
            )

    @app.post("/api/learn")
    def learn(body: LearnIn) -> JSONResponse:
        formed: list[ExperienceUnit] = []
        rejected: list[dict[str, str]] = []
        with tracked(body.progress_id) as report, lock:
            sess, s = turn_of(body.compare_id, body.session_id)
            if s["learned"]:
                raise HTTPException(409, "already learned from this comparison")
            # Both sides share the same web search step (recorded in the trajectory so
            # comparative formers see the common search context vs. the guidance difference).
            sides = [side for side in ("left", "right") if side in s["judgements"]]
            if not sides:
                raise HTTPException(422, "judge at least one answer first")
            target_id, target_lib, target_cfg = resolve_target_library(
                body.library_id, body.new_library
            )
            lookup = _lookup_of((s.get("data") or {}).get("search"))
            usage_ids = s.get("usage_ids") or (
                {rt.manager.default_id: s["usage_id"]} if s.get("usage_id") else {}
            )
            for n, side in enumerate(sides):  # the right attempt is formed with the left in view
                judged = s["judgements"][side]
                trajectory = rt.agent.trajectory(
                    s["task"],
                    _answer_of(s["answers"][side]),
                    "success" if judged["success"] else "failure",
                    feedback=_with_contrast(judged["feedback"], s.get("comparison"), side),
                    feedback_source=judged["source"],
                    task_family=body.task_family or None,
                    attempt_group=body.compare_id,
                    tags=[f"web:{side}"],
                    project=sess.project,
                    lookup=lookup,
                )
                if side == "right" and target_id in usage_ids:
                    target_lib.record_outcome(usage_ids[target_id], trajectory=trajectory)
                result = target_lib.form(trajectory, progress=_part(report, n, len(sides)))
                formed += result.units
                rejected += [{"text": u.guidance_text(), "reason": r} for u, r in result.rejected]
            if body.maintain and formed:
                report("admit")
            plan = target_lib.maintain(formed, sweep=False) if body.maintain and formed else None
            result = _finite(
                {
                    "target_library": _lib_summary(target_cfg),
                    "formed": [_summary(target_lib.get(u.id) or u) for u in formed],
                    "rejected": rejected,
                    **(_plan(plan) if plan else {"decisions": [], "notes": []}),
                }
            )
            s["learned"] = result
            save_session(sess)
            return respond(result)

    @app.post("/api/trajectories")
    def add_trajectory(body: TrajectoryIn) -> JSONResponse:
        try:
            trajectory = _parse_trajectory(body)
        except (ValueError, TypeError, AttributeError) as exc:  # malformed JSON or messages
            raise HTTPException(422, f"could not read the trajectory: {exc}") from exc
        with lock:
            project = project_ref(body.project)
            if project:
                trajectory = trajectory.model_copy(update={"project": project})
            _, target_lib, target_cfg = resolve_target_library(body.library_id, body.new_library)
            result = target_lib.form(trajectory)
            plan = target_lib.maintain(result.units, sweep=False) if body.maintain else None
            return respond(
                {
                    "trajectory_id": trajectory.id,
                    "target_library": _lib_summary(target_cfg),
                    "formed": [_summary(target_lib.get(u.id) or u) for u in result.units],
                    "rejected": [
                        {"text": u.guidance_text(), "reason": r} for u, r in result.rejected
                    ],
                    **(_plan(plan) if plan else {"decisions": [], "notes": []}),
                }
            )

    def learn_reading(
        document: Document,
        body: DocumentIn | SkillLearnIn,
        report: Callable[..., None],
        whole: ExperienceUnit | None = None,
    ) -> JSONResponse:
        """Form candidates from a document (and store ``whole``, a skill kept as it is)."""
        with lock:
            project = project_ref(body.project)
            _, target_lib, target_cfg = resolve_target_library(body.library_id, body.new_library)
            try:
                result = target_lib.learn_from_document(
                    document,
                    project=project,
                    focus=body.focus,
                    task_family=body.task_family or None,
                    max_units=body.max_units or rt.settings.reading_max_units,
                    max_windows=body.max_windows or rt.settings.reading_max_windows,
                    review=body.review,
                    progress=report,
                )
            except ReadLimitError as exc:
                detail = {
                    "code": "read_limit",
                    "message": str(exc),
                    "needed": exc.needed,
                    "limit": exc.limit,
                    "max": MAX_READ_CALLS,
                }
                raise HTTPException(422, detail) from exc
            except DocumentError as exc:
                raise HTTPException(422, str(exc)) from exc
            imported: list[ExperienceUnit] = []
            if whole is not None:
                if body.task_family:
                    whole = whole.model_copy(update={"task_family": body.task_family})
                imported = target_lib.add_skills([whole], project=project)
            formed = result.units + imported
            if body.maintain and formed:
                report("admit")
            plan = target_lib.maintain(formed, sweep=False) if body.maintain and formed else None
            reading = result.source
            stored = [target_lib.get(u.id) or u for u in formed]
            reviews = current_reviews(target_lib.store, stored)
            return respond(
                {
                    "trajectory_id": reading.id if reading else None,
                    "target_library": _lib_summary(target_cfg),
                    "document": {
                        "title": document.title,
                        "source": document.source,
                        "kind": document.kind,
                        "published": next(
                            (u.source_time for u in result.units if u.source_time),
                            document.published,
                        ),
                        "chars": len(document.text),
                        "passages": len(reading.steps) if reading else 0,
                    },
                    "formed": [
                        _summary(u, reviews.get(u.id))
                        | {"evidence": [_evidence(target_lib, e) for e in u.evidence]}
                        for u in stored
                    ],
                    "rejected": [
                        {"text": u.guidance_text(), "reason": r} for u, r in result.rejected
                    ],
                    "errors": result.errors,
                    "cost": result.cost.model_dump() if result.cost else None,
                    **(_plan(plan) if plan else {"decisions": [], "notes": []}),
                }
            )

    @app.post("/api/documents")
    def learn_from_document(body: DocumentIn) -> JSONResponse:
        """Theory learning: read an article or paper and form candidates from it."""
        with tracked(body.progress_id) as report:
            report("fetch")
            try:
                document = body.read()  # fetching happens outside the library lock
            except DocumentError as exc:
                raise HTTPException(422, f"could not read the document: {exc}") from exc
            report("wait")
            return learn_reading(document, body, report)

    @app.post("/api/documents/batch")
    def learn_from_documents_batch(body: DocumentBatchIn) -> JSONResponse:
        """Batch theory learning from a directory of txt/md/pdf/html files. Runs in the
        background using the configured LLM concurrency; poll ``/api/documents/batch/{job}``."""
        exts = tuple(body.extensions) if body.extensions else DOCUMENT_EXTENSIONS
        try:
            paths = discover_documents(body.path.strip(), recursive=body.recursive, extensions=exts)
        except DocumentError as exc:
            raise HTTPException(422, f"could not scan directory: {exc}") from exc
        if not paths:
            raise HTTPException(422, f"no matching documents found in {body.path.strip()}")

        with lock:
            _, lib, target_cfg = resolve_target_library(body.library_id, body.new_library)
            if lib.llm is None:
                raise HTTPException(422, "this needs a model; configure one in Settings")
            project = project_ref(body.project)
            concurrency = body.max_concurrency or rt.settings.llm_max_concurrency

        job_id = new_id("batch")
        job: dict[str, Any] = {
            "id": job_id,
            "status": "running",
            "stage": "read",
            "done": 0,
            "total": len(paths),
            "files_total": len(paths),
            "max_concurrency": concurrency,
            "target_library": _lib_summary(target_cfg),
            "result": None,
            "error": None,
        }

        def progress(stage: str, done: int, total: int) -> None:
            with lock:
                job.update(stage=stage, done=done, total=total)

        def work() -> None:
            try:
                batch = lib.learn_from_documents(
                    paths,
                    directory=body.path.strip(),
                    focus=body.focus,
                    task_family=body.task_family or None,
                    max_units=body.max_units,
                    max_windows=body.max_windows,
                    review=body.review,
                    maintain=body.maintain,
                    skip_existing=body.skip_existing,
                    project=project,
                    max_concurrency=concurrency,
                    progress=progress,
                    store_lock=lock,
                )
                with lock:
                    stored = [lib.get(u.id) or u for u in batch.units]
                    reviews = current_reviews(lib.store, stored)
                    formed_view = [
                        _summary(u, reviews.get(u.id))
                        | {"evidence": [_evidence(lib, e) for e in u.evidence]}
                        for u in stored
                    ]
                items_view = [
                    {
                        "path": item.path,
                        "title": item.title,
                        "kind": item.kind,
                        "trajectory_id": item.trajectory_id,
                        "passages": item.passages,
                        "formed": len(item.units),
                        "rejected": len(item.rejected),
                        "errors": item.errors,
                        "error": item.error,
                        "skipped": item.skipped,
                        "cost": item.cost.model_dump(),
                    }
                    for item in batch.items
                ]
                result = _finite(
                    {
                        "directory": batch.directory,
                        "target_library": _lib_summary(target_cfg),
                        "max_concurrency": concurrency,
                        "total_files": batch.total_files,
                        "succeeded": batch.succeeded,
                        "failed": batch.failed,
                        "skipped": batch.skipped,
                        "items": items_view,
                        "formed": formed_view,
                        "rejected": [
                            {"text": u.guidance_text(), "reason": r} for u, r in batch.rejected
                        ],
                        "errors": batch.errors,
                        "cost": batch.cost.model_dump(),
                        "costs": {
                            "formation": batch.formation_cost.model_dump(),
                            "evaluation": batch.evaluation_cost.model_dump(),
                            "maintenance": batch.maintenance_cost.model_dump(),
                        },
                        **(_plan(batch.plan) if batch.plan else {"decisions": [], "notes": []}),
                    }
                )
                with lock:
                    job["result"] = result
                    job["status"] = "finished"
            except Exception as exc:
                with lock:
                    job["status"] = "failed"
                    job["error"] = f"{type(exc).__name__}: {exc}"

        with lock:
            jobs[job_id] = job
            while len(jobs) > MAX_JOBS:
                jobs.popitem(last=False)
            snapshot = dict(job)
        threading.Thread(target=work, name=job_id, daemon=True).start()
        return respond(snapshot)

    @app.get("/api/documents/batch/{job_id}")
    def document_batch_job(job_id: str) -> JSONResponse:
        with lock:
            job = jobs.get(job_id)
            if job is None or not job_id.startswith("batch"):
                raise HTTPException(404, f"no batch job {job_id}")
            return respond(dict(job))

    @app.post("/api/skills/load")
    def load_skills(body: SkillLoadIn) -> JSONResponse:
        """List the skills at a local path, in an uploaded file, or behind a URL. Reading
        them changes nothing."""
        try:
            bundles = body.read()
        except DocumentError as exc:
            raise HTTPException(422, f"could not load skills: {exc}") from exc
        return respond(
            {
                "skills": [
                    {
                        "name": b.name,
                        "description": b.description,
                        "location": b.location,
                        "folder": b.folder,
                        "references": b.references,
                        "chars": sum(map(len, b.files.values())),
                        "files": b.files,
                    }
                    for b in bundles
                ]
            }
        )

    @app.post("/api/skills/learn")
    def learn_from_skill(body: SkillLearnIn) -> JSONResponse:
        """Distill experience from one loaded skill, read as a document."""
        try:
            bundle = body.bundle()
            document = skill_document(bundle, references=body.references)
        except DocumentError as exc:
            raise HTTPException(422, f"could not read the skill: {exc}") from exc
        with tracked(body.progress_id) as report:
            whole = skill_unit(bundle) if body.whole else None
            return learn_reading(document, body, report, whole)

    @app.get("/api/trajectories")
    def list_trajectories(
        project: str | None = None,
        outcome: str | None = None,
        q: str = "",
        library_id: str | None = None,
    ) -> JSONResponse:
        """The episodes stored in the library, newest first, with how many units cite each.
        Readings (documents, skills) and invalidated trajectories are not episodes to form."""
        with lock:
            _, lib, _ = library_of(library_id)
            cited: dict[str, int] = {}
            for f in lib.store.unit_facets():
                for trajectory_id in f.evidence_trajectories:
                    cited[trajectory_id] = cited.get(trajectory_id, 0) + 1
            summaries = lib.store.trajectory_summaries(
                projects=_project_scope(project),
                outcome=outcome or None,
                without_tags=_UNFORMABLE_TAGS,
            )
            needle = q.strip().casefold()
            found = [
                {
                    "id": t.id,
                    "task": t.task,
                    "outcome": t.outcome,
                    "steps": t.steps,
                    "task_family": t.task_family,
                    "project": t.project,
                    "created_at": datetime.fromisoformat(t.created_at).isoformat(),
                    "units": cited.get(t.id, 0),
                }
                for t in summaries
                if needle in f"{t.task} {t.task_family or ''}".casefold()
            ]
        return respond({"trajectories": found})

    @app.post("/api/trajectories/form")
    def form_stored(body: FormStoredIn) -> JSONResponse:
        """Form candidates from trajectories already in the library."""
        with tracked(body.progress_id) as report, lock:
            src_id, src_lib, _ = library_of(body.source_library_id)
            picked: list[Trajectory] = []
            for trajectory_id in dict.fromkeys(body.ids):
                trajectory = src_lib.store.get_trajectory(trajectory_id)
                if trajectory is None:
                    raise HTTPException(404, f"no trajectory {trajectory_id}")
                if not _formable(trajectory):
                    raise HTTPException(422, f"{trajectory_id} is a reading or was invalidated")
                picked.append(trajectory)
            target_id, target_lib, target_cfg = resolve_target_library(
                body.library_id if body.library_id is not None else src_id, body.new_library
            )
            formed: list[ExperienceUnit] = []
            rejected: list[dict[str, str]] = []
            errors: list[str] = []
            for n, trajectory in enumerate(picked):
                if target_id != src_id and target_lib.store.get_trajectory(trajectory.id) is None:
                    target_lib.add_trajectory(trajectory)
                result = target_lib.form(trajectory, progress=_part(report, n, len(picked)))
                formed += result.units
                rejected += [{"text": u.guidance_text(), "reason": r} for u, r in result.rejected]
                errors += result.errors
            if body.maintain and formed:
                report("admit")
            plan = target_lib.maintain(formed, sweep=False) if body.maintain and formed else None
            return respond(
                {
                    "target_library": _lib_summary(target_cfg),
                    "formed": [_summary(target_lib.get(u.id) or u) for u in formed],
                    "rejected": rejected,
                    "errors": errors,
                    **(_plan(plan) if plan else {"decisions": [], "notes": []}),
                }
            )

    @app.get("/api/trajectories/{trajectory_id}")
    def get_trajectory(trajectory_id: str, library_id: str | None = None) -> JSONResponse:
        with lock:
            _, lib, _ = library_of(library_id)
            trajectory = lib.store.get_trajectory(trajectory_id)
        if trajectory is None:
            raise HTTPException(404, f"no trajectory {trajectory_id}")
        return respond(trajectory.model_dump(mode="json"))

    @app.post("/api/maintain")
    def maintain(body: MaintainIn) -> JSONResponse:
        with lock:
            _, lib, _ = library_of(body.library_id)
            plan = lib.maintain(dry_run=body.dry_run, sweep=body.sweep)
            return respond(_plan(plan))

    @app.get("/api/units")
    def units(
        status: Status | None = None,
        form: Form | None = None,
        family: str | None = None,
        q: str | None = None,
        project: str | None = None,
        library_id: str | None = None,
        limit: int = Query(default=200, ge=1, le=1000),
        offset: int = Query(default=0, ge=0),
    ) -> JSONResponse:
        """One page of units, most recently updated first, filtered in the store."""
        with lock:
            lid, lib, cfg = library_of(library_id)
            found, total = lib.store.find_units(
                status=status,
                form=form,
                task_family=family or None,
                projects=_project_scope(project),
                text=q or None,
                limit=limit,
                offset=offset,
            )
            reviews = current_reviews(lib.store, found)
        return respond(
            {
                "library": _lib_summary(cfg),
                "units": [
                    _summary(u, reviews.get(u.id)) | {"library_id": lid, "library_name": cfg.name}
                    for u in found
                ],
                "total": total,
                "offset": offset,
                "limit": limit,
            }
        )

    @app.get("/api/units/{unit_id}")
    def unit(unit_id: str, library_id: str | None = None) -> JSONResponse:
        with lock:
            lid, lib, cfg = library_of(library_id)
            shown = rt.tools_for(lid).show(unit_id)
            if "error" in shown:
                raise HTTPException(404, shown["error"])
            u = lib.get(unit_id)
            if u is None:  # show() found it under the same lock
                raise HTTPException(404, f"no unit {unit_id}")
            gain = lib.utility_gain(unit_id)
            utility = lib.utility(unit_id)
            shown["history"] = [
                {**h, "mechanism_id": r.mechanism_id}
                for h, r in zip(shown["history"], lib.store.history(unit_id), strict=True)
            ]
            keys = lib.store.keys(unit_id)
            shown["keys"] = [{"kind": k.kind, "text": k.text} for k in keys]
            shown["gain"] = {
                "gain": gain.gain,
                "stderr": gain.stderr,
                "applied": gain.applied,
                "baseline": gain.baseline,
                "describe": gain.describe(),
            }
            shown["utility"] = {"mean": utility.mean, "observations": utility.observations}
            shown["evidence"] = [_evidence(lib, e) for e in u.evidence]
            shown["text"] = u.guidance_text()
            shown["library"] = _lib_summary(cfg)
            shown["summary"] = _summary(u, lib.review_of(unit_id)) | {
                "library_id": lid,
                "library_name": cfg.name,
            }
            return respond(shown)

    overview_cache: dict[str, Any] = {}
    """The last overview served, keyed by store, store revision, and project."""

    @app.get("/api/experience")
    def experience(project: str | None = None, library_id: str | None = None) -> JSONResponse:
        """The experience overview: aggregate library metrics, admitted vs. candidate
        summaries, domain (task family) and project shares, and composition breakdowns.
        Individual units are listed by /api/units."""
        with lock:
            _, lib, _ = library_of(library_id)
            store = lib.store
            key = (id(store), store.revision(), project)
            if overview_cache.get("key") == key and overview_cache.get("store") is store:
                return respond(overview_cache["data"])
            facets = store.unit_facets(projects=_project_scope(project))
            events = store.list_usage()
            project_names = {p.id: p.name for p in rt.library.projects()}
            refs: list[str] = []
            for f in facets:
                refs.extend(f.evidence_trajectories)
                if f.precedent_trajectory:
                    refs.append(f.precedent_trajectory)
            tags = store.trajectory_tags(refs)
            data = _experience_overview(facets, events, tags, project_names)
            # Taken before computing, under the lock: a write since then changes the revision.
            overview_cache.update(key=key, store=store, data=data)
            return respond(data)

    @app.patch("/api/units/{unit_id}/project")
    def unit_project(unit_id: str, body: UnitProjectIn) -> JSONResponse:
        """Scope a unit to a project or make it general: a versioned update with history."""
        with lock:
            project = project_ref(body.project)
            _, lib, _ = library_of(body.library_id)
            try:
                unit = lib.set_project(
                    unit_id, project, body.reason.strip(), validate_project=False
                )
            except KeyError as exc:
                raise HTTPException(404, f"no unit {unit_id}") from exc
            return respond(_summary(unit, lib.review_of(unit_id)))

    # --- projects and sessions ------------------------------------------------------------

    def project_view(project: Project, facets: list[UnitFacets] | None = None) -> dict[str, Any]:
        """``facets``: every unit's, when listing all projects (read once for all of them)."""
        if facets is None:
            facets = rt.library.store.unit_facets(projects=[project.id])
        units = [u for u in facets if u.project == project.id]
        return {
            **project.model_dump(mode="json"),
            "sessions": len(rt.library.store.list_sessions(project=project.id)),
            "units": sum(u.status == "admitted" for u in units),
            "candidates": sum(u.status == "candidate" for u in units),
        }

    @app.get("/api/projects")
    def projects() -> JSONResponse:
        with lock:
            facets = rt.library.store.unit_facets(status=["admitted", "candidate"])
            return respond([project_view(p, facets) for p in rt.library.projects()])

    @app.post("/api/projects")
    def create_project(body: ProjectIn) -> JSONResponse:
        with lock:
            try:
                project = rt.library.create_project(
                    body.name, description=body.description.strip(), path=(body.path or "").strip()
                )
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            return respond(project_view(project))

    @app.patch("/api/projects/{project_id}")
    def update_project(project_id: str, body: ProjectPatch) -> JSONResponse:
        with lock:
            project = rt.library.store.get_project(project_id)
            if project is None:
                raise HTTPException(404, f"no project {project_id}")
            updates: dict[str, Any] = {"updated_at": utcnow()}
            if body.name is not None:
                name = body.name.strip()
                if not name:
                    raise HTTPException(422, "a project needs a name")
                if any(p.name == name and p.id != project_id for p in rt.library.projects()):
                    raise HTTPException(422, f"a project named {name!r} exists")
                updates["name"] = name
            if body.description is not None:
                updates["description"] = body.description.strip()
            if body.path is not None:
                updates["path"] = body.path.strip() or None
            project = project.model_copy(update=updates)
            rt.library.store.put_project(project)
            return respond(project_view(project))

    @app.delete("/api/projects/{project_id}")
    def delete_project(project_id: str) -> JSONResponse:
        """Its experience becomes general and its sessions move outside any project."""
        with lock:
            if rt.library.store.get_project(project_id) is None:
                raise HTTPException(404, f"no project {project_id}")
            rt.library.delete_project(project_id)
            return respond({"deleted": project_id})

    @app.get("/api/sessions")
    def list_sessions(project: str | None = None) -> JSONResponse:
        """Session headers, most recent first: all, one project's, or (``none``) those
        outside any project."""
        with lock:
            if project == "none":
                found = rt.library.store.list_sessions(unscoped=True)
            else:
                found = rt.library.store.list_sessions(project=project or None)
        return respond([_session_header(x) for x in found])

    @app.post("/api/sessions")
    def create_session(body: SessionIn) -> JSONResponse:
        with lock:
            valid_libs = {c.id for c in rt.manager.list_configs()}
            sess = Session(
                project=project_ref(body.project),
                libraries=[lid for lid in body.libraries if lid in valid_libs],
                title=body.title.strip(),
            )
            save_session(sess)
            return respond(_session_header(sess))

    @app.get("/api/sessions/{session_id}")
    def get_session(session_id: str) -> JSONResponse:
        with lock:
            sess = rt.library.store.get_session(session_id)
        if sess is None:
            raise HTTPException(404, f"no session {session_id}")
        return respond({**_session_header(sess), "turns": [_turn_view(t) for t in sess.turns]})

    @app.patch("/api/sessions/{session_id}")
    def update_session(session_id: str, body: SessionPatch) -> JSONResponse:
        """Rename, or move to another project; later turns consult that project's
        experience, and what is learned from them is scoped to it."""
        with lock:
            sess = rt.library.store.get_session(session_id)
            if sess is None:
                raise HTTPException(404, f"no session {session_id}")
            if body.title is not None:
                sess.title = body.title.strip()
            if body.move:
                sess.project = project_ref(body.project)
            if body.libraries is not None:
                for lid in body.libraries:
                    library_of(lid)
                sess.libraries = list(dict.fromkeys(body.libraries))
            save_session(sess)
            return respond(_session_header(sess))

    @app.delete("/api/sessions/{session_id}")
    def delete_session(session_id: str) -> JSONResponse:
        """The session only; what was learned from it stays in the library."""
        with lock:
            if rt.library.store.get_session(session_id) is None:
                raise HTTPException(404, f"no session {session_id}")
            rt.library.store.delete_session(session_id)
        return respond({"deleted": session_id})

    def search_ids(body: SearchIn) -> tuple[Context, list[str]]:
        """The request's context and libraries; call under the lock."""
        context = Context(project=project_ref(body.project))
        if body.library_ids is not None:
            if not body.library_ids:
                raise HTTPException(422, "select at least one experience library")
            selected_ids = list(dict.fromkeys(body.library_ids))
        elif body.library_id:
            selected_ids = [body.library_id]
        else:
            selected_ids = [rt.manager.default_id]
        for lid in selected_ids:
            library_of(lid)
        return context, selected_ids

    def search_view(
        fed: FederatedInspection,
        selected_ids: list[str],
        manager: LibraryManager | None = None,
    ) -> dict[str, Any]:
        """The page's view of an inspection: candidates that reached selection (selected or
        excluded, with why) and a count of those that did not."""
        mgr = manager or rt.manager
        inspection = fed.inspection
        selection = inspection.selection
        selected = {s.unit.id: s for s in selection.items}
        excluded = dict(selection.excluded)
        shown = [c for c in inspection.candidates if c.unit.id in selected or c.unit.id in excluded]
        reviews: dict[str, Review] = {}
        by_lib: dict[str, list[ExperienceUnit]] = {}
        for c in shown:
            by_lib.setdefault(c.library_id or selected_ids[0], []).append(c.unit)
        for lid, lib_units in by_lib.items():
            reviews.update(current_reviews(mgr.get(lid).store, lib_units))
        return {
            "query": inspection.query.model_dump(mode="json"),
            "libraries": [{"id": c.id, "name": c.name} for c in fed.libraries],
            "decision": selection.decision,
            "reason": selection.reason,
            "explored": selection.explored,
            "retrieved": len(inspection.candidates),
            "not_reached": len(inspection.candidates) - len(shown),
            "candidates": [
                {
                    **_summary(c.unit, reviews.get(c.unit.id)),
                    "library_id": c.library_id,
                    "library_name": c.library_name,
                    "score": c.score,
                    "source": c.source,
                    "outcome": "selected" if c.unit.id in selected else "excluded",
                    "selection_score": selected[c.unit.id].score
                    if c.unit.id in selected else None,
                    "adapted": selected[c.unit.id].adapted if c.unit.id in selected else None,
                    "why": excluded.get(c.unit.id),
                }
                for c in shown
            ],
            "guidance": _guidance(inspection.guidance),
        }

    @app.post("/api/search")
    def search_library(body: SearchIn) -> JSONResponse:
        with lock:
            context, selected_ids = search_ids(body)
            agent = rt.agent
            manager = rt.manager
        points = agent.analyze(body.query)[0] if body.plan else []
        fed = manager.inspect_multi(
            selected_ids, body.query, context=context, points=points
        )
        return respond(search_view(fed, selected_ids, manager))

    @app.post("/api/search/stream")
    def search_library_stream(body: SearchIn) -> StreamingResponse:
        """``/api/search`` step by step, as newline-delimited JSON events while it runs:
        ``stage`` (a step starting, or done with what it found), ``model`` (a model call
        starting with its prompt, then done with its reasoning and reply), and finally
        ``result`` (the ``/api/search`` view) or ``error``. Records no usage."""
        with lock:
            context, selected_ids = search_ids(body)
            agent = rt.agent
            manager = rt.manager
        events: queue.Queue[dict[str, Any] | None] = queue.Queue()

        def emit(kind: str, **data: Any) -> None:
            events.put(_finite({"type": kind, **data}))

        def work() -> None:
            current = {"stage": "plan"}
            started: dict[str, float] = {}
            calls: dict[int, int] = {}
            titles: dict[str, str] = {}

            def watcher(call: ModelCall) -> None:
                if call.done:
                    emit(
                        "model",
                        id=calls[id(call)],
                        stage=current["stage"],
                        phase="end",
                        response=call.response,
                        reasoning=call.reasoning,
                        error=call.error,
                        seconds=call.seconds,
                    )
                    return
                calls[id(call)] = len(calls) + 1
                emit(
                    "model",
                    id=calls[id(call)],
                    stage=current["stage"],
                    phase="start",
                    model=call.model,
                    system=call.system,
                    prompt=call.prompt,
                )

            def begin(stage: str, **data: Any) -> None:
                current["stage"] = stage
                started[stage] = time.perf_counter()
                emit("stage", stage=stage, status="start", **data)

            def end(stage: str, **data: Any) -> None:
                seconds = time.perf_counter() - started.get(stage, time.perf_counter())
                emit("stage", stage=stage, status="done", seconds=seconds, **data)

            def on_stage(stage: str, data: Any) -> None:
                again = data == "again"
                if stage == "query":
                    emit("stage", stage="query", status="done", query=data.model_dump(mode="json"))
                elif stage in ("retrieve", "select", "adapt"):
                    begin(stage, again=again)
                elif stage == "retrieved":
                    for c in data:
                        titles[c.unit.id] = c.unit.title or c.unit.guidance_text()[:80]
                    end(
                        "retrieve",
                        count=len(data),
                        sources=dict(Counter(c.source.split(" ")[0] for c in data)),
                    )
                elif stage == "selected":
                    end(
                        "select",
                        decision=data.decision,
                        reason=data.reason,
                        selected=[
                            {
                                "id": s.unit.id,
                                "title": titles.get(s.unit.id, s.unit.title),
                                "adapted": s.adapted,
                            }
                            for s in data.items
                        ],
                        excluded=[
                            {"id": uid, "title": titles.get(uid, uid), "why": why}
                            for uid, why in data.excluded
                        ],
                        not_reached=max(
                            0, len(data.retrieved) - len(data.items) - len(data.excluded)
                        ),
                    )
                elif stage == "adapted":
                    end("adapt", adapter=data.adapter, items=len(data.items))

            try:
                with watch_calls(watcher):
                    points: list[str] = []
                    if body.plan:
                        begin("plan")
                        points = agent.analyze(body.query)[0]
                        end("plan", points=points)
                    fed = manager.inspect_multi(
                        selected_ids, body.query, context=context, points=points,
                        on_stage=on_stage,
                    )
                    view = search_view(fed, selected_ids, manager)
                emit("result", data=view)
            except Exception as exc:  # reported to the page; nothing was written
                emit("error", message=f"{type(exc).__name__}: {exc}")
            finally:
                events.put(None)

        threading.Thread(target=work, name="search-stream", daemon=True).start()

        def lines() -> Iterator[str]:
            while (item := events.get()) is not None:
                yield json.dumps(item, ensure_ascii=False) + "\n"

        return StreamingResponse(
            lines(),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/eval")
    def evaluate(body: EvalIn) -> JSONResponse:
        """Start a batch comparison in the background; poll ``/api/eval/{job}`` for progress.
        It runs on copies taken under the lock, so the page stays usable meanwhile."""
        with lock:
            if body.library_ids is not None:
                if not body.library_ids:
                    raise HTTPException(422, "select at least one experience library")
                selected_ids = list(dict.fromkeys(body.library_ids))
            else:
                selected_ids = [rt.manager.default_id]
            selected_configs = [library_of(lid)[2] for lid in selected_ids]
            agent = rt.agent  # the job keeps the model it started with if settings change
        references: dict[str, str] = {}
        tasks = []
        for i, t in enumerate(body.tasks):
            task_id = f"t{i + 1}"
            references[task_id] = t.reference
            tasks.append(EvalTask(t.task, family=t.family or None, id=task_id))
        job_id = new_id("job")
        job: dict[str, Any] = {
            "id": job_id,
            "status": "running",
            "done": 0,
            "total": len(tasks) * body.repeats * 2,
            "libraries": [{"id": c.id, "name": c.name} for c in selected_configs],
            "result": None,
            "error": None,
        }

        def work() -> None:
            fork_manager: LibraryManager | None = None
            try:
                with lock:
                    forked = {lid: rt.manager.get(lid).fork() for lid in selected_ids}
                fork_manager = LibraryManager(
                    selected_configs, default_id=selected_ids[0], opened=forked
                )

                def run(task: EvalTask, lib: ExperienceLibrary | None) -> Trajectory:
                    if lib is None:
                        guidance = None
                    elif len(selected_ids) == 1:
                        guidance = lib.utilize(task.task, context=task.context)
                    else:
                        assert fork_manager is not None
                        guidance = fork_manager.consult_inspected(
                            selected_ids, task.task, context=task.context
                        ).guidance
                    answer = agent.answer(task.task, guidance.render() if guidance else None)
                    verdict, _ = agent.judge(task.task, answer.output, references[task.id])
                    outcome = (
                        "unknown"
                        if verdict is None
                        else "success"
                        if verdict.success
                        else "failure"
                    )
                    with lock:
                        job["done"] += 1
                    return agent.trajectory(task.task, answer, outcome, feedback_source="model")

                report = compare_access(
                    run, fork_manager.get(selected_ids[0]), tasks, repeats=body.repeats
                )
                result = {
                    **_report(report, {t.id: t.task for t in tasks}),
                    "libraries": [{"id": c.id, "name": c.name} for c in selected_configs],
                }
                with lock:
                    job["result"] = result
                    job["status"] = "finished"
            except Exception as exc:  # reported to the page; the libraries are untouched
                with lock:
                    job["status"] = "failed"
                    job["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                if fork_manager is not None:
                    fork_manager.close_all()

        with lock:
            jobs[job_id] = job
            while len(jobs) > MAX_JOBS:
                jobs.popitem(last=False)
            snapshot = dict(job)
        threading.Thread(target=work, name=job_id, daemon=True).start()
        return respond(snapshot)

    @app.get("/api/eval/{job_id}")
    def evaluation(job_id: str) -> JSONResponse:
        with lock:
            job = jobs.get(job_id)
            if job is None:
                raise HTTPException(404, f"no evaluation {job_id}")
            return respond(dict(job))

    def reviews_of(units: list[ExperienceUnit]) -> dict[str, Review]:
        return current_reviews(rt.library.store, units)

    @app.get("/api/quality")
    def quality(project: str | None = None, library_id: str | None = None) -> JSONResponse:
        """What is known about experience quality without running anything, over every
        candidate, deferred, and admitted unit (of ``project``, if given; ``general`` for
        units without one): the stored review scores, the structural diagnostics of the
        admitted ones (without queries, so no unreachable check), and the units with issues,
        each with what is wrong with it."""
        with lock:
            lid, lib, cfg = library_of(library_id)
            units = _in_project(lib.units(status=REVIEWABLE), project)
            reviews = current_reviews(lib.store, units)
            findings = diagnose(
                lib.store,
                lib.embedder,
                retriever_options=lib.retriever_options,
            )
            ids = {u.id for u in units}
            findings = [f for f in findings if f.unit_id in ids]
            issues = find_issues(units, reviews, findings, lib.store.list_usage())
            return respond(
                {
                    "library": _lib_summary(cfg),
                    "reviews": summarize(units, reviews),
                    "criteria": [
                        {"name": n, "component": COMPONENTS[n], "survey": n in SURVEY_QUESTIONS}
                        for n in CRITERIA
                    ],
                    "findings": _findings(lib, findings),
                    "health": health(units, reviews, issues),
                    "issues": [
                        _issue_view(x) | {"library_id": lid, "library_name": cfg.name}
                        for x in issues
                    ],
                }
            )

    last_coherence: dict[str, CoherenceResult] = {}

    @app.post("/api/assess")
    def assess(body: AssessIn) -> JSONResponse:
        """Start an assessment in the background; poll ``/api/assess/{job}``. Reviews are
        given on the library, one unit at a time under the lock, and stored as records. The
        audit against the reference and the diagnostics run on a copy. No unit changes."""
        try:
            reference = QualityReference.model_validate(body.reference)
        except ValidationError as exc:
            raise HTTPException(422, f"invalid reference: {_validation_message(exc)}") from exc
        audit = bool(body.reference) or body.coherence or bool(body.queries)
        with lock:
            target_lid, target_lib, target_cfg = library_of(body.library_id)
            if (body.review != "none" or body.judge) and target_lib.llm is None:
                raise HTTPException(422, "this needs a model; configure one in Settings")
            unknown = sorted(i for i in reference.unit_ids() if target_lib.get(i) is None)
            if unknown:
                raise HTTPException(422, f"invalid reference: no unit {', '.join(unknown)}")
            pool = (
                [u for u in (target_lib.get(i) for i in body.unit_ids) if u is not None]
                if body.unit_ids
                else target_lib.units(status=REVIEWABLE)
            )
            pool.sort(key=lambda u: u.created_at)
            reviewed_now = current_reviews(target_lib.store, pool)
            db = target_cfg.path or ""
        todo = (
            []
            if body.review == "none"
            else [u.id for u in pool if body.review == "all" or u.id not in reviewed_now]
        )
        job_id = new_id("assess")
        job: dict[str, Any] = {
            "id": job_id,
            "status": "running",
            "stage": "review" if todo else "audit",
            "done": 0,
            "total": len(todo),
            "result": None,
            "error": None,
        }

        def progress(stage: str, done: int, total: int) -> None:
            with lock:
                job.update(stage=stage, done=done, total=total)

        def work() -> None:
            cost = Cost()
            review = {"reviewed": 0, "skipped": len(pool) - len(todo), "errors": []}
            audited: dict[str, Any] | None = None
            findings: list[dict[str, Any]] | None = None
            try:
                for n, unit_id in enumerate(todo, 1):
                    with lock:
                        lib_now = rt.manager.get(target_lid)
                        report = lib_now.assess([unit_id], review="all", diagnostics=False)
                    run = report.review_run
                    if run is not None:
                        review["reviewed"] += len(run.reviewed)
                        review["errors"] += run.errors
                    cost = cost + report.cost
                    progress("review", n, len(todo))
                if audit:
                    with lock:
                        copy = rt.manager.get(target_lid).fork()
                        before = last_coherence.get(db)
                    try:
                        report = copy.assess(
                            [],
                            reference=reference if body.reference else None,
                            coherence=body.coherence,
                            judge=body.judge,
                            aces=body.aces,
                            max_groups=body.max_groups if body.judge else None,
                            before_coherence=before,
                            queries=body.queries,
                            progress=progress,
                        )
                        cost = cost + report.cost
                        result = report.audit
                        if result is not None and result.coherence is not None:
                            with lock:
                                last_coherence[db] = result.coherence
                        if result is not None:
                            audited = {
                                **_audit_view(result, copy),
                                "options": {
                                    "judge": body.judge,
                                    "aces": body.aces and body.judge,
                                    "coherence": body.coherence,
                                    "declared_groups": reference.coherence is not None,
                                },
                            }
                        findings = _findings(copy, report.findings)
                    finally:
                        copy.close()
                with lock:
                    job["result"] = {
                        "review": review,
                        "audit": audited,
                        "findings": findings,
                        "queries": len(body.queries),
                        "cost": cost.model_dump(),
                    }
                    job["status"] = "finished"
            except Exception as exc:  # reported to the page; no unit is changed
                with lock:
                    job["status"] = "failed"
                    job["error"] = f"{type(exc).__name__}: {exc}"

        with lock:
            jobs[job_id] = job
            while len(jobs) > MAX_JOBS:
                jobs.popitem(last=False)
            snapshot = dict(job)
        threading.Thread(target=work, name=job_id, daemon=True).start()
        return respond(snapshot)

    @app.get("/api/assess/{job_id}")
    def assess_job(job_id: str) -> JSONResponse:
        with lock:
            job = jobs.get(job_id)
            if job is None or not job_id.startswith("assess"):
                raise HTTPException(404, f"no assessment {job_id}")
            return respond(dict(job))

    register_maintenance_routes(app, rt, lock, tracked, respond)

    class RevalidatedStatic(StaticFiles):
        """Static files the browser must revalidate (a cheap 304), so an upgrade shows at once."""

        def file_response(self, *args: Any, **kwargs: Any) -> Any:
            response = super().file_response(*args, **kwargs)
            response.headers.update(NO_CACHE)
            return response

    app.mount("/static", RevalidatedStatic(directory=STATIC), name="static")
    return app


def _part(report: Callable[..., None], index: int, count: int) -> Callable[[int, int], None]:
    """Formation progress of item ``index`` of ``count``, as steps over all of them."""
    return lambda done, total: report("form", index * total + done, count * total)


def _scrub(message: str, keys: dict[str, str]) -> str:
    """Provider errors may quote the key they were given; keys never go back to the page."""
    for value in keys.values():
        value = value.strip()
        if len(value) >= 4:
            message = message.replace(value, "****")
    return message


# --- views ----------------------------------------------------------------------------------


def _report(report, texts: dict[str, str]) -> dict[str, Any]:
    transitions = report.transitions.model_dump()
    return {
        "success": report.success.model_dump(),
        "transitions": {k: [texts[i] for i in v] for k, v in transitions.items()},
        "runs": [r.model_dump() | {"task": texts[r.task_id]} for r in report.runs],
        "cost_with": report.cost_with.model_dump(),
        "cost_without": report.cost_without.model_dump(),
        "preparation": report.preparation.model_dump(),
    }


def _validation_message(exc: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(p) for p in e['loc']) or 'reference'}: {e['msg']}" for e in exc.errors()
    )[:1000]


def _audit_view(report: IntrinsicQualityReport, library: ExperienceLibrary) -> dict[str, Any]:
    """The report with each result's rates (properties on the models) and the text and status
    of every unit it names, so the page can show what was audited."""
    data = _with_properties(report)
    ids: set[str] = set()
    for key in ("correctness", "evidential_support", "actionability", "applicability"):
        ids.update(data[key])
    if report.coverage:
        ids.update(i for v in report.coverage.verdicts for i in v.covering_unit_ids)
    if report.validity:
        ids.update(v.unit_id for v in report.validity.verdicts)
    if report.coherence:
        ids.update(i for v in report.coherence.verdicts for i in v.unit_ids)
    units = {}
    for uid in sorted(ids):
        u = library.get(uid)
        units[uid] = {"text": u.guidance_text(), "status": u.status} if u else None
    return {"report": data, "units": units}


def _findings(library: ExperienceLibrary, findings: list[Finding]) -> list[dict[str, Any]]:
    """Diagnostic findings with the text of the unit each one is about."""
    texts = {}
    for f in findings:
        if f.unit_id not in texts:
            u = library.get(f.unit_id)
            texts[f.unit_id] = u.guidance_text() if u else ""
    return [
        {"unit_id": f.unit_id, "kind": f.kind, "detail": f.detail, "text": texts[f.unit_id]}
        for f in findings
    ]


def _issue_view(x: UnitIssues) -> dict[str, Any]:
    """A unit with issues: enough of the unit to recognize it, its review, and each issue."""
    u = x.unit
    return {
        "id": u.id,
        "title": u.title,
        "status": u.status,
        "project": u.project,
        "text": u.guidance_text(),
        "when": u.conditions.when,
        "reliability": u.reliability.mean,
        "observations": u.reliability.observations,
        "severity": x.severity,
        "score": x.review.score if x.review else None,
        "feedback": x.review.feedback if x.review else "",
        "issues": [
            {
                "kind": i.kind,
                "severity": i.severity,
                "detail": i.detail,
                "criterion": i.criterion,
                "count": i.count,
            }
            for i in x.issues
        ],
    }


def _with_properties(value: Any) -> Any:
    """A model as JSON with its computed properties (rates, P/R/F1) alongside its fields."""
    if isinstance(value, BaseModel):
        data = {name: _with_properties(getattr(value, name)) for name in type(value).model_fields}
        for cls in type(value).__mro__:
            if cls is BaseModel:
                break
            for name, attr in vars(cls).items():
                if isinstance(attr, property):
                    data[name] = getattr(value, name)
        return data
    if isinstance(value, dict):
        return {k: _with_properties(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_with_properties(v) for v in value]
    return value


def _common_family(units: list[ExperienceUnit]) -> str | None:
    """The task family most supplied units share, if at least half of them do."""
    counts: dict[str, int] = {}
    for u in units:
        if u.task_family:
            counts[u.task_family] = counts.get(u.task_family, 0) + 1
    if not counts:
        return None
    family, n = max(counts.items(), key=lambda kv: (kv[1], kv[0]))
    return family if 2 * n >= len(units) else None


def _finite(value: Any) -> Any:
    """JSON has no infinity or NaN: a standard error over fewer than two pairs is unknown."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_finite(v) for v in value]
    return value


def _with_contrast(feedback: str, comparison: dict[str, Any] | None, side: str) -> str:
    """A side's feedback for its trajectory: the verdict's reason, then how the answer fared
    against the other one, which is what lets a lesson credit the difference between them."""
    own = (feedback or "").strip()
    if not comparison:
        return own
    result = Contrast.model_validate(comparison)
    if result.better == "tie":
        versus = "Judged about as good as the other answer"
    elif result.better == side:
        versus = "Judged better than the other answer"
    else:
        versus = "Judged worse than the other answer"
    why = result.reason.strip()
    return " ".join(x for x in (own, f"{versus}{': ' + why if why else '.'}") if x)


def _answer_of(data: dict[str, Any]) -> Answer:
    return Answer(
        output=data.get("output") or "",
        seconds=data.get("seconds") or 0.0,
        cost=Cost.model_validate(data.get("cost") or {}),
        error=data.get("error"),
    )


def _project_scope(project: str | None) -> list[str | None] | None:
    """The store's ``projects`` filter for a page's ``project``: all units without it,
    ``general`` for those of no project, else one's."""
    if not project:
        return None
    return [None] if project == "general" else [project]


def _in_project(units: list[ExperienceUnit], project: str | None) -> list[ExperienceUnit]:
    """All units without ``project``; ``general`` for those of no project; else one's."""
    if not project:
        return units
    wanted = None if project == "general" else project
    return [u for u in units if u.project == wanted]


def _session_header(sess: Session) -> dict[str, Any]:
    return {
        "id": sess.id,
        "project": sess.project,
        "libraries": list(sess.libraries),
        "title": sess.title,
        "turns": len(sess.turns),
        "created_at": sess.created_at.isoformat(),
        "updated_at": sess.updated_at.isoformat(),
    }


def _turn_view(turn: dict[str, Any]) -> dict[str, Any]:
    """A stored turn as the page shows it again: what the user saw, not the bookkeeping."""
    return {
        k: turn.get(k)
        for k in ("id", "task", "data", "judgements", "learned", "comparison")
    }


def _answer(answer: Answer) -> dict[str, Any]:
    return {
        "output": answer.output,
        "error": answer.error,
        "seconds": answer.seconds,
        "cost": answer.cost.model_dump(),
    }


def _lookup_of(data: dict[str, Any] | None) -> Lookup | None:
    if not data:
        return None
    return Lookup(
        query=data.get("query") or "",
        results=[SearchResult.model_validate(r) for r in (data.get("results") or [])],
        seconds=data.get("seconds") or 0.0,
        cost=Cost.model_validate(data.get("cost") or {}),
        error=data.get("error"),
    )


def _lookup(lookup: Lookup, provider: str | None) -> dict[str, Any]:
    return {
        "provider": provider,
        "query": lookup.query,
        "results": [r.model_dump() for r in lookup.results],
        "seconds": lookup.seconds,
        "cost": lookup.cost.model_dump(),
        "error": lookup.error,
    }


def _summary(u: ExperienceUnit, review: Review | None = None) -> dict[str, Any]:
    """A unit for lists, with its current review if the caller looked it up."""
    return {
        "id": u.id,
        "title": u.title,
        "form": u.form,
        "status": u.status,
        "origin": u.origin,
        "text": u.guidance_text(),
        "when": u.conditions.when,
        "conditions": [c.model_dump() for c in u.conditions.items],
        "task_family": u.task_family,
        "domain": u.domain,
        "task": u.task,
        "project": u.project,
        "reliability": u.reliability.mean,
        "check_level": u.reliability.check_level,
        "flags": u.flags,
        "version": u.version,
        "formed_by": u.formed_by,
        "source": u.source,
        "source_time": u.source_time,
        "review": review.model_dump(mode="json") if review else None,
        "updated_at": u.updated_at.isoformat(),
    }


def _source_kind(u: UnitFacets) -> str:
    src = u.source or ""
    if src.startswith(("skill:", "skills:")):
        return "skill"
    if src.startswith("doc:"):
        return "document"
    if u.evidence_trajectories or u.precedent_trajectory:
        return "trajectory"
    return "other"


def _experience_overview(
    units: list[UnitFacets],
    events: list,
    trajectory_tags: dict[str, list[str]],
    project_names: dict[str, str],
) -> dict[str, Any]:
    total = len(units)

    def count_attr(
        subset: list[UnitFacets], key: Callable[[UnitFacets], Any]
    ) -> dict[str, int]:
        counts: dict[str, int] = {}
        for u in subset:
            val = key(u)
            values = val if isinstance(val, list | tuple) else [val]
            for v in values:
                if v is not None:
                    counts[str(v)] = counts.get(str(v), 0) + 1
        return counts

    def usage_of(subset: list[UnitFacets]) -> dict[str, Any]:
        ids = {u.id for u in subset}
        supplied = applied = success = 0
        if ids:
            for event in events:
                supplied += sum(1 for uid in event.supplied if uid in ids)
                app_hits = sum(1 for uid in (event.applied or []) if uid in ids)
                applied += app_hits
                if event.outcome == "success":
                    success += app_hits
        return {
            "supplied": supplied,
            "applied": applied,
            "success": success,
            "success_rate": success / applied if applied else None,
        }

    def bucket_summary(subset: list[UnitFacets]) -> dict[str, Any]:
        n = len(subset)
        rev = [u.review for u in subset if u.review is not None]
        return {
            "units": n,
            "share": n / total if total else 0.0,
            "reliability": sum(u.reliability for u in subset) / n if n else None,
            "reviewed": len(rev),
            "review": sum(rev) / len(rev) if rev else None,
            "by_form": count_attr(subset, lambda u: u.form),
            "by_type": count_attr(subset, lambda u: list(u.types)),
            "by_origin": count_attr(subset, lambda u: u.origin),
            "by_source_kind": count_attr(subset, _source_kind),
            "usage": usage_of(subset),
        }

    admitted_units = [u for u in units if u.status == "admitted"]
    candidate_units = [u for u in units if u.status == "candidate"]
    reviewable_units = [u for u in units if u.status in REVIEWABLE]
    all_reviewed = [u.review for u in reviewable_units if u.review is not None]

    by_status: dict[str, int] = {}
    for status_name in ("admitted", "candidate", "deferred", "rejected", "retired"):
        c = sum(1 for u in units if u.status == status_name)
        if c:
            by_status[status_name] = c

    family_buckets: dict[str | None, list[UnitFacets]] = {}
    project_buckets: dict[str | None, list[UnitFacets]] = {}
    for u in units:
        family_buckets.setdefault(u.task_family or None, []).append(u)
        project_buckets.setdefault(u.project or None, []).append(u)

    def group_rows(
        buckets: dict[str | None, list[UnitFacets]],
        label_fn: Callable[[str | None], dict[str, Any]],
    ) -> list[dict[str, Any]]:
        rows = []
        for key, items in buckets.items():
            adm = sum(1 for u in items if u.status == "admitted")
            cand = sum(1 for u in items if u.status == "candidate")
            rows.append(
                {
                    **label_fn(key),
                    "total": len(items),
                    "admitted": adm,
                    "candidate": cand,
                    "other": len(items) - adm - cand,
                    "share": len(items) / total if total else 0.0,
                    "reliability": sum(u.reliability for u in items) / len(items),
                }
            )
        rows.sort(key=lambda r: (-r["total"], (r.get("family") or r.get("name") or "")))
        return rows

    by_family = group_rows(family_buckets, lambda k: {"family": k})
    by_project = group_rows(
        project_buckets,
        lambda k: {"project": k, "name": project_names.get(k, k) if k else None},
    )

    document_count = sum(1 for tags in trajectory_tags.values() if DOCUMENT_TAG in tags)
    episode_count = len(trajectory_tags) - document_count
    distinct_families = len({u.task_family for u in units if u.task_family})
    distinct_projects = len({u.project for u in units if u.project})

    return {
        "overview": {
            "total": total,
            "admitted": len(admitted_units),
            "candidate": len(candidate_units),
            "deferred": by_status.get("deferred", 0),
            "rejected": by_status.get("rejected", 0),
            "retired": by_status.get("retired", 0),
            "by_status": by_status,
            "by_form": count_attr(units, lambda u: u.form),
            "by_type": count_attr(units, lambda u: list(u.types)),
            "by_origin": count_attr(units, lambda u: u.origin),
            "by_source_kind": count_attr(units, _source_kind),
            "families": distinct_families,
            "projects": distinct_projects,
            "trajectories": episode_count,
            "documents": document_count,
            "reliability": sum(u.reliability for u in units) / total if total else None,
            "reviewable": len(reviewable_units),
            "reviewed": len(all_reviewed),
            "review": (
                sum(all_reviewed) / len(all_reviewed) if all_reviewed else None
            ),
            "usage": usage_of(units),
        },
        "admitted": bucket_summary(admitted_units),
        "candidate": bucket_summary(candidate_units),
        "by_family": by_family,
        "by_project": by_project,
    }


def _trace(
    library: ExperienceLibrary,
    inspection: Inspection,
    context: Context,
    *,
    staged: bool,
    analysis_cost: Cost,
    consult_cost: Cost | None,
    fed: FederatedInspection | None = None,
    manager: LibraryManager | None = None,
) -> dict[str, Any]:
    """One consultation step by step, for the turn's trace: the query, every retrieved
    candidate, what selection did with each and why, and what adaptation delivered. The
    prompt text and the answer step are added by the caller."""
    query, selection, guidance = inspection.query, inspection.selection, inspection.guidance
    selector = Selector(library.store, **library.selector_options)
    chosen = {s.unit.id: s for s in selection.items}
    excluded = dict(selection.excluded)
    delivered = {i.unit_id: i for i in guidance.items}
    unit_libs = fed.unit_libraries if fed else {}
    consulted_libs = [{"id": c.id, "name": c.name} for c in fed.libraries] if fed else []

    def unit_row(
        unit: ExperienceUnit,
        lib_id: str | None = None,
        lib_name: str | None = None,
    ) -> dict[str, Any]:
        if lib_id is None and unit.id in unit_libs:
            lib_id, lib_name = unit_libs[unit.id]
        return {
            "unit_id": unit.id,
            "library_id": lib_id,
            "library_name": lib_name,
            "title": unit.title,
            "form": unit.form,
            "scope": scope_of(unit, context.project),
            "reliability": unit.reliability.mean,
        }

    def title_for(uid: str) -> str:
        owner = unit_libs.get(uid)
        if owner and manager is not None:
            return _title_of(manager.get(owner[0]), uid)
        return _title_of(library, uid)

    candidates = []
    for c in inspection.candidates:
        uid = c.unit.id
        outcome = "selected" if uid in chosen else "excluded" if uid in excluded else "not_reached"
        candidates.append(
            {
                **unit_row(c.unit, c.library_id, c.library_name),
                "score": c.score,
                "relevance": c.relevance,
                "source": c.source,
                "outcome": outcome,
                "reason": excluded.get(uid),
            }
        )
    selected = []
    for s in selection.items:
        item = delivered.get(s.unit.id)
        selected.append(
            {
                **unit_row(s.unit, s.library_id, s.library_name),
                "score": s.score,
                "utility": s.utility,
                "source": s.source,
                "checks": [
                    {"condition": ch.condition.describe(), "status": ch.status,
                     "essential": ch.condition.essential}
                    for ch in s.checks
                ],
                "condensed": s.condensed,
                "judged": s.adapted is not None,
                "chars": len(item.text) if item else len(s.text or s.unit.guidance_text()),
            }
        )
    return {
        "trigger": "manual",
        "analysis": {
            "staged": staged,
            "points": list(query.points),
            "cost": analysis_cost.model_dump() if staged else None,
        },
        "query": {
            "task": query.task,
            "points": list(query.points),
            "project": context.project,
            "libraries": consulted_libs,
            "text": query.text(),
        },
        "retrieval": {
            "searches": selection.searches,
            "count": len(inspection.candidates),
            "candidates": candidates,
        },
        "selection": {
            "decision": selection.decision,
            "reason": selection.reason,
            "explored": selection.explored,
            "judge": selector.judge is not None,
            "weights": list(selector.weights),
            "max_units": selector.max_units,
            "max_chars": selector.max_chars,
            "selected": selected,
            "excluded": [
                {
                    "unit_id": uid,
                    "library_id": unit_libs.get(uid, (None, None))[0],
                    "library_name": unit_libs.get(uid, (None, None))[1],
                    "reason": reason,
                    "title": title_for(uid),
                }
                for uid, reason in selection.excluded
            ],
            "conflicts": [list(c) for c in selection.conflicts],
        },
        "adaptation": {
            "adapter": guidance.adapter,
            "decision": guidance.decision,
            "reason": guidance.reason,
            "strategy": guidance.strategy.model_dump(mode="json") if guidance.strategy else None,
            "items": [
                {
                    "unit_id": i.unit_id,
                    "library_id": i.library_id,
                    "library_name": i.library_name,
                    "adapted": i.adapted,
                    "condensed": i.condensed,
                    "repeated": i.repeated,
                    "chars": len(i.text),
                }
                for i in guidance.items
            ],
            "chars": sum(len(i.text) for i in guidance.items)
            + (len(guidance.strategy.render()) if guidance.strategy else 0),
        },
        "prompt": {"chars": len(guidance.render())},
        "cost": consult_cost.model_dump() if consult_cost else None,
    }


def _title_of(library: ExperienceLibrary, unit_id: str) -> str:
    unit = library.get(unit_id)
    return unit.title if unit else unit_id


def _guidance(g: SituatedGuidance) -> dict[str, Any]:
    return {
        "decision": g.decision,
        "adapter": g.adapter,
        "reason": g.reason,
        "strategy": g.strategy.model_dump(mode="json") if g.strategy else None,
        "rendered": g.render(),
        "items": [i.model_dump(mode="json") for i in g.items],
    }


def _plan(plan: MaintenancePlan) -> dict[str, Any]:
    return {
        "applied": plan.applied,
        "summary": plan.summary(),
        "decisions": [
            {
                "operation": d.operation,
                "unit_id": d.unit_id,
                "target_id": d.target_id,
                "check_level": d.check_level,
                "reason": d.reason,
            }
            for d in plan.decisions
        ],
        "notes": plan.notes,
        "cost": plan.cost.model_dump(),
    }


def _text_of(library: ExperienceLibrary, unit_id: str) -> str:
    unit = library.get(unit_id)
    return unit.guidance_text() if unit else ""


def _evidence(library: ExperienceLibrary, ref) -> dict[str, Any]:
    trajectory = library.store.get_trajectory(ref.trajectory_id)
    return {
        **ref.model_dump(mode="json"),
        "task": trajectory.task if trajectory else None,
        "outcome": trajectory.outcome if trajectory else None,
        "document": document_info(trajectory) if trajectory else None,
        "steps": [s.model_dump(mode="json") for s in trajectory.steps] if trajectory else [],
    }


_UNFORMABLE_TAGS = (DOCUMENT_TAG, "invalidated")
"""Readings (documents, skills) and invalidated runs are not episodes to form."""


def _formable(trajectory: Trajectory) -> bool:
    return not any(tag in trajectory.tags for tag in _UNFORMABLE_TAGS)


def _parse_trajectory(body: TrajectoryIn) -> Trajectory:
    data = json.loads(body.content)
    if body.format == "trajectory":
        trajectory = Trajectory.model_validate(data)
    else:
        messages = data["messages"] if isinstance(data, dict) and "messages" in data else data
        convert = from_openai_messages if body.format == "openai" else from_anthropic_messages
        trajectory = convert(messages, task=body.task, outcome=body.outcome)
    updates: dict[str, Any] = {}
    if body.task:
        updates["task"] = body.task
    if body.outcome != "unknown":
        updates["outcome"] = body.outcome
    if body.task_family:
        updates["task_family"] = body.task_family
    if body.project:
        updates["project"] = body.project
    if body.feedback.strip():
        updates["feedback"] = [
            *trajectory.feedback,
            Feedback(source="human", text=body.feedback.strip()),
        ]
    return trajectory.model_copy(update=updates) if updates else trajectory
