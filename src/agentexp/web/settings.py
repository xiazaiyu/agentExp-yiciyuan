"""Settings of the web UI: which model answers, judges, and forms experience, which embedder
indexes it, which web search serves comparisons, and which library file is open.

They live in ``settings.yaml`` in the working directory (or the file named by ``--config`` or
``AGENTEXP_SETTINGS``). The web UI reads that file at start-up, and saving on the Settings page
rewrites it, so the next ``agentexp ui`` opens the same library with the same model. Settings
are saved without secrets. API keys entered on the page are saved, on *Save and apply*, to the
``.env`` file beside the settings file, which ``agentexp ui`` reads at start-up; they are never
sent back to the browser."""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from agentexp.integrations.mcp_server import ExperienceTools
from agentexp.library import ExperienceLibrary
from agentexp.llm.base import LEXICAL, LLM, embedder_name
from agentexp.llm.deepseek import DEEPSEEK_BASE_URL, DEFAULT_DEEPSEEK_MODEL
from agentexp.llm.glm import DEFAULT_GLM_MODEL, GLM_CODING_BASE_URL
from agentexp.llm.specs import AUTO
from agentexp.multi import LibraryConfig, LibraryManager, LibraryOpener, new_library_id
from agentexp.search import SearchError, WebSearch, search_from_spec
from agentexp.utilization import ADAPTER_NAMES, adapter_from_name
from agentexp.web.agent import AnswerAgent

CONFIG_ENV = "AGENTEXP_SETTINGS"
CONFIG_FILE = "settings.yaml"  # in the working directory, unless a path is given
ENV_FILE = ".env"  # beside the settings file; holds the API keys
LEGACY_CONFIG = Path.home() / ".agentexp" / "ui.json"  # read once if no settings.yaml exists
DEFAULT_LIBRARY_DIR = "library"
DEFAULT_DB = f"{DEFAULT_LIBRARY_DIR}/agentexp.db"
_HEADER = """\
# AgentExp settings, read by `agentexp ui` and the web UI's Settings page.
# Saving on the page rewrites this file. API keys are never stored here: set them in the
# environment (for example ZHIPUAI_API_KEY) or enter them on the page, which saves them to
# the .env file beside this one.
"""
MAX_RECENT = 6

# Provider -> the environment variable its API key is read from (None: no key needed).
LLM_KEYS: dict[str, str | None] = {
    "deepseek": "DEEPSEEK_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "glm": "ZHIPUAI_API_KEY",
    "openai": "OPENAI_API_KEY",
}
EMBEDDER_KEYS: dict[str, str | None] = {
    "auto": None,  # resolved per library (``resolve_embedder_spec``); its pick's key is checked
    "bm25": None,
    "aliyun": "DASHSCOPE_API_KEY",
    "zhipu": "ZHIPUAI_API_KEY",
    "openai": "OPENAI_API_KEY",
    "st": None,
}
SEARCH_KEYS: dict[str, str | None] = {
    "tavily": "TAVILY_API_KEY",
}
MAX_SEARCH_RESULTS = 10
MAX_READ_UNITS = 100
MAX_READ_CALLS = 200
DEFAULT_LLM_CONCURRENCY = 4
MAX_LLM_CONCURRENCY = 32
# Provider -> the model and base URL the Settings page fills in for it. Left empty, a field
# still means the provider's own default.
LLM_DEFAULTS: dict[str, dict[str, str]] = {
    "glm": {"model": DEFAULT_GLM_MODEL, "base_url": GLM_CODING_BASE_URL},
    "deepseek": {"model": DEFAULT_DEEPSEEK_MODEL, "base_url": DEEPSEEK_BASE_URL},
}
_ALTERNATIVE_KEYS = {
    "ZHIPUAI_API_KEY": ("GLM_API_KEY", "ZAI_API_KEY"),
    "DASHSCOPE_API_KEY": ("ALIYUN_API_KEY",),
}


class SettingsError(ValueError):
    """Settings that cannot be applied; ``code`` tells the page what to offer."""

    def __init__(self, message: str, code: str = "invalid") -> None:
        super().__init__(message)
        self.code = code


class UISettings(BaseModel):
    library_dir: str = DEFAULT_LIBRARY_DIR
    """Default directory for experience library ``.db`` files; all ``.db`` files inside are
    automatically loaded as candidate libraries by the web UI."""
    db: str = DEFAULT_DB
    llm_provider: str = "glm"  # GLM-5.4 on the Zhipu (BigModel) Coding Plan endpoint
    llm_model: str = ""
    """Not given: the provider's model from ``LLM_DEFAULTS`` (GLM-5.4 for ``glm``)."""
    llm_base_url: str = ""
    """Not given: the provider's base URL from ``LLM_DEFAULTS`` (the Coding Plan endpoint)."""
    llm_max_concurrency: int = Field(
        default=DEFAULT_LLM_CONCURRENCY, ge=1, le=MAX_LLM_CONCURRENCY
    )
    """Maximum concurrent LLM requests for batch operations (e.g. batch document learning)."""
    embedder_provider: str = AUTO
    """``auto``: the embedder the library was indexed with, or for a new library the first one
    whose API key is set, else ``bm25`` (``resolve_embedder_spec``). ``bm25``: no embedder,
    lexical search only. Settings saved before ``hash`` was removed are read as ``bm25``."""
    embedder_model: str = ""
    embedder_base_url: str = ""
    judge_support: bool = False
    """Admission asks the model whether the cited segments support each candidate."""
    judge_selection: bool = True
    """The model decides which retrieved experience fits a request, and restates it. On by
    default: it is the only check that reads a unit's prose conditions against the request and
    may supply nothing, and similarity alone keeps supplying units on the right topic in the
    wrong setting (experiments/nlp_frontier)."""
    adapter: str = "strategy_synthesis"
    """How selected experience is adapted for the current decision (``strategy_synthesis`` by
    default, or ``direct``, ``contextual_grounding``, ``guidance_specialization``,
    ``procedural_reconfiguration``)."""
    search_provider: str = "tavily"
    """Web search provider used on every session comparison (default: ``tavily``)."""
    search_max_results: int = Field(default=5, ge=1, le=MAX_SEARCH_RESULTS)
    reading_max_units: int = Field(default=12, ge=1, le=MAX_READ_UNITS)
    """At most this many candidates learned from one document or skill."""
    reading_max_windows: int = Field(default=20, ge=1, le=MAX_READ_CALLS)
    """At most this many model calls to read one; a longer document is refused."""
    recent: list[str] = Field(default_factory=list)
    """Library files opened before, most recent first."""
    libraries: list[LibraryConfig] = Field(default_factory=list)
    """Registered experience libraries (each a physical SQLite file)."""
    default_library: str = "default"
    """Id of the primary/default library in ``libraries`` (holds projects and sessions)."""

    @field_validator("search_provider", mode="before")
    @classmethod
    def _default_search(cls, value: str | None) -> str:
        text = ("" if value is None else str(value)).strip()
        return "tavily" if not text or text.lower() == "none" else text

    @field_validator("adapter", mode="before")
    @classmethod
    def _valid_adapter(cls, value: str | None) -> str:
        name = ("" if value is None else str(value)).strip().lower() or "strategy_synthesis"
        if name not in ADAPTER_NAMES:
            raise ValueError(
                f"unknown adapter {name!r}; expected one of {', '.join(ADAPTER_NAMES)}"
            )
        return name

    @field_validator("embedder_provider", mode="before")
    @classmethod
    def _without_hash(cls, value: str) -> str:
        return LEXICAL if not value or value == "hash" else value

    @model_validator(mode="after")
    def _provider_defaults(self) -> UISettings:
        defaults = LLM_DEFAULTS.get(self.llm_provider, {})
        if "llm_model" not in self.model_fields_set:
            self.llm_model = defaults.get("model", "")
        if "llm_base_url" not in self.model_fields_set:
            self.llm_base_url = defaults.get("base_url", "")
        self._sync_libraries()
        return self

    @field_validator("library_dir", mode="before")
    @classmethod
    def _clean_library_dir(cls, value: str | None) -> str:
        if value is None:
            return DEFAULT_LIBRARY_DIR
        return str(value).strip()

    def _default_db_path(self) -> str:
        folder = self.library_dir.strip().rstrip("/\\")
        return f"{folder}/agentexp.db" if folder else "agentexp.db"

    def _sync_libraries(self) -> None:
        db = self.db.strip() or self._default_db_path()
        if not self.libraries:
            name = _library_label(db)
            lid = self.default_library or "default"
            self.libraries = [LibraryConfig(id=lid, name=name, path=db)]
            self.default_library = lid
            return
        by_id = {c.id: c for c in self.libraries}
        if self.default_library not in by_id:
            self.default_library = self.libraries[0].id
        default_cfg = by_id[self.default_library]
        if "db" in self.model_fields_set and db != default_cfg.path:
            # Explicit db override (CLI --db or Settings db field): match or update default.
            matched = next((c for c in self.libraries if c.path == db), None)
            if matched is not None:
                self.default_library = matched.id
            else:
                self.libraries = [
                    c.model_copy(update={"path": db}) if c.id == self.default_library else c
                    for c in self.libraries
                ]
        else:
            self.db = default_cfg.path

    @property
    def llm_spec(self) -> str:
        return _spec(self.llm_provider, self.llm_model, self.llm_base_url)

    @property
    def embedder_spec(self) -> str:
        if self.embedder_provider == AUTO:  # a model or URL belongs to the provider it picks
            return AUTO
        return _spec(self.embedder_provider, self.embedder_model, self.embedder_base_url)

    @classmethod
    def from_specs(cls, db: str, llm: str, embedder: str = AUTO, **kw: Any) -> UISettings:
        lp, lm, lu = _parse(llm)
        ep, em, eu = _parse(embedder)
        return cls(
            db=db,
            llm_provider=lp,
            llm_model=lm,
            llm_base_url=lu,
            embedder_provider=ep,
            embedder_model=em,
            embedder_base_url=eu,
            **kw,
        )

    @classmethod
    def describe(cls, library: ExperienceLibrary, llm: LLM, provider: str | None) -> UISettings:
        """Best-effort settings for a library and model made elsewhere (embedding the app)."""
        model = getattr(llm, "model", None)
        policy = getattr(library, "policy", None)
        return cls(
            library_dir="",
            db=str(getattr(library.store, "path", "") or ""),
            llm_provider=provider or getattr(llm, "name", "") or "",
            llm_model=model if isinstance(model, str) else "",
            embedder_provider=embedder_name(library.embedder).split(":", 1)[0],
            judge_support=bool(getattr(policy, "judge_support", False)),
            judge_selection=library.selector_options.get("judge") is not None,
            adapter=(
                getattr(library.adapter, "name", "direct")
                if getattr(library.adapter, "name", "direct") in ADAPTER_NAMES
                else "direct"
            ),
        )

    def opened(self) -> UISettings:
        """The same settings with ``db`` first among the recent libraries."""
        recent = [self.db, *(r for r in self.recent if r != self.db)][:MAX_RECENT]
        return self.model_copy(update={"recent": recent})

    def with_db_selected(self, db: str) -> UISettings:
        """Return settings with ``db`` as the active default library (registering it if new)."""
        clean = db.strip() or self._default_db_path()
        for cfg in self.libraries:
            if cfg.path == clean:
                return self.model_copy(update={"db": clean, "default_library": cfg.id})
        existing_ids = {c.id for c in self.libraries}
        existing_names = {c.name for c in self.libraries}
        base_name = _library_label(clean)
        name = base_name
        idx = 2
        while name in existing_names:
            name = f"{base_name} ({idx})"
            idx += 1
        lid = new_library_id(name, existing_ids)
        new_cfg = LibraryConfig(id=lid, name=name, path=clean)
        return self.model_copy(
            update={
                "db": clean,
                "default_library": lid,
                "libraries": [*self.libraries, new_cfg],
            }
        )


def _library_label(db: str) -> str:
    if not db or db == ":memory:":
        return "Default"
    stem = Path(db).stem.strip()
    return stem or "Default"


def _spec(provider: str, model: str, base_url: str) -> str:
    spec = provider.strip()
    if model.strip():
        spec += f":{model.strip()}"
    if base_url.strip():
        spec += f"{'' if model.strip() else ':'}@{base_url.strip()}"
    return spec


def _parse(spec: str) -> tuple[str, str, str]:
    provider, _, rest = spec.partition(":")
    model, _, base_url = rest.partition("@")
    return provider, model, base_url


# --- persistence --------------------------------------------------------------------------


def config_path(path: str | Path | None = None) -> Path:
    """The settings file: ``path``, else ``AGENTEXP_SETTINGS``, else ``settings.yaml`` here."""
    if path:
        return Path(path)
    env = os.environ.get(CONFIG_ENV) or os.environ.get("AGENTEXP_UI_CONFIG")
    return Path(env) if env else Path.cwd() / CONFIG_FILE


def to_document(settings: UISettings) -> dict[str, Any]:
    """The YAML layout: the library file, then the model and embedder each with its fields."""
    return {
        "library_dir": settings.library_dir,
        "db": settings.db,
        "llm": {
            "provider": settings.llm_provider,
            "model": settings.llm_model,
            "base_url": settings.llm_base_url,
            "max_concurrency": settings.llm_max_concurrency,
        },
        "embedder": {
            "provider": settings.embedder_provider,
            "model": settings.embedder_model,
            "base_url": settings.embedder_base_url,
        },
        "judge_support": settings.judge_support,
        "judge_selection": settings.judge_selection,
        "adapter": settings.adapter,
        "search": {
            "provider": settings.search_provider,
            "max_results": settings.search_max_results,
        },
        "reading": {
            "max_units": settings.reading_max_units,
            "max_windows": settings.reading_max_windows,
        },
        "recent": list(settings.recent),
        "default_library": settings.default_library,
        "libraries": [c.model_dump() for c in settings.libraries],
    }


def from_document(doc: Any) -> UISettings:
    """Settings from a YAML document. Fields left out keep their defaults; a document that
    does not fit the layout raises ``ValueError``."""
    if not isinstance(doc, dict):
        raise ValueError("settings.yaml must hold a mapping of settings")
    llm = doc.get("llm") or {}
    embedder = doc.get("embedder") or {}
    search = doc.get("search") or {}
    reading = doc.get("reading") or {}
    if not all(isinstance(part, dict) for part in (llm, embedder, search, reading)):
        raise ValueError("llm, embedder, search, and reading must be mappings")
    pairs = {
        "library_dir": doc.get("library_dir"),
        "db": doc.get("db"),
        "llm_provider": llm.get("provider"),
        "llm_model": llm.get("model"),
        "llm_base_url": llm.get("base_url"),
        "llm_max_concurrency": llm.get("max_concurrency"),
        "embedder_provider": embedder.get("provider"),
        "embedder_model": embedder.get("model"),
        "embedder_base_url": embedder.get("base_url"),
        "judge_support": doc.get("judge_support"),
        "judge_selection": doc.get("judge_selection"),
        "adapter": doc.get("adapter"),
        "search_provider": search.get("provider"),
        "search_max_results": search.get("max_results"),
        "reading_max_units": reading.get("max_units"),
        "reading_max_windows": reading.get("max_windows"),
        "recent": doc.get("recent"),
        "default_library": doc.get("default_library"),
        "libraries": doc.get("libraries"),
    }
    return UISettings.model_validate({k: v for k, v in pairs.items() if v is not None})


def load_settings(path: str | Path | None = None) -> UISettings | None:
    """The saved settings, or None when there are none or the file cannot be read. With no
    explicit path and no ``settings.yaml`` yet, a ``ui.json`` saved by an earlier version is
    read once; the next save writes ``settings.yaml``."""
    file = config_path(path)
    legacy = path is None and not os.environ.get(CONFIG_ENV) and not file.exists()
    try:
        if legacy and LEGACY_CONFIG.exists():
            return UISettings.model_validate(
                json.loads(LEGACY_CONFIG.read_text(encoding="utf-8"))
            )
        return from_document(yaml.safe_load(file.read_text(encoding="utf-8")))
    except FileNotFoundError:
        return None
    except (OSError, ValueError, yaml.YAMLError):
        return None  # an unreadable file must not stop the UI from starting


def save_settings(settings: UISettings, path: str | Path | None = None) -> Path:
    """Write the settings as YAML, without secrets, replacing the file in one step."""
    file = config_path(path)
    file.parent.mkdir(parents=True, exist_ok=True)
    text = _HEADER + yaml.safe_dump(
        to_document(settings), sort_keys=False, allow_unicode=True, default_flow_style=False
    )
    tmp = file.with_name(file.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(file)
    return file


# --- keys ---------------------------------------------------------------------------------


def key_status() -> dict[str, bool]:
    """Which API key variables are set in this process; never their values."""
    names = {k for k in (*LLM_KEYS.values(), *EMBEDDER_KEYS.values(), *SEARCH_KEYS.values()) if k}
    return {
        name: any(os.environ.get(n) for n in (name, *_ALTERNATIVE_KEYS.get(name, ())))
        for name in sorted(names)
    }


def _checked(keys: dict[str, str]) -> dict[str, str]:
    """The non-empty entered keys. Unknown variable names are refused, so the page cannot set
    arbitrary environment variables; so are values that would break out of a ``.env`` line."""
    allowed = set(key_status())
    entered = {}
    for name, value in keys.items():
        if name not in allowed:
            raise SettingsError(f"not an API key variable: {name}")
        value = value.strip()
        if "\n" in value or "\r" in value:
            raise SettingsError(f"{name}: an API key is a single line")
        if value:
            entered[name] = value
    return entered


def apply_keys(keys: dict[str, str]) -> None:
    """Set entered API keys in this process."""
    os.environ.update(_checked(keys))


# --- the .env file ------------------------------------------------------------------------

_ASSIGNMENT = re.compile(r"^\s*(?:export\s+)?([A-Za-z_]\w*)\s*=(.*)$")
_BARE = re.compile(r"[\w.:/+=@-]+")


def env_path(config: str | Path | None = None) -> Path:
    """The ``.env`` file beside the settings file."""
    return config_path(config).parent / ENV_FILE


def _unquoted(text: str) -> str:
    text = text.strip()
    if text[:1] == "'":
        return text[1:].partition("'")[0]
    if text[:1] == '"':
        quoted = re.match(r'"((?:\\.|[^"\\])*)"', text)
        return re.sub(r"\\(.)", r"\1", quoted.group(1)) if quoted else text[1:]
    return re.split(r"\s+#", text)[0].strip()


def _quoted(value: str) -> str:
    if _BARE.fullmatch(value):
        return value
    if "'" not in value:
        return f"'{value}'"
    escaped = re.sub(r'([\\"$`])', r"\\\1", value)
    return f'"{escaped}"'


def load_keys(path: str | Path) -> list[str]:
    """Set the API keys the ``.env`` file at ``path`` holds and the environment lacks; a
    variable already set wins. Only API key variables are read. Returns the names set. A
    missing or unreadable file sets nothing."""
    try:
        lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeDecodeError):
        return []
    names = set(key_status())
    names.update(other for others in _ALTERNATIVE_KEYS.values() for other in others)
    found = {}
    for line in lines:
        match = _ASSIGNMENT.match(line)
        if match and match.group(1) in names:
            found[match.group(1)] = _unquoted(match.group(2))  # the last assignment holds
    loaded = [name for name, value in found.items() if value and not os.environ.get(name)]
    os.environ.update({name: found[name] for name in loaded})
    return loaded


def save_keys(keys: dict[str, str], path: str | Path) -> Path | None:
    """Write the entered keys into the ``.env`` file at ``path``, replacing their assignments
    and keeping every other line. A new file is readable by its owner only. Returns None,
    writing nothing, when no key was entered."""
    entered = _checked(keys)
    if not entered:
        return None
    file = Path(path).resolve()  # a linked .env stays a link
    try:
        text = file.read_bytes().decode("utf-8")
        mode = file.stat().st_mode & 0o777
    except FileNotFoundError:
        text, mode = "", 0o600
    newline = "\r\n" if "\r\n" in text else "\n"
    lines, written = [], set()
    for line in text.splitlines():
        match = _ASSIGNMENT.match(line)
        name = match.group(1) if match else None
        if name in entered:
            prefix = "export " if line.lstrip().startswith("export ") else ""
            line = f"{prefix}{name}={_quoted(entered[name])}"
            written.add(name)
        lines.append(line)
    lines += [f"{name}={_quoted(v)}" for name, v in entered.items() if name not in written]
    file.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp = tempfile.mkstemp(prefix=".env.", suffix=".tmp", dir=file.parent)
    try:
        with os.fdopen(handle, "wb") as out:
            out.write((newline.join(lines) + newline).encode("utf-8"))
        os.chmod(tmp, mode)
        os.replace(tmp, file)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return file


@contextmanager
def temporary_keys(keys: dict[str, str]) -> Iterator[None]:
    """Temporarily set entered API keys for a connection test, restoring the environment after."""
    allowed = set(key_status())
    previous: dict[str, str | None] = {}
    for name, value in keys.items():
        if name not in allowed:
            raise SettingsError(f"not an API key variable: {name}")
        if value.strip():
            previous[name] = os.environ.get(name)
    try:
        for name, value in keys.items():
            if value.strip():
                os.environ[name] = value.strip()
        yield
    finally:
        for name, old in previous.items():
            if old is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = old


# --- building -----------------------------------------------------------------------------

Factory = Callable[[UISettings, bool], tuple[ExperienceLibrary, LLM]]
"""Builds the library and model for settings; the flag allows re-embedding the index."""


def missing_key(providers: dict[str, str | None], provider: str, base_url: str = "") -> str | None:
    """The key variable a provider needs and this process lacks. An OpenAI-compatible
    service at its own base URL may need no key (a local server), so it is not required."""
    name = providers.get(provider)
    if not name or (provider == "openai" and base_url.strip()):
        return None
    return None if key_status().get(name) else name


def build_llm(settings: UISettings) -> LLM:
    from agentexp.llm.specs import llm_from_spec

    missing = missing_key(LLM_KEYS, settings.llm_provider, settings.llm_base_url)
    if missing:
        raise SettingsError(f"model: {missing} is not set; enter the API key", "llm_key")
    try:
        llm = llm_from_spec(settings.llm_spec)
    except Exception as exc:  # unknown provider, missing key, missing SDK
        raise SettingsError(f"model: {exc}", "llm") from exc
    if llm is None:
        raise SettingsError("choose a model provider", "llm")
    return llm


def build_search(settings: UISettings) -> WebSearch:
    """The web search the settings name; required for session comparisons."""
    if settings.search_provider not in SEARCH_KEYS:
        raise SettingsError(f"search: unknown provider {settings.search_provider}", "search")
    missing = missing_key(SEARCH_KEYS, settings.search_provider)
    if missing:
        raise SettingsError(f"search: {missing} is not set; enter the API key", "search_key")
    try:
        searcher = search_from_spec(settings.search_provider)
    except SearchError as exc:
        raise SettingsError(f"search: {exc}", "search") from exc
    if searcher is None:
        raise SettingsError("choose a web search provider", "search")
    return searcher


def open_library_for_settings(
    db: str, settings: UISettings, llm: LLM, *, reindex: bool = False
) -> ExperienceLibrary:
    """Open or create one SQLite ``ExperienceLibrary`` using the embedder/adapter/policy
    settings of ``settings``."""
    from agentexp.llm.specs import embedder_from_spec, resolve_embedder_spec
    from agentexp.maintenance import MaintenancePolicy
    from agentexp.store.sqlite import SQLiteGraphStore, recorded_embedder
    from agentexp.utilization import Judge

    db = db.strip()
    if not db:
        raise SettingsError("enter a library file", "db")
    if db != ":memory:":
        parent = Path(db).expanduser().resolve().parent
        if not parent.is_dir():
            lib_dir = settings.library_dir.strip()
            if lib_dir and parent == Path(lib_dir).expanduser().resolve():
                parent.mkdir(parents=True, exist_ok=True)
            else:
                raise SettingsError(f"folder does not exist: {parent}", "db")
    spec = resolve_embedder_spec(settings.embedder_spec, recorded_embedder(db))
    provider, _, base_url = _parse(spec)
    missing = missing_key(EMBEDDER_KEYS, provider, base_url)
    if missing:
        raise SettingsError(f"embedder: {missing} is not set; enter the API key", "embedder_key")
    try:
        embedder = embedder_from_spec(spec)
    except Exception as exc:
        raise SettingsError(f"embedder: {exc}", "embedder") from exc
    store = None
    try:
        store = SQLiteGraphStore(str(Path(db).expanduser()) if db != ":memory:" else db)
        return ExperienceLibrary(
            store,
            llm=llm,
            embedder=embedder,
            policy=MaintenancePolicy(judge_support=settings.judge_support),
            adapter=adapter_from_name(settings.adapter, llm),
            selector_options=(
                {"judge": Judge(llm, limit=3), "max_units": 12} if settings.judge_selection else {}
            ),
            reindex=reindex,
        )
    except Exception as exc:  # sqlite errors: not a database, permission denied
        if store is not None:
            store.close()  # the app keeps serving the library it had
        if isinstance(exc, ValueError) and "reindex=True" in str(exc):
            raise SettingsError(str(exc), "embedder_mismatch") from exc
        raise SettingsError(f"library: {exc}", "db") from exc


def default_factory(settings: UISettings, reindex: bool = False) -> tuple[ExperienceLibrary, LLM]:
    llm = build_llm(settings)
    library = open_library_for_settings(settings.db, settings, llm, reindex=reindex)
    return library, llm


class Runtime:
    """What the app is currently serving. Replaced as a whole when settings change."""

    def __init__(
        self,
        library: ExperienceLibrary,
        llm: LLM,
        provider: str | None,
        settings: UISettings,
        search: WebSearch | None = None,
        manager: LibraryManager | None = None,
        opener: LibraryOpener | None = None,
    ) -> None:
        self.llm = llm
        self.provider = provider
        self.settings = settings
        self.search = search
        self.agent = AnswerAgent(llm)
        if manager is None:
            configs = list(settings.libraries)
            if not configs:
                configs = [
                    LibraryConfig(
                        id="default",
                        name=_library_label(settings.db),
                        path=settings.db or ":memory:",
                    )
                ]
            default_id = (
                settings.default_library
                if any(c.id == settings.default_library for c in configs)
                else configs[0].id
            )
            manager = LibraryManager(
                configs,
                default_id=default_id,
                opened={default_id: library},
                opener=opener,
            )
        self.manager = manager
        if settings.library_dir.strip():
            discovered = self.manager.discover_from_directory(settings.library_dir)
            if discovered:
                self.settings = self.settings.model_copy(
                    update={"libraries": self.manager.list_configs()}
                )
        self._tools_cache: dict[int, ExperienceTools] = {}

    @property
    def library(self) -> ExperienceLibrary:
        return self.manager.get_default()

    @property
    def tools(self) -> ExperienceTools:
        return self.tools_for(None)

    def get_library(self, library_id: str | None = None) -> ExperienceLibrary:
        return self.manager.get(library_id)

    def tools_for(self, library_id: str | None = None) -> ExperienceTools:
        lib = self.get_library(library_id)
        key = id(lib)
        cached = self._tools_cache.get(key)
        if cached is None:
            cached = ExperienceTools(lib, auto_maintain=False)
            self._tools_cache[key] = cached
        return cached

    def sync_settings_libraries(self) -> UISettings:
        """Sync ``settings.libraries``, ``default_library``, and ``db`` from ``manager``."""
        self.settings = self.settings.model_copy(
            update={
                "libraries": self.manager.list_configs(),
                "default_library": self.manager.default_id,
                "db": self.manager.default_config.path,
            }
        ).opened()
        return self.settings
