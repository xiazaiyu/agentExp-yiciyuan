"""Command line: ``agentexp --help``."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Annotated, Literal

import typer
from typer.core import TyperGroup

from agentexp.formation.base import DEFAULT_LANGUAGE
from agentexp.io.trajectories import from_anthropic_messages, from_openai_messages
from agentexp.library import ExperienceLibrary
from agentexp.llm.base import LEXICAL, LLM, Embedder, embedder_name
from agentexp.llm.specs import AUTO, embedder_from_spec, llm_from_spec, resolve_embedder_spec
from agentexp.maintenance import MaintenancePolicy
from agentexp.model import Outcome, Review, Status, Trajectory, parse_source_time
from agentexp.utilization import Judge

_ENV_ASSIGNMENT = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")


def _unquote_env(text: str) -> str:
    text = text.strip()
    if text[:1] == "'":
        return text[1:].partition("'")[0]
    if text[:1] == '"':
        quoted = re.match(r'"((?:\\.|[^"\\])*)"', text)
        return re.sub(r"\\(.)", r"\1", quoted.group(1)) if quoted else text[1:]
    return re.split(r"\s+#", text)[0].strip()


def _load_dotenv(path: str | Path = ".env") -> list[str]:
    """Load variables from a ``.env`` file into ``os.environ`` without overwriting variables
    already set in the environment. Skipped when ``AGENTEXP_NO_DOTENV`` is set."""
    if os.environ.get("AGENTEXP_NO_DOTENV"):
        return []
    try:
        lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeDecodeError):
        return []
    found: dict[str, str] = {}
    for line in lines:
        match = _ENV_ASSIGNMENT.match(line)
        if match:
            found[match.group(1)] = _unquote_env(match.group(2))
    loaded = [name for name, value in found.items() if value and not os.environ.get(name)]
    os.environ.update({name: found[name] for name in loaded})
    return loaded


class _DotenvGroup(TyperGroup):
    def make_context(self, info_name, args, parent=None, **extra):
        _load_dotenv()
        return super().make_context(info_name, args, parent=parent, **extra)


app = typer.Typer(
    help="AgentExp: form, organize, utilize, and maintain experience for LLM agents.",
    no_args_is_help=True,
    cls=_DotenvGroup,
)

Db = Annotated[str, typer.Option("--db", envvar="AGENTEXP_DB", help="Library file.")]
LlmSpec = Annotated[
    str | None,
    typer.Option(
        "--llm",
        envvar="AGENTEXP_LLM",
        help=(
            "glm[:model][@base_url] (default: GLM-5.4), deepseek[:model][@base_url], "
            "anthropic[:model], or openai:<model>[@base_url]. Without it, formation is heuristic."
        ),
    ),
]
EmbedderSpec = Annotated[
    str,
    typer.Option(
        "--embedder",
        envvar="AGENTEXP_EMBEDDER",
        help=(
            "auto (default: the embedder the library was indexed with; for a new library, "
            "aliyun when DASHSCOPE_API_KEY is set, else bm25), "
            "bm25 (no vectors; lexical search over index keys), "
            "aliyun[:model][@base_url] (default: qwen3.7-text-embedding), "
            "zhipu[:model][@base_url] (default: embedding-3), "
            "openai:<model>[@base_url], or st:<sentence-transformers model>."
        ),
    ),
]


def _llm(spec: str | None) -> LLM | None:
    try:
        return llm_from_spec(spec)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


def _embedder(spec: str) -> Embedder | None:
    try:
        return embedder_from_spec(spec)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


def _resolved(db: str, spec: str) -> Embedder | None:
    """The embedder for ``spec`` on the library at ``db``; ``auto`` follows what it recorded."""
    from agentexp.store.sqlite import recorded_embedder

    return _embedder(resolve_embedder_spec(spec, recorded_embedder(db)))


def _open(db: str, llm: str | None = None, embedder: str = AUTO, **kw) -> ExperienceLibrary:
    return ExperienceLibrary.open(db, llm=_llm(llm), embedder=_resolved(db, embedder), **kw)


ProjectRef = Annotated[
    str | None,
    typer.Option("--project", help="Scope the units to this project (name or id)."),
]


def _project(lib: ExperienceLibrary, ref: str | None) -> str | None:
    if not ref:
        return None
    found = lib.project(ref)
    if found is None:
        raise typer.BadParameter(
            f"no project {ref!r}; create it with `agentexp projects --add NAME`",
            param_hint="--project",
        )
    return found.id


def _echo_json(data: object) -> None:
    typer.echo(json.dumps(data, indent=2, ensure_ascii=False))


@app.command()
def init(db: Db = "agentexp.db") -> None:
    """Create an empty library file."""
    _open(db).close()
    typer.echo(f"library ready: {Path(db).resolve()}")


@app.command()
def ingest(
    file: Path,
    db: Db = "agentexp.db",
    format: Annotated[
        Literal["trajectory", "openai", "anthropic"],
        typer.Option(help="trajectory JSON, or a chat transcript with tool calls."),
    ] = "trajectory",
    task: Annotated[
        str | None, typer.Option(help="Task request, if not the first user turn.")
    ] = None,
    outcome: Annotated[
        str, typer.Option(help="success, failure, partial, or unknown.")
    ] = "unknown",
    no_form: Annotated[bool, typer.Option("--no-form", help="Store without forming.")] = False,
    llm: LlmSpec = None,
    embedder: EmbedderSpec = AUTO,
) -> None:
    """Store a trajectory and form candidate experience from it."""
    data = json.loads(file.read_text(encoding="utf-8"))
    if format == "trajectory":
        trajectory = Trajectory.model_validate(data)
    else:
        messages = data["messages"] if isinstance(data, dict) and "messages" in data else data
        convert = from_openai_messages if format == "openai" else from_anthropic_messages
        trajectory = convert(messages, task=task, outcome=_outcome(outcome))
    with _open(db, llm, embedder) as lib:
        if no_form:
            lib.add_trajectory(trajectory)
            typer.echo(f"stored trajectory {trajectory.id}")
            return
        result = lib.form(trajectory)
    typer.echo(
        f"trajectory {trajectory.id}: {len(result.units)} candidates, "
        f"{len(result.rejected)} rejected"
    )
    for unit in result.units:
        typer.echo(f"  {unit.id}  {unit.form:<10}  {unit.title}")
    for unit, reason in result.rejected:
        typer.echo(f"  rejected {unit.form}: {reason}")
    typer.echo("run `agentexp maintain` to decide which candidates to admit")


@app.command()
def read(
    document: Annotated[
        str, typer.Argument(help="A .txt/.md/.pdf/.html file, a directory of them, or a URL.")
    ],
    db: Db = "agentexp.db",
    title: Annotated[str | None, typer.Option(help="Document title (single file/URL).")] = None,
    published: Annotated[
        str | None,
        typer.Option(
            help="When the document was published, YYYY[-MM[-DD]] (single file/URL); "
            "default: from its metadata or arXiv id, else stated in the text, else unset."
        ),
    ] = None,
    focus: Annotated[
        str, typer.Option(help="Who the experience is for, e.g. 'a coding agent'.")
    ] = "",
    family: Annotated[str | None, typer.Option(help="Task family of the units.")] = None,
    max_units: Annotated[int, typer.Option(help="At most this many units per document.")] = 12,
    max_windows: Annotated[
        int, typer.Option(help="At most this many model calls to read; longer is refused.")
    ] = 20,
    window_chars: Annotated[
        int, typer.Option(help="Approximate character budget per reading window.")
    ] = 25_000,
    strip_backmatter: Annotated[
        bool,
        typer.Option(
            "--strip-backmatter/--keep-backmatter",
            help="Strip trailing References/Bibliography and Appendix sections before reading.",
        ),
    ] = True,
    anchor_context: Annotated[
        bool,
        typer.Option(
            "--anchor-context/--no-anchor-context",
            help="Include read-only paper outline, abstract, and method overview in every window.",
        ),
    ] = True,
    project: ProjectRef = None,
    review: Annotated[
        bool,
        typer.Option(help="Review each candidate with the model (one call each; see assess)."),
    ] = True,
    maintain: Annotated[
        bool | None,
        typer.Option(
            "--maintain/--no-maintain",
            help="Run admission after reading (default: on for directories, off for single files).",
        ),
    ] = None,
    recursive: Annotated[
        bool,
        typer.Option(
            "--recursive/--no-recursive",
            help="Scan subdirectories when reading a folder.",
        ),
    ] = True,
    concurrency: Annotated[
        int | None,
        typer.Option(
            "--concurrency",
            min=1,
            help="Max concurrent LLM requests for directory batch learning "
            "(defaults to llm.max_concurrency in settings.yaml, else 4).",
        ),
    ] = None,
    skip_existing: Annotated[
        bool,
        typer.Option("--skip-existing", help="Skip files already stored as reading trajectories."),
    ] = False,
    llm: LlmSpec = None,
    embedder: EmbedderSpec = AUTO,
) -> None:
    """Learn candidate experience by reading an article, paper, or directory of documents."""
    from agentexp.io.documents import DocumentError, fetch_url, read_file
    from agentexp.web.settings import DEFAULT_LLM_CONCURRENCY, load_settings

    if not llm:
        raise typer.BadParameter("reading a document needs a model; pass --llm", param_hint="--llm")
    is_url = document.startswith(("http://", "https://"))
    if not is_url and Path(document).expanduser().is_dir():
        saved = load_settings()
        workers = (
            concurrency
            if concurrency is not None
            else (saved.llm_max_concurrency if saved else DEFAULT_LLM_CONCURRENCY)
        )
        run_maintain = True if maintain is None else maintain
        try:
            with _open(db, llm, embedder) as lib:
                batch = lib.learn_from_directory(
                    document,
                    recursive=recursive,
                    focus=focus,
                    task_family=family,
                    max_units=max_units,
                    max_windows=max_windows,
                    window_chars=window_chars,
                    strip_backmatter=strip_backmatter,
                    anchor_context=anchor_context,
                    review=review,
                    maintain=run_maintain,
                    skip_existing=skip_existing,
                    project=_project(lib, project),
                    max_concurrency=workers,
                    progress=lambda stage, done, total: typer.echo(
                        f"[{stage} {done}/{total}]", err=True
                    ),
                )
        except (DocumentError, OSError, ValueError) as exc:
            raise typer.BadParameter(str(exc), param_hint="DOCUMENT") from exc
        typer.echo(
            f"read directory {batch.directory!r} (concurrency={workers}): "
            f"{batch.succeeded}/{batch.total_files} files succeeded, "
            f"{batch.failed} failed, {batch.skipped} skipped; "
            f"{len(batch.units)} units formed, {len(batch.rejected)} rejected"
        )
        for item in batch.items:
            if item.skipped:
                typer.echo(f"  skipped  {item.path}")
            elif item.error:
                typer.echo(f"  failed   {item.path}: {item.error}")
            else:
                typer.echo(
                    f"  ok       {item.path} ({item.passages} passages): "
                    f"{len(item.units)} candidates, {len(item.rejected)} rejected"
                )
        if batch.plan is not None:
            typer.echo(f"maintenance: {json.dumps(batch.plan.summary())}")
        elif not run_maintain:
            typer.echo("run `agentexp maintain` to decide which candidates to admit")
        return

    try:
        doc = (
            fetch_url(document, title=title, published=published)
            if is_url
            else read_file(document, title=title, published=published)
        )
        with _open(db, llm, embedder) as lib:
            result = lib.learn_from_document(
                doc,
                focus=focus,
                task_family=family,
                max_units=max_units,
                max_windows=max_windows,
                window_chars=window_chars,
                strip_backmatter=strip_backmatter,
                anchor_context=anchor_context,
                review=review,
                project=_project(lib, project),
            )
            plan = lib.maintain(result.units, sweep=False) if maintain and result.units else None
            reviews = {u.id: lib.review_of(u.id) for u in result.units}
    except (DocumentError, OSError) as exc:
        raise typer.BadParameter(str(exc), param_hint="DOCUMENT") from exc
    passages = len(result.source.steps) if result.source else 0
    typer.echo(
        f"read {doc.title!r} ({passages} passages): {len(result.units)} candidates, "
        f"{len(result.rejected)} rejected"
    )
    for unit in result.units:
        typer.echo(f"  {unit.id}  {unit.form:<10}  {unit.title}")
        _echo_review(reviews.get(unit.id))
    for unit, reason in result.rejected:
        typer.echo(f"  rejected {unit.form}: {reason}")
    for error in result.errors:
        typer.echo(f"  note: {error}")
    if plan is not None:
        typer.echo(f"maintenance: {json.dumps(plan.summary())}")
    else:
        typer.echo("run `agentexp maintain` to decide which candidates to admit")


@app.command("bulk-read")
def bulk_read_command(
    source: Annotated[
        str,
        typer.Argument(
            help="A directory of documents, a single file, or a .json/.jsonl manifest."
        ),
    ],
    out: Annotated[
        Path,
        typer.Option("--out", help="Output directory for append-only JSONL checkpoints."),
    ],
    llm: LlmSpec = None,
    db: Annotated[
        str | None,
        typer.Option(
            "--db",
            help="Optional library file to import completed JSONL results into after reading.",
        ),
    ] = None,
    start_concurrency: Annotated[
        int,
        typer.Option(
            "--start-concurrency",
            min=1,
            help="Initial concurrency for gentle slow-start (default 16).",
        ),
    ] = 16,
    min_concurrency: Annotated[
        int,
        typer.Option(
            "--min-concurrency",
            min=1,
            help="Lower bound for adaptive backoff when many clients share a gateway (default 4).",
        ),
    ] = 4,
    max_concurrency: Annotated[
        int,
        typer.Option(
            "--max-concurrency",
            min=1,
            help="Upper ceiling adaptive concurrency can expand to off-peak (default 600).",
        ),
    ] = 600,
    adaptive: Annotated[
        bool,
        typer.Option(
            "--adaptive/--fixed",
            help="Use decentralized TTFB+error AIMD congestion control (default: on).",
        ),
    ] = True,
    stream: Annotated[
        bool,
        typer.Option(
            "--stream/--no-stream",
            help="Use SSE streaming to defeat reverse-proxy timeouts and measure TTFB.",
        ),
    ] = True,
    review: Annotated[
        bool,
        typer.Option("--review/--no-review", help="Review candidates in cross-paper batches."),
    ] = True,
    review_batch_size: Annotated[
        int,
        typer.Option("--review-batch-size", min=1, help="Units per isolated review batch."),
    ] = 3,
    offset: Annotated[
        int,
        typer.Option("--offset", min=0, help="Skip the first N discovered documents (sharding)."),
    ] = 0,
    limit: Annotated[
        int | None,
        typer.Option("--limit", min=1, help="Process at most N documents after offset."),
    ] = None,
    recursive: Annotated[
        bool,
        typer.Option("--recursive/--no-recursive", help="Scan subdirectories when reading a dir."),
    ] = True,
    ext: Annotated[
        list[str] | None,
        typer.Option(
            "--ext",
            help="Limit directory discovery to these extensions, e.g. --ext .md (repeatable).",
        ),
    ] = None,
    focus: Annotated[str, typer.Option(help="Who the experience is for.")] = "",
    family: Annotated[str | None, typer.Option(help="Task family of the units.")] = None,
    project: ProjectRef = None,
    max_units: Annotated[int, typer.Option(help="At most this many units per document.")] = 12,
    max_windows: Annotated[int, typer.Option(help="At most this many model calls per doc.")] = 20,
    window_chars: Annotated[
        int, typer.Option(help="Character budget per reading window.")
    ] = 25_000,
    strip_backmatter: Annotated[
        bool,
        typer.Option("--strip-backmatter/--keep-backmatter"),
    ] = True,
    anchor_context: Annotated[
        bool,
        typer.Option("--anchor-context/--no-anchor-context"),
    ] = True,
    language: Annotated[
        str, typer.Option(help="Language for extracted experience and review comments (zh or en).")
    ] = DEFAULT_LANGUAGE,
    reasoning_effort: Annotated[
        str | None,
        typer.Option(
            "--reasoning-effort",
            help="Effort for extraction and review (e.g. high). Enables DeepSeek thinking.",
        ),
    ] = None,
) -> None:
    """High-throughput, resumable, multi-client adaptive extraction + review to JSONL.

    Skips online SQLite maintenance/dedup so throughput scales across unstable or shared
    gateways. Re-running with the same ``--out`` resumes cleanly; import into SQLite later
    with ``agentexp import-bulk``.
    """
    import asyncio

    from agentexp.bulk import (
        BulkConfig,
        discover_bulk_inputs,
        import_bulk_to_library,
        run_bulk_read,
    )
    from agentexp.io.documents import DocumentError

    if not llm:
        raise typer.BadParameter("bulk reading needs a model; pass --llm", param_hint="--llm")
    if min_concurrency > max_concurrency:
        raise typer.BadParameter("--min-concurrency cannot exceed --max-concurrency")

    try:
        exts = (
            tuple(
                e if e.startswith(".") else f".{e}"
                for e in (x.strip().lower() for x in ext)
                if e
            )
            if ext
            else None
        )
        items = (
            discover_bulk_inputs(
                source, recursive=recursive, extensions=exts, offset=offset, limit=limit
            )
            if exts
            else discover_bulk_inputs(source, recursive=recursive, offset=offset, limit=limit)
        )
    except (DocumentError, OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc), param_hint="SOURCE") from exc

    cfg = BulkConfig(
        start_concurrency=start_concurrency,
        min_concurrency=min_concurrency,
        max_concurrency=max_concurrency,
        adaptive=adaptive,
        stream=stream,
        review=review,
        review_batch_size=review_batch_size,
        focus=focus,
        task_family=family,
        project=project,
        max_units=max_units,
        max_windows=max_windows,
        window_chars=window_chars,
        strip_backmatter=strip_backmatter,
        anchor_context=anchor_context,
        language=language,
        reasoning_effort=reasoning_effort,
        install_signal_handlers=True,
    )
    try:
        summary = asyncio.run(
            run_bulk_read(
                items,
                out,
                llm_spec=llm,
                config=cfg,
                on_progress=lambda line: typer.echo(line, err=True),
            )
        )
    except (ValueError, ImportError) as exc:
        raise typer.BadParameter(str(exc)) from exc

    _echo_json(summary)

    if db:
        with ExperienceLibrary.open(
            db, embedder=_stored_embedder(db), register_mechanism=False
        ) as lib:
            res = import_bulk_to_library(lib, [out], project=_project(lib, project))
        typer.echo(
            f"imported into {Path(db).resolve()}: "
            f"{res.papers_imported} papers ({res.papers_skipped} skipped), "
            f"{res.units_imported} units, {res.reviews_imported} reviews",
            err=True,
        )


@app.command()
def assess(
    db: Db = "agentexp.db",
    unit: Annotated[
        list[str] | None, typer.Option("--unit", help="Assess only this unit (repeatable).")
    ] = None,
    status: Annotated[
        list[str] | None,
        typer.Option(help="Statuses to assess (repeatable); default candidate/deferred/admitted."),
    ] = None,
    review: Annotated[
        Literal["none", "missing", "all"],
        typer.Option(help="Review with the model: none, units without a current review, or all."),
    ] = "none",
    queries: Annotated[
        Path | None,
        typer.Option(
            "--queries",
            help="Task requests for the unreachable check, one per line or JSONL with a "
            "task/prompt/query field. Use requests held out from formation.",
        ),
    ] = None,
    reference: Annotated[
        Path | None,
        typer.Option(help="JSON reference for the §7.2 audit (QualityReference)."),
    ] = None,
    coherence: Annotated[
        bool, typer.Option("--coherence", help="Check candidate pairs for conflicts.")
    ] = False,
    judge: Annotated[
        bool, typer.Option("--judge", help="Let the model settle open audit items.")
    ] = False,
    aces: Annotated[
        bool, typer.Option("--aces", help="Add the ACES rubric to actionability (with --judge).")
    ] = False,
    llm: LlmSpec = None,
    embedder: EmbedderSpec = AUTO,
) -> None:
    """Assess experience quality: the model's review, structural diagnostics, and the §7.2
    audit against a declared reference, side by side. Changes no unit."""
    from pydantic import ValidationError

    from agentexp.evaluation import COMPONENTS, QualityReference

    if (review != "none" or judge) and not llm:
        raise typer.BadParameter(
            "reviewing and judging need a model; pass --llm", param_hint="--llm"
        )
    declared = None
    if reference is not None:
        try:
            declared = QualityReference.model_validate_json(reference.read_text(encoding="utf-8"))
        except (OSError, ValidationError) as exc:
            raise typer.BadParameter(str(exc), param_hint="--reference") from exc
    try:
        with _open(db, llm, embedder, register_mechanism=False) as lib:
            report = lib.assess(
                unit or None,
                status=[_status(s) for s in status] if status else None,
                review=review,
                queries=_read_queries(queries) if queries else (),
                reference=declared,
                coherence=coherence,
                judge=judge,
                aces=aces,
                progress=lambda stage, done, total: typer.echo(
                    f"[{stage} {done}/{total}]", err=True
                ),
            )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    typer.echo("== review (the model's reading; advisory)")
    run = report.review_run
    if run is not None:
        for r in run.reviewed:
            u = next(x for x in report.units if x.id == r.unit_id)
            typer.echo(f"{u.id}  {u.status:<9}  {u.form:<10}  {u.title}")
            _echo_review(r, indent="    ")
        for error in run.errors:
            typer.echo(f"note: {error}")
        typer.echo(
            f"reviewed {len(run.reviewed)}, skipped {run.skipped} with a current review"
            + (" (pass --review all to review them again)" if run.skipped else "")
        )
    summary = report.review_summary()
    typer.echo(f"{summary['reviewed']} of {summary['units']} units have a current review")
    if summary["score"] is not None:
        typer.echo(f"mean {summary['score']:.2f}/5")
        for name, score in summary["criteria"].items():
            typer.echo(f"  {name:<19} ({COMPONENTS.get(name, '?')})  {score:.2f}")

    typer.echo("== diagnostics (structural; advisory)")
    for f in report.findings:
        typer.echo(f"{f.kind:<11} {f.unit_id}  {f.detail}")
    if not report.findings:
        typer.echo("no findings" + ("" if queries else " (pass --queries for unreachable units)"))

    if report.audit is not None:
        typer.echo("== audit against the declared reference (§7.2)")
        typer.echo(report.audit.to_markdown().rstrip())
    if report.cost.llm_calls:
        typer.echo(f"model calls: {report.cost.llm_calls}, tokens: {report.cost.tokens}")


@app.command()
def maintain(
    db: Db = "agentexp.db",
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Show the plan only.")] = False,
    llm: LlmSpec = None,
    embedder: EmbedderSpec = AUTO,
    relate: Annotated[
        bool,
        typer.Option(
            "--relate",
            help="Ask the --llm model how newly admitted units relate to existing ones "
            "(requires, conflicts_with, alternative_to).",
        ),
    ] = False,
    trust_packs: Annotated[
        bool,
        typer.Option(
            "--trust-packs",
            help="Admit units imported from packs without a paired or collection check "
            "(by default they wait as deferred).",
        ),
    ] = False,
) -> None:
    """Admit, consolidate, refine, and retire experience."""
    if relate and not llm:
        raise typer.BadParameter("--relate needs --llm", param_hint="--relate")
    policy = (
        MaintenancePolicy(judge_relations=relate, trust_packs=trust_packs)
        if relate or trust_packs
        else None
    )
    with _open(db, llm, embedder, policy=policy, register_mechanism=not dry_run) as lib:
        plan = lib.maintain(dry_run=dry_run)
    for d in plan.decisions:
        target = f" -> {d.target_id}" if d.target_id else ""
        typer.echo(f"{d.operation:<7} {d.unit_id}{target}  [{d.check_level}]  {d.reason}")
    typer.echo(json.dumps(plan.summary()) if plan.decisions else "nothing to do")
    if dry_run:
        typer.echo("dry run: nothing changed")


@app.command()
def search(
    query: str,
    db: Db = "agentexp.db",
    limit: int = 10,
    embedder: EmbedderSpec = AUTO,
) -> None:
    """Show what retrieval finds for a request (records no usage)."""
    with _open(db, embedder=embedder, register_mechanism=False) as lib:
        hits = lib.search(query, limit=limit)
    for c in hits:
        typer.echo(
            f"{c.unit.id}  {c.unit.form:<10}  {c.score:.4f}  {c.unit.title}"
            + ("" if c.source == "match" else f"  ({c.source})")
        )
    if not hits:
        typer.echo("no matching experience")


@app.command()
def show(unit_id: str, db: Db = "agentexp.db") -> None:
    """Print a unit with its history, relations, and usage counts."""
    from agentexp.integrations.mcp_server import ExperienceTools

    with ExperienceLibrary.open(
        db, embedder=_stored_embedder(db), register_mechanism=False
    ) as lib:
        _echo_json(ExperienceTools(lib).show(unit_id))


@app.command("list")
def list_units(
    db: Db = "agentexp.db",
    status: Annotated[str | None, typer.Option(help="candidate, admitted, retired, ...")] = None,
) -> None:
    """List units."""
    from agentexp.evaluation import current_reviews

    with ExperienceLibrary.open(
        db, embedder=_stored_embedder(db), register_mechanism=False
    ) as lib:
        units = lib.units(status=_status(status) if status else None)
        reviews = current_reviews(lib.store, units)
    for u in units:
        score = f"{reviews[u.id].score:.1f}" if u.id in reviews else "  - "
        typer.echo(
            f"{u.id}  {u.status:<9}  {u.form:<10}  {score}  {u.title}"
        )


@app.command("import-skills")
def import_skills_command(
    path: Path, db: Db = "agentexp.db", project: ProjectRef = None
) -> None:
    """Import Agent Skills folders (SKILL.md) as authored candidates."""
    with ExperienceLibrary.open(
        db, embedder=_stored_embedder(db), register_mechanism=False
    ) as lib:
        units = lib.import_skills(path, project=_project(lib, project))
    typer.echo(f"imported {len(units)} authored skills as candidates; run `agentexp maintain`")


@app.command()
def export(path: Path, db: Db = "agentexp.db", status: str = "admitted") -> None:
    """Export units, cited trajectories, relations, and reviews as a JSONL pack."""
    with ExperienceLibrary.open(
        db, embedder=_stored_embedder(db), register_mechanism=False
    ) as lib:
        _echo_json(lib.export_pack(path, status=_status(status)))


@app.command("import-pack")
def import_pack_command(
    path: Path, db: Db = "agentexp.db", project: ProjectRef = None
) -> None:
    """Import a JSONL pack; its units re-enter as candidates. ``--project`` scopes the units
    that carry no project of their own."""
    with ExperienceLibrary.open(
        db, embedder=_stored_embedder(db), register_mechanism=False
    ) as lib:
        typer.echo(json.dumps(lib.import_pack(path, project=_project(lib, project))))


@app.command("import-bulk")
def import_bulk_command(
    dirs: Annotated[
        list[Path],
        typer.Argument(help="One or more output directories created by `agentexp bulk-read`."),
    ],
    db: Db = "agentexp.db",
    project: ProjectRef = None,
) -> None:
    """Import one or more `bulk-read` JSONL directories into a library in fast batches."""
    from agentexp.bulk import import_bulk_to_library

    with ExperienceLibrary.open(
        db, embedder=_stored_embedder(db), register_mechanism=False
    ) as lib:
        res = import_bulk_to_library(lib, dirs, project=_project(lib, project))
    _echo_json(
        {
            "directories": res.directories,
            "papers_imported": res.papers_imported,
            "papers_skipped": res.papers_skipped,
            "units_imported": res.units_imported,
            "reviews_imported": res.reviews_imported,
            "reviews_skipped": res.reviews_skipped,
            "formation_cost": res.formation_cost.model_dump(),
            "evaluation_cost": res.evaluation_cost.model_dump(),
        }
    )


@app.command()
def projects(
    db: Db = "agentexp.db",
    add: Annotated[str | None, typer.Option(help="Create a project with this name.")] = None,
    description: Annotated[str, typer.Option(help="Description of the new project.")] = "",
) -> None:
    """List projects, or create one with --add."""
    with ExperienceLibrary.open(
        db, embedder=_stored_embedder(db), register_mechanism=False
    ) as lib:
        if add:
            if lib.project(add) is not None:
                raise typer.BadParameter(f"project {add!r} exists", param_hint="--add")
            created = lib.create_project(add, description=description)
            typer.echo(f"created {created.id}  {created.name}")
            return
        units = lib.units()
        for p in lib.projects():
            n = sum(u.project == p.id and u.status == "admitted" for u in units)
            typer.echo(f"{p.id}  {p.name}  ({n} admitted units)")


@app.command()
def stats(db: Db = "agentexp.db") -> None:
    """Counts by status and form, and what consultation, formation, and maintenance spent."""
    with ExperienceLibrary.open(
        db, embedder=_stored_embedder(db), register_mechanism=False
    ) as lib:
        costs = {kind: cost.model_dump() for kind, cost in lib.costs().items()}
        _echo_json({**lib.stats(), "costs": costs})


@app.command("backfill-source-time")
def backfill_source_time(
    db: Db = "agentexp.db",
    venue: Annotated[
        list[str] | None,
        typer.Option(
            "--venue",
            help="FRAGMENT=DATE: date the documents whose source path, URL or title contains "
            "FRAGMENT (case ignored), e.g. ACL26=2026-01-05; replaces any time they hold. "
            "Repeatable; the first match wins.",
        ),
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Report what would be set; change nothing.")
    ] = False,
) -> None:
    """Set the publication time (source_time) of units learned from documents before it was
    recorded, from the reading trajectory or a paper id (arXiv, ACL Anthology) in the source,
    or from --venue rules. No model is called; units whose document gives no time are left
    unset."""
    venues: dict[str, str] = {}
    for rule in venue or []:
        fragment, sep, time = rule.rpartition("=")
        if not sep or not fragment.strip() or parse_source_time(time) is None:
            raise typer.BadParameter(f"expected FRAGMENT=YYYY[-MM[-DD]], got {rule!r}",
                                     param_hint="--venue")  # fmt: skip
        venues[fragment.strip()] = time
    with ExperienceLibrary.open(
        db, embedder=_stored_embedder(db), register_mechanism=False
    ) as lib:
        found = lib.backfill_source_times(venues=venues, dry_run=dry_run)
        pending = sum(
            1
            for u in lib.store.list_units()
            if (u.source or "").startswith("doc:") and not u.source_time
        )
    by_time: dict[str, int] = {}
    for _, time in found:
        by_time[time] = by_time.get(time, 0) + 1
    verb = "would set" if dry_run else "set"
    typer.echo(f"{verb} source_time on {len(found)} units")
    for time, n in sorted(by_time.items()):
        typer.echo(f"  {time}: {n}")
    left = pending - (len(found) if dry_run else 0)
    typer.echo(f"{left} document units have no publication time in their source")


@app.command()
def reindex(db: Db = "agentexp.db", embedder: EmbedderSpec = AUTO) -> None:
    """Re-embed index keys with another embedder."""
    from agentexp.store.sqlite import SQLiteGraphStore

    store = SQLiteGraphStore(db)
    indexed_with = store.get_meta("embedder")
    store.close()
    # ``auto`` here means the best embedder available, not the one recorded: switching is
    # what reindexing is for.
    spec = resolve_embedder_spec(embedder, None)
    with _open(db, embedder=spec, reindex=True) as lib:
        # Opening with another embedder already re-embeds; only the same one needs a pass here.
        count = (
            lib.reindex()
            if indexed_with == embedder_name(lib.embedder)
            else len(lib.units(status="admitted"))
        )
    typer.echo(f"reindexed {count} units with {embedder_name(lib.embedder)}")


@app.command()
def mcp(
    db: Db = "agentexp.db",
    llm: LlmSpec = None,
    embedder: EmbedderSpec = AUTO,
    no_auto_maintain: Annotated[
        bool, typer.Option("--no-auto-maintain", help="Leave candidates for `agentexp maintain`.")
    ] = False,
    judge: Annotated[
        bool,
        typer.Option(
            "--judge",
            help="Let the --llm model decide which retrieved experience fits (one call each).",
        ),
    ] = False,
    adapter: Annotated[
        str | None,
        typer.Option(
            "--adapter",
            help="Adaptation mode: strategy_synthesis (default with --llm), direct (default "
            "without --llm), contextual_grounding, guidance_specialization, or "
            "procedural_reconfiguration.",
        ),
    ] = None,
    min_relevance: Annotated[
        float,
        typer.Option(
            min=0.0, max=1.0, help="Do not supply matches less relevant than this (0 to 1)."
        ),
    ] = 0.0,
    background: Annotated[
        bool,
        typer.Option(
            "--background",
            help="Form and maintain asynchronously so exp_record_trajectory returns immediately.",
        ),
    ] = False,
) -> None:
    """Serve the library to MCP clients over stdio."""
    from agentexp.integrations.mcp_server import create_server
    from agentexp.utilization import adapter_from_name

    model = _llm(llm)
    selection: dict[str, object] = {}
    if judge:
        if model is None:
            raise typer.BadParameter("--judge needs --llm", param_hint="--judge")
        selection.update(judge=Judge(model, limit=3), max_units=8)
    adapter_name = adapter or ("strategy_synthesis" if model is not None else "direct")
    try:
        chosen_adapter = adapter_from_name(adapter_name, model)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--adapter") from exc
    if min_relevance:
        selection["min_relevance"] = min_relevance
    lib = ExperienceLibrary.open(
        db,
        llm=model,
        embedder=_resolved(db, embedder),
        adapter=chosen_adapter,
        selector_options=selection,
    )
    create_server(lib, auto_maintain=not no_auto_maintain, background=background).run("stdio")


@app.command()
def hook(
    db: Db = "agentexp.db",
    llm: LlmSpec = None,
    embedder: EmbedderSpec = AUTO,
    project: ProjectRef = None,
    background: Annotated[
        bool,
        typer.Option(
            "--background",
            help="On Stop, run formation and maintenance in a detached background process.",
        ),
    ] = False,
    no_auto_maintain: Annotated[
        bool, typer.Option("--no-auto-maintain", help="Leave candidates for `agentexp maintain`.")
    ] = False,
    input_file: Annotated[
        Path | None,
        typer.Option("--input-file", hidden=True, help="Read hook event JSON from a file."),
    ] = None,
) -> None:
    """Handle one Claude Code lifecycle hook event (JSON on stdin, JSON on stdout)."""
    from agentexp.integrations.claude_hooks import ClaudeHookHandler

    raw = (
        input_file.read_text(encoding="utf-8")
        if input_file is not None
        else sys.stdin.read()
    )
    if not raw.strip():
        typer.echo("{}")
        return
    try:
        payload = json.loads(raw)
    except ValueError as exc:
        raise typer.BadParameter(f"invalid hook JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise typer.BadParameter("hook payload must be a JSON object")

    event_name = str(payload.get("hook_event_name") or payload.get("event") or "")
    # Only Stop without --background forms/maintains in-process and registers a mechanism.
    mutates_lifecycle = event_name == "Stop" and not background
    with _open(
        db,
        llm if mutates_lifecycle else None,
        embedder,
        register_mechanism=mutates_lifecycle,
    ) as lib:
        handler = ClaudeHookHandler(
            lib,
            project=project,
            auto_maintain=not no_auto_maintain,
            spawn_background=background,
            db_path=str(Path(db).resolve()) if db != ":memory:" else db,
            llm_spec=llm,
            embedder_spec=embedder,
        )
        out = handler.handle(payload)
    typer.echo(json.dumps(out, ensure_ascii=False))


@app.command("hooks-config")
def hooks_config(
    db: Db = "agentexp.db",
    llm: LlmSpec = None,
    embedder: EmbedderSpec = AUTO,
    project: ProjectRef = None,
    no_background: Annotated[
        bool, typer.Option("--no-background", help="Run Stop hook learning inline.")
    ] = False,
) -> None:
    """Print Claude Code ``.claude/settings.json`` hooks configuration for this library."""
    from agentexp.integrations.claude_hooks import claude_hooks_settings

    _echo_json(
        claude_hooks_settings(
            str(Path(db).expanduser()),
            llm=llm,
            embedder=embedder,
            project=project,
            background=not no_background,
        )
    )


@app.command("_learn-trajectory", hidden=True)
def learn_trajectory_internal(
    trajectory_id: str,
    db: Db = "agentexp.db",
    llm: LlmSpec = None,
    embedder: EmbedderSpec = AUTO,
    no_auto_maintain: Annotated[bool, typer.Option("--no-auto-maintain")] = False,
) -> None:
    """Internal worker invoked by ``agentexp hook --background`` on Stop."""
    with _open(db, llm, embedder) as lib:
        traj = lib.store.get_trajectory(trajectory_id)
        if traj is None:
            return
        formed = lib.form(traj)
        if not no_auto_maintain:
            sweep = lib._sweep_due()
            lib.maintain(None if sweep else formed.units, sweep=sweep)


@app.command()
def ui(
    db: Annotated[
        str | None,
        typer.Option("--db", envvar="AGENTEXP_DB", help="Library file (default: last used)."),
    ] = None,
    llm: LlmSpec = None,
    embedder: Annotated[
        str | None,
        typer.Option("--embedder", envvar="AGENTEXP_EMBEDDER", help="Embedder spec, as elsewhere."),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option(
            help="Settings file (default: settings.yaml here, or AGENTEXP_SETTINGS)."
        ),
    ] = None,
    judge: Annotated[
        bool | None,
        typer.Option(
            "--judge/--no-judge",
            help="Let the model decide which retrieved experience fits (default: as saved).",
        ),
    ] = None,
    adapter: Annotated[
        str | None,
        typer.Option(
            "--adapter",
            help="Adaptation mode: direct, strategy_synthesis, contextual_grounding, "
            "guidance_specialization, or procedural_reconfiguration (default: as saved).",
        ),
    ] = None,
    host: Annotated[str, typer.Option(help="Interface to bind; keep it local.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port to serve on.")] = 8765,
) -> None:
    """Serve the web UI: compare answers with web search alone vs. experience + web search,
    and inspect formation, the library, quality, and retrieval. Options given here override
    the settings saved from the UI's settings page."""
    try:
        import uvicorn

        from agentexp.web import create_app
        from agentexp.web.settings import (
            SettingsError,
            UISettings,
            build_search,
            default_factory,
            env_path,
            load_keys,
            load_settings,
            save_settings,
        )
    except ImportError as exc:
        raise typer.BadParameter('the web UI needs: pip install "agentexp[ui]"') from exc
    from agentexp.multi import _display_path, discover_library_files

    load_keys(env_path(config))  # keys saved from the settings page, or written by hand
    saved = load_settings(config)
    base = saved or UISettings()  # default model: GLM-5.4 on the Zhipu Coding Plan
    initial_db = db or base.db
    if not db and saved is None:
        discovered = discover_library_files(base.library_dir)
        if discovered and not Path(base.db).expanduser().exists():
            initial_db = _display_path(discovered[0])
    settings = UISettings.from_specs(
        initial_db,
        llm or base.llm_spec,
        embedder or base.embedder_spec,
        library_dir=base.library_dir,
        judge_support=base.judge_support,
        judge_selection=base.judge_selection if judge is None else judge,
        adapter=base.adapter if adapter is None else adapter,
        search_provider=base.search_provider,
        search_max_results=base.search_max_results,
        reading_max_units=base.reading_max_units,
        reading_max_windows=base.reading_max_windows,
        recent=base.recent,
        libraries=base.libraries,
        default_library=base.default_library,
    )
    if db:
        settings = settings.with_db_selected(db)
    settings = settings.opened()
    if host not in ("127.0.0.1", "localhost", "::1"):
        typer.echo(
            f"warning: serving on {host}; the UI has no authentication and can spend your "
            "API credits",
            err=True,
        )
    try:
        lib, model = default_factory(settings)
    except SettingsError as exc:
        raise typer.BadParameter(str(exc)) from exc
    try:
        searcher = build_search(settings)
    except SettingsError as exc:  # start anyway so the user can enter TAVILY_API_KEY in Settings
        typer.echo(
            f"warning: web search is not configured ({exc}); set the key in Settings to compare",
            err=True,
        )
        searcher = None
    try:
        save_settings(settings, config)  # the next plain `agentexp ui` reopens the same setup
    except OSError as exc:
        typer.echo(f"warning: settings not saved: {exc}", err=True)
    typer.echo(
        f"AgentExp UI on http://{host}:{port}  (library {settings.db}, model {settings.llm_spec})"
    )
    app_ = create_app(
        lib,
        model,
        provider=settings.llm_provider,
        settings=settings,
        factory=default_factory,
        config_file=config,
        search=searcher,
    )
    uvicorn.run(app_, host=host, port=port)


def _stored_embedder(db: str) -> Embedder | None:
    """Commands that do not search reuse whatever embedder name the library recorded."""
    from agentexp.store.sqlite import recorded_embedder

    name = recorded_embedder(db)
    if name in (None, LEXICAL):
        return None
    return _NamedEmbedder(name)


class _NamedEmbedder:
    """Placeholder that satisfies the embedder check for commands that never embed."""

    def __init__(self, name: str) -> None:
        self.name = name

    def embed(self, texts):  # pragma: no cover - never called by these commands
        raise RuntimeError("this command does not embed; pass --embedder to commands that do")


def _read_queries(path: Path) -> list[str]:
    queries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            row = line
        if isinstance(row, dict):
            row = row.get("task") or row.get("prompt") or row.get("query") or ""
        queries.append(str(row).strip())
    return [q for q in queries if q]


def _echo_review(review: Review | None, indent: str = "      ") -> None:
    if review is None:
        return
    scores = "  ".join(f"{c.criterion} {c.score}" for c in review.criteria)
    typer.echo(f"{indent}review {review.score:.1f}/5  ({scores})")
    typer.echo(f"{indent}feedback: {review.feedback}")


def _outcome(value: str) -> Outcome:
    if value not in ("success", "failure", "partial", "unknown"):
        raise typer.BadParameter("outcome must be success, failure, partial, or unknown")
    return value  # type: ignore[return-value]


def _status(value: str) -> Status:
    allowed = ("candidate", "deferred", "admitted", "rejected", "retired")
    if value not in allowed:
        raise typer.BadParameter(f"status must be one of {', '.join(allowed)}")
    return value  # type: ignore[return-value]


if __name__ == "__main__":  # pragma: no cover
    app()
