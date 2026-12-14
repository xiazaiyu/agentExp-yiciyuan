"""The facade: one object that forms, maintains, and supplies experience.

lib = ExperienceLibrary.open("exp.db")
lib.form(trajectory)                    # Form: candidates only
lib.maintain()                          # Update: admit, consolidate, refine, retire
g = lib.utilize(task, history, context) # Utilize: situated guidance A_{k,t}, maybe empty
lib.record_outcome(g.usage_id, outcome="success", applied=[...])
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext, suppress
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Literal

from agentexp import mechanism
from agentexp.cost import meter
from agentexp.evaluation import quality
from agentexp.evaluation.models import CoherenceResult, QualityReference
from agentexp.evaluation.review import current_reviews, review_units
from agentexp.formation import (
    DEFAULT_LANGUAGE,
    DocumentFormer,
    FormationContext,
    FormationResult,
    Former,
    default_formers,
    form,
)
from agentexp.io.documents import (
    DOCUMENT_EXTENSIONS,
    Document,
    DocumentError,
    ReadLimitError,
    discover_documents,
    document_info,
    is_reading,
    published_from_name,
    read_file,
    to_trajectory,
)
from agentexp.io.packs import export_pack, import_pack
from agentexp.io.skills import import_skills
from agentexp.llm.base import LLM, Embedder, LLMError, embedder_name
from agentexp.maintenance import Maintainer, MaintenancePlan, MaintenancePolicy, Runner
from agentexp.mechanism import Provenance
from agentexp.model import (
    Cost,
    EpisodeEnd,
    Executor,
    ExperienceUnit,
    Feedback,
    Form,
    HistoryRecord,
    Outcome,
    Project,
    Relation,
    RelationCheck,
    RelationType,
    Review,
    Revision,
    Status,
    Step,
    Trajectory,
    UsageEvent,
    new_id,
    parse_source_time,
)
from agentexp.organization import index_unit
from agentexp.store.base import GraphStore
from agentexp.store.sqlite import SQLiteGraphStore
from agentexp.utilization import (
    Adapter,
    Candidate,
    Context,
    DirectUse,
    FeedbackRevision,
    Query,
    Retriever,
    Selection,
    Selector,
    SituatedGuidance,
    StrategySynthesis,
    Trigger,
    TriggerState,
    UtilityEstimate,
    UtilityGain,
    default_trigger,
    utility,
    utility_gain,
)


@dataclass
class DocumentBatchItem:
    """Result of reading and forming experience from one file in a batch."""

    path: str
    title: str | None = None
    kind: str | None = None
    trajectory_id: str | None = None
    passages: int = 0
    units: list[ExperienceUnit] = field(default_factory=list)
    rejected: list[tuple[ExperienceUnit, str]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    error: str | None = None
    skipped: bool = False
    cost: Cost = field(default_factory=Cost)


@dataclass
class DocumentBatchResult:
    """Aggregated outcome of ``learn_from_directory`` / ``learn_from_documents``."""

    directory: str
    items: list[DocumentBatchItem] = field(default_factory=list)
    units: list[ExperienceUnit] = field(default_factory=list)
    rejected: list[tuple[ExperienceUnit, str]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    plan: MaintenancePlan | None = None
    formation_cost: Cost = field(default_factory=Cost)
    evaluation_cost: Cost = field(default_factory=Cost)
    maintenance_cost: Cost = field(default_factory=Cost)

    @property
    def total_files(self) -> int:
        return len(self.items)

    @property
    def succeeded(self) -> int:
        return sum(1 for item in self.items if item.error is None and not item.skipped)

    @property
    def failed(self) -> int:
        return sum(1 for item in self.items if item.error is not None)

    @property
    def skipped(self) -> int:
        return sum(1 for item in self.items if item.skipped)

    @property
    def cost(self) -> Cost:
        return self.formation_cost + self.evaluation_cost + self.maintenance_cost


class ExperienceLibrary:
    def __init__(
        self,
        store: GraphStore,
        *,
        llm: LLM | None = None,
        embedder: Embedder | None = None,
        formers: Sequence[Former] | None = None,
        adapter: Adapter | None = None,
        policy: MaintenancePolicy | None = None,
        runner: Runner | None = None,
        retriever_options: dict[str, Any] | None = None,
        selector_options: dict[str, Any] | None = None,
        reindex: bool = False,
        sweep_every: int = 10,
        provenance: Provenance | None = None,
        language: str = DEFAULT_LANGUAGE,
        register_mechanism: bool = True,
    ) -> None:
        """``language`` is what experience is written in (see ``DEFAULT_LANGUAGE``); formers
        passed in ``formers`` keep their own.

        ``reindex=True`` re-embeds the index keys when the library was indexed with a
        different embedder; vectors from two embedders cannot be compared.

        A closed-loop episode admits what it formed and reviews new failures; every
        ``sweep_every`` closed-loop episodes it also sweeps the repository (deferred
        candidates, consolidation, retirement). ``1`` sweeps after every episode.

        The configuration is the learning mechanism: opening a library registers it in the
        store under its id and stamps that id on what the library forms, changes, and
        serves. ``provenance`` records who produced it when the configuration is new to the
        store; see ``revise_mechanism``."""
        self.store = store
        self.llm = llm
        self.runner = runner
        self.policy = policy
        self.embedder = embedder
        self.language = language
        self.formers = (
            list(formers) if formers is not None else default_formers(llm, language=language)
        )
        self.adapter = adapter or (StrategySynthesis(llm) if llm is not None else DirectUse())
        self.retriever_options = retriever_options or {}
        self.selector_options = selector_options or {}
        self.sweep_every = max(1, sweep_every)
        self.maintainer = Maintainer(
            store,
            self.embedder,
            llm=llm,
            policy=policy,
            runner=runner,
            adapter=self.adapter,
            retriever_options=self.retriever_options,
            selector_options=self.selector_options,
            language=language,
        )
        indexed_with = store.get_meta("embedder")
        if indexed_with is None:
            if register_mechanism:
                store.set_meta("embedder", embedder_name(self.embedder))
        elif indexed_with != embedder_name(self.embedder):
            if not reindex:
                raise ValueError(
                    f"this library was indexed with the {indexed_with!r} embedder; open it with "
                    f"the same embedder, or pass reindex=True to re-embed with "
                    f"{embedder_name(self.embedder)!r}"
                )
            self.reindex()
        spec = mechanism.mechanism_spec(self)
        if register_mechanism:
            self.mechanism = mechanism.register(store, spec, provenance)
        else:
            active = mechanism.get(store, store.get_meta("mechanism:active"))
            self.mechanism = active or mechanism.MechanismRecord(
                id=mechanism.mechanism_id(spec), spec=spec
            )
        store.mechanism_id = self.mechanism.id

    def reindex(self) -> int:
        """Rebuild the index keys of admitted units with the current embedder (none: lexical)."""
        units = self.store.list_units(status="admitted")
        with meter() as metered, self.store.transaction():
            for unit in units:
                index_unit(self.store, self.embedder, unit)
            self.store.set_meta("embedder", embedder_name(self.embedder))
        self._spend("maintenance", metered.cost)
        return len(units)

    @classmethod
    def open(cls, path: str | Path = "agentexp.db", **kwargs: Any) -> ExperienceLibrary:
        return cls(SQLiteGraphStore(path), **kwargs)

    def fork(self, path: str | Path = ":memory:", **overrides: Any) -> ExperienceLibrary:
        """An independent copy of this library: same contents, same configuration unless
        overridden (``formers``, ``policy``, ``adapter``, ...). Changes to either do not reach
        the other, so evaluation conditions can start from one shared state. An override that
        changes the mechanism registers it in the copy; pass ``provenance`` to say who
        produced it."""
        settings = self._settings()
        settings.update(overrides)
        return ExperienceLibrary(self.store.clone(str(path)), **settings)

    def revise_mechanism(
        self, provenance: Provenance | None = None, **overrides: Any
    ) -> ExperienceLibrary:
        """Switch this store to a revised learning mechanism (new ``formers``, ``policy``,
        ``adapter``, options, ...) and return the library that runs it; stop using this one.
        The revision is registered with its parent and ``provenance``: who produced it
        (``human``, ``optimizer``, or ``agent``), from which trajectories, and how it was
        selected. A revision that changes nothing is refused."""
        settings = self._settings()
        settings.update(overrides)
        candidate = mechanism.mechanism_id(
            mechanism.mechanism_spec(_Configured(settings))
        )
        if candidate == self.mechanism.id:
            raise ValueError("the revision does not change the learning mechanism")
        return ExperienceLibrary(self.store, provenance=provenance, **settings)

    def mechanisms(self) -> list[tuple[mechanism.MechanismRecord, str]]:
        """The mechanisms this store has run, in order of activation, with when each became
        active."""
        return mechanism.history(self.store)

    def _settings(self) -> dict[str, Any]:
        return {
            "llm": self.llm,
            "embedder": self.embedder,
            "formers": self.formers,
            "adapter": self.adapter,
            "policy": self.policy,
            "runner": self.runner,
            "retriever_options": self.retriever_options,
            "selector_options": self.selector_options,
            "sweep_every": self.sweep_every,
            "language": self.language,
        }

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> ExperienceLibrary:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # --- trajectories and formation -------------------------------------------------------

    def add_trajectory(self, trajectory: Trajectory) -> Trajectory:
        self.store.put_trajectory(trajectory)
        return trajectory

    def form(
        self,
        trajectory: Trajectory,
        *,
        history: Sequence[Trajectory] | None = None,
        existing: Sequence[ExperienceUnit] | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> FormationResult:
        """Store the trajectory and the candidates formed from it. Nothing is admitted here.

        Without ``history``, the formers compare against earlier related episodes (same
        ``attempt_group``, or same ``task_family`` within compatible scope); for a trajectory
        already stored, only those stored before it. Without ``existing``, relevant retained
        experience ``R_k`` is supplied to LLM formers so they extract delta knowledge rather
        than restating what is already stored. ``progress(done, total)`` counts the formers
        run."""
        if history is None:
            history = self._comparable_history(trajectory)
        with meter() as metered:
            if existing is None:
                existing = self._existing_for_formation(trajectory)
            result = form(
                trajectory,
                self.formers,
                FormationContext(history=history, existing=existing),
                progress=progress,
            )
        return self._store_formation(trajectory, result, metered.cost)

    def _comparable_history(self, trajectory: Trajectory, limit: int = 20) -> list[Trajectory]:
        if trajectory.task_family is None and trajectory.attempt_group is None:
            return []

        def matches(t: Trajectory) -> bool:
            if t.id == trajectory.id or "invalidated" in t.tags or is_reading(t):
                return False
            if trajectory.attempt_group is not None and t.attempt_group == trajectory.attempt_group:
                return True
            if trajectory.task_family is None or t.task_family != trajectory.task_family:
                return False
            return trajectory.project is None or t.project in (trajectory.project, None)

        recent = getattr(self.store, "recent_trajectories", None)
        if callable(recent):
            return recent(limit=limit, before_id=trajectory.id, predicate=matches)
        stored = self.store.list_trajectories()
        position = next((i for i, t in enumerate(stored) if t.id == trajectory.id), None)
        return [t for t in stored[:position] if matches(t)][-limit:]

    def _existing_for_formation(
        self, trajectory: Trajectory, limit: int = 8
    ) -> list[ExperienceUnit]:
        """Retained experience ``R_k`` relevant to ``trajectory``: units supplied in its
        episode consultations first, followed by top retrieved admitted units."""
        if self.llm is None or not self.store.list_units(status="admitted"):
            return []
        found: dict[str, ExperienceUnit] = {}
        for event in self.store.list_usage():
            if event.trajectory_id != trajectory.id:
                continue
            for uid in [*(event.applied or []), *event.supplied]:
                unit = self.store.get_unit(uid)
                if unit is not None and unit.status == "admitted" and uid not in found:
                    found[uid] = unit
        if len(found) < limit:
            symptoms = list(dict.fromkeys(err for _, err in trajectory.errors()))
            query = Query(task=trajectory.task, symptoms=symptoms)
            for cand in self._retriever(trajectory.project).retrieve(query):
                if cand.unit.id not in found:
                    found[cand.unit.id] = cand.unit
                if len(found) >= limit:
                    break
        return list(found.values())[:limit]

    def learn_from_document(
        self,
        document: Document,
        *,
        focus: str = "",
        task_family: str | None = None,
        max_units: int = 12,
        max_windows: int = 20,
        window_chars: int = 25_000,
        strip_backmatter: bool = True,
        strip_boilerplate: bool = True,
        anchor_context: bool = True,
        section_aware: bool = True,
        review: bool = True,
        project: str | None = None,
        progress: quality.Progress | None = None,
    ) -> FormationResult:
        """Read an article or paper and store the candidates learned from it. The document is
        kept as a reading trajectory (one step per passage) that the candidates cite. Nothing
        is admitted here; what is learned has not been observed in execution.

        With ``review``, each stored candidate is then reviewed against the passages it cites
        (one model call each; see ``assess``). Reviews are kept apart from the units and
        their cost counts as evaluation, not formation.

        ``progress(stage, done, total)`` reports the windows read (``"read"``), then the
        candidates reviewed (``"review"``).

        A document that needs more than ``max_windows`` model calls to read is refused, not
        truncated; raise it to read a long one whole."""
        if self.llm is None:
            raise ValueError("learning from a document needs an LLM")
        trajectory = to_trajectory(
            document,
            task_family=task_family,
            project=project,
            strip_backmatter=strip_backmatter,
            strip_boilerplate=strip_boilerplate,
        )
        former = DocumentFormer(
            self.llm,
            focus=focus,
            language=self.language,
            max_units=max_units,
            window_chars=window_chars,
            progress=partial(progress, "read") if progress else None,
            anchor_context=anchor_context,
            section_aware=section_aware,
        )
        windows = len(former.windows(trajectory))
        if windows > max_windows:
            raise ReadLimitError(windows, max_windows)
        with meter() as metered:
            result = form(trajectory, [former], FormationContext())
        result = self._store_formation(trajectory, result, metered.cost)
        if review and result.units:
            report = partial(progress, "review") if progress else None
            if report is not None:
                report(0, len(result.units))
            run = review_units(
                self.store, self.llm, result.units, progress=report, language=self.language
            )
            result.errors += run.errors
            self._spend("evaluation", run.cost)
        return result

    def learn_from_documents(
        self,
        paths: Sequence[str | Path],
        *,
        directory: str | Path = "",
        focus: str = "",
        task_family: str | None = None,
        max_units: int = 12,
        max_windows: int = 20,
        window_chars: int = 25_000,
        strip_backmatter: bool = True,
        strip_boilerplate: bool = True,
        anchor_context: bool = True,
        section_aware: bool = True,
        review: bool = True,
        maintain: bool = True,
        skip_existing: bool = False,
        project: str | None = None,
        max_concurrency: int = 1,
        progress: quality.Progress | None = None,
        store_lock: Any | None = None,
    ) -> DocumentBatchResult:
        """Read multiple document files concurrently, store candidates, optionally review them
        concurrently, and optionally admit them via maintenance.

        ``max_concurrency`` bounds concurrent LLM calls in both extraction and review. Store
        reads and writes remain serialized (guarded by ``store_lock`` if given). A failure on
        one file is recorded on its item and does not abort the rest of the batch."""
        if self.llm is None:
            raise ValueError("learning from documents needs an LLM")
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")

        guard = store_lock if store_lock is not None else nullcontext()
        file_paths = [Path(p) for p in paths]
        batch = DocumentBatchResult(
            directory=Path(directory).as_posix() if directory else "",
            items=[DocumentBatchItem(path=p.as_posix()) for p in file_paths],
        )
        if not file_paths:
            return batch

        existing_sources: set[str] = set()
        if skip_existing:
            with guard:
                for traj in self.store.list_trajectories():
                    info = document_info(traj)
                    src = info.get("source") if info else None
                    if src:
                        existing_sources.add(src)
                        with suppress(OSError):
                            existing_sources.add(Path(src).resolve().as_posix())

        todo: list[tuple[int, Path]] = []
        for idx, path in enumerate(file_paths):
            if skip_existing:
                candidates = {path.as_posix()}
                with suppress(OSError):
                    candidates.add(path.resolve().as_posix())
                if candidates & existing_sources:
                    batch.items[idx].skipped = True
                    continue
            todo.append((idx, path))

        if not todo:
            return batch

        llm = self.llm
        workers = min(int(max_concurrency), len(todo))
        if progress is not None:
            progress("read", 0, len(todo))

        def extract_one(
            index: int, path: Path
        ) -> tuple[
            int, Document | None, Trajectory | None, FormationResult | None, Cost, str | None
        ]:
            try:
                doc = read_file(path)
                trajectory = to_trajectory(
                    doc,
                    task_family=task_family,
                    project=project,
                    strip_backmatter=strip_backmatter,
                    strip_boilerplate=strip_boilerplate,
                )
                former = DocumentFormer(
                    llm,
                    focus=focus,
                    language=self.language,
                    max_units=max_units,
                    window_chars=window_chars,
                    anchor_context=anchor_context,
                    section_aware=section_aware,
                )
                windows = len(former.windows(trajectory))
                if windows > max_windows:
                    raise DocumentError(
                        f"the document needs {windows} model calls to read (limit {max_windows}); "
                        "pass a shorter excerpt"
                    )
                with meter() as metered:
                    formed = form(trajectory, [former], FormationContext())
                return index, doc, trajectory, formed, metered.cost, None
            except Exception as exc:
                return index, None, None, None, Cost(), str(exc)

        done_read = 0
        if workers == 1:
            outcomes = [extract_one(idx, path) for idx, path in todo]
            for index, doc, trajectory, formed, cost, err in outcomes:
                self._record_batch_item(batch, index, doc, trajectory, formed, cost, err, guard)
                done_read += 1
                if progress is not None:
                    progress("read", done_read, len(todo))
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(extract_one, idx, path) for idx, path in todo]
                for fut in as_completed(futures):
                    index, doc, trajectory, formed, cost, err = fut.result()
                    self._record_batch_item(batch, index, doc, trajectory, formed, cost, err, guard)
                    done_read += 1
                    if progress is not None:
                        progress("read", done_read, len(todo))

        # Preserve deterministic item order in aggregated units/rejected/errors.
        for item in batch.items:
            batch.units.extend(item.units)
            batch.rejected.extend(item.rejected)
            batch.errors.extend(item.errors)

        if review and batch.units:
            report_review = partial(progress, "review") if progress else None
            if report_review is not None:
                report_review(0, len(batch.units))
            run = review_units(
                self.store,
                llm,
                batch.units,
                progress=report_review,
                language=self.language,
                max_concurrency=max_concurrency,
                store_lock=store_lock,
            )
            batch.errors.extend(run.errors)
            batch.evaluation_cost = run.cost
            with guard:
                self._spend("evaluation", run.cost)

        if maintain and batch.units:
            if progress is not None:
                progress("admit", 0, len(batch.units))
            with guard:
                plan = self.maintain(batch.units, sweep=False)
            batch.plan = plan
            batch.maintenance_cost = plan.cost
            if progress is not None:
                progress("admit", len(batch.units), len(batch.units))

        return batch

    def _record_batch_item(
        self,
        batch: DocumentBatchResult,
        index: int,
        doc: Document | None,
        trajectory: Trajectory | None,
        formed: FormationResult | None,
        cost: Cost,
        err: str | None,
        guard: Any,
    ) -> None:
        item = batch.items[index]
        if err is not None or doc is None or trajectory is None or formed is None:
            item.error = err or "failed to read document"
            batch.errors.append(f"{item.path}: {item.error}")
            return
        with guard:
            stored = self._store_formation(trajectory, formed, cost)
        item.title = doc.title
        item.kind = doc.kind
        item.trajectory_id = trajectory.id
        item.passages = len(trajectory.steps)
        item.units = list(stored.units)
        item.rejected = list(stored.rejected)
        item.errors = list(stored.errors)
        item.cost = cost
        batch.formation_cost = batch.formation_cost + cost

    def learn_from_directory(
        self,
        directory: str | Path,
        *,
        recursive: bool = True,
        extensions: Sequence[str] = DOCUMENT_EXTENSIONS,
        focus: str = "",
        task_family: str | None = None,
        max_units: int = 12,
        max_windows: int = 20,
        window_chars: int = 25_000,
        strip_backmatter: bool = True,
        strip_boilerplate: bool = True,
        anchor_context: bool = True,
        section_aware: bool = True,
        review: bool = True,
        maintain: bool = True,
        skip_existing: bool = False,
        project: str | None = None,
        max_concurrency: int = 1,
        progress: quality.Progress | None = None,
        store_lock: Any | None = None,
    ) -> DocumentBatchResult:
        """Discover readable documents (txt/md/pdf/html) under ``directory`` and learn from
        them in parallel up to ``max_concurrency``."""
        paths = discover_documents(directory, recursive=recursive, extensions=extensions)
        return self.learn_from_documents(
            paths,
            directory=directory,
            focus=focus,
            task_family=task_family,
            max_units=max_units,
            max_windows=max_windows,
            window_chars=window_chars,
            strip_backmatter=strip_backmatter,
            strip_boilerplate=strip_boilerplate,
            anchor_context=anchor_context,
            section_aware=section_aware,
            review=review,
            maintain=maintain,
            skip_existing=skip_existing,
            project=project,
            max_concurrency=max_concurrency,
            progress=progress,
            store_lock=store_lock,
        )

    def _store_formation(
        self, trajectory: Trajectory, result: FormationResult, cost: Cost
    ) -> FormationResult:
        result.cost = cost
        result.source = trajectory
        self._spend("formation", result.cost)
        with self.store.transaction():
            self.store.put_trajectory(trajectory)
            for replay in result.trajectories:
                self.store.put_trajectory(replay)
            for i, unit in enumerate(result.units):
                stamp: dict[str, Any] = {}
                if unit.mechanism_id is None:
                    stamp["mechanism_id"] = self.mechanism.id
                if unit.project is None and trajectory.project is not None:
                    stamp["project"] = trajectory.project  # scoped like the episode
                if stamp:
                    unit = unit.model_copy(update=stamp)
                    result.units[i] = unit
                self.store.put_unit(unit, operation="propose", reason=f"formed by {unit.formed_by}")
            for relation in result.relations:
                self.store.add_relation(relation)
        return result

    def assess(
        self,
        units: Sequence[ExperienceUnit | str] | None = None,
        *,
        status: Status | list[Status] | None = None,
        review: quality.ReviewMode = "none",
        diagnostics: bool = True,
        queries: Sequence[str] = (),
        reference: QualityReference | dict[str, Any] | None = None,
        coherence: bool = False,
        judge: bool = False,
        aces: bool = False,
        max_groups: int | None = None,
        before_coherence: CoherenceResult | None = None,
        progress: quality.Progress | None = None,
    ) -> quality.QualityReport:
        """Read experience quality three ways, reported side by side and never combined (see
        ``agentexp.evaluation.quality``): the model's review of each unit, the structural
        diagnostics, and the audit against ``reference``, declared beforehand.

        ``review="missing"`` reviews the units without a current review and ``"all"`` every
        one of them (one model call each); each review is stored as its own record. Nothing
        else is written: no unit, status, or reliability changes. ``queries``, a
        representative set of requests, enables the unreachable check; ``coherence`` checks
        candidate pairs when the reference declares no groups; ``judge`` lets the model
        settle open audit items and ``aces`` adds the ACES rubric to actionability."""
        if isinstance(reference, dict):
            reference = QualityReference.model_validate(reference)
        report = quality.assess(
            self.store,
            llm=self.llm,
            embedder=self.embedder,
            retriever_options=self.retriever_options,
            units=units,
            status=status,
            review=review,
            diagnostics=diagnostics,
            queries=queries,
            reference=reference,
            coherence=coherence,
            judge=judge,
            aces=aces,
            max_groups=max_groups,
            before_coherence=before_coherence,
            progress=progress,
            language=self.language,
        )
        self._spend("evaluation", report.cost)
        return report

    def review_of(self, unit_id: str) -> Review | None:
        """The unit's latest review that still applies to its guidance and conditions."""
        unit = self.get(unit_id)
        return current_reviews(self.store, [unit]).get(unit_id) if unit else None

    def _unit(self, unit: ExperienceUnit | str) -> ExperienceUnit | None:
        return self.store.get_unit(unit if isinstance(unit, str) else unit.id)

    def import_skills(
        self, path: str | Path, *, project: str | None = None
    ) -> list[ExperienceUnit]:
        """Authored skills enter as candidates; ``maintain()`` decides on admission."""
        return self.add_skills(import_skills(path), project=project)

    def add_skills(
        self, units: Sequence[ExperienceUnit], *, project: str | None = None
    ) -> list[ExperienceUnit]:
        """Store skills loaded as authored units (see ``agentexp.io.skills``) as candidates."""
        units = [u.model_copy(update={"project": project}) for u in units]
        with self.store.transaction():
            for unit in units:
                self.store.put_unit(unit, operation="import", reason="authored skill")
        return units

    def import_pack(self, path: str | Path, *, project: str | None = None) -> dict[str, int]:
        return import_pack(self.store, path, project=project)

    # --- projects -------------------------------------------------------------------------

    def create_project(
        self, name: str, *, description: str = "", path: str | None = None
    ) -> Project:
        project = Project(name=name.strip(), description=description, path=path or None)
        if not project.name:
            raise ValueError("a project needs a name")
        # Names are how the CLI and MCP refer to projects, so two must not share one.
        if any(p.name == project.name for p in self.store.list_projects()):
            raise ValueError(f"a project named {project.name!r} exists")
        self.store.put_project(project)
        return project

    def projects(self) -> list[Project]:
        return self.store.list_projects()

    def project(self, ref: str) -> Project | None:
        """A project by id, or else by name."""
        found = self.store.get_project(ref)
        if found is not None:
            return found
        return next((p for p in self.store.list_projects() if p.name == ref), None)

    def set_project(
        self,
        unit_id: str,
        project: str | None,
        reason: str = "",
        *,
        validate_project: bool = True,
    ) -> ExperienceUnit:
        """Scope a unit to a project, or make it general (``None``). A versioned update with
        history, so it can be rolled back; the guidance is not touched, so authored units may
        be rescoped too."""
        unit = self.store.get_unit(unit_id)
        if unit is None:
            raise KeyError(unit_id)
        if validate_project and project is not None and self.store.get_project(project) is None:
            raise KeyError(project)
        if unit.project == project:
            return unit
        return self.store.update_unit(
            unit.model_copy(update={"project": project}),
            operation="rescope",
            reason=reason or f"scoped to {project or 'general'}",
        )

    def backfill_source_times(
        self, *, venues: Mapping[str, str] | None = None, dry_run: bool = False
    ) -> list[tuple[str, str]]:
        """Set ``source_time`` on units learned from a document before it was recorded: the
        publication time the reading trajectory holds, else one a paper id (arXiv, ACL
        Anthology) in the document's source path, URL or title implies. No model is asked and
        nothing is guessed: a unit whose document gives no time keeps none.

        ``venues`` maps a fragment of a source path, URL or title (case ignored) to the time
        its documents are dated by, such as ``{"ACL26": "2026-01-05"}`` for papers kept under
        ``papers/ACL26/``: a person's statement about a collection, so it is applied whatever
        the unit holds, and the first fragment found wins. Without a matching venue, only a
        unit with no ``source_time`` is set.

        Each change is a versioned update with history (``source_time``), so it can be rolled
        back; guidance is not touched. Returns ``(unit_id, source_time)`` for every unit set,
        or with ``dry_run`` that would be."""
        given: list[tuple[str, str]] = []
        for fragment, time in (venues or {}).items():
            parsed = parse_source_time(time)
            if not fragment.strip() or parsed is None:
                raise ValueError(f"a venue needs a name and a date: {fragment!r}={time!r}")
            given.append((fragment.strip().casefold(), parsed))
        documents: dict[str, tuple[str | None, list[str]]] = {}

        def of_trajectory(trajectory_id: str) -> tuple[str | None, list[str]]:
            """What the reading records: its publication time and its names."""
            if trajectory_id not in documents:
                trajectory = self.store.get_trajectory(trajectory_id)
                info = (document_info(trajectory) if trajectory else None) or {}
                names = [str(n) for n in (info.get("source"), info.get("title")) if n]
                documents[trajectory_id] = (parse_source_time(info.get("published")), names)
            return documents[trajectory_id]

        def venue(names: list[str]) -> str | None:
            folded = [n.replace("\\", "/").casefold() for n in names]
            return next((t for f, t in given if any(f in n for n in folded)), None)

        found: list[tuple[str, str]] = []
        for unit in self.store.list_units():
            if not (unit.source or "").startswith("doc:"):
                continue
            read = [of_trajectory(t) for t in dict.fromkeys(e.trajectory_id for e in unit.evidence)]
            names = [n for _, ns in read for n in ns] + [unit.source.removeprefix("doc:")]
            time = venue(names)
            if time is None and unit.source_time is None:
                time = next((t for t, _ in read if t), None) or published_from_name(*names)
            if time and time != unit.source_time:
                found.append((unit.id, time))
        if not dry_run:
            with self.store.transaction():
                for unit_id, time in found:
                    unit = self.store.get_unit(unit_id)
                    if unit is not None:
                        self.store.update_unit(
                            unit.model_copy(update={"source_time": time}),
                            operation="source_time",
                            reason=f"publication time of the source document: {time}",
                        )
        return found

    def delete_project(self, project_id: str) -> None:
        """Remove a project: its units become general (each a rescope with history) and its
        sessions move outside any project."""
        with self.store.transaction():
            for unit in self.store.list_units():
                if unit.project == project_id:
                    self.set_project(unit.id, None, "project deleted")
            for session in self.store.list_sessions(project=project_id):
                self.store.put_session(session.model_copy(update={"project": None}))
            self.store.delete_project(project_id)

    def export_pack(self, path: str | Path, *, status: Status | list[Status] | None = "admitted"):
        return export_pack(self.store, path, status=status)

    # --- maintenance ----------------------------------------------------------------------

    def maintain(
        self,
        candidates: Sequence[ExperienceUnit] | None = None,
        *,
        dry_run: bool = False,
        sweep: bool = True,
    ) -> MaintenancePlan:
        plan = self.maintainer.maintain(candidates, dry_run=dry_run, sweep=sweep)
        self._spend("maintenance", plan.cost)
        return plan

    def invalidate(self, trajectory_id: str, reason: str, *, dry_run: bool = False):
        """Withdraw a trajectory as evidence and repair the units built on it."""
        plan = self.maintainer.invalidate(trajectory_id, reason, dry_run=dry_run)
        self._spend("maintenance", plan.cost)
        return plan

    def relabel(
        self,
        trajectory_id: str,
        outcome: Outcome,
        *,
        feedback: Sequence[Feedback] = (),
        reason: str = "",
        dry_run: bool = False,
    ) -> MaintenancePlan:
        """Correct a trajectory's outcome after the fact (a delayed or audited verdict)."""
        plan = self.maintainer.relabel(
            trajectory_id, outcome, feedback=feedback, reason=reason, dry_run=dry_run
        )
        self._spend("maintenance", plan.cost)
        return plan

    def costs(self) -> dict[str, Cost]:
        """What the library has spent so far: on consultations (from their usage events), on
        formation, on maintenance (``maintain`` and every other operation of this facade that
        changes or re-indexes units: restores, region consolidation, source corrections,
        rollbacks, re-indexing), and on evaluation (``assess`` and the reviews of
        ``learn_from_document``). Set the first three against the task benefit to judge
        whether experience pays off."""
        consultation = sum(
            (e.cost for e in self.store.list_usage() if e.cost is not None), Cost()
        )
        return {
            "consultation": consultation,
            "formation": self._spent("formation"),
            "maintenance": self._spent("maintenance"),
            "evaluation": self._spent("evaluation"),
        }

    def _spent(self, kind: str) -> Cost:
        raw = self.store.get_meta(f"cost:{kind}")
        return Cost.model_validate_json(raw) if raw else Cost()

    def _spend(self, kind: str, cost: Cost | None) -> None:
        if cost is not None:
            with self.store.transaction():
                self.store.set_meta(
                    f"cost:{kind}", (self._spent(kind) + cost).model_dump_json()
                )

    def _sweep_due(self) -> bool:
        """Count closed-loop episodes in the store, so the schedule survives reopening."""
        with self.store.transaction():
            count = int(self.store.get_meta("episodes_since_sweep") or 0) + 1
            due = count >= self.sweep_every
            self.store.set_meta("episodes_since_sweep", "0" if due else str(count))
            return due

    def retire(self, unit_id: str, reason: str) -> ExperienceUnit:
        return self.maintainer.retire(unit_id, reason)

    def rollback(self, unit_id: str, version: int) -> ExperienceUnit:
        """Forced restore of an earlier version, without checks."""
        with meter() as metered:  # an admitted version is indexed again
            unit = self.maintainer.rollback(unit_id, version)
        self._spend("maintenance", metered.cost)
        return unit

    def restore(self, unit_id: str, reason: str) -> MaintenancePlan:
        """Bring an archived (retired) unit back through admission checks."""
        plan = self.maintainer.restore(unit_id, reason)
        self._spend("maintenance", plan.cost)
        return plan

    def consolidate_region(
        self, unit_ids: Sequence[str], *, dry_run: bool = False
    ) -> MaintenancePlan:
        """Replace related units jointly, if the replacement passes the region checks;
        ``plan.notes`` says why not otherwise."""
        plan = self.maintainer.consolidate_region(unit_ids, dry_run=dry_run)
        self._spend("maintenance", plan.cost)
        return plan

    def rollback_region(self, region_id: str, reason: str = "region rolled back") -> None:
        with meter() as metered:  # the restored units are indexed again
            self.maintainer.rollback_region(region_id, reason)
        self._spend("maintenance", metered.cost)

    def purge(self, unit_id: str, reason: str) -> HistoryRecord:
        """Delete a retired or rejected unit irreversibly, leaving a tombstone."""
        return self.maintainer.purge(unit_id, reason)

    def relate(
        self,
        src: str,
        dst: str,
        type: RelationType,
        *,
        check: RelationCheck = "declared",
        note: str = "",
    ) -> Relation:
        relation = Relation(type=type, src=src, dst=dst, check=check, note=note)
        self.store.add_relation(relation)
        return relation

    # --- utilization ----------------------------------------------------------------------

    def utilize(
        self,
        task: str,
        history: Sequence[Step] = (),
        context: Context | None = None,
        *,
        subgoal: str | None = None,
        trigger: Trigger | None = None,
        next_action: str | None = None,
        episode_id: str | None = None,
        task_family: str | None = None,
        adapter: Adapter | None = None,
    ) -> SituatedGuidance:
        """Supply situated guidance for the current decision, or none. Without a ``trigger``
        the call itself is the (manual) decision to consult."""
        context = context or Context()
        trigger_label = "manual"
        if trigger is not None:
            decision = trigger.decide(TriggerState(task, history, next_action))
            if not decision.consult:
                return SituatedGuidance(
                    decision="not_triggered", reason=f"{trigger.name} did not fire"
                )
            trigger_label = f"{trigger.name}: {decision.reason}"
        query = Query.from_history(task, history, subgoal=subgoal, next_action=next_action)
        return self._consult(
            query,
            context,
            trigger_label,
            len(history),
            episode_id,
            task_family,
            adapter=adapter,
        ).guidance

    def consult_inspected(
        self, task: str, context: Context | None = None, *, points: Sequence[str] = ()
    ) -> Inspection:
        """``utilize`` at the start of a task, returning also what was retrieved and excluded.
        Unlike ``inspect`` followed by ``utilize``, it selects once, so what it reports is
        what was supplied, and a judge is asked once. ``points`` are the decisions the task
        turns on (``Query.points``), each searched as a focus of its own; they share one
        selection, one delivery budget, and one usage event."""
        context = context or Context()
        query = Query(task=task, points=[p.strip() for p in points if p.strip()])
        return self._consult(query, context, "manual", 0, None, None)

    def _consult(
        self,
        query: Query,
        context: Context,
        trigger_label: str,
        step: int,
        episode_id: str | None,
        task_family: str | None,
        *,
        adapter: Adapter | None = None,
    ) -> Inspection:
        active_adapter = adapter or self.adapter
        with meter() as metered:
            candidates, selection = self._select(query, context, self.selector_options)
            guidance = active_adapter.adapt(selection, query, context)
        if episode_id is not None:
            guidance = self._mark_repeated(guidance, episode_id)
        # A revised unit keeps its id and an adapted one reads differently in every task, so
        # the id alone does not say what the agent was given.
        event = UsageEvent(
            task=query.task,
            episode_id=episode_id,
            step=step,
            executor=context.executor,
            task_family=task_family or context.task_family,
            project=context.project,
            trigger=trigger_label,
            retrieved=selection.retrieved,
            selected=[s.unit.id for s in selection.items],
            supplied=guidance.unit_ids(),
            versions={i.unit_id: i.version for i in guidance.items},
            supplied_text={
                i.unit_id: i.text for i in guidance.items if i.adapted or i.condensed
            },
            cost=metered.cost,
            mechanism_id=self.mechanism.id,
            explored=selection.explored,
        )
        self.store.put_usage(event)
        guidance = guidance.model_copy(update={"usage_id": event.id})
        return Inspection(
            query=query, candidates=candidates, selection=selection, guidance=guidance
        )

    def inspect(
        self,
        task: str,
        history: Sequence[Step] = (),
        context: Context | None = None,
        *,
        subgoal: str | None = None,
        next_action: str | None = None,
        points: Sequence[str] = (),
        on_stage: StageHook | None = None,
    ) -> Inspection:
        """What a consultation would retrieve, select, exclude (and why), and supply, for
        inspection and debugging. Records no usage and does not advance the exploration
        schedule, so it ranks with observed gain as a regular turn would. ``points`` are the
        decisions the task turns on, as in ``consult_inspected``; ``on_stage(stage, data)``
        is told each step as it starts and ends (see ``StageHook``)."""
        context = context or Context()
        note = on_stage or _quiet
        query = Query.from_history(task, history, subgoal=subgoal, next_action=next_action)
        query.points = [p.strip() for p in points if p.strip()]
        note("query", query)
        options = {**self.selector_options, "explore_every": 0}
        candidates, selection = self._select(query, context, options, note)
        note("adapt", None)
        guidance = self.adapter.adapt(selection, query, context)
        note("adapted", guidance)
        return Inspection(
            query=query, candidates=candidates, selection=selection, guidance=guidance
        )

    def _select(
        self,
        query: Query,
        context: Context,
        options: dict[str, Any],
        note: StageHook | None = None,
    ) -> tuple[list[Candidate], Selection]:
        """Retrieve and select. When every candidate of the pool is excluded, search once
        more past it, so that something applicable ranked below can still be found."""
        note = note or _quiet
        retriever = self._retriever(context.project)
        note("retrieve", None)
        candidates = retriever.retrieve(query)
        note("retrieved", candidates)
        note("select", None)
        selection = Selector(self.store, **options).select(candidates, context, query)
        note("selected", selection)
        if selection.decision != "renew_search":
            return candidates, selection
        retriever = self._retriever(context.project)
        retriever.exclude |= set(selection.retrieved)
        retriever.search_budget *= 2  # the units already seen count against it
        note("retrieve", "again")
        more = retriever.retrieve(query)
        note("retrieved", more)
        if not more:
            return candidates, selection.model_copy(update={"searches": 2})
        # The retry is the same selection turn: it does not advance exploration.
        note("select", "again")
        again = Selector(self.store, **{**options, "explore_every": 0}).select(more, context, query)
        note("selected", again)
        return candidates + more, again.model_copy(
            update={
                "retrieved": selection.retrieved + again.retrieved,
                "excluded": selection.excluded + again.excluded,
                "conflicts": selection.conflicts + again.conflicts,
                "explored": selection.explored,
                "searches": 2,
            }
        )

    def _mark_repeated(self, guidance: SituatedGuidance, episode_id: str) -> SituatedGuidance:
        """Mark what the episode has been given before. It is still supplied: the agent may no
        longer have it in view, and a pitfall matters again before the action it concerns."""
        seen = {
            pair for e in self.store.usage_for_episode(episode_id) for pair in e.versions.items()
        }
        items = [
            i.model_copy(update={"repeated": (i.unit_id, i.version) in seen})
            for i in guidance.items
        ]
        return guidance.model_copy(update={"items": items})

    def revise(
        self,
        guidance: SituatedGuidance,
        feedback: str,
        task: str,
        history: Sequence[Step] = (),
        context: Context | None = None,
        *,
        max_revisions: int = 2,
    ) -> SituatedGuidance:
        """Re-adapt guidance within the episode after feedback. Needs an LLM; writes no unit.
        What the agent now reads and what it cost are added to the consultation's usage event.
        After ``max_revisions`` of one consultation nothing is supplied: a mismatch that
        rewriting has not resolved calls for consulting again or going on without."""
        if self.llm is None:
            raise LLMError("revise() needs an LLM")
        if guidance.is_empty():
            return guidance
        event = self.store.get_usage(guidance.usage_id) if guidance.usage_id else None
        if event is not None and len(event.revisions) >= max_revisions:
            return SituatedGuidance(
                decision="none",
                reason=f"revision budget of {max_revisions} exhausted; consult again or "
                "continue without this guidance",
                usage_id=guidance.usage_id,
            )
        query = Query.from_history(task, history)
        with meter() as metered:
            revised = FeedbackRevision(self.llm).revise(
                guidance, feedback, query, context or Context()
            )
        if event is not None:
            record = Revision(
                feedback=feedback, supplied_text={i.unit_id: i.text for i in revised.items}
            )
            self.store.put_usage(
                event.model_copy(
                    update={
                        "revisions": [*event.revisions, record],
                        "cost": (event.cost or Cost()) + metered.cost,
                    }
                )
            )
        return revised

    def record_outcome(
        self,
        usage_id: str,
        *,
        outcome: Outcome | None = None,
        applied: Sequence[str] | None = None,
        trajectory: Trajectory | None = None,
    ) -> UsageEvent:
        """Report how the episode ended and which supplied units the agent actually applied.
        Only applied units with an outcome count toward utility."""
        event = self.store.get_usage(usage_id)
        if event is None:
            raise KeyError(f"no usage event {usage_id}")
        updates: dict[str, Any] = {}
        if trajectory is not None:
            self.store.put_trajectory(trajectory)
            updates["trajectory_id"] = trajectory.id
            outcome = outcome or trajectory.outcome
        if outcome is not None:
            updates["outcome"] = outcome
        if applied is not None:
            updates["applied"] = [u for u in applied if u in event.supplied]
        event = event.model_copy(update=updates)
        self.store.put_usage(event)
        return event

    def search(self, text: str, *, limit: int = 10) -> list[Candidate]:
        """Raw retrieval for inspection; records no usage."""
        return self._retriever().retrieve(Query(task=text))[:limit]

    def utility(self, unit_id: str, *, executor: str | None = None) -> UtilityEstimate:
        """Success rate of episodes that applied the unit (used for ranking)."""
        return utility(self.store, unit_id, executor=executor)

    def utility_gain(self, unit_id: str, *, executor: str | None = None) -> UtilityGain:
        """Success with the unit applied versus without it, within task families."""
        return utility_gain(self.store, unit_id, executor=executor)

    def episode(
        self,
        task: str,
        context: Context | None = None,
        *,
        mode: Literal["closed_loop", "frozen"] = "closed_loop",
        trigger: Trigger | None = None,
        task_family: str | None = None,
        attempt_group: str | None = None,
    ) -> Episode:
        """``attempt_group`` ties retries of the same goal together; pass the same value for
        each attempt so formation can compare them."""
        return Episode(
            self, task, context or Context(), mode, trigger, task_family, attempt_group
        )

    def _retriever(self, project: str | None = None) -> Retriever:
        return Retriever(self.store, self.embedder, project=project, **self.retriever_options)

    # --- inspection -----------------------------------------------------------------------

    def get(self, unit_id: str) -> ExperienceUnit | None:
        return self.store.get_unit(unit_id)

    def units(
        self, *, status: Status | list[Status] | None = None, form: Form | None = None
    ) -> list[ExperienceUnit]:
        return self.store.list_units(status=status, form=form)

    def stats(self) -> dict[str, Any]:
        by_status, by_form = self.store.unit_counts()
        return {
            "units": by_status,
            "admitted_by_form": by_form,
            "trajectories": self.store.trajectory_count(),
            "consultations": self.store.usage_count(),
            "mechanism": self.mechanism.id,
        }


StageHook = Callable[[str, Any], None]
"""``on_stage(stage, data)`` of ``inspect``: each step as it starts, then as it ends with its
result: ``query`` (the ``Query``), ``retrieve`` / ``retrieved`` (the candidates), ``select`` /
``selected`` (the ``Selection``), ``adapt`` / ``adapted`` (the ``SituatedGuidance``). A
search renewed past an all-excluded pool starts ``retrieve`` and ``select`` again with data
``"again"``. Model calls of a step happen between its start and its end."""


def _quiet(stage: str, data: Any) -> None:
    return None


@dataclass
class Inspection:
    """One consultation laid open: the query, every retrieved candidate with its score and
    source, the selection (with excluded units and reasons), and the guidance supplied."""

    query: Query
    candidates: list[Candidate]
    selection: Selection
    guidance: SituatedGuidance


class _Configured:
    """Settings seen as a library, to compute a mechanism spec before building one."""

    def __init__(self, settings: dict[str, Any]) -> None:
        formers = settings["formers"]
        self.language = settings["language"]
        self.formers = (
            list(formers)
            if formers is not None
            else default_formers(settings["llm"], language=self.language)
        )
        self.adapter = settings["adapter"] or (
            StrategySynthesis(self.llm) if self.llm is not None else DirectUse()
        )
        self.policy = settings["policy"]
        self.retriever_options = settings["retriever_options"] or {}
        self.selector_options = settings["selector_options"] or {}
        self.embedder = settings["embedder"]
        self.llm = settings["llm"]
        self.runner = settings["runner"]
        self.sweep_every = max(1, settings["sweep_every"])


class Episode:
    """Records one bounded attempt, links its consultations to its outcome, and in
    ``closed_loop`` mode forms and maintains experience from it when it ends. ``frozen`` mode
    is fixed-repository reuse: the library's units do not change."""

    def __init__(
        self,
        library: ExperienceLibrary,
        task: str,
        context: Context,
        mode: Literal["closed_loop", "frozen"],
        trigger: Trigger | None,
        task_family: str | None,
        attempt_group: str | None = None,
    ) -> None:
        self.id = new_id("ep")
        self.library = library
        self.task = task
        self.context = context
        self.mode = mode
        self.trigger = trigger or default_trigger()
        self.task_family = task_family
        self.attempt_group = attempt_group
        self.steps: list[Step] = []
        self.usage_ids: list[str] = []
        self._applied: set[str] | None = None
        self.trajectory: Trajectory | None = None
        self.formation: FormationResult | None = None
        self.plan: MaintenancePlan | None = None

    def __enter__(self) -> Episode:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if self.trajectory is None:
            self.finish("failure" if exc_type else "unknown", end="terminated")

    def record(self, step: Step) -> None:
        self.steps.append(step)

    def consult(
        self, *, subgoal: str | None = None, next_action: str | None = None
    ) -> SituatedGuidance:
        """Consult explicitly, regardless of the trigger; with ``next_action``, about the
        action the agent is about to take."""
        return self._utilize(subgoal=subgoal, trigger=None, next_action=next_action)

    def maybe_consult(
        self, *, next_action: str | None = None, subgoal: str | None = None
    ) -> SituatedGuidance:
        """Consult if the episode's trigger fires (task start, error, a loop, irreversible
        action)."""
        return self._utilize(subgoal=subgoal, trigger=self.trigger, next_action=next_action)

    def _utilize(self, **kwargs: Any) -> SituatedGuidance:
        guidance = self.library.utilize(
            self.task,
            self.steps,
            self.context,
            episode_id=self.id,
            task_family=self.task_family,
            **kwargs,
        )
        if guidance.usage_id:
            self.usage_ids.append(guidance.usage_id)
        return guidance

    def revise(self, guidance: SituatedGuidance, feedback: str) -> SituatedGuidance:
        """Re-adapt guidance of this episode after feedback (see ``ExperienceLibrary.revise``)."""
        return self.library.revise(guidance, feedback, self.task, self.steps, self.context)

    def mark_applied(self, unit_ids: Sequence[str]) -> None:
        """Report which supplied units the agent actually followed."""
        self._applied = (self._applied or set()) | set(unit_ids)

    def finish(
        self,
        outcome: Outcome,
        *,
        feedback: Sequence[Feedback] = (),
        output: str | None = None,
        end: EpisodeEnd = "completed",
    ) -> Trajectory:
        self.trajectory = Trajectory(
            task=self.task,
            steps=self.steps,
            output=output,
            feedback=list(feedback),
            outcome=outcome,
            end=end,
            executor=Executor(model=self.context.executor, tools=self.context.tools or []),
            task_family=self.task_family or self.context.task_family,
            project=self.context.project,
            attempt_group=self.attempt_group,
        )
        self.library.add_trajectory(self.trajectory)
        for usage_id in self.usage_ids:
            event = self.library.store.get_usage(usage_id)
            if event is None:
                continue
            applied = (
                None if self._applied is None else [u for u in event.supplied if u in self._applied]
            )
            self.library.record_outcome(
                usage_id, outcome=outcome, applied=applied, trajectory=self.trajectory
            )
        if self.mode == "closed_loop":
            self.formation = self.library.form(self.trajectory)
            sweep = self.library._sweep_due()
            # Without a sweep, admit only what this episode formed; leftovers wait for one.
            self.plan = self.library.maintain(
                None if sweep else self.formation.units, sweep=sweep
            )
        return self.trajectory
