"""Formation: Form(T_k, R_k, H_<k) -> candidate units E_k."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from agentexp.formation.base import (
    DEFAULT_LANGUAGE,
    FormationContext,
    FormationResult,
    Former,
)
from agentexp.formation.checks import check_candidate
from agentexp.formation.corrective import CorrectiveFormer
from agentexp.formation.document import DocumentFormer
from agentexp.formation.lesson import (
    ContrastiveLessonFormer,
    GeneralizingLessonFormer,
    ReflectiveLessonFormer,
)
from agentexp.formation.precedent import PrecedentFormer
from agentexp.formation.procedure import ProcedureFormer, Verifier
from agentexp.llm.base import LLM, LLMError
from agentexp.model import (
    EvidenceRef,
    ExperienceUnit,
    Lesson,
    Precedent,
    Procedure,
    Relation,
    Trajectory,
)


def default_formers(
    llm: LLM | None = None, *, language: str = DEFAULT_LANGUAGE
) -> list[Former]:
    """Without an LLM, heuristic formers keep a trajectory precedent, observed repairs, and
    action steps. With an LLM, reflection, comparison, generalization, and parameterized
    procedures replace raw case-bound precedents (pass ``PrecedentFormer`` explicitly in
    ``formers`` when precedents are wanted alongside an LLM)."""
    if llm is None:
        return [
            PrecedentFormer(language),
            CorrectiveFormer(None, language=language),
            ProcedureFormer(None, language=language),
        ]
    return [
        CorrectiveFormer(llm, language=language),
        ProcedureFormer(llm, language=language),
        ReflectiveLessonFormer(llm, language=language),
        ContrastiveLessonFormer(llm, language=language),
        GeneralizingLessonFormer(llm, language=language),
    ]


def form(
    trajectory: Trajectory,
    formers: Sequence[Former] | None = None,
    context: FormationContext | None = None,
    *,
    progress: Callable[[int, int], None] | None = None,
) -> FormationResult:
    """Run the formers and keep the candidates that pass the formation checks.
    ``progress(done, total)`` counts the formers run."""
    context = context or FormationContext()
    formers = default_formers() if formers is None else formers
    raw = FormationResult()
    for done, former in enumerate(formers):
        if progress is not None:
            progress(done, len(formers))
        try:
            raw.extend(former.form(trajectory, context))
        except LLMError as exc:
            raw.errors.append(f"{former.name}: {exc}")
    if progress is not None:
        progress(len(formers), len(formers))

    known = {t.id: t for t in context.history}
    known.update({t.id: t for t in raw.trajectories})
    known[trajectory.id] = trajectory
    result = FormationResult(
        trajectories=raw.trajectories, rejected=raw.rejected, errors=raw.errors
    )
    for unit in raw.units:
        problems = check_candidate(unit, known)
        if problems:
            result.rejected.append((unit, "; ".join(problems)))
        else:
            result.units.append(_with_producers(unit, trajectory, known))
    kept = {u.id for u in result.units}
    result.relations = [r for r in raw.relations if r.src in kept and r.dst in kept]
    result.relations += link_implementations(result.units, trajectory)
    return result


def link_implementations(
    units: Sequence[ExperienceUnit], trajectory: Trajectory
) -> list[Relation]:
    """``implemented_by`` from each lesson to each procedure formed from the same run whose
    steps carried it out: every step the lesson cites lies within the span the procedure was
    drawn from. The link is observed, not judged: the run did what the lesson says by following
    the procedure. A lesson that cites another run (contrastive, generalizing) is not linked,
    nor are units learned from a document, which name each problem once, as a lesson or as a
    procedure, so passages they share do not make one carry out the other."""
    last = len(trajectory.steps) - 1

    def spans(unit: ExperienceUnit) -> list[tuple[int, int]] | None:
        found = []
        for ref in unit.evidence:
            if ref.role != "supports":
                continue
            if ref.trajectory_id != trajectory.id:
                return None
            found.append(tuple(ref.step_span) if ref.step_span else (0, last))
        return found or None

    formed = [u for u in units if u.origin != "imported"]
    procedures = [
        (u, s) for u in formed if isinstance(u.guidance, Procedure) and (s := spans(u))
    ]
    links: list[Relation] = []
    for lesson in formed:
        if not isinstance(lesson.guidance, Lesson) or not (cited := spans(lesson)):
            continue
        for procedure, drawn in procedures:
            if all(any(a <= start and end <= b for a, b in drawn) for start, end in cited):
                links.append(
                    Relation(
                        type="implemented_by",
                        src=lesson.id,
                        dst=procedure.id,
                        check="observed",
                        evidence=[
                            EvidenceRef(trajectory_id=trajectory.id, step_span=span)
                            for span in cited
                        ],
                    )
                )
    return links


def _with_producers(
    unit: ExperienceUnit, trajectory: Trajectory, known: dict[str, Trajectory]
) -> ExperienceUnit:
    """Record the executor models whose trajectories the unit cites (or, citing none, the one
    it was formed from), unless the former already did."""
    if unit.producers:
        return unit
    cited = [e.trajectory_id for e in unit.evidence]
    if isinstance(unit.guidance, Precedent):
        cited.append(unit.guidance.trajectory_id)
    sources = [known[i] for i in cited if i in known] or [trajectory]
    models = sorted({t.executor.model for t in sources if t.executor.model})
    return unit.model_copy(update={"producers": models}) if models else unit


__all__ = [
    "ContrastiveLessonFormer",
    "DEFAULT_LANGUAGE",
    "CorrectiveFormer",
    "DocumentFormer",
    "FormationContext",
    "FormationResult",
    "Former",
    "GeneralizingLessonFormer",
    "PrecedentFormer",
    "ProcedureFormer",
    "ReflectiveLessonFormer",
    "Verifier",
    "check_candidate",
    "default_formers",
    "form",
    "link_implementations",
]
