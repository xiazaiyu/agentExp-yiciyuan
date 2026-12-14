"""Core records: trajectories, experience units E = <g, c, e, r>, relations, and usage events.

Names follow the survey. An experience unit's *form* is fixed by its guidance carrier:
a precedent is trajectory-level, a lesson semantic-level, and a procedure procedural-level.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from datetime import UTC, date, datetime
from typing import Annotated, Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator

Form = Literal["trajectory", "semantic", "procedural"]
ExperienceType = Literal["success", "failure", "comparative", "corrective"]
Granularity = Literal["task", "subtask", "step"]
Status = Literal["candidate", "deferred", "admitted", "rejected", "retired"]
Origin = Literal["agent_formed", "human_authored", "imported"]
CheckLevel = Literal["none", "support", "paired", "collection"]
FeedbackSource = Literal["env", "verifier", "human", "model", "self"]
Outcome = Literal["success", "failure", "partial", "unknown"]
EpisodeEnd = Literal["completed", "terminated", "budget_exhausted"]
ConditionKind = Literal["task", "environment", "tool", "permission", "executor"]
ApplicationFunction = Literal[
    "interpretation", "generation", "decision", "procedure_reuse", "evaluation"
]
RelationType = Literal[
    "derived_from",  # unit -> trajectory it is grounded in
    "implemented_by",  # lesson -> procedure that carries it out
    "fixed_by",  # failure -> observed correction
    "contradicts",
    "similar_to",
    "part_of",  # step or sub-procedure -> containing procedure
    "specializes",  # concrete unit -> more general unit
    "variant_of",  # variant -> shared base
    "requires",  # unit -> unit it depends on
    "alternative_to",
    "conflicts_with",
    "followed_by",  # operation -> possible continuation
    "merged_into",  # consolidated unit -> surviving unit
    "supersedes",  # newer unit -> replaced unit
]
RelationCheck = Literal["observed", "llm_judged", "similarity", "declared"]
StepSpan = tuple[int, int]

# Most to least independent of the executor's own judgment.
_SOURCE_ORDER: tuple[FeedbackSource, ...] = ("verifier", "env", "human", "model", "self")
_FORM_OF_KIND: dict[str, Form] = {
    "precedent": "trajectory",
    "lesson": "semantic",
    "procedure": "procedural",
}


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


_SOURCE_TIME = re.compile(
    r"(\d{4})(?:[-/.年](\d{1,2})(?:[-/.月](\d{1,2})日?|月)?)?(?:[T\s].*)?", re.DOTALL
)


def parse_source_time(value: str | date | None) -> str | None:
    """A publication time as ``YYYY``, ``YYYY-MM`` or ``YYYY-MM-DD``: as precise as the source
    states it and no more, so a paper dated only by year is not given a made-up day. Accepts
    dates, datetimes and strings such as ``2024-03-15T08:00:00Z``, ``2024/3``, ``2024年3月5日``;
    ``None`` when the value is empty or not a date."""
    if value is None:
        return None
    if isinstance(value, date):  # datetime is a date too
        return value.strftime("%Y-%m-%d")
    m = _SOURCE_TIME.fullmatch(str(value).strip())
    if not m:
        return None
    year, month, day = int(m.group(1)), m.group(2), m.group(3)
    if not 1000 <= year <= 9999:
        return None
    if month is None:
        return f"{year:04d}"
    if not 1 <= int(month) <= 12:
        return None
    if day is None:
        return f"{year:04d}-{int(month):02d}"
    try:
        return date(year, int(month), int(day)).isoformat()
    except ValueError:
        return None


def utcnow() -> datetime:
    return datetime.now(UTC)


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --- trajectories ---------------------------------------------------------------------------


class Step(_Record):
    """One action and the observation that followed it."""

    action: str = ""
    observation: str = ""
    thought: str | None = None
    error: str | None = None


class Feedback(_Record):
    """Feedback on the trajectory, or with ``step_span`` on the steps it evaluates: whether an
    action ran, whether it changed what it was meant to, and whether the task was completed
    are different findings, and a later failure does not undo an earlier step that worked."""

    source: FeedbackSource
    value: float | None = None
    text: str = ""
    step_span: StepSpan | None = None


class Executor(_Record):
    """The agent whose behavior experience is meant to guide."""

    model: str | None = None
    agent: str | None = None
    tools: list[str] = Field(default_factory=list)


class Trajectory(_Record):
    """T = (q, h, f): task request, interaction history, and available outcomes and feedback."""

    id: str = Field(default_factory=lambda: new_id("traj"))
    task: str
    steps: list[Step] = Field(default_factory=list)
    output: str | None = None
    feedback: list[Feedback] = Field(default_factory=list)
    outcome: Outcome = "unknown"
    end: EpisodeEnd = "completed"
    executor: Executor = Field(default_factory=Executor)
    environment: dict[str, Any] = Field(default_factory=dict)
    task_family: str | None = None
    project: str | None = None
    """Id of the project the episode belongs to; ``None`` for an episode outside any project.
    Units formed from it are scoped to the same project."""
    attempt_group: str | None = None
    """Attempts at the same goal share a group (a retry after failure, parallel samples), so
    formation can compare what changed between them."""
    tags: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utcnow)

    @classmethod
    def from_openai_messages(cls, messages: Any, **kwargs: Any) -> Trajectory:
        from agentexp.io.trajectories import from_openai_messages

        return from_openai_messages(messages, **kwargs)

    @classmethod
    def from_anthropic_messages(cls, messages: Any, **kwargs: Any) -> Trajectory:
        from agentexp.io.trajectories import from_anthropic_messages

        return from_anthropic_messages(messages, **kwargs)

    @model_validator(mode="after")
    def _feedback_spans_exist(self) -> Trajectory:
        for f in self.feedback:
            if f.step_span is not None and not self.span_exists(f.step_span):
                raise ValueError(f"feedback span {list(f.step_span)} not in the trajectory")
        return self

    def span_exists(self, span: StepSpan) -> bool:
        start, end = span
        return 0 <= start <= end < len(self.steps)

    def label_source(self) -> FeedbackSource | None:
        """The most independent feedback source available for the outcome label. Step-level
        feedback evaluates its steps, not the outcome, and does not count."""
        sources = {f.source for f in self.feedback if f.step_span is None}
        return next((s for s in _SOURCE_ORDER if s in sources), None)

    def errors(self) -> list[tuple[int, str]]:
        return [(i, s.error) for i, s in enumerate(self.steps) if s.error]

    def render(self, span: StepSpan | None = None, max_chars: int = 600) -> str:
        """Plain-text view of the trajectory, or of one span of it, for prompts and keys."""
        start, end = span if span else (0, len(self.steps) - 1)
        lines = [f"Task: {self.task}"]
        for i in range(max(start, 0), min(end, len(self.steps) - 1) + 1):
            step = self.steps[i]
            if step.thought:
                lines.append(f"[{i}] thought: {_clip(step.thought, max_chars)}")
            lines.append(f"[{i}] action: {_clip(step.action, max_chars)}")
            lines.append(f"[{i}] observation: {_clip(step.observation, max_chars)}")
            if step.error:
                lines.append(f"[{i}] error: {_clip(step.error, max_chars)}")
            lines.extend(
                f"[{i}] feedback ({f.source}): {_clip(f.text, max_chars)}"
                for f in self.feedback
                if f.text and f.step_span and f.step_span[1] == i
            )
        if span is None:
            if self.output:
                lines.append(f"Output: {_clip(self.output, max_chars)}")
            lines.append(f"Outcome: {self.outcome}")
            lines.extend(
                f"Feedback ({f.source}): {f.text}"
                for f in self.feedback
                if f.text and f.step_span is None
            )
        return "\n".join(lines)


def _clip(text: str, n: int) -> str:
    return text if len(text) <= n else text[: n - 3] + "..."


# --- experience units -----------------------------------------------------------------------


class Precedent(_Record):
    """Trajectory-level guidance: a trajectory or segment to consult."""

    kind: Literal["precedent"] = "precedent"
    trajectory_id: str
    step_span: StepSpan | None = None
    summary: str


class _Reasoned(_Record):
    """What makes guidance transfer beyond the case it came from: a directive alone says what
    to do, but not how to recognize the problem in a different form or how to decide when the
    situation differs. Both fields are optional and grounded in the same evidence."""

    analysis: str = ""
    """The problem behind the guidance: what goes wrong, why (cause or mechanism), and how it
    shows up, stated generally enough to recognize it in a differently described task."""
    decision_guide: str = Field(
        default="",
        validation_alias=AliasChoices("decision_guide", "reasoning"),
    )
    """Execution-time decision criteria ("How to decide"): observable signals or checks to judge
    which case applies or verify the outcome, if-then branch choices and trade-offs when
    alternatives exist, and calibration notes. Empty when the evidence gives a single
    unconditional path with no extra signals or trade-offs; when the guidance should not be
    followed at all is an applicability condition (``excludes``), not this."""

    def _reasoned_lines(self, decision_guide: bool = True) -> list[str]:
        lines = []
        if self.analysis.strip():
            lines.append(f"Why: {self.analysis.strip()}")
        if decision_guide and self.decision_guide.strip():
            lines.append(f"How to decide: {self.decision_guide.strip()}")
        return lines


class Lesson(_Reasoned):
    """Semantic-level guidance: a statement readable without replaying the source episode."""

    kind: Literal["lesson"] = "lesson"
    text: str


class Procedure(_Reasoned):
    """Procedural-level guidance: reusable steps, parameters, and optionally code."""

    kind: Literal["procedure"] = "procedure"
    name: str
    description: str = ""
    steps: list[str] = Field(default_factory=list)
    params: dict[str, str] = Field(default_factory=dict)
    preconditions: list[str] = Field(default_factory=list)
    termination: str | None = None
    body: str | None = None
    code: str | None = None
    language: str | None = None


Guidance = Annotated[Precedent | Lesson | Procedure, Field(discriminator="kind")]


class Condition(_Record):
    """One applicability condition. ``key`` makes it machine-checkable against a Context:
    ``tool:<name>``, ``permission:<name>``, ``fact:<name>``, or ``executor:<substring>``.

    With ``excludes`` the condition names a situation in which the unit does not apply (when
    not to follow it): it is met when that situation does not hold, so the checker reports it
    contradicted when the key holds. It is not an index key: a request in that situation should
    not find the unit by it."""

    kind: ConditionKind
    statement: str
    essential: bool = True
    key: str | None = None
    excludes: bool = False

    def describe(self) -> str:
        """The condition as the agent and the maintainer read it."""
        return f"not when {self.statement}" if self.excludes else self.statement


class Conditions(_Record):
    when: str
    items: list[Condition] = Field(default_factory=list)


class EvidenceRef(_Record):
    """Points to the trajectory segment that supports (or contradicts) a unit or relation."""

    trajectory_id: str
    step_span: StepSpan | None = None
    role: Literal["supports", "contradicts"] = "supports"
    derived: bool = False
    note: str = ""


class Reliability(_Record):
    """Beta(alpha, beta) summary of supporting versus contradicting evidence.

    An estimate with uncertainty, not a calibrated probability, and not utility: whether
    using the unit pays off for an executor is tracked separately from usage events.
    """

    alpha: float = 1.0
    beta: float = 1.0
    check_level: CheckLevel = "none"
    label_source: FeedbackSource | None = None
    notes: str = ""

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def variance(self) -> float:
        n = self.alpha + self.beta
        return self.alpha * self.beta / (n * n * (n + 1))

    @property
    def observations(self) -> float:
        return self.alpha + self.beta - 2.0

    def observe(self, supports: bool, weight: float = 1.0) -> Reliability:
        if supports:
            return self.model_copy(update={"alpha": self.alpha + weight})
        return self.model_copy(update={"beta": self.beta + weight})


class CriterionScore(_Record):
    """One criterion of a review, scored 1 (poor) to 5 (excellent)."""

    criterion: str
    score: int = Field(ge=1, le=5)
    comment: str = ""


class Review(_Record):
    """A model's reading of a unit as written, scored per criterion against the evidence it
    cites (see ``agentexp.evaluation.review``). An evaluation record, kept apart from the unit:
    it is not evidence that the unit works, so it never changes the unit, its status, or its
    reliability. It describes the guidance and conditions it was given (``content_hash``), and
    stops applying once they are rewritten."""

    id: str = Field(default_factory=lambda: new_id("rev"))
    unit_id: str
    unit_version: int
    """The unit's version when reviewed, for the record; applicability follows the content."""
    content_hash: str
    """``ExperienceUnit.content_hash()`` of what was reviewed."""
    rubric: int = 3
    """Rubric version. 1 is the rubric before it was aligned with the survey's §7.2 questions;
    its ``faithfulness`` scores are kept under ``evidential_support``. 3 moves "when not to
    follow it" from ``decision_guide`` to ``applicability`` (exclusion conditions)."""
    score: float = Field(ge=1.0, le=5.0)
    """The mean of the criterion scores."""
    criteria: list[CriterionScore] = Field(default_factory=list)
    feedback: str = ""
    """What is good about the unit and what to change, concretely."""
    reviewer: str | None = None
    mechanism_id: str | None = None
    """The learning mechanism active in the library when the review was stored."""
    reviewed_at: datetime = Field(default_factory=utcnow)


_SENTENCE_END = re.compile(r"[。！？；]|[.!?;](?=\s|$)")
TITLE_CHARS = 80


def default_title(guidance: Precedent | Lesson | Procedure) -> str:
    """The title of guidance that was given none: a procedure's name, otherwise the first
    sentence of a lesson's text or a precedent's summary, clipped at a word boundary."""
    if isinstance(guidance, Procedure):
        text = guidance.name.replace("_", " ")
    else:
        text = guidance.text if isinstance(guidance, Lesson) else guidance.summary
        text = _SENTENCE_END.split(text.strip().split("\n")[0], maxsplit=1)[0]
    text = " ".join(text.split())
    if len(text) <= TITLE_CHARS:
        return text
    cut = text[: TITLE_CHARS - 3]
    space = cut.rfind(" ")
    return (cut[:space] if space > TITLE_CHARS // 2 else cut).rstrip(" ,:，、：") + "..."


class ExperienceUnit(_Record):
    """E = <g, c, e, r>: guidance, applicability conditions, execution evidence, reliability."""

    id: str = Field(default_factory=lambda: new_id("exp"))
    title: str = ""
    """What the unit is about, in a few words, like a web page's title: for people scanning a
    library. Never blank (``default_title`` fills it). It labels the unit and is not guidance:
    it is not supplied to agents, indexed, or part of ``content_hash``."""
    guidance: Guidance
    conditions: Conditions
    evidence: list[EvidenceRef] = Field(default_factory=list)
    reliability: Reliability = Field(default_factory=Reliability)
    types: list[ExperienceType] = Field(default_factory=list)
    granularity: Granularity = "task"
    application: ApplicationFunction | None = None
    reminder: str | None = None
    """One line restated where the agent makes its next decision, for as long as the unit is
    in use. Guidance supplied ahead of the work steers one-off choices but does not hold a
    habit the agent must keep applying turn after turn; a reminder restates that habit."""
    status: Status = "candidate"
    origin: Origin = "agent_formed"
    formed_by: str | None = None
    mechanism_id: str | None = None
    """The learning mechanism (see ``agentexp.mechanism``) it was formed under; ``None`` for
    imported and authored units."""
    task_family: str | None = None
    domain: str | None = None
    """Controlled two-level subject domain (``"<L1> / <L2>"``), classified once per source
    document when learned by reading. ``None`` when unspecified."""
    task: str | None = None
    """Concise functional task phrase this unit governs (e.g. ``"程序变体差分测试用例生成"``),
    anchoring standalone comprehension and retrieval."""
    project: str | None = None
    """Id of the project the unit is scoped to; ``None`` for general experience. Scope only
    ranks: a consultation in a project prefers that project's units, then general ones,
    then other projects'. It is not part of the content (``content_hash``)."""
    tags: list[str] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)
    version: int = 1
    producers: list[str] = Field(default_factory=list)
    """Executor models whose trajectories the unit was formed from (provenance)."""
    lineage: list[str] = Field(default_factory=list)
    """Ids of the units this one absorbed or was merged from, so an error found in one can be
    traced to the units that carry it forward."""
    source: str | None = None
    """Where the unit entered this library when it was not formed from an episode here:
    ``skills:<dir>``, ``pack:<file>``, or ``doc:<title>`` / ``skill:<name>`` for experience
    learned by reading a document or a skill. A pack's claims about authorship and evidence
    come from elsewhere."""
    source_time: str | None = None
    """When the source the unit was learned from was published, as ``YYYY``, ``YYYY-MM`` or
    ``YYYY-MM-DD`` (see ``parse_source_time``): a paper's or article's publication date.
    ``None`` when the source states none, and for experience formed from episodes here, whose
    time is ``created_at``. Provenance, not content: not part of ``content_hash``."""
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)

    @field_validator("source_time", mode="before")
    @classmethod
    def _source_time(cls, value: Any) -> str | None:
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        parsed = parse_source_time(value)
        if parsed is None:
            raise ValueError(f"not a date (YYYY, YYYY-MM or YYYY-MM-DD): {value!r}")
        return parsed

    @model_validator(mode="before")
    @classmethod
    def _drop_legacy_review(cls, data: Any) -> Any:
        """Units stored before reviews became separate records carried one inline; the store
        moves it to its own record (schema 3), and old history snapshots still hold it."""
        if isinstance(data, dict) and "review" in data:
            data = {k: v for k, v in data.items() if k != "review"}
        return data

    @model_validator(mode="after")
    def _titled(self) -> ExperienceUnit:
        self.title = " ".join(self.title.split()) or default_title(self.guidance)
        return self

    @property
    def form(self) -> Form:
        return _FORM_OF_KIND[self.guidance.kind]

    def content_hash(self) -> str:
        """A digest of the guidance and conditions: what a review reads, and what a rewrite
        changes. Status, reliability, evidence, and version do not enter it."""
        payload = json.dumps(
            {
                "guidance": self.guidance.model_dump(mode="json"),
                "conditions": self.conditions.model_dump(mode="json"),
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def guidance_text(self, *, decision_guide: bool = True, details: bool = False) -> str:
        """The guidance as text. ``decision_guide=False`` leaves out the execution decision guide
        ("How to decide"), as the index keys do: its general words (alternatives, trade-off)
        would match unrelated requests. ``details=True`` is what the agent reads: it adds what a
        procedure needs in order to be followed (preconditions, parameters, when it is done),
        which would only dilute the keys."""
        g = self.guidance
        if isinstance(g, Lesson):
            return "\n".join([g.text, *g._reasoned_lines(decision_guide)])
        if isinstance(g, Precedent):
            return g.summary
        parts = [g.name.replace("_", " ")]
        if g.description:
            parts.append(g.description)
        parts.extend(g._reasoned_lines(decision_guide))
        parts.extend(f"{i + 1}. {s}" for i, s in enumerate(g.steps))
        if not g.steps and g.body:
            parts.append(g.body)
        if details:
            if g.preconditions:
                parts.append(f"Preconditions: {'; '.join(g.preconditions)}")
            if g.params:
                listed = "; ".join(f"{{{name}}}: {text}" for name, text in g.params.items())
                parts.append(f"Parameters: {listed}")
            if g.termination:
                parts.append(f"Done when: {g.termination}")
        return "\n".join(parts)


class Relation(_Record):
    """A typed edge. Read its label together with ``check``: how the relation was established."""

    id: str = Field(default_factory=lambda: new_id("rel"))
    type: RelationType
    src: str
    dst: str
    weight: float = 1.0
    check: RelationCheck = "declared"
    evidence: list[EvidenceRef] = Field(default_factory=list)
    note: str = ""
    created_at: datetime = Field(default_factory=utcnow)


class Cost(_Record):
    """What one operation spent: model calls and tokens, embeddings, agent runs, web searches,
    and time.

    Tokens are summed only over calls whose provider reported them; ``unmetered_calls``
    counts the rest, so a total is never presented as complete when it is not."""

    llm_calls: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    unmetered_calls: int = 0
    llm_seconds: float = 0.0
    embed_calls: int = 0
    embedded_texts: int = 0
    embed_seconds: float = 0.0
    agent_runs: int = 0
    agent_seconds: float = 0.0
    search_calls: int = 0
    search_seconds: float = 0.0
    seconds: float = 0.0
    """Wall time of the whole operation, including the parts counted above."""

    def __add__(self, other: Cost) -> Cost:
        fields = Cost.model_fields
        return Cost(**{name: getattr(self, name) + getattr(other, name) for name in fields})

    @property
    def tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class Revision(_Record):
    """Guidance re-adapted within an episode after feedback."""

    feedback: str
    supplied_text: dict[str, str] = Field(default_factory=dict)
    """What the agent read for each unit from this revision on."""
    created_at: datetime = Field(default_factory=utcnow)


class UsageEvent(_Record):
    """One consultation. Retrieved, selected, supplied, and applied are counted separately:
    retrieval alone never shows use or benefit."""

    id: str = Field(default_factory=lambda: new_id("use"))
    task: str
    episode_id: str | None = None
    step: int | None = None
    executor: str | None = None
    task_family: str | None = None
    project: str | None = None
    trigger: str = "manual"
    retrieved: list[str] = Field(default_factory=list)
    selected: list[str] = Field(default_factory=list)
    supplied: list[str] = Field(default_factory=list)
    versions: dict[str, int] = Field(default_factory=dict)
    """Version of each supplied unit: a revised unit keeps its id."""
    supplied_text: dict[str, str] = Field(default_factory=dict)
    """What the agent actually read for each adapted unit; it differs from task to task."""
    revisions: list[Revision] = Field(default_factory=list)
    """Revisions after the first supply, in order; their cost is added to ``cost``."""
    applied: list[str] | None = None
    outcome: Outcome | None = None
    trajectory_id: str | None = None
    reviewed: bool = False
    cost: Cost | None = None
    """What the consultation spent on retrieval, selection, and adaptation."""
    mechanism_id: str | None = None
    explored: bool = False
    """Selection ranked without observed gain for this consultation (see ``Selector``)."""
    created_at: datetime = Field(default_factory=utcnow)

    @model_validator(mode="before")
    @classmethod
    def _drop_legacy_role(cls, data: Any) -> Any:
        """Events recorded while selection allocated experience by role carried one."""
        if isinstance(data, dict) and "role" in data:
            data = {k: v for k, v in data.items() if k != "role"}
        return data


class HistoryRecord(_Record):
    """Append-only record of one change to a unit, with the check that justified it."""

    unit_id: str
    version: int
    operation: str
    check_level: CheckLevel = "none"
    reason: str = ""
    snapshot: dict[str, Any]
    mechanism_id: str | None = None
    """The learning mechanism active when the change was made."""
    created_at: datetime = Field(default_factory=utcnow)


class Project(_Record):
    """A named group of sessions and the experience scoped to them. ``path`` is a note of
    where the work lives; nothing reads it."""

    id: str = Field(default_factory=lambda: new_id("proj"))
    name: str
    description: str = ""
    path: str | None = None
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)


class Session(_Record):
    """A conversation in the web UI, inside a project or outside any. Each turn is kept as
    the page needs it to show, judge, and learn from it again."""

    id: str = Field(default_factory=lambda: new_id("sess"))
    project: str | None = None
    libraries: list[str] = Field(default_factory=list)
    """Selected experience library ids for consultation; empty uses the default library."""
    title: str = ""
    turns: list[dict[str, Any]] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
