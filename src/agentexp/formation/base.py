"""Formation proposes candidate experience from trajectories; it never admits anything."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any, Protocol

from pydantic import BaseModel, BeforeValidator

from agentexp.model import (
    Condition,
    ConditionKind,
    Cost,
    ExperienceType,
    ExperienceUnit,
    Relation,
    StepSpan,
    Trajectory,
)


@dataclass
class FormationContext:
    """What a former may consult besides the new trajectory: earlier trajectories (H_<k) and
    experience already retained (R_k)."""

    history: Sequence[Trajectory] = ()
    existing: Sequence[ExperienceUnit] = ()


@dataclass
class FormationResult:
    units: list[ExperienceUnit] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    trajectories: list[Trajectory] = field(default_factory=list)
    rejected: list[tuple[ExperienceUnit, str]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    cost: Cost | None = None
    source: Trajectory | None = None
    """The trajectory the units were formed from, once the library has stored it."""

    def extend(self, other: FormationResult) -> None:
        self.units += other.units
        self.relations += other.relations
        self.trajectories += other.trajectories
        self.rejected += other.rejected
        self.errors += other.errors


class Former(Protocol):
    name: str

    def form(self, trajectory: Trajectory, context: FormationContext) -> FormationResult: ...


# --- shared pieces ----------------------------------------------------------------------------

DEFAULT_LANGUAGE = "zh"
"""The language formed experience is written in. ``"zh"`` (Chinese) and ``"en"`` also cover the
fixed wording of the rule-based formers; any other name is passed to the model, and their
wording stays English. ``""`` asks the model for no particular language."""

_LANGUAGE_NAMES = {"zh": "Simplified Chinese (简体中文)", "en": "English"}


def language_name(language: str) -> str:
    """``language`` as a prompt names it."""
    return _LANGUAGE_NAMES.get(language, language)


def language_help(language: str) -> str:
    """The instruction that fixes the language of what a model writes into experience."""
    if not language:
        return ""
    return (
        f"Language: write all newly generated prose in {language_name(language)}, regardless "
        "of the source language. This includes title, task, text, analysis, decision_guide, "
        "when, scope, condition statements, procedure names, descriptions, steps, "
        "preconditions, and termination. Translate example phrases such as 'presumably "
        "because' too. Before returning, check the language of every item. "
        "Keep as they are: code, commands, file paths, identifiers, error messages, JSON field "
        "names and fixed values, domain labels, condition keys, verbatim source quotes, and any "
        "existing condition statement you are told to preserve."
    )

CONDITION_KEY_HELP = (
    "Give a checkable condition a key: tool:<name>, permission:<name> "
    "(for example permission:write_env or permission:network), fact:<name>, "
    "or executor:<model>. Mark a condition essential only if the guidance is "
    "wrong or unsafe without it. Where the evidence shows a situation in which the guidance "
    "should not be followed, state it as a condition with \"excludes\": true, naming the "
    "situation itself (for example {\"kind\": \"environment\", \"statement\": \"the package "
    "is vendored in the repository\", \"key\": \"fact:vendored\", \"excludes\": true}); its key "
    "names the situation, so it holding excludes the guidance. An exclusion is only for a "
    "situation in which the guidance as a whole should not be followed; where the guidance "
    "itself says what to do instead (\"if X, do Y\"), that branch belongs in the guidance "
    "and is not an exclusion, since excluding the unit would also withhold Y."
)


TITLE_HELP = """Give each item a "title": what it is about, like a web page's title, in at
most twelve words (or about thirty Chinese characters), naming the problem or decision rather
than repeating the whole directive. Write it in the language of the item."""


DECISION_GUIDE_HELP = f"""{TITLE_HELP}
Besides the directive itself, include:
- "analysis" (required): 1-3 sentences grounded in the evidence: what goes wrong or what is at
  stake, why (cause or mechanism), and how it shows up, so an agent can recognize the same
  problem in a task described differently. State it in general terms, not this case's values;
  mark inferred causes as tentative and never invent facts, alternatives, or numbers.
- "decision_guide" (optional, "" if none): 1-2 concise sentences of execution-time criteria
  grounded in the evidence: observable signals or checks to tell which case applies or verify
  the outcome, if-then branch choices/trade-offs when alternatives exist, and concrete criteria
  or thresholds (note if requiring calibration). Never repeat the directive or "analysis", and
  never invent unsupported alternatives; leave "" for a single-path rule with no extra signals
  or trade-offs. When the directive should not be followed at all is not a decision_guide: give
  it as a condition with "excludes": true."""
"""For LLM formers: analysis (why) is required; decision_guide (how to decide) is optional and
grounded in the evidence."""


def _one_span_as_list(value: Any) -> Any:
    """A model asked for a list of spans often writes the single span ``[2, 5]`` for
    ``[[2, 5]]``. That reading is unambiguous; any other shape is left to validation."""
    if isinstance(value, list) and len(value) == 2 and all(type(v) is int for v in value):
        return [value]
    return value


Spans = Annotated[list[StepSpan], BeforeValidator(_one_span_as_list)]
"""``evidence_spans`` of an LLM former's output item."""


class ReasonedOut(BaseModel):
    """The title, analysis, and decision_guide fields of an LLM former's output item."""

    title: str = ""
    analysis: str = ""
    decision_guide: str = ""


class ConditionOut(BaseModel):
    kind: ConditionKind
    statement: str
    essential: bool = True
    key: str | None = None
    excludes: bool = False

    def to_condition(self) -> Condition:
        return Condition(**self.model_dump())


def existing_help(existing: Sequence[ExperienceUnit]) -> str:
    """Render retained experience ``R_k`` so LLM formers extract only delta knowledge rather
    than restating lessons or workflows the library already holds."""
    if not existing:
        return ""
    lines = ["Existing experience already retained in the library:"]
    for i, unit in enumerate(existing[:8], 1):
        first = unit.guidance_text(decision_guide=False).splitlines()[0]
        lines.append(f"- [R{i}] ({unit.form}) when {unit.conditions.when}: {clip(first, 200)}")
    lines.append(
        "Do not restate or paraphrase experience already listed above. Only propose an item if "
        "this trajectory reveals a genuinely new problem, workflow, or an applicability caveat "
        "the existing items miss; if everything reusable is already covered, return empty."
    )
    return "\n".join(lines) + "\n\n"


_MODIFYING = re.compile(
    r"\b(?:pip3?|uv|poetry|conda|npm|yarn|pnpm|apt(?:-get)?|brew|cargo|gem)\s+"
    r"(?:install|add|remove|uninstall|update|upgrade|sync)\b"
    r"|^\s*(?:edit|write|create|delete|patch)\s*:"
    r"|^\s*(?:edit|edit_file|write|write_file|create_file|delete_file|patch|apply_patch)\s*\("
    r"|\b(?:rm|mv|chmod|chown)\s"
    r"|\bsed\s+-i\b"
    r"|\bgit\s+(?:commit|push|reset|checkout|rebase|merge|apply|cherry-pick)\b",
    re.IGNORECASE,
)


def modifies_environment(action: str) -> bool:
    """Whether an action changes the environment (installs, edits, deletes) rather than
    inspecting it. Heuristic: an LLM former states such permissions explicitly."""
    return bool(_MODIFYING.search(action))


def write_permission(essential: bool, language: str = DEFAULT_LANGUAGE) -> Condition:
    return Condition(
        kind="permission",
        statement="允许修改环境" if language == "zh" else "may modify the environment",
        key="permission:write_env",
        essential=essential,
    )


def outcome_types(trajectory: Trajectory) -> list[ExperienceType]:
    by_outcome: dict[str, list[ExperienceType]] = {"success": ["success"], "failure": ["failure"]}
    return by_outcome.get(trajectory.outcome, [])


_QUOTED = re.compile(r"""(['"`])(?:(?!\1).)+\1""")
_NUMBER = re.compile(r"\b\d+\b")


def normalize_error(error: str) -> str:
    """Keep the error's kind and wording, drop the specifics that vary between occurrences."""
    return _NUMBER.sub("<n>", _QUOTED.sub("'<value>'", error)).strip()


def clip(text: str, n: int = 160) -> str:
    return text if len(text) <= n else text[: n - 3] + "..."
