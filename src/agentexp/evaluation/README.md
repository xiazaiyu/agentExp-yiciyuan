# `agentexp.evaluation`

Evaluation following survey §7: intrinsic experience quality (§7.2), the utilization process
(§7.3), and downstream effects of fixed reuse and of learning (§7.4–7.5). Spec:
[design.md §12](../../../docs/design.md#12-evaluation).

Nothing here is part of the lifecycle, so it does not change the learning mechanism's id.
Each protocol reports what a claim needs rather than one composite score.

## Quality: `assess` (`quality.py`)

`ExperienceLibrary.assess()` (CLI `agentexp assess`, web `POST /api/assess`) is the one entry
for reading experience quality. It reports three readings side by side and never combines
them:

| Reading | Module | What it is |
|---|---|---|
| Review | `review.py` | A model reads each unit next to the evidence it cites and scores it 1–5 (comment before score, with explicit 1–5 anchors) on `evidential_support`, `actionability`, `applicability` (the §7.2 questions readable without a reference), plus `reasoning` and `generality`, with actionable feedback. `review_units` groups units across distinct source trajectories into isolated small batches (`batch_size=3`, each item carrying only its own evidence) with single-unit fallback. |
| Diagnostics | `diagnostics.py` | Deterministic structural checks: `long` guidance, `bound` units that copy a long run from their source task or a held-out query, and `unreachable` units no query brings into the candidate pool. |
| Audit | `intrinsic.py`, `unit_quality.py`, `repo_quality.py`, `models.py` | The seven §7.2 / Table 17 questions (correctness, evidential support, actionability, applicability; coverage, validity, coherence), each only against a `QualityReference` declared beforehand. A question without a reference is not audited, and the report says so. |

Assessing changes no unit. The only records it writes are `Review`s, kept apart from the units
and keyed by a hash of the unit's guidance and conditions, so a review stops applying once a
rewrite changes what it read (`current_reviews`). Admission, retrieval, and maintenance never
consult reviews. An `unreachable` unit is a reason to check its index keys, not to retire it.

**Issues** (`issues.py`): `find_issues(units, reviews, findings, usage)` gathers, per unit, what
the readings and the library's own records say is wrong: a review mean below 3 (`low_score`) or
unreviewed failed uses (`failed_use`) are high; a criterion scored ≤ 2 (`weak_criterion`), low
reliability over enough observations, a `review:` flag, `bound`, and `unreachable` are medium;
`long` is low. Severity only orders the list; it is no score. An unreviewed unit without
findings is not an issue: `health()` counts it as `unchecked`, apart from the reviewed
`healthy` ones. Nothing is written. The web UI's quality page is built on it.

## Process (`process.py`, §7.3)

- `utilization_report`: consultations per gate, the funnel retrieved → selected →
  supplied → applied, proceeding without experience, cost; with annotations, pool vs.
  delivery recall and decision points never consulted.
- `replay`: one decision under the original unit, no unit, a checked replacement, and an
  irrelevant length-matched unit, to estimate the unit's net contribution.

## Downstream (`downstream.py`, §7.4–7.5)

An evaluated agent is an `EvalAgent(task, library | None) -> Trajectory`: it may consult the
library but not change it. Every condition runs on its own `ExperienceLibrary.fork()`, and
updating conditions learn from a trajectory only after it is scored.

| Protocol | Section | Claim |
|---|---|---|
| `compare_access` | 7.4.1–7.4.2 | fixed experience reuse: with vs. without a frozen repository, task-level gains and harms, matched budget, preparation cost |
| `stream_comparison` | 7.5.2 | sustained improvement: updating vs. frozen copy by window |
| `checkpoint_audit` | 7.5.1 | sustained improvement: configurations from one start audited at common checkpoints |
| `mechanism_contrast` | 7.5.4 | improvement of the learning mechanism: difference in differences from a shared start |

## Tests

`tests/test_intrinsic_quality.py`, `tests/test_review.py`, `tests/test_diagnostics.py`,
`tests/test_evaluation_protocols.py`.
