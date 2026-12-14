# `agentexp.utilization`

`Utilize(R_k, q_k, h_{k,<=t}) -> A_{k,t}`: decide when to consult experience, what to supply,
and in what words, for one decision of a running agent. Spec: [design.md §7](../../../docs/design.md#7-utilization).

The output is `SituatedGuidance`, possibly empty. Utilization never writes a unit
(invariant 3): an in-episode correction becomes experience only through formation and
maintenance.

## Pipeline

| Step | Module | What it does |
|---|---|---|
| Triggering | `triggers.py` | When to consult. `default_trigger()` is `AnyTrigger` of `TaskStartTrigger`, `ErrorTrigger`, `LoopTrigger`, `BeforeIrreversibleTrigger`, and `ManualTrigger`. |
| Retrieval | `retrieval.py` | `Retriever` builds a candidate pool: field-routed BM25 (FTS5) over index keys (`symptom` boosted on error queries, `guidance`/`condition` prioritized over `task`), plus vector matching when an embedder is set, fused by reciprocal rank, then expanded along `fixed_by`, `requires`, `implemented_by`, `alternative_to`. A high rank reflects only the matcher. |
| Selection | `selection.py` | `Selector` checks applicability against `Context`, ranks, builds the set, and stops at the delivery budget. Optional `Judge` (`judge.py`) decides fit in one model call. |
| Adaptation | `adaptation.py` | `Adapter`s turn the selected set into `SituatedGuidance`: `StrategySynthesis` (default with an LLM), `DirectUse` (default without an LLM), `ContextualGrounding`, `GuidanceSpecialization`, `ProceduralReconfiguration`, `FeedbackRevision` (`adapter_from_name` resolves built-ins by name). |
| Usage | `usage.py` | Utility from usage events: `utility()` (success rate when applied) and `utility_gain()` (stratified by `(task_family, error_triggered)`, and restricted to retrieved/considered counterfactuals when `task_family` is unset). |

`context.py` holds `Context` (facts conditions are checked against; `None` means unknown, so
the condition stays open) and `Query` (the retrieval request; observed symptoms stay observed).

## Retrieval foci

- **Step focus.** With a subgoal, symptoms, `next_action`, or a request for help, the focus
  decides and the task counts at `context_weight` (0.5), so steps of one episode do not all
  receive the same units.
- **Decision points.** `Query.points` names the decisions a task turns on, known before acting
  (`ExperienceLibrary.consult_inspected(points=...)`; the web UI's staged mode draws them from
  `AnswerAgent.analyze`). Each point is searched on its own, and a unit counts by the point it
  matches best, not the sum over points, so a unit touching several points weakly does not push
  out the one answering a point. The task keeps its full weight beside them, so an analysis
  that misses a situation the task names loses nothing the task alone finds. The points share
  one selection, budget, judge call, and usage event.

## Selection

- **Applicability.** `ApplicabilityChecker` checks keyed conditions against the `Context`. A
  violated required condition excludes the unit; unkeyed or unknown conditions travel on as
  open checks for the agent.
- **Ranking.** `weights=(0.6, 0.2, 0.2)` over relevance, reliability, and observed gain (the
  executor's own once it rests on enough episodes), plus `recency_weight` (0.01) times the
  unit's place in the candidates' time range (`source_time` if learned from a published
  source, else `created_at`; compared by day), so among otherwise equal units the newer
  ranks first; exact ties go to the newer unit. `scope_weights` ranks the request's project
  first, then general units, then other projects' (applied once, without compounding
  retrieval's pool ordering); scope never excludes. When a `Precedent` is selected, key steps
  from its cited `step_span` are expanded (condensing back to `summary` when tight on budget).
  `min_relevance` drops weak matches (off by default). Every `explore_every`-th consultation
  ranks without the gain term, so disuse caused by downweighting is not taken as evidence.
- **Set construction.** Drops near-duplicates, all but one unit per source document (`doc:`), and one of two `alternative_to` units, flags
  `conflicts_with`, and supplies a unit only together with the units it `requires`.
- **Budget.** At most `max_units` units (5) and `max_chars` characters (4000).
- **Decision guide.** The first `decision_guide_units` supplied units, in rank order (1 by
  default; `None` for all), carry their decision guide ("How to decide"); the rest are
  delivered *condensed*, with directive and analysis but without the decision guide. A unit that
  does not fit the budget in full is condensed before it is skipped, so a shorter,
  lower-ranked unit never takes the room of a higher one. `deliver_decision_guide=False` leaves
  the decision guide out of every unit. The stored unit always keeps it. See design.md §7 and
  `experiments/reasoning`, `experiments/openended` for the measurements behind the default.

Condensed or adapted items are marked on `GuidanceItem` (`condensed`, `adapted`), and the text
the agent read is recorded on the usage event (`supplied_text`).

```python
lib = ExperienceLibrary.open(
    "exp.db",
    selector_options={"max_units": 8, "max_chars": 6000, "decision_guide_units": 2},
)
```

## Judge

`Judge(llm, limit=..., max_chars=800)` reads the pooled candidates (with full decision
guide preserved until after the judge chooses) against the request, keeps those whose
conditions hold (possibly none), keeps the set free of contradictions, and restates each one.
Each candidate shows its basis (`evidence_basis`); one paper's findings are kept only when the
request is in that paper's setting, and restating never moves a unit to another subject. The
web UI turns the judge on by default (`judge_selection`).
A rewrite may only remove, bind to entities the request names, and reorder; an over-long
rewrite is discarded, not truncated. A failed or malformed call supplies nothing.

## Rendering

`SituatedGuidance.render()` is the block placed ahead of the work (starting with the
`SynthesizedStrategy` when `StrategySynthesis` produced one, followed by the numbered
supporting experience items); `render_reminders()` is the short tail appended to every later
request. Rendered text omits unit ids and paper titles; an item read from a paper says so as
its `Basis` (one study's findings in its own setting, and whether observed in execution) and
keeps its `Applies when` even after the judge restated it; the title stays on `GuidanceItem.origin_title` for display.

## Tests

`tests/test_utilization.py` and `tests/test_usage.py`; offline, with `ScriptedLLM` for the judge
and LLM adapters.
