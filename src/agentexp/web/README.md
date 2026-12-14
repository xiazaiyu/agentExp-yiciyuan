# AgentExp Web UI

A local web interface for watching the experience lifecycle work: formation, storage, indexing,
retrieval, and utilization. Its main page runs one shared web search (Tavily) and puts the task
side by side, answered by a real model with **web search only** (left) and with **situated
guidance from the library + web search** (right). You can then judge the answers and let the
library learn from the run.

The backend is FastAPI. The frontend is a static single page shipped inside the package (no Node
build, no CDN), so it works offline apart from the model calls. The interface is available in
Chinese and English.

## Run it

```bash
pip install "agentexp[ui]"            # fastapi + uvicorn; or: uv sync --extra all

export ZHIPUAI_API_KEY=...             # Zhipu GLM Coding Plan key
export TAVILY_API_KEY=...              # Tavily web search key (or enter on the Settings page)
agentexp ui --db demo.db               # model defaults to glm (GLM-5.4)
# AgentExp UI on http://127.0.0.1:8765  (library demo.db, model glm:GLM-5.4)
```

| Option | Default | Meaning |
|---|---|---|
| `--db` | last used, else `agentexp.db` | SQLite library file; created if missing |
| `--llm` | last used (required the first time) | `provider[:model][@base_url]` |
| `--embedder` | last used, else `auto` | `auto` (the library's own; for a new library `aliyun` when `DASHSCOPE_API_KEY` is set, else `bm25`), `bm25` (no vectors), `aliyun[:model]`, `zhipu[:model]`, `openai:<model>`, `st:<model>` |
| `--config` | `settings.yaml` in the working directory | settings file read and saved (or `AGENTEXP_SETTINGS`) |
| `--host` | `127.0.0.1` | interface to bind |
| `--port` | `8765` | port |

The comparison needs a real model. The default is `glm` (GLM-5.4 on the Zhipu Coding Plan),
so set `ZHIPUAI_API_KEY` or pass `--llm` to use another provider. After the first run,
`agentexp ui` alone reopens the library, model, and embedder last used, and you can change them
on the **Settings** page. Options given on the command line override the saved settings.

The saved settings live in `settings.yaml` (the repository ships one with the defaults). The
UI reads its fields as the defaults of the Settings page, and saving on the page rewrites it:

```yaml
db: agentexp.db
llm:
  provider: glm
  model: GLM-5.4
  base_url: https://open.bigmodel.cn/api/coding/paas/v4
  max_concurrency: 4
embedder:
  provider: auto
  model: ''
  base_url: ''
judge_support: false
judge_selection: true    # the model decides which retrieved experience fits (`ui --no-judge` to skip)
search:
  provider: tavily      # required for session comparisons
  max_results: 5
reading:                # learning from a document or skill
  max_units: 12         # at most this many candidates per document (1–100)
  max_windows: 20       # at most this many model calls to read one (1–200); longer is refused
recent: []
```

A model or base URL left out takes the provider's default (GLM-5.4 on the BigModel Coding Plan
endpoint for `glm`, `deepseek-chat` on `https://api.deepseek.com` for `deepseek`); the Settings
page fills those in and swaps them when you change provider. An empty value also means the
provider's default.

API keys are read from the environment on the server, never reach the browser, and are never
written to `settings.yaml`:

| `--llm` | Key |
|---|---|
| `glm` (default, GLM-5.4) | `ZHIPUAI_API_KEY` |
| `deepseek` | `DEEPSEEK_API_KEY` |
| `anthropic` | `ANTHROPIC_API_KEY` |
| `openai:<model>@<base_url>` | `OPENAI_API_KEY` (any OpenAI-compatible endpoint) |
| web search `tavily` | `TAVILY_API_KEY` |

The default `auto` keeps a library on the embedder it was indexed with. A new library gets
Aliyun's Qwen embedding model when `DASHSCOPE_API_KEY` is set, which also finds experience
worded differently from the request, and otherwise `bm25`, which needs no model or network:
matching by keyword, with Chinese text segmented into words. A GLM Coding Plan key does not
cover Zhipu embeddings, so `auto` never picks `zhipu`; choose it, or `openai:<model>`, by name.

If the library is empty, a banner offers to **load examples**. This adds the survey's running
example (a missing-dependency test failure, its failed attempt, and a release task) and admits
the units formed from it. No model is needed for this step.

## Layout

An app shell like a desktop chat client: a **sidebar** on the left (the projects with their
sessions at the top, then navigation grouped as Experience / Experience acquisition /
Experience maintenance / Experience debugging, each group folding open and shut on its caret
(open by default; a group you close stays closed), and the library status:
model, embedder, mechanism id, admitted and candidate counts, language switch), and the
current page on the right. Drag the sidebar's right edge (or focus it and use the arrow keys)
to resize it between 200 and 480 px; the width is kept, and a double-click resets it. Light and
dark follow the system; below 900 px the sidebar becomes a drawer. The page and its static
files are served with `Cache-Control: no-cache`, so an upgrade shows on the next reload.

- **Multiple experience libraries.** You can register multiple independent SQLite `.db` files
  (in *Settings* or inline when acquiring experience). Projects remain orthogonal to libraries:
  projects organize sessions and soft-rank scope, while experience libraries provide hard
  isolation.
  - **Consulting (Compare & Retrieval):** pick one or more experience libraries in the composer
    or retrieval debugger. Each selected library runs its own retriever; candidates are merged
    (normalized by retrieval modality) into one unified selection pass, tagged with their source
    library, and outcome/applied stats are recorded back to each source library.
  - **Acquisition:** *Learn* (on a comparison turn), *Learn from materials* (single or directory
    batch), *Distill from trajectories*, and *Distill from skills* all let you choose an existing
    library or create a new `.db` library inline.
  - **Maintenance & browsing:** *Experience overview*, *All units*, *Quality assessment*, and all
    maintenance pages (*Deduplication*, *Conflict detection*, *Refinement*, *Merge*, *Retirement*,
    *Distillation*) have a library selector so each library is inspected and maintained on its own.

### Projects and sessions

Sessions are organized by project, as in Codex or Claude Code. A project is a name with an
optional description and local path (a note; nothing reads it). The sidebar lists each
project with its sessions, then the sessions outside any project (no heading and no
placeholder when a list is empty). *+* next to *Projects*
creates one; *+* on a project starts a session in it; *⋯* edits or deletes it. Sessions are
stored in the library, so they survive a reload and can be judged and learned from later.

- **Consulting.** A session in a project ranks that project's experience first, then general
  experience (units of no project), then other projects'. Scope only weighs the ranking, so a
  clearly better unit of another project can still be supplied; the consultation step marks
  each unit *this project*, *general*, or *other project*. A session outside any project ranks
  general experience first. A session's project is chosen in the composer before its first
  turn and is fixed after that.
- **Learning.** What is learned from a session's turns is scoped to its project. *Read and
  learn* has a *Project* field (general by default, or the current project); experience formed
  from a stored trajectory keeps that trajectory's project.
- **Browsing.** The experience overview and *All units* filter by project; a unit's drawer
  changes its project (a versioned `rescope` you can roll back).
- **Maintenance.** Merging similar units of one project keeps the project; a merge across
  projects makes the result general. Deleting a project makes its units general and moves its
  sessions outside any project; deleting a session keeps what was learned from it.

## Pages

1. **Compare** (the main page) is a conversation thread with a composer at the bottom.
   - Type a task and press Enter (Shift+Enter for a new line). Example tasks are offered on an
     empty thread.
   - Each turn runs one shared web search (`search` in `/api/compare`), shown in a collapsible
     *Web search* step with the query and numbered reference pages `[1]..[n]`, followed by a
     collapsible *Consulted the library* step with the funnel *retrieved → selected → supplied*
     and the consultation's trace, one numbered step each (`right.trace` in `/api/compare`,
     kept with the session turn):
     1. *Trigger*: why the library was consulted (a single-turn answer: manually, at task start).
     2. *Decision points* (staged only): the points the model named, with their cost.
     3. *Query*: the task, the points, and the project scope it ranks by.
     4. *Retrieval*: every candidate with its score, relevance, source (a match or a relation),
        scope, and what selection did with it (selected, excluded with the reason, not reached).
     5. *Selection*: the ranking formula and delivery budget, each selected unit with its
        score, reliability, gain weight, length, and every condition checked against the
        context (holds / does not hold / to check), then the excluded units and conflicts.
     6. *Adaptation*: the adapter and how each unit was delivered (as stored, condensed,
        adapted), with its length against the budget.
     7. *Prompt*: the exact text placed in the prompt.
     8. *Answer*: the units the answer says it applied and, when staged, whether the check
        revised it.

     Turns stored before the trace existed show the earlier view: supplied units, prompt text,
     and excluded candidates.
   - The two answers sit side by side (**Web search only** vs. **Experience + web search**),
     both citing the same `[n]` search results, with time and tokens. Mark each 👍/👎 with
     feedback, or **auto-judge** with the model. If `TAVILY_API_KEY` is missing or the search
     fails, the comparison stops with an error rather than falling back to unsearched answers.
   - **Compare** (composer toggle, on by default, remembered in the browser): once both
     answers are in, the page calls `/api/contrast`. The model compares them blind — in random
     order, not told which one had experience (`AnswerAgent.contrast`) — and returns a short
     analysis, a verdict on each answer, and which is better (`left` / `right` / `tie`). The
     better answer is outlined; the card can be re-run. Each side no person has judged takes
     the model's verdict from it (recording the consultation outcome as a judgement does); a
     person's verdict is never overwritten, and a later one replaces the model's (flagged if
     they disagree). After *Learn* a comparison changes no verdict.
   - **Staged** (composer toggle, `staged` in `/api/compare`): the model first names the
     decisions the task turns on (in parallel with the web search), experience is searched by
     them (`Query.points`), and the answer with experience + web search is checked against the
     supplied guidance and revised where it misses or contradicts an item (`AnswerAgent.analyze`,
     `answer_checked`; two more model calls, counted in that answer's cost). The decision points
     are shown above the prompt text, with whether the check changed the answer.
   - An answer given experience ends with an `Experience applied:` line naming the numbered
     items it relied on; the line is cut from the answer, mapped to unit ids, and recorded as
     the applied set when the answer is judged. Without that line every supplied unit counts.
   - **Learn** stores the judged runs as two-step trajectories (`search` + `answer`), with
     the comparison's conclusion appended to each side's feedback, forms
     candidates, and runs admission on them. The task family is suggested from the supplied
     units, and admission can be skipped so the new units wait as candidates.
   - Admission after *Learn* is checked by default only when a person has judged a side: with
     verdicts from the model alone (auto-judge or *Compare*) the new units stay candidates,
     unless you tick it. When a person and the model disagree on the same answer, the turn
     flags it and unchecks admission.
   - Earlier turns stay in the thread; the session is listed under its project in the
     sidebar. *New session* starts an empty one in the current project.
2. **Experience overview**: what the library has learned, as cards grouped by task family.
   Only admitted units are shown (the units an agent can be supplied); *Include candidates*
   adds those waiting for admission. Units in any other status are under *All units*.
   - Lessons, procedures (preconditions, steps, completion criterion, code), and precedents.
   - Applicability conditions, with the essential ones highlighted.
   - Reliability, supplied/applied counts, and utility gain.
   - The source trajectories and the cited steps each unit was distilled from.
   - The review score (1-5) on each card with its feedback and per-criterion scores; cards
     can be sorted by it. Library-wide scores, reviewing, and low-quality units are on the **Quality assessment** page.
3. **All units**: a filterable table of every unit, in any status (deferred, rejected, and
   retired included), for checking what maintenance did.
   - The detail drawer shows guidance, evidence linked to trajectory steps, version history
     with the mechanism id, relations, index keys, usage, and gain.
4. **Quality assessment**: the library's overall quality and its low-quality units, built on
   `ExperienceLibrary.assess` and `evaluation/issues.py`; filterable by project.
   - *Overall quality*: four tiles (the mean review score with review coverage, reviewed units
     with no issue, units with issues by severity, unreviewed units without findings), then
     how the review scores spread (≥4 / 3-4 / <3, per status), each criterion's mean, and how
     many units have each kind of issue (a click filters the list). *Review unscored
     experience* reviews every candidate, deferred, and admitted unit without a current
     review (one model call each), or all of them again with *Re-review scored units*. Reviews
     are stored as their own records and change no unit.
   - *Low-quality experience and its problems*: every unit with an issue, most severe first,
     filterable by severity, kind, status, and text. Each card lists its problems (low review
     score, weak criteria with the reviewer's comment, failed uses not yet reviewed, low
     reliability, `review:` flags, case-bound or over-long guidance) and the review's
     feedback, with actions: open the unit, review it again, retire it (admitted units), or
     *Refine with these problems*, which opens the refinement editor on it with the problems
     filled in as feedback for the model. An unreviewed unit is never judged low quality.
   - *Advanced: audit against declared references* (folded; survey §7.2,
     `IntrinsicQualityEvaluator`): a table of which §7.2 question each reading answers, then
     whether experience holds against references declared beforehand and independently of
     the units.
     Paste or load a reference JSON (*Insert template* shows the format): claims with tests
     (correctness), claims marked observation or inferred (evidential support), required
     decisions (actionability), labeled contexts (applicability), all keyed by unit id; and
     for the library, weighted requirements (coverage), known-invalid and required-valid
     lists (validity), and unit groups (coherence). A question without a reference is not
     audited; coherence, if checked, finds candidate pairs itself. Each question is reported
     on its own, with its reference, scorer, counting unit, rates, and a verdict per item;
     there is no composite score. The checks are deterministic unless *Let the model judge
     open items* is on (one call per item; at most 50 discovered coherence groups). Coherence
     is compared with the previous audit of the same library and scorer. The audit runs in
     the background on a copy of the library; the reference is kept in the browser.
     Representative requests entered below the reference add the unreachable diagnostic,
     shown with the audit.
5. **Learn from materials** (theory learning): experience from an article or paper.
   - Paste the text, upload a `.txt` / `.md` / `.pdf` / `.html` file, or give a URL (an arXiv
     abstract page is fetched as its PDF). PDF needs `pypdf`, which the `ui` extra installs.
   - The document becomes a reading trajectory, one step per passage. The model reads it in
     windows and keeps only guidance an agent can act on; the API also takes a stated *focus*
     ("who the experience is for").
   - Each unit cites its passages and quotes one verbatim; a quote that is not in the cited
     passages rejects it. The result shows the cited passages and quotes, rejected candidates,
     admission decisions, and cost.
   - With the API's `review` (on by default), every candidate that passed the checks is
     reviewed against its cited passages, one model call each: a 1-5 score on evidential
     support, actionability, applicability, reasoning, and generality (with a comment each),
     their mean, and feedback on what to fix. The review is advisory and does not affect
     admission.
   - These units are admitted as *not yet observed in execution* and badged so on their cards;
     their use is measured on the comparison page like any other unit's.
6. **Distill from trajectories** lists the episodes stored in the library file (from comparisons
   you learned from, MCP recording, or the API), newest first, filtered by outcome, project, or
   text; by default only those no unit cites yet. Form the selected ones (at most 50 at a time)
   to see the candidates, rejections, and admission decisions. Document and skill readings and
   invalidated trajectories are not listed.
7. **Distill from skills**: experience from Agent Skills (folders with a `SKILL.md`).
   - Load a path on the server (a skill folder, a folder of skills such as `~/.claude/skills`,
     a `SKILL.md`, or a zip), an uploaded `SKILL.md` / zip / `.skill`, or a URL (a GitHub
     repository, folder, or file; a zip; a raw `SKILL.md`). Loading changes nothing.
   - Pick the skills to distill. Each is read like a document, with its Markdown reference files
     unless unchecked (one model call per window, plus one per review). Only Markdown is read;
     scripts are never run.
   - *Also import whole as a procedure* stores the skill itself as an authored unit, which is
     admitted on its stated conditions without an evidence check (off by default).
8. **Retrieval**: a retrieval debugger. For a query (in a project, optionally) it shows:
   - every candidate with its score and where it came from (a direct match, or reached through a
     typed relation);
   - the outcome of selection for each candidate and the reason;
   - the final text the agent would receive.
9. **Batch evaluation** (open `/#eval` directly): one task per line, optionally `task || reference`.
   - Runs `compare_access` in the background on a copy of the library, with a progress bar,
     and reports success rates, the paired difference with its standard error, the four
     transition counts, and cost.

10. **Settings** (at the bottom of the sidebar): the library file, the model, and the embedder.
   - **Library**: the SQLite file (relative paths are relative to the folder the UI was started
     in; a new name creates a new library), recently opened files, and whether admission asks
     the model to check that the cited segments support each candidate.
   - **Model**: provider, model name, base URL, and API key. *Test connection* makes one
     short call and shows the reply or the provider's error.
   - **Embedder**: provider, model name, base URL, and API key. A library indexed with another
     embedder is not opened silently: the page offers to rebuild the index with the new one.
   - **Web search**: Tavily (required for session comparisons), with the number of results
     (1-10) and its API key (`TAVILY_API_KEY`). `agentexp ui` still starts with a warning if
     the key is missing so you can enter and save it here.
   - *Save and apply* opens the library and model and switches the whole app to them. If
     anything fails, the app keeps serving what it had. Comparisons of the previous setup are
     cleared; a running batch evaluation finishes on its own copy.
   - Settings are read from and saved without keys to `settings.yaml`. *Save and apply* writes
     an API key entered on the page, in plain text, to the `.env` file beside it (other lines
     are kept), and `agentexp ui` reads the API keys in that file at start-up; a variable
     already set in the environment wins over the file. Keep `.env` out of version control.
     *Test connection* saves nothing. A key is never sent back to the page (which only shows
     whether each key variable is set) and is removed from provider error messages.
   - When the app is embedded with `create_app(...)` and no factory, the page is read-only.

The language follows the browser until you switch it in the sidebar.

While experience is being formed (*Learn*, *Read and learn*, *Form experience*, and
distilling skills), a progress bar shows the stage: passage windows read, candidates reviewed,
or formers run, then admission.

## What changes the library

The UI follows the library's invariants (see [`docs/design.md`](../../../docs/design.md)):

- **Comparing, searching, and browsing never write units.**
  - A comparison records one usage event for the right-hand side.
  - Judging it reports the outcome. Every supplied unit counts as applied, because the
    single-turn agent sees all of them.
  - The retrieval page and the experience page record nothing.
- **Learning happens only when you ask.** This means *Learn* on a comparison, *Read and learn*, *Form experience*,
  or *Load examples*. New units enter as candidates and only maintenance
  admits them.
  - A run can be learned once, and only after at least one side has been judged. Each stored
    trajectory records the shared web search as step 0 and the answer as step 1.
  - The two sides share an attempt group, so a success/failure pair can form contrastive
    lessons.
- **Batch evaluation and the quality audit run on `ExperienceLibrary.fork()`.** The library
  you are viewing is unchanged afterwards. Reviewing stores each review as its own record and
  changes no unit.
- **Web search itself records no usage event or unit.** Search results are kept with the
  session turn (and as observation context on learned trajectories), never entered directly as
  units.
- **All model calls and searches are metered**, so their cost shows up in `agentexp stats` and in the
  library's cost report.

## Security

The UI has no authentication. Anyone who can reach it can read the library and spend your API
credits. It binds to `127.0.0.1` by default, and `agentexp ui` warns when `--host` is anything
else. Model output and unit text are always inserted as text, never as HTML. The settings page
can open any SQLite file the server can reach and sets API key variables (only those listed
above) in the server process and in `.env`, so the same caution applies. *Learn from
reading* fetches the URLs you enter from the server (http and https only, up to 20 MB, 50 MB for
skill archives), so on a shared host it can reach whatever the server can. *Distill from skills*
also reads Markdown files from whatever server path you enter. With web search on, each task is
sent to the search provider (Tavily) as the query, and the pages it returns are inserted as
text, with only http and https links.

## HTTP API

The page uses only these JSON endpoints. Interactive docs are at `/api/docs`.

| Method | Path | Purpose |
|---|---|---|
| GET / POST | `/api/libraries` | list registered experience libraries with counts / create or attach a `.db` library |
| PATCH / DELETE | `/api/libraries/{id}` | rename, edit description, or set default / unregister a library from the workspace |
| GET | `/api/status` | provider, model, embedder, web search, mechanism id, counts, cost, and registered libraries (`library_id`) |
| POST | `/api/seed` | load the example trajectories and admit what forms |
| POST | `/api/compare` | run one shared web search and answer a task with web search only (`left`) vs. experience + web search (`right`), as a turn of a session (`session_id`, or a new one in `project`); `staged` searches by decision points and checks the right-hand answer |
| POST | `/api/judge` | record a manual or model verdict for `left` or `right` |
| POST | `/api/contrast` | the model compares both answers blind and names the better one; fills unjudged verdicts |
| POST | `/api/learn` | form (and optionally admit) candidates from a judged comparison |
| GET / POST | `/api/projects` | list projects (with session and unit counts) / create one |
| PATCH / DELETE | `/api/projects/{id}` | edit a project / delete it (its units become general) |
| GET / POST | `/api/sessions` | session headers (`project`: an id or `none`) / create an empty session |
| GET / PATCH / DELETE | `/api/sessions/{id}` | a session with its turns / rename or move it / delete it |
| PATCH | `/api/units/{id}/project` | scope a unit to a project, or make it general |
| POST | `/api/trajectories` | form candidates from pasted JSON (`trajectory`, `openai`, `anthropic`; `project`) |
| POST | `/api/documents` | learn from a document (`kind`: `text`, `file` as base64, or `url`; `project`) |
| POST / GET | `/api/documents/batch` / `/api/documents/batch/{job}` | start / poll concurrent batch learning from a directory of `.txt`/`.md`/`.pdf`/`.html` files using `llm_max_concurrency` |
| POST | `/api/skills/load` | list the skills at a `path`, in an uploaded `file`, or behind a `url` |
| POST | `/api/skills/learn` | distill one loaded skill (`references`, `whole`, `project`) |
| GET | `/api/trajectories` | stored episodes, newest first (`project`: an id or `general`, `outcome`, `q`) with how many units cite each; read from the store's trajectory and unit indexes, no trajectory or unit parsed |
| POST | `/api/trajectories/form` | form (and optionally admit) candidates from stored trajectories (`ids`) |
| GET | `/api/trajectories/{id}` | one stored trajectory |
| GET | `/api/progress/{progress_id}` | stage and `done` / `total` of a running `/api/learn`, `/api/documents`, `/api/skills/learn`, or `/api/trajectories/form` request that sent this `progress_id` |
| POST | `/api/maintain` | maintenance plan (`dry_run`) or apply it (`sweep` for the whole library) |
| GET | `/api/units` | one page of units, newest first, filtered in the store (`status`, `form`, `family`, `project`: an id or `general`, `q`; `limit` 1-1000, default 200, `offset`): `{units, total, offset, limit}`; the *All units* table loads more on demand |
| GET | `/api/units/{id}` | unit detail: history, relations, keys, usage, evidence |
| GET | `/api/experience` | aggregate overview (`project`) from the store's unit facets (no unit or trajectory parsed); cached until the store's `revision()` changes |
| GET | `/api/quality` | over every candidate, deferred, and admitted unit (`project`: an id or `general`): stored review scores, the criteria, long and case-bound findings, `health` (units, reviewed, healthy, unchecked, with issues by severity and kind), and `issues` (each unit with issues, its review, and each problem) |
| POST | `/api/assess` | start an assessment (`review`: `none`/`missing`/`all`, `unit_ids`; `reference`, `coherence`, `judge`, `aces`, `max_groups`; `queries`); returns a job |
| GET | `/api/assess/{job}` | progress (`stage`, `done` / `total`) and, when finished, the review counts, the audit with rates and the units it names, and the findings |
| POST | `/api/search` | retrieval and selection trace without recording usage |
| POST | `/api/eval` | start a batch with/without comparison on a fork; returns a job |
| GET | `/api/eval/{job}` | progress (`done` / `total`) and, when finished, the report |
| GET | `/api/settings` | current settings, whether each key variable is set, providers |
| POST | `/api/settings` | open the library and model the settings name and switch to them (`reindex` to re-embed) |
| POST | `/api/settings/test` | one short call to the model the settings name |

You can embed the app in your own process:

```python
from agentexp import ExperienceLibrary
from agentexp.llm.deepseek import DeepSeekLLM
from agentexp.web import create_app

llm = DeepSeekLLM()
app = create_app(ExperienceLibrary.open("demo.db", llm=llm), llm, provider="deepseek")
# uvicorn.run(app, host="127.0.0.1", port=8765)
```

Embedded this way the settings page is read-only. Pass `settings=` and `factory=` (for example
`agentexp.web.settings.default_factory`) to let it switch libraries and models.

## Code layout

```
web/
  app.py      FastAPI app and endpoints (one lock serializes library access)
  agent.py    single-turn answer agent (optionally with web search), LLM judge, blind pairwise
              comparison, run → Trajectory
  seed.py     example trajectories for an empty library
  settings.py settings model, saving (keys to .env), factory that opens a setup
  static/     index.html, app.js, i18n.js (zh/en strings), style.css
```

Tests are in `tests/test_web.py`. They use `ScriptedLLM` and an in-memory library, so they run
offline: `uv run pytest tests/test_web.py`.
