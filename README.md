# AgentExp 亿次元批量论文抽取套件（`agentExp-yiciyuan-kit`）

> **给 AI Coding Agent（Claude Code / Codex / Cursor / Antigravity 等）**：  
> 请直接阅读并严格执行 **[AGENT_RUNBOOK.md](AGENT_RUNBOOK.md)**（所有升级命令、红线保护、不碰 `.env`/旧进度、离线预检、默认参数与续跑巡检均已完整写明，切勿自行删改参数或执行 `git clean`）。  
> **手动操作参考**：[STUDENT_GUIDE.zh-CN.md](STUDENT_GUIDE.zh-CN.md) ｜ **更新日志**：[CHANGELOG.md](CHANGELOG.md)

---

# AgentExp

**English** | [简体中文](README.zh-CN.md)

**A workbench for experience-driven LLM agents: ask, compare, learn, and maintain what your
agent has learned, all in one local web app.**

An agent that solved a problem once often repeats the same detour the next time. AgentExp
keeps what was learned as **experience** and gives it back when it applies. Its web UI puts
the whole loop on one screen. You ask a question and see how the answer changes with
experience. You judge the two answers, let the library learn from them, and then review,
clean up, and debug the experience it holds.

![AgentExp web UI: one task answered without and with experience, side by side](docs/images/web-ui.png)

AgentExp is the reference implementation of the survey
[*From Trajectories to Experience: A Survey of Experience-Driven LLM Agents*](https://www.preprints.org/manuscript/202610.0937)
([paper list](https://github.com/xiaohuiyan/awesome-experience-driven-agents)). The pages
follow the survey's lifecycle: **acquire** (formation), **use** (utilization), **maintain**,
and **evaluate**.

> Status: pre-release (`0.1.0.dev0`).

## Quick start

```bash
pip install "agentexp[ui]"          # or, from a clone: uv sync --extra all

export ZHIPUAI_API_KEY=...           # the model (GLM-5.4 by default; other providers below)
export TAVILY_API_KEY=...            # web search, used by the comparison page
agentexp ui --db demo.db             # → http://127.0.0.1:8765
```

On an empty library, click **Load examples** in the banner to add the survey's running example
(a test run failing on a missing dependency). Then ask anything on the **Sessions** page. The
next time, `agentexp ui` on its own reopens the library and model you used last. You can enter
API keys on the **Settings** page instead of exporting them.

The interface comes in Chinese and English (switch it at the bottom of the sidebar), follows
the system's light or dark theme, and needs no build step or CDN.

## The loop

```
   ask ──▶ compare ──▶ judge ──▶ learn ──▶ candidates ──▶ admit ──▶ supplied next time
                                              ▲                        │
     materials · trajectories · skills ───────┘        review · refine · merge · retire
```

1. **Ask and compare.** Each question gets two answers built from the same web search: one
   with **web search only** and one with **experience + web search**.
2. **Judge and learn.** Mark the answers 👍/👎, or let the model judge them. **Learn** turns
   both runs into candidate experience.
3. **Acquire more.** Read a paper, distill stored trajectories, or import Agent Skills.
4. **Maintain.** Admit candidates, find low-quality units, and deduplicate, resolve conflicts,
   refine, merge, retire, or distill. Every change is versioned and can be rolled back.
5. **Debug and evaluate.** See why a unit was or wasn't retrieved, and measure with vs.
   without experience on a batch of tasks.

## Pages

The sidebar lists your projects and sessions at the top, then the pages, grouped as below.

### Sessions (the main page)

This page is a chat-style thread. For each question:

- **One shared web search.** Both answers cite the same numbered sources `[1]..[n]`.
- **Consulted the library.** A collapsible step shows the whole consultation: why the library
  was consulted, the query, every retrieved candidate and its score, which units were selected
  or excluded and why (including each applicability condition checked), how they were adapted,
  and the exact text placed in the prompt.
- **Side by side.** The two answers appear with their time and tokens. The experience answer
  says which supplied items it actually applied.
- **Compare** (toggle): the model compares the two answers blind and outlines the better one.
- **Staged** (toggle): the model first names the decisions the task turns on. It searches
  experience for each, then checks its answer against the guidance.
- **Judge and Learn.** Judge each side, then **Learn**. New units are admitted only when a
  person has judged a side. With verdicts from the model alone, they wait as candidates.

**Projects** group sessions and experience, the way a desktop chat client does. A session in
a project ranks that project's experience first, then general experience, then other
projects'.

### Experience

| Page | What it shows |
|---|---|
| **Experience overview** | What the library has learned, as cards grouped by task family. Each card shows its guidance (a lesson, a procedure, or a precedent), applicability conditions, source evidence, reliability, usage and gain, and review score. |
| **All units** | Every unit in any status (candidate, admitted, deferred, rejected, retired), with filters and batch admission. The detail drawer shows the unit's evidence linked to trajectory steps, version history, relations, index keys, and usage. |
| **Quality assessment** | The library's overall quality: review score and coverage, healthy units, units with issues by severity, and per-criterion scores. Below that, a list of **low-quality units and their problems**: low review scores, weak criteria with the reviewer's comment, failed uses, low reliability, maintenance flags, and case-bound or over-long guidance. Each unit can be opened, reviewed again, retired, or sent to **Refine** with its problems filled in as feedback. The survey's §7.2 audit against declared references is folded under *Advanced*. |

### Experience acquisition

| Page | Learn from |
|---|---|
| **Learn from materials** | An article or paper: paste it, upload `.txt` / `.md` / `.pdf` / `.html`, or give a URL (arXiv works). The model keeps only actionable guidance. Each unit quotes the passages it came from, and a unit whose quote is not in them is rejected. |
| **Distill from trajectories** | Episodes stored in the library (from sessions, MCP recording, or the API), filtered by outcome, project, or text. |
| **Distill from skills** | Agent Skills (`SKILL.md` folders) from a server path, an upload, a zip, or a GitHub URL. A skill can also be imported whole as a procedure. |

New experience always enters as a **candidate**, with a progress bar while the model reads.

### Experience maintenance

| Page | What it does |
|---|---|
| **Deduplication** | Finds near-duplicate pairs. A candidate is absorbed into the admitted unit it duplicates, and two admitted units are merged. |
| **Conflict detection** | Finds contradicting units and units whose conditions overlap. Optionally, the model judges each pair. |
| **Refinement** | Rewrites a unit with the model's help, from your feedback or from failed uses. |
| **Merge** | Combines two or more units, by keeping one and absorbing the others' evidence or by having the model write one unified unit. |
| **Retirement** | Retires unreliable units, with coverage protection. Retired units can be restored or purged. |
| **Distillation** | Turns a cluster of related units into fewer, more general rules, and checks that every original condition is still covered. |

Every operation shows a preview first, writes version history, and can be rolled back.

### Experience debugging

| Page | What it does |
|---|---|
| **Retrieval** | Shows, for any query, every candidate with its score and source (a direct match or a typed relation), what selection did with it, and the final text the agent would receive. It records nothing. |
| **Batch evaluation** | Runs a set of tasks with and without experience on a copy of the library. It reports success rates, the paired difference with its standard error, the solved and failed transitions between the two conditions, and cost. |

### Settings

Settings cover the library file (open recent ones or create a new one), the model (with
*Test connection*), the embedder, and web search. *Save and apply* switches the running app. Settings are saved to `settings.yaml`, and API keys to `.env` beside it, never to the
browser.

## Models and keys

| Provider | `--llm` | Key |
|---|---|---|
| Zhipu GLM Coding Plan (default, GLM-5.4) | `glm[:model]` | `ZHIPUAI_API_KEY` |
| DeepSeek | `deepseek[:model]` | `DEEPSEEK_API_KEY` |
| Anthropic | `anthropic[:model]` | `ANTHROPIC_API_KEY` |
| Any OpenAI-compatible endpoint (vLLM, Ollama, gateways) | `openai:<model>@<base_url>` | `OPENAI_API_KEY` |
| Tavily web search | (Settings page) | `TAVILY_API_KEY` |

By default, retrieval uses BM25 keyword matching, offline, with Chinese text segmented into
words. Set `DASHSCOPE_API_KEY` and a new library uses Aliyun's Qwen embeddings instead, which
also match differently worded requests. `--embedder` picks another: `zhipu`, `openai:<model>`,
or `st:<sentence-transformers model>`. Experience is written in Chinese by default.

## What an experience unit is

Each unit is `E = <guidance, conditions, evidence, reliability>`:

- **Guidance**: what to do, avoid, or check. It takes the form of a *lesson*, a *procedure*
  (steps or code), or a *precedent* (a trajectory segment to consult).
- **Conditions**: when it applies. They are checked against the request before the unit is
  supplied.
- **Evidence**: the trajectory steps or document passages it came from.
- **Reliability**: how strong that support is. Whether a unit pays off in use (**utility**)
  is tracked separately, from the answers it was applied to.

Units and trajectories live in one typed graph (relations such as `fixed_by`, `requires`,
`contradicts`, `supersedes`), stored in a single SQLite file.

## What the UI will and won't change

- **Comparing, browsing, retrieval debugging, and quality assessment never change a unit.**
  Reviews are stored as separate records.
- **Learning happens only when you ask**: *Learn*, *Read and learn*, *Form experience*, or
  *Load examples*. New units are candidates until admitted.
- **Maintenance is versioned.** Every change writes history and can be rolled back, and
  retirement is soft.
- **Batch evaluation and the reference audit run on a copy** of the library.
- **Every model call and web search is metered**, so its cost shows up in the library's cost
  report.

The UI has no authentication. It binds to `127.0.0.1` by default; keep it there.

## Beyond the web UI

The same library is available without the browser:

- **Python**: `ExperienceLibrary.open("exp.db")`, then `form()`, `maintain()`, `utilize()`,
  `record_outcome()`, and `assess()`. See [`examples/01_quickstart.py`](examples/01_quickstart.py)
  (offline) and the package READMEs under [`src/agentexp/`](src/agentexp/).
- **CLI**: `agentexp ingest | read | maintain | assess | search | list | show | export | import-pack | stats`
  (`agentexp --help`).
- **MCP**: `agentexp mcp --db exp.db` lets Claude Code or any MCP client consult the library,
  record trajectories, and report outcomes
  ([`examples/03_mcp_claude_code.md`](examples/03_mcp_claude_code.md)).
- **Packs**: `agentexp export pack.jsonl` / `agentexp import-pack pack.jsonl` share experience.
  [`docs/packs/agentExp-paper.jsonl`](docs/packs/agentExp-paper.jsonl) holds 231 units learned
  from reading the survey.

The design, data model, and invariants are in [docs/design.md](docs/design.md). The web UI's
full reference (options, endpoints, `settings.yaml`) is in
[`src/agentexp/web/README.md`](src/agentexp/web/README.md).

## Development

```bash
uv sync --extra all
uv run pytest          # offline, no API keys needed
uv run ruff check
uv run agentexp ui
```

## Citation

If you use AgentExp, please cite the survey:

```bibtex
@misc{yan2026trajectories,
  title        = {From Trajectories to Experience: A Survey of Experience-Driven {LLM} Agents},
  author       = {Yan, Xiaohui and Zhang, Yingchen and Liu, Shiyao and
                  Huang, Xiaofei and Yue, Yuxin and Xia, Zaiyu and Yao, Jiayu and
                  Chen, Xinjie and Hu, Yun and Li, Furong and Liu, Shenghua and
                  Fan, Yixing and Li, Zixuan and Zhang, Ruqing and Guo, Jiafeng},
  year         = {2026},
  howpublished = {Preprints.org},
  url          = {https://www.preprints.org/manuscript/202610.0937},
  note         = {Preprint}
}
```

## License

Apache-2.0
