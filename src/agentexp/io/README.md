# `agentexp.io`

Bring experience and trajectories in from outside the agent loop, and share them between
libraries. Imports bypass formation but still enter as **candidates**: the receiving
library's maintenance decides what to admit.

## Modules

| Module | In / out | What it does |
|---|---|---|
| `trajectories.py` | chat transcript → `Trajectory` | `from_openai_messages` (Chat Completions `tool_calls` / `tool` messages) and `from_anthropic_messages` (`tool_use` / `tool_result`, `is_error` marks a failed call); `extract_error` picks the most specific error line of a tool output. |
| `documents.py` | article / paper → reading trajectory | Reads text, Markdown, PDF, HTML, or an http(s) URL (an arXiv abstract page is fetched as its PDF), `segment`s it into passages under their heading path, and `to_trajectory` makes one step per passage, with an unknown outcome. `Document.published` (given by the caller, else HTML date meta tags or an arXiv / ACL Anthology id in the URL / file name (`published_from_name`), else unset) is kept in the trajectory's `environment["document"]`. `DocumentFormer` then learns from it. |
| `skills.py` | Agent Skills (`SKILL.md`) → units or documents | `skill_unit`: a skill whole, as one `human_authored` procedure whose description is its condition. `skill_document`: the skill read like a document, so formation distills the lessons inside it. Loads from a folder, a `SKILL.md`, a zip, or a URL (GitHub repository, folder, or file). Only Markdown is read; nothing is executed and archives are never unpacked to disk. |
| `packs.py` | JSONL pack ↔ library | `export_pack` writes units with the trajectories they cite, their relations, and their reviews; `import_pack` brings them back as candidates. Authorship is kept; reviews arrive without the exporting library's mechanism id. |

## Through the library

```python
from agentexp.io.documents import read_file
from agentexp.io.trajectories import from_anthropic_messages

lib.form(from_anthropic_messages(messages, task=task, outcome="success"))
lib.learn_from_document(read_file("paper.pdf"))      # or fetch_url(...); agentexp read
lib.import_skills("~/.claude/skills")                # agentexp import-skills
lib.import_pack("docs/packs/agentExp-paper.jsonl")   # agentexp import-pack
lib.export_pack("out.jsonl")                         # admitted units by default
```

Pack units carry another library's claims about authorship and evidence, so unless
`MaintenancePolicy.trust_packs` (`agentexp maintain --trust-packs`) they are admitted only on
a paired or collection check. `docs/packs/agentExp-paper.jsonl` is the shipped survey pack.

## Tests

`tests/test_io.py`, `tests/test_documents.py`, `tests/test_trajectories.py`.
