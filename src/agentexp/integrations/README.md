# `agentexp.integrations`

Connections between an experience library and agent frameworks or protocols. Spec:
[design.md §9](../../../docs/design.md#9-integrations).

## MCP server (`mcp_server.py`)

`agentexp mcp --db exp.db` gives any MCP client (Claude Code, Claude Desktop, Cursor, ...)
access to a library. The tools mirror the lifecycle:

| Tool | Lifecycle step |
|---|---|
| `exp_consult` | utilization: situated guidance for the current decision, `item_map` (`{"1": "exp_..."}`), a `usage_id`, and an `episode_id` |
| `exp_revise` | adaptation after feedback (only when a model is configured with `--llm`) |
| `exp_feedback` | usage: which units were applied (unit ids or 1-based item numbers) and how the episode ended |
| `exp_record_trajectory` | formation + scheduled maintenance (`sweep_every`): links episode consultations, infers applied units if `exp_feedback` was skipped, and supports `--background` async learning |
| `exp_propose` | one candidate written by the agent; it still goes through admission |
| `exp_show` | inspect a unit |

```bash
claude mcp add agentexp -- agentexp mcp --db ~/.agentexp/exp.db --background
```

See [`examples/03_mcp_claude_code.md`](../../../examples/03_mcp_claude_code.md).

## Claude Code lifecycle hooks (`claude_hooks.py`)

`ClaudeHookHandler` and CLI commands `agentexp hook` / `agentexp hooks-config` attach AgentExp
to Claude Code's lifecycle events (`UserPromptSubmit`, `PreToolUse`, `PostToolUse`,
`PostToolUseFailure`, `Stop`) without requiring voluntary tool calls from the model:

- persists episode state across short-lived hook subprocesses in SQLite metadata
  (`hook_session:<session_id>`);
- scopes requests automatically by matching `cwd` against registered `Project.path` / `Project.name`;
- consults at task start, ahead of destructive `Bash` commands (`BeforeIrreversibleTrigger`), and
  after tool errors or loops (`ErrorTrigger`, `LoopTrigger`);
- captures ground-truth tool steps and objective test-runner verdicts (`pytest`, `cargo test`,
  `npm test`, `ruff check`, ...), and spawns detached background learning on `Stop` with
  `--background`.

## Python agent harness & ReAct loop (`harness.py`, `attribution.py`)

`ExperienceHarness` (`HarnessSession`) wraps any Python tool map around an `ExperienceLibrary`
(or `None` for a no-experience baseline), automating `TaskStartTrigger`,
`BeforeIrreversibleTrigger`, `ErrorTrigger` / `LoopTrigger`, reminder rendering, objective
`verify` feedback, and `infer_applied_units()` behavioral attribution. `ReActAgent` provides a
reference multi-step tool-calling loop with `.as_eval_agent()` for direct use in
`evaluation.downstream` protocols (`compare_access`, `stream_comparison`, `checkpoint_audit`).

See [`examples/06_react_harness_closed_loop.py`](../../../examples/06_react_harness_closed_loop.py).

## Tests

`tests/test_mcp.py`, `tests/test_phase3_harness.py`.
