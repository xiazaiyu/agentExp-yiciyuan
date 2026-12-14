"""Agent integrations: MCP server, Claude Code lifecycle hooks, and Python ReAct harness."""

from agentexp.integrations.attribution import infer_applied_units, resolve_applied_refs
from agentexp.integrations.claude_hooks import ClaudeHookHandler, claude_hooks_settings
from agentexp.integrations.harness import ExperienceHarness, HarnessSession, ReActAgent
from agentexp.integrations.mcp_server import ExperienceTools, create_server

__all__ = [
    "ClaudeHookHandler",
    "ExperienceHarness",
    "ExperienceTools",
    "HarnessSession",
    "ReActAgent",
    "claude_hooks_settings",
    "create_server",
    "infer_applied_units",
    "resolve_applied_refs",
]
