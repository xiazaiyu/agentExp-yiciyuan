"""Local web UI: compare answers with and without experience side by side, and inspect
formation, storage, indexing, retrieval, and maintenance. Needs ``agentexp[ui]``."""

from agentexp.web.app import create_app

__all__ = ["create_app"]
