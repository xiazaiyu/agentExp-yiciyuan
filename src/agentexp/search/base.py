"""The ``WebSearch`` protocol, its result record, and the metered call site."""

from __future__ import annotations

import re
import time
from typing import Protocol, runtime_checkable

from pydantic import BaseModel

from agentexp.cost import record_search

MAX_QUERY_CHARS = 400  # Tavily refuses longer queries; a task's opening says what it is about
MAX_SOURCE_CHARS = 800  # per result, in the prompt


class SearchError(RuntimeError):
    """A search that could not be made: no key, network, refused, or an unreadable reply."""


class SearchResult(BaseModel):
    title: str = ""
    url: str
    content: str = ""
    score: float | None = None


@runtime_checkable
class WebSearch(Protocol):
    name: str

    def search(self, query: str, max_results: int = 5) -> list[SearchResult]: ...


def web_search(searcher: WebSearch, query: str, max_results: int = 5) -> list[SearchResult]:
    """Every search goes through here, so it is counted in the open cost scopes."""
    started = time.perf_counter()
    try:
        return list(searcher.search(query, max_results))[:max_results]
    finally:
        record_search(time.perf_counter() - started)


def search_query(task: str, limit: int = MAX_QUERY_CHARS) -> str:
    """A query from a task: whitespace collapsed, cut at a word boundary within ``limit``."""
    text = re.sub(r"\s+", " ", task).strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    space = cut.rfind(" ")
    return cut[:space] if space > limit // 2 else cut


def render_sources(results: list[SearchResult], limit: int = MAX_SOURCE_CHARS) -> str:
    """A prompt block of numbered results, so the answer can cite them as [n]."""
    if not results:
        return ""
    lines = ["Web search results (external and unverified):"]
    for n, r in enumerate(results, 1):
        content = re.sub(r"\s+", " ", r.content).strip()
        if len(content) > limit:
            content = content[:limit].rstrip() + " …"
        lines.append(f"[{n}] {r.title.strip() or r.url}\n{r.url}\n{content}")
    return "\n\n".join(lines)
