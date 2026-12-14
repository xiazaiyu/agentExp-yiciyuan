"""Tavily web search (https://docs.tavily.com), over the standard library's HTTP client."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any, Literal

from agentexp.search.base import SearchError, SearchResult

TAVILY_URL = "https://api.tavily.com/search"
TAVILY_KEY = "TAVILY_API_KEY"
MAX_RESULTS = 20  # the API's own limit


class TavilySearch:
    name = "tavily"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        search_depth: Literal["basic", "advanced"] = "basic",
        timeout: float = 20.0,
        url: str = TAVILY_URL,
        opener: Callable[..., Any] | None = None,
    ) -> None:
        key = api_key or os.environ.get(TAVILY_KEY)
        if not key:
            raise SearchError(f"{TAVILY_KEY} is not set")
        self._key = key
        self.search_depth = search_depth
        self.timeout = timeout
        self.url = url
        self._open = opener or urllib.request.urlopen

    def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        if not query.strip():
            return []
        body = {
            "query": query,
            "max_results": max(1, min(max_results, MAX_RESULTS)),
            "search_depth": self.search_depth,
            "include_answer": False,
        }
        request = urllib.request.Request(
            self.url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._key}",
                "User-Agent": "agentexp",
            },
            method="POST",
        )
        try:
            with self._open(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise SearchError(f"tavily: HTTP {exc.code}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise SearchError(f"tavily: {exc}") from exc
        except ValueError as exc:
            raise SearchError("tavily: the reply is not JSON") from exc
        found = data.get("results") if isinstance(data, dict) else None
        if not isinstance(found, list):
            raise SearchError("tavily: the reply has no results")
        results = []
        for item in found:
            if not isinstance(item, dict) or not isinstance(item.get("url"), str):
                continue
            score = item.get("score")
            results.append(
                SearchResult(
                    title=str(item.get("title") or ""),
                    url=item["url"],
                    content=str(item.get("content") or ""),
                    score=float(score) if isinstance(score, int | float) else None,
                )
            )
        return results
