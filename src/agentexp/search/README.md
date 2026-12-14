# `agentexp.search`

Optional web search: current knowledge the library never saw, consulted next to experience
but kept apart from it. Spec: [design.md §14](../../../docs/design.md#14-external-knowledge-web-search).

## Results are not experience

Search results go into the prompt as reference material for an answer. They never become
units, index keys, or relations on their own, and a search is not a consultation: it records
no usage event. In the web UI each comparison runs one shared search and compares web search
only against experience + web search; when *Learn* is run, the shared search is recorded as step
0 of each trajectory so formation contrasts how guidance shaped the answer over the same
retrieved sources.

## API

- `WebSearch` (`base.py`): `search(query, max_results) -> list[SearchResult]`, each a title,
  URL, content, and score.
- `TavilySearch` (`tavily.py`): Tavily over the standard library's HTTP client; key
  `TAVILY_API_KEY`.
- `web_search(searcher, query, ...)`: the only call site. It counts `search_calls` and
  `search_seconds` in the open cost meters. A failed search raises `SearchError`, whose
  message never carries the key.
- `search_query(task)`: the task with whitespace collapsed, cut at a word boundary within 400
  characters.
- `render_sources(results)`: a numbered prompt block, marked external and unverified, so the
  answer can cite `[n]`.
- `search_from_spec("tavily" | "none")`: the provider a setting names.

## Tests

`tests/test_search.py`, offline.
