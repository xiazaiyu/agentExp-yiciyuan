"""Cost accounting. Consulting, forming, and maintaining experience all spend model calls,
embeddings, agent runs, and time before the guidance helps, and a benefit is worth claiming
only net of them (survey sections 5.6 and 7.4.2).

``meter()`` opens a scope; the library's LLM, embedding, and runner call sites report into
every open scope, so nested operations are counted in each. A provider reports tokens by
setting ``last_usage = (input_tokens, output_tokens)`` after each call; one that does not is
still counted, as an unmetered call. Web searches (``search.web_search``) are counted too."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from agentexp.model import Cost

_open: ContextVar[tuple[_Meter, ...]] = ContextVar("agentexp_cost_meters", default=())


class _Meter:
    def __init__(self) -> None:
        self.fields: dict[str, Any] = {}
        self.started = time.perf_counter()
        self.cost: Cost | None = None

    def add(self, **amounts: float) -> None:
        for name, amount in amounts.items():
            self.fields[name] = self.fields.get(name, 0) + amount

    def close(self) -> Cost:
        self.cost = Cost(**self.fields, seconds=time.perf_counter() - self.started)
        return self.cost


class Metered:
    """The result of a ``meter()`` scope; ``cost`` is set when the scope closes."""

    def __init__(self, meter: _Meter) -> None:
        self._meter = meter

    @property
    def cost(self) -> Cost:
        return self._meter.cost if self._meter.cost is not None else self._meter.close()


@contextmanager
def meter() -> Iterator[Metered]:
    m = _Meter()
    token = _open.set((*_open.get(), m))
    try:
        yield Metered(m)
    finally:
        _open.reset(token)
        m.close()


def _record(**amounts: float) -> None:
    for m in _open.get():
        m.add(**amounts)


def record_llm_call(llm: Any, seconds: float) -> None:
    usage = getattr(llm, "last_usage", None)
    details = getattr(llm, "last_usage_details", None) or {}
    if usage is None:
        _record(llm_calls=1, unmetered_calls=1, llm_seconds=seconds)
    else:
        input_tokens, output_tokens = usage
        _record(
            llm_calls=1,
            input_tokens=int(input_tokens),
            cached_input_tokens=int(details.get("cached_input_tokens", 0) or 0),
            output_tokens=int(output_tokens),
            reasoning_tokens=int(details.get("reasoning_tokens", 0) or 0),
            llm_seconds=seconds,
        )


def record_embedding(texts: int, seconds: float) -> None:
    _record(embed_calls=1, embedded_texts=texts, embed_seconds=seconds)


def record_agent_run(seconds: float) -> None:
    _record(agent_runs=1, agent_seconds=seconds)


def record_search(seconds: float) -> None:
    _record(search_calls=1, search_seconds=seconds)


__all__ = [
    "Cost",
    "Metered",
    "meter",
    "record_agent_run",
    "record_embedding",
    "record_llm_call",
    "record_search",
]
