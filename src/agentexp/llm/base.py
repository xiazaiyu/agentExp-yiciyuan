"""Provider-neutral LLM and embedding interfaces, plus deterministic stand-ins for tests and
offline use."""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar, cast

from pydantic import BaseModel, ValidationError

from agentexp.cost import record_embedding, record_llm_call

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """The model could not produce a usable response (refusal, exhausted script, ...)."""


class LLM(Protocol):
    """``complete`` returns the text, or raises ``LLMError`` when the call fails, whatever
    the cause (refusal, auth, network), so callers can fall back instead of crashing. A
    provider that knows what a call used sets ``last_usage = (input_tokens, output_tokens)``
    after it, for cost accounting; one that several threads call at once declares
    ``last_usage = PerThreadUsage()``. A provider whose model returns its reasoning apart
    from the answer may set ``last_reasoning`` (text) the same way, for ``watch_calls``."""

    name: str

    def complete(
        self, prompt: str, *, system: str | None = None, max_tokens: int | None = None
    ) -> str: ...


class Embedder(Protocol):
    name: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class PerThreadUsage:
    """A ``last_usage`` attribute kept per thread, for a provider instance that several
    threads call at once (the web UI answers three ways in parallel): each thread reads the
    usage of its own last call, not of whichever call finished last."""

    def __set_name__(self, owner: type, name: str) -> None:
        self._key = f"_{name}_per_thread"

    def _local(self, instance: object) -> threading.local:
        # dict.setdefault is atomic, so two threads never install two locals.
        return instance.__dict__.setdefault(self._key, threading.local())

    def __get__(self, instance: object, owner: type | None = None):
        if instance is None:
            return self
        return getattr(self._local(instance), "value", None)

    def __set__(self, instance: object, value: tuple[int, int] | None) -> None:
        self._local(instance).value = value


_FENCE_START = re.compile(r"```(?:json)?\s*\{", re.IGNORECASE)
_DECODER = json.JSONDecoder()


@dataclass
class ModelCall:
    """One model call as ``watch_calls`` sees it: ``response`` and ``seconds`` are set when
    it ends; ``reasoning`` only when the provider returns it apart from the answer."""

    prompt: str
    system: str | None
    model: str
    response: str | None = None
    reasoning: str | None = None
    error: str | None = None
    seconds: float | None = None
    done: bool = False


CallWatcher = Callable[[ModelCall], None]
_watchers: ContextVar[tuple[CallWatcher, ...]] = ContextVar("agentexp_call_watchers", default=())


@contextmanager
def watch_calls(watcher: CallWatcher) -> Iterator[None]:
    """Show ``watcher`` every model call made through ``complete`` in this context, once as
    it starts and once as it ends (the same ``ModelCall``, then ``done``), to trace a
    consultation step by step. Calls made on other threads are not seen."""
    token = _watchers.set((*_watchers.get(), watcher))
    try:
        yield
    finally:
        _watchers.reset(token)


def _notify(call: ModelCall) -> None:
    for watcher in _watchers.get():
        watcher(call)


def complete(llm: LLM, prompt: str, *, system: str | None = None) -> str:
    """Call the model and report the call to any open cost meter, failed calls included."""
    if hasattr(llm, "last_usage"):
        # A provider that fails mid-call must not report the last call's usage.
        cast(Any, llm).last_usage = None
    if hasattr(llm, "last_usage_details"):
        cast(Any, llm).last_usage_details = None
    if hasattr(llm, "last_reasoning"):
        cast(Any, llm).last_reasoning = None
    watched = bool(_watchers.get())
    call = ModelCall(prompt, system, getattr(llm, "name", "")) if watched else None
    if call is not None:
        _notify(call)
    started = time.perf_counter()
    try:
        text = llm.complete(prompt, system=system)
        if call is not None:
            call.response = text
        return text
    except Exception as exc:
        if call is not None:
            call.error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        seconds = time.perf_counter() - started
        record_llm_call(llm, seconds)
        if call is not None:
            reasoning = getattr(llm, "last_reasoning", None)
            call.reasoning = reasoning if isinstance(reasoning, str) and reasoning else None
            call.seconds, call.done = seconds, True
            _notify(call)


LEXICAL = "bm25"
"""Name recorded for a library without an embedder: retrieval is BM25 over index keys only."""


def embedder_name(embedder: Embedder | None) -> str:
    return embedder.name if embedder is not None else LEXICAL


def embed(embedder: Embedder, texts: Sequence[str]) -> list[list[float]]:
    """Embed and report the call to any open cost meter. Without an embedder (lexical
    retrieval) nothing calls this."""
    started = time.perf_counter()
    try:
        return embedder.embed(texts)
    finally:
        record_embedding(len(texts), time.perf_counter() - started)


def complete_json(
    llm: LLM,
    prompt: str,
    schema: type[T],
    *,
    system: str | None = None,
    retries: int = 1,
) -> T | None:
    """Ask for a JSON object matching ``schema``, retrying with the validation error.

    When ``system`` is supplied, the JSON schema is appended to ``system`` so the static
    instructions and schema stay together in the prefix (friendly to automatic prefix caching)
    while ``prompt`` carries only the dynamic payload.

    Returns ``None`` if the response is still invalid after ``retries``."""
    schema_block = (
        "Respond with only a JSON object that matches this JSON schema:\n"
        f"{json.dumps(schema.model_json_schema(), separators=(',', ':'))}"
    )
    if system is not None:
        effective_system: str | None = f"{system}\n\n{schema_block}"
        request = prompt
    else:
        effective_system = None
        request = f"{prompt}\n\n{schema_block}"
    current = request
    for attempt in range(retries + 1):
        text = complete(llm, current, system=effective_system)
        try:
            return schema.model_validate(json.loads(_extract_json(text)))
        except (ValueError, ValidationError) as exc:
            if attempt == retries:
                return None
            current = (
                f"{request}\n\nYour previous response was invalid: {str(exc)[:500]}\n"
                f"Previous response:\n{text[:2000]}\n\nRespond again with only the JSON object."
            )
    return None


def judge_json(llm: LLM, prompt: str, schema: type[T]) -> T | None:
    """``complete_json`` for a judgment among many (an audit item, a coherence group): a
    provider error gives no verdict, like an invalid answer, instead of ending the run."""
    try:
        return complete_json(llm, prompt, schema)
    except Exception:
        return None


def _extract_json(text: str) -> str:
    """Extract the first valid JSON object, preferring fenced blocks so braces in surrounding
    prose are skipped, while using a real JSON lexer so nested code fences inside JSON strings
    never truncate the object."""
    for match in _FENCE_START.finditer(text):
        brace = match.end() - 1
        try:
            _, end = _DECODER.raw_decode(text, brace)
            return text[brace:end]
        except ValueError:
            continue
    pos = text.find("{")
    while pos != -1:
        try:
            _, end = _DECODER.raw_decode(text, pos)
            return text[pos:end]
        except ValueError:
            pos = text.find("{", pos + 1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found in the response")
    return text[start : end + 1]


@dataclass
class Call:
    prompt: str
    system: str | None


@dataclass
class ScriptedLLM:
    """Replays fixed responses, or answers with a function of the prompt. Records every call."""

    responses: Sequence[str] | Callable[[str], str]
    name: str = "scripted"
    calls: list[Call] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def complete(
        self, prompt: str, *, system: str | None = None, max_tokens: int | None = None
    ) -> str:
        with self._lock:
            self.calls.append(Call(prompt, system))
            index = len(self.calls) - 1
        if callable(self.responses):
            return self.responses(prompt)
        if index >= len(self.responses):
            raise LLMError("ScriptedLLM has no response left")
        return self.responses[index]
