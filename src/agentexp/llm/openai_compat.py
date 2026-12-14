"""OpenAI and any OpenAI-compatible endpoint (vLLM, Ollama, hosted gateways)
(``pip install "agentexp[openai]"``)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from agentexp.llm.base import LLMError, PerThreadUsage


def _client(client: Any, base_url: str | None, api_key: str | None) -> Any:
    if client is not None:
        return client
    try:
        import openai
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            'OpenAI-compatible providers need: pip install "agentexp[openai]"'
        ) from exc
    return openai.OpenAI(base_url=base_url, api_key=api_key)


def _extract_usage_details(usage: Any) -> dict[str, int]:
    """Read cache-hit and reasoning token counts across OpenAI-compatible providers."""
    prompt_details = getattr(usage, "prompt_tokens_details", None)
    completion_details = getattr(usage, "completion_tokens_details", None)
    cached = (
        (getattr(prompt_details, "cached_tokens", None) if prompt_details is not None else None)
        or getattr(usage, "prompt_cache_hit_tokens", None)
        or getattr(usage, "cache_read_input_tokens", None)
        or getattr(usage, "cached_tokens", None)
        or 0
    )
    reasoning = (
        (
            getattr(completion_details, "reasoning_tokens", None)
            if completion_details is not None
            else None
        )
        or getattr(usage, "completion_thinking_tokens", None)
        or getattr(usage, "reasoning_tokens", None)
        or 0
    )
    return {"cached_input_tokens": int(cached), "reasoning_tokens": int(reasoning)}


class OpenAICompatLLM:
    last_usage = PerThreadUsage()
    last_usage_details = PerThreadUsage()
    last_reasoning = PerThreadUsage()

    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        client: Any = None,
        max_tokens: int = 4096,
    ) -> None:
        self.client = _client(client, base_url, api_key)
        self.model = model
        self.max_tokens = max_tokens
        self.name = f"openai-compat:{model}"
        self.last_usage = None
        self.last_usage_details = None
        self.last_reasoning = None

    def complete(
        self, prompt: str, *, system: str | None = None, max_tokens: int | None = None
    ) -> str:
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})
        try:
            response = self.client.chat.completions.create(
                model=self.model, messages=messages, max_tokens=max_tokens or self.max_tokens
            )
        except Exception as exc:  # SDK errors: auth, connection, rate limits, bad requests
            raise LLMError(f"{type(exc).__name__}: {exc}") from exc
        usage = getattr(response, "usage", None)
        if usage is not None:
            self.last_usage = (usage.prompt_tokens or 0, usage.completion_tokens or 0)
            self.last_usage_details = _extract_usage_details(usage)
        message = response.choices[0].message
        # DeepSeek, Qwen and GLM reasoning models return their reasoning apart from the answer.
        reasoning = getattr(message, "reasoning_content", None)
        self.last_reasoning = reasoning if isinstance(reasoning, str) and reasoning else None
        return message.content or ""


class OpenAICompatEmbedder:
    def __init__(
        self,
        model: str = "text-embedding-3-small",
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        dimensions: int | None = None,
        client: Any = None,
    ) -> None:
        self.client = _client(client, base_url, api_key)
        self.model = model
        self.dimensions = dimensions
        self.name = f"openai-compat:{model}"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        kwargs: dict[str, Any] = {"model": self.model, "input": list(texts)}
        if self.dimensions is not None:
            kwargs["dimensions"] = self.dimensions
        response = self.client.embeddings.create(**kwargs)
        return [list(d.embedding) for d in response.data]


class SentenceTransformerEmbedder:
    """Local embeddings (``pip install "agentexp[local-embed]"``)."""

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import (  # pyright: ignore[reportMissingImports]
                SentenceTransformer,  # optional extra
            )
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError('Local embeddings need: pip install "agentexp[local-embed]"') from exc
        self._model = SentenceTransformer(model)
        self.name = f"sentence-transformers:{model}"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:  # pragma: no cover
        return self._model.encode(list(texts), normalize_embeddings=True).tolist()
