"""Claude through the official Anthropic SDK (``pip install "agentexp[anthropic]"``)."""

from __future__ import annotations

from typing import Any

from agentexp.llm.base import LLMError, PerThreadUsage

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicLLM:
    """Messages API client.

    ``fallbacks=True`` asks the Claude API to re-run a request that the model declines on a
    fallback model it chooses (server-side fallback, Claude API only); pass ``False`` when the
    client targets Bedrock, Vertex AI, or Foundry. Thinking is left at the model default.
    """

    last_usage = PerThreadUsage()
    last_reasoning = PerThreadUsage()

    def __init__(
        self,
        model: str = "claude-opus-5-5",
        *,
        client: Any = None,
        effort: str | None = None,
        fallbacks: bool = True,
        max_tokens: int = 16000,
    ) -> None:
        if client is None:
            try:
                import anthropic
            except ImportError as exc:  # pragma: no cover - depends on the environment
                raise ImportError('AnthropicLLM needs: pip install "agentexp[anthropic]"') from exc
            client = anthropic.Anthropic()
        self.client = client
        self.model = model
        self.effort = effort
        self.fallbacks = fallbacks
        self.max_tokens = max_tokens
        self.name = f"anthropic:{model}"
        self.last_usage = None
        self.last_reasoning = None

    def complete(
        self, prompt: str, *, system: str | None = None, max_tokens: int | None = None
    ) -> str:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens or self.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            kwargs["system"] = system
        if self.effort:
            kwargs["output_config"] = {"effort": self.effort}
        try:
            if self.fallbacks:
                response = self.client.beta.messages.create(
                    betas=[FALLBACK_BETA], fallbacks="default", **kwargs
                )
            else:
                response = self.client.messages.create(**kwargs)
        except Exception as exc:  # SDK errors: auth, connection, rate limits, bad requests
            raise LLMError(f"{type(exc).__name__}: {exc}") from exc
        usage = getattr(response, "usage", None)
        if usage is not None:
            self.last_usage = (usage.input_tokens or 0, usage.output_tokens or 0)
        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            raise LLMError(f"request declined by the model (category: {category})")
        thinking = "".join(
            getattr(block, "thinking", "") or ""
            for block in response.content
            if block.type == "thinking"
        )
        self.last_reasoning = thinking or None
        return "".join(block.text for block in response.content if block.type == "text")
