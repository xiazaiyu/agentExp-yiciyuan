"""LLM and embedding interfaces plus built-in providers.

The default LLM provider is GLM Coding Plan (``GLMCodingPlanLLM``) with model ``GLM-5.4``.
"""

from __future__ import annotations

from typing import Any

from agentexp.llm.aliyun import (
    ALIYUN_BASE_URL,
    ALIYUN_INTL_BASE_URL,
    DEFAULT_ALIYUN_EMBEDDING_MODEL,
    AliyunEmbedder,
)
from agentexp.llm.base import LEXICAL, LLM, Embedder, LLMError, ScriptedLLM, complete_json
from agentexp.llm.deepseek import DEEPSEEK_BASE_URL, DEFAULT_DEEPSEEK_MODEL, DeepSeekLLM
from agentexp.llm.glm import (
    DEFAULT_GLM_MODEL,
    DEFAULT_ZHIPU_EMBEDDING_MODEL,
    GLM_CODING_BASE_URL,
    GLM_CODING_INTL_BASE_URL,
    ZHIPU_BASE_URL,
    ZHIPU_INTL_BASE_URL,
    GLMCodingPlanLLM,
    ZhipuEmbedder,
)

DEFAULT_LLM_PROVIDER = "glm-coding"
DEFAULT_LLM_MODEL = DEFAULT_GLM_MODEL
DEFAULT_EMBEDDER_PROVIDER = "aliyun"
DEFAULT_EMBEDDER_MODEL = DEFAULT_ALIYUN_EMBEDDING_MODEL


def create_llm(
    provider: str = DEFAULT_LLM_PROVIDER,
    *,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    client: Any = None,
    **kwargs: Any,
) -> LLM:
    """Create an LLM client by provider name.

    Supported providers:
    - ``"glm-coding"`` / ``"glm"`` / ``"default"`` (default): GLM Coding Plan (``GLM-5.4``)
    - ``"deepseek"``: DeepSeek API (``DEEPSEEK_MODEL``, else ``deepseek-chat``)
    - ``"anthropic"``: Anthropic Messages API
    - ``"openai"``: OpenAI or any OpenAI-compatible endpoint
    """
    normalized = provider.strip().lower()
    if normalized in ("glm", "glm-coding", "default"):
        return GLMCodingPlanLLM(
            model or DEFAULT_GLM_MODEL,
            base_url=base_url,
            api_key=api_key,
            client=client,
            **kwargs,
        )
    if normalized == "deepseek":
        return DeepSeekLLM(
            model,
            base_url=base_url,
            api_key=api_key,
            client=client,
            **kwargs,
        )
    if normalized == "anthropic":
        from agentexp.llm.anthropic import AnthropicLLM

        return (
            AnthropicLLM(model, client=client, **kwargs)
            if model
            else AnthropicLLM(client=client, **kwargs)
        )
    if normalized == "openai":
        from agentexp.llm.openai_compat import OpenAICompatLLM

        if not model:
            raise ValueError("openai provider requires a model name")
        return OpenAICompatLLM(
            model,
            base_url=base_url,
            api_key=api_key,
            client=client,
            **kwargs,
        )
    raise ValueError(f"unknown LLM provider {provider!r}")


def default_llm(**kwargs: Any) -> LLM:
    """Return the default LLM client: GLM Coding Plan with model ``GLM-5.4``."""
    return GLMCodingPlanLLM(**kwargs)


def create_embedder(
    provider: str = DEFAULT_EMBEDDER_PROVIDER,
    *,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    client: Any = None,
    **kwargs: Any,
) -> Embedder | None:
    """Create an Embedder client by provider name, or ``None`` for ``"bm25"``: lexical search
    over index keys only, with no vectors and no network.

    Supported providers:
    - ``"bm25"``: no embedder (the default for a library and for the web UI)
    - ``"aliyun"`` / ``"dashscope"``: Aliyun DashScope (``qwen3.7-text-embedding``)
    - ``"zhipu"`` / ``"zhipuai"`` / ``"glm"``: Zhipu BigModel embeddings (``embedding-3``)
    - ``"openai"``: OpenAI or any OpenAI-compatible embeddings endpoint
    - ``"st"`` / ``"sentence-transformers"``: Local ``sentence-transformers`` model
    """
    normalized = provider.strip().lower()
    if normalized in (LEXICAL, "none", ""):
        return None
    if normalized in ("aliyun", "dashscope"):
        return AliyunEmbedder(
            model or DEFAULT_ALIYUN_EMBEDDING_MODEL,
            base_url=base_url,
            api_key=api_key,
            client=client,
            **kwargs,
        )
    if normalized in ("zhipu", "zhipuai", "glm"):
        return ZhipuEmbedder(
            model or DEFAULT_ZHIPU_EMBEDDING_MODEL,
            base_url=base_url,
            api_key=api_key,
            client=client,
            **kwargs,
        )
    if normalized == "openai":
        from agentexp.llm.openai_compat import OpenAICompatEmbedder

        return OpenAICompatEmbedder(
            model or "text-embedding-3-small",
            base_url=base_url,
            api_key=api_key,
            client=client,
            **kwargs,
        )
    if normalized in ("st", "sentence-transformers"):
        from agentexp.llm.openai_compat import SentenceTransformerEmbedder

        return SentenceTransformerEmbedder(model) if model else SentenceTransformerEmbedder()
    raise ValueError(f"unknown embedder provider {provider!r}")


def default_embedder(**kwargs: Any) -> Embedder:
    """Return the default Embedder client: Aliyun DashScope with ``qwen3.7-text-embedding``."""
    return AliyunEmbedder(**kwargs)


__all__ = [
    "ALIYUN_BASE_URL",
    "ALIYUN_INTL_BASE_URL",
    "DEEPSEEK_BASE_URL",
    "DEFAULT_ALIYUN_EMBEDDING_MODEL",
    "DEFAULT_DEEPSEEK_MODEL",
    "DEFAULT_EMBEDDER_MODEL",
    "DEFAULT_EMBEDDER_PROVIDER",
    "DEFAULT_GLM_MODEL",
    "DEFAULT_LLM_MODEL",
    "DEFAULT_LLM_PROVIDER",
    "DEFAULT_ZHIPU_EMBEDDING_MODEL",
    "GLM_CODING_BASE_URL",
    "GLM_CODING_INTL_BASE_URL",
    "ZHIPU_BASE_URL",
    "ZHIPU_INTL_BASE_URL",
    "AliyunEmbedder",
    "DeepSeekLLM",
    "Embedder",
    "GLMCodingPlanLLM",
    "LLM",
    "LLMError",
    "ScriptedLLM",
    "ZhipuEmbedder",
    "complete_json",
    "create_embedder",
    "create_llm",
    "default_embedder",
    "default_llm",
]
