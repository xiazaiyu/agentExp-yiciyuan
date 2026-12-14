"""Build models and embedders from ``provider[:model][@base_url]`` specs, as the command line
and the web UI's settings take them. Unknown providers raise ``ValueError``."""

from __future__ import annotations

import os
from collections.abc import Mapping

from agentexp.llm.base import LEXICAL, LLM, Embedder

AUTO = "auto"
"""The command line's and the web UI's default embedder spec (see ``resolve_embedder_spec``)."""

AUTO_EMBEDDERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("aliyun", ("DASHSCOPE_API_KEY", "ALIYUN_API_KEY")),
)
"""Embedders ``auto`` picks for a new library, in order, with the keys that make each usable.
Only keys used for nothing but embedding count: a Zhipu key is usually the GLM Coding Plan
key of the default model, whose plan does not cover embeddings, and an OpenAI key often
serves an OpenAI-compatible model at its own URL. Those embedders are chosen by name."""

_SPEC_OF_NAME = {
    "aliyun": "aliyun",
    "zhipu": "zhipu",
    "openai-compat": "openai",
    "sentence-transformers": "st",
}


def resolve_embedder_spec(
    spec: str, recorded: str | None = None, env: Mapping[str, str] | None = None
) -> str:
    """The embedder spec to open a library with. Any spec but ``auto`` is returned as given.

    ``auto`` keeps an indexed library on the embedder it was indexed with (``recorded``, the
    name the library stored), since vectors from two embedders cannot be compared and a
    switch means re-embedding every key; a library indexed without one stays lexical. A new
    library (nothing recorded) gets the first embedder in ``AUTO_EMBEDDERS`` whose API key is
    set (a DashScope key: Aliyun's Qwen embedding model), and BM25 when none is: vectors
    match a request worded differently from the experience, which lexical search misses
    (design.md section 5)."""
    if spec.strip().lower() != AUTO:
        return spec
    if recorded:
        provider, _, model = recorded.partition(":")
        if recorded == LEXICAL or provider not in _SPEC_OF_NAME:
            return LEXICAL
        return f"{_SPEC_OF_NAME[provider]}:{model}" if model else _SPEC_OF_NAME[provider]
    env = os.environ if env is None else env
    for provider, keys in AUTO_EMBEDDERS:
        if any(env.get(key) for key in keys):
            return provider
    return LEXICAL


def llm_from_spec(spec: str | None) -> LLM | None:
    """``provider[:model][@base_url]``: glm, deepseek, anthropic, or openai."""
    if not spec:
        return None
    provider, _, rest = spec.partition(":")
    model, _, base_url = rest.partition("@")
    if provider in ("glm", "glm-coding", "default"):
        from agentexp.llm.glm import DEFAULT_GLM_MODEL, GLMCodingPlanLLM

        return GLMCodingPlanLLM(model or DEFAULT_GLM_MODEL, base_url=base_url or None)
    if provider == "deepseek":
        from agentexp.llm.deepseek import DeepSeekLLM

        return DeepSeekLLM(model or None, base_url=base_url or None)
    if provider == "anthropic":
        from agentexp.llm.anthropic import AnthropicLLM

        return AnthropicLLM(model) if model else AnthropicLLM()
    if provider == "openai":
        from agentexp.llm.openai_compat import OpenAICompatLLM

        return OpenAICompatLLM(model, base_url=base_url or None)
    raise ValueError(f"unknown LLM provider {provider!r}")


def embedder_from_spec(spec: str) -> Embedder | None:
    """``provider[:model][@base_url]``: bm25 (no embedder), aliyun, zhipu, openai, or st."""
    provider, _, rest = spec.partition(":")
    model, _, base_url = rest.partition("@")
    if provider in (LEXICAL, "none", ""):
        return None
    if provider in ("aliyun", "dashscope"):
        from agentexp.llm.aliyun import DEFAULT_ALIYUN_EMBEDDING_MODEL, AliyunEmbedder

        return AliyunEmbedder(model or DEFAULT_ALIYUN_EMBEDDING_MODEL, base_url=base_url or None)
    if provider in ("zhipu", "zhipuai", "glm"):
        from agentexp.llm.glm import DEFAULT_ZHIPU_EMBEDDING_MODEL, ZhipuEmbedder

        return ZhipuEmbedder(model or DEFAULT_ZHIPU_EMBEDDING_MODEL, base_url=base_url or None)
    if provider == "openai":
        from agentexp.llm.openai_compat import OpenAICompatEmbedder

        return OpenAICompatEmbedder(model or "text-embedding-3-small", base_url=base_url or None)
    if provider == "st":
        from agentexp.llm.openai_compat import SentenceTransformerEmbedder

        return SentenceTransformerEmbedder(model) if model else SentenceTransformerEmbedder()
    raise ValueError(f"unknown embedder {provider!r}")
