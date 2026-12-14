"""Aliyun DashScope embedding API provider via OpenAI-compatible interface
(``pip install "agentexp[openai]"``).

Defaults to the DashScope China endpoint
(``https://dashscope.aliyuncs.com/compatible-mode/v1``) and model ``qwen3.7-text-embedding``.
Pass ``region="intl"`` for the Singapore international endpoint
(``https://dashscope-intl.aliyuncs.com/compatible-mode/v1``), or pass ``base_url`` / set
``DASHSCOPE_BASE_URL`` (or ``ALIYUN_BASE_URL``). Reads ``DASHSCOPE_API_KEY`` or
``ALIYUN_API_KEY`` from the environment.
"""

from __future__ import annotations

import os
from typing import Any, Literal

from agentexp.llm.openai_compat import OpenAICompatEmbedder

ALIYUN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
ALIYUN_INTL_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
DEFAULT_ALIYUN_EMBEDDING_MODEL = "qwen3.7-text-embedding"


class AliyunEmbedder(OpenAICompatEmbedder):
    """OpenAI-compatible embedding client targeting Aliyun DashScope."""

    def __init__(
        self,
        model: str = DEFAULT_ALIYUN_EMBEDDING_MODEL,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        region: Literal["cn", "intl"] = "cn",
        dimensions: int | None = None,
        client: Any = None,
    ) -> None:
        resolved_base_url = (
            base_url
            or os.getenv("DASHSCOPE_BASE_URL")
            or os.getenv("ALIYUN_BASE_URL")
            or (ALIYUN_INTL_BASE_URL if region == "intl" else ALIYUN_BASE_URL)
        )
        resolved_api_key = (
            api_key
            or os.getenv("DASHSCOPE_API_KEY")
            or os.getenv("ALIYUN_API_KEY")
        )
        super().__init__(
            model,
            base_url=resolved_base_url,
            api_key=resolved_api_key,
            dimensions=dimensions,
            client=client,
        )
        self.base_url = resolved_base_url
        self.name = f"aliyun:{model}"
