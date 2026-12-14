"""GLM Coding Plan API provider via OpenAI-compatible interface
(``pip install "agentexp[openai]"``).

Defaults to the BigModel Coding Plan endpoint (``https://open.bigmodel.cn/api/coding/paas/v4``)
and model ``GLM-5.4``. Pass ``region="intl"`` for the Z.ai international Coding Plan endpoint
(``https://api.z.ai/api/coding/paas/v4``), or pass ``base_url`` / set ``GLM_CODING_BASE_URL``.
"""

from __future__ import annotations

import os
from typing import Any, Literal

from agentexp.llm.openai_compat import OpenAICompatEmbedder, OpenAICompatLLM

GLM_CODING_BASE_URL = "https://open.bigmodel.cn/api/coding/paas/v4"
GLM_CODING_INTL_BASE_URL = "https://api.z.ai/api/coding/paas/v4"
DEFAULT_GLM_MODEL = "GLM-5.4"

ZHIPU_BASE_URL = "https://open.bigmodel.cn/api/paas/v4"
ZHIPU_INTL_BASE_URL = "https://api.z.ai/api/paas/v4"
DEFAULT_ZHIPU_EMBEDDING_MODEL = "embedding-3"


class GLMCodingPlanLLM(OpenAICompatLLM):
    """OpenAI-compatible client targeting the GLM Coding Plan endpoint."""

    def __init__(
        self,
        model: str = DEFAULT_GLM_MODEL,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        region: Literal["cn", "intl"] = "cn",
        client: Any = None,
        max_tokens: int = 4096,
    ) -> None:
        resolved_base_url = (
            base_url
            or os.getenv("GLM_CODING_BASE_URL")
            or (GLM_CODING_INTL_BASE_URL if region == "intl" else GLM_CODING_BASE_URL)
        )
        resolved_api_key = (
            api_key
            or os.getenv("ZHIPUAI_API_KEY")
            or os.getenv("GLM_API_KEY")
            or os.getenv("ZAI_API_KEY")
        )
        super().__init__(
            model,
            base_url=resolved_base_url,
            api_key=resolved_api_key,
            client=client,
            max_tokens=max_tokens,
        )
        self.base_url = resolved_base_url
        self.name = f"glm-coding:{model}"


class ZhipuEmbedder(OpenAICompatEmbedder):
    """OpenAI-compatible embedding client targeting Zhipu BigModel (GLM)."""

    def __init__(
        self,
        model: str = DEFAULT_ZHIPU_EMBEDDING_MODEL,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        region: Literal["cn", "intl"] = "cn",
        dimensions: int | None = None,
        client: Any = None,
    ) -> None:
        resolved_base_url = (
            base_url
            or os.getenv("ZHIPU_BASE_URL")
            or os.getenv("ZHIPUAI_BASE_URL")
            or (ZHIPU_INTL_BASE_URL if region == "intl" else ZHIPU_BASE_URL)
        )
        resolved_api_key = (
            api_key
            or os.getenv("ZHIPUAI_API_KEY")
            or os.getenv("GLM_API_KEY")
            or os.getenv("ZAI_API_KEY")
        )
        super().__init__(
            model,
            base_url=resolved_base_url,
            api_key=resolved_api_key,
            dimensions=dimensions,
            client=client,
        )
        self.base_url = resolved_base_url
        self.name = f"zhipu:{model}"
