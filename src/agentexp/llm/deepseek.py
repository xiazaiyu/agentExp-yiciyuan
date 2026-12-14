"""DeepSeek API provider via OpenAI-compatible interface
(``pip install "agentexp[openai]"``).

Defaults to ``https://api.deepseek.com`` and model ``deepseek-chat``, reading
``DEEPSEEK_API_KEY`` and optional ``DEEPSEEK_BASE_URL`` and ``DEEPSEEK_MODEL`` from the
environment. A model given explicitly (``deepseek:<model>``) wins over ``DEEPSEEK_MODEL``.
"""

from __future__ import annotations

import os
from typing import Any

from agentexp.llm.openai_compat import OpenAICompatLLM

DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"


class DeepSeekLLM(OpenAICompatLLM):
    """OpenAI-compatible client targeting the DeepSeek API.

    Defaults ``max_tokens`` to 16384 so thinking models (where reasoning tokens share the
    completion budget with the final JSON) are not truncated mid-response.
    """

    def __init__(
        self,
        model: str | None = None,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        client: Any = None,
        max_tokens: int = 16384,
    ) -> None:
        model = model or os.getenv("DEEPSEEK_MODEL") or DEFAULT_DEEPSEEK_MODEL
        resolved_base_url = base_url or os.getenv("DEEPSEEK_BASE_URL") or DEEPSEEK_BASE_URL
        resolved_api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        super().__init__(
            model,
            base_url=resolved_base_url,
            api_key=resolved_api_key,
            client=client,
            max_tokens=max_tokens,
        )
        self.base_url = resolved_base_url
        self.name = f"deepseek:{model}"
