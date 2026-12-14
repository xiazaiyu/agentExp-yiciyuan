# `agentexp.llm`

Small, provider-neutral `LLM` and `Embedder` protocols, the built-in providers, and the
deterministic `ScriptedLLM` the tests use. Spec:
[design.md §10](../../../docs/design.md#10-llm-embedding-and-search-providers).

## Protocols and call sites (`base.py`)

- `LLM.complete(...)` returns text or raises `LLMError` (refusal, auth, network, exhausted
  script), so callers fall back instead of crashing.
- `Embedder.embed(texts)` returns vectors.

Every model call goes through `complete()` / `complete_json()` (or `judge_json()`), and every
embedding through `embed()`. These report the call to any open `agentexp.cost.meter()`
scope, failed calls included; calling a provider directly escapes cost accounting.

`complete_json(llm, prompt, schema)` asks for a JSON object matching a pydantic schema and
retries with the validation error. Lifecycle code that gets no valid answer produces nothing
rather than a guess.

## Providers

| Provider spec | Class | Module | Extra | Key |
|---|---|---|---|---|
| `glm` (default, `GLM-5.4`) | `GLMCodingPlanLLM` | `glm.py` | `openai` | `ZHIPUAI_API_KEY` (or `GLM_API_KEY`, `ZAI_API_KEY`) |
| `deepseek` (`DEEPSEEK_MODEL`, else `deepseek-chat`) | `DeepSeekLLM` | `deepseek.py` | `openai` | `DEEPSEEK_API_KEY` (optional `DEEPSEEK_BASE_URL`) |
| `anthropic` | `AnthropicLLM` | `anthropic.py` | `anthropic` | `ANTHROPIC_API_KEY` |
| `openai` | `OpenAICompatLLM` | `openai_compat.py` | `openai` | `OPENAI_API_KEY` |

| Embedder spec | Class | Module |
|---|---|---|
| `auto` (CLI and web UI default) | resolved per library by `specs.resolve_embedder_spec`: the embedder it recorded; for a new library `aliyun` when `DASHSCOPE_API_KEY` is set, else `bm25` | `specs.py` |
| `bm25` (library default) | none: lexical retrieval only, no network | — |
| `aliyun` | `AliyunEmbedder` (`qwen3.7-text-embedding`) | `aliyun.py` |
| `zhipu` | `ZhipuEmbedder` (`embedding-3`) | `glm.py` |
| `openai:<model>` | `OpenAICompatEmbedder` | `openai_compat.py` |
| `st:<model>` | `SentenceTransformerEmbedder` (extra `local-embed`) | `openai_compat.py` |

`create_llm(provider, model=...)` / `create_embedder(...)` build them by name;
`specs.llm_from_spec` / `embedder_from_spec` parse the `provider[:model][@base_url]` strings
the CLI and the web UI take.

## Tests

`tests/test_llm.py` (offline: no key is needed).
