# LLM token use and cost per /rag question

Measured 3 Dec 2026. Model in use: `openai/gpt-oss-120b` on Groq (`LLM_INFERENCE_BACKEND=openai_compatible`).
Written by Claude from a measurement run. No project files were changed.

## Result (20 questions, real `usage` returned by Groq, 0 failures, 0 rate-limit errors)

| Call | Avg prompt (in) | Avg completion (out) | of which reasoning | Range in / out |
|---|---|---|---|---|
| 1. SelfQuery | 216 | 38 | 28 | 214–219 / 32–86 |
| 2. QueryExpansion | 159 | 147 | 109 | 157–162 / 116–204 |
| 3. Answer (top-3 chunks as context) | 1,112 | 309 | 121 | 785–2,055 / 72–598 |
| **Per question** | **1,486** | **494** | **258** (visible text: 236) | total 1,980 avg, max 3,183 |

The answer call is about 75% of the input tokens, because it carries the 3 retrieved chunks. Over half of the
output tokens (258 of 494) are gpt-oss "reasoning" tokens: they are billed but never shown.

Since 31 Dec 2026 the API counts this itself for every question, from the same `usage` field. The log line starts with
`RAG tokens:`, and the Opik trace has `llm_input_tokens`, `llm_output_tokens` (reasoning included),
`llm_reasoning_tokens` and `llm_tokens_by_step`. Code: `llm_engineering/application/utils/token_usage.py`.
An answer that comes from the Redis cache makes no LLM call, so it has no such line and costs no tokens.

## Cost per question

| Model | Price per 1M in / out | Per question | Per 1,000 questions |
|---|---|---|---|
| Groq gpt-oss-120b, free plan | $0 | $0 | $0 (but see limits below) |
| Groq gpt-oss-120b, paid | $0.33 / $0.71 | $0.00084 | **$0.84** |
| OpenAI gpt-4o-mini | $0.15 / $0.60 | $0.00036 (no reasoning) | **$0.36** (would be $0.52 if it made as many output tokens as gpt-oss) |
| OpenAI gpt-4.1-mini | $0.40 / $1.60 | $0.00097 (no reasoning) | **$0.97** (would be $1.38 if it made as many output tokens as gpt-oss) |

gpt-4o-mini and gpt-4.1-mini are not reasoning models, so their row uses the same input (1,486) plus the visible
output only (236). This is an estimate: they would write answers of a different length.

Free plan limits: about 1,980 tokens per question against 8K tokens/min means about 4 questions a minute at
most. If the limit is 200K tokens/day (see prices below), that is about 100 questions a day.

## Prices (seen 3 Dec 2026)

- Groq gpt-oss-120b: $0.33 per 1M input ($0.17 cached), $0.71 per 1M output.
  Source: https://console.groq.com/docs/model/openai/gpt-oss-120b (same figures on https://console.groq.com/docs/models).
  https://groq.com/pricing was fetched but showed no per-model prices.
  https://console.groq.com/docs/rate-limits lists 30 RPM, 1K RPD, 8K TPM, 200K TPD for gpt-oss-120b. The
  page labels these "base limits", and it was unclear which plan they apply to. The limits page in your Groq
  account is the authority.
- OpenAI, Standard tier: gpt-4o-mini $0.15 in / $0.075 cached / $0.60 out. gpt-4.1-mini $0.40 in / $0.10 cached / $1.60 out.
  Source: https://developers.openai.com/api/docs/pricing (platform.openai.com/docs/pricing redirects there).

## Method

- A scratch script (outside the project) ran the same steps as `rag()` in `inference_pipeline_api.py`:
  `ContextRetriever().search(q, k=3)`, then `EmbeddedChunk.to_context`, then
  `InferenceExecutor(LLMInferenceOpenAICompatible(), q, context).execute()`. It used local Mongo and Qdrant
  (localhost), with Opik tracking off.
- It recorded the `usage` field of every call by wrapping `openai...Completions.create` and LangChain's
  `BaseChatOpenAI._create_chat_result` in memory. Each call was labelled from the call stack: `self_query.py`,
  `query_expansion.py` or `openai_compatible.py`. All 60 calls returned usage, so tiktoken was not needed.
- Reasoning tokens come from `usage.completion_tokens_details.reasoning_tokens` and are already included in
  `completion_tokens`.
- The script waited 25 s between questions. All 20 questions returned 3 chunks and a non-empty answer.

## Caveats

- Only 20 questions, all short and about the book. Answer input varies a lot (785–2,055 tokens) with chunk length.
  Longer questions or chunks cost more.
- Reasoning tokens vary from run to run, and they are more than half of all output. `MAX_NEW_TOKENS_INFERENCE=1500`
  caps the answer call.
- Retries are not counted. The OpenAI client's internal retry (`LLM_MAX_RETRIES=1`) would bill a failed or
  repeated call again. No 429s or errors happened in this run.
- Prompt tokens are Groq's count, which includes the chat-format overhead. OpenAI models use a different
  tokenizer and format, so their input would be slightly different.
- Not included: embeddings and reranking (they run locally on CPU, so there is no API cost), and server and
  database costs.
- No prompt caching is assumed. The fixed prompt templates are short, so cached-input prices would change little.
