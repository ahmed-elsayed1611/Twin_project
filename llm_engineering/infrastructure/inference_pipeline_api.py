import re
import secrets
import time
import traceback
from functools import cache
from typing import Literal

import httpx
import openai
import opik
from fastapi import Depends, FastAPI, HTTPException, Header
from fastapi.responses import HTMLResponse
from loguru import logger
from opik import opik_context
from pydantic import BaseModel, Field
from pymongo.errors import PyMongoError
from qdrant_client.http.exceptions import ResponseHandlingException

from llm_engineering import settings
from llm_engineering.application.rag.retriever import ContextRetriever
from llm_engineering.application.utils import misc
from llm_engineering.application.utils.token_usage import TokenUsage, count_tokens, record_tokens
from llm_engineering.domain.embedded_chunks import EmbeddedChunk
from llm_engineering.infrastructure.answer_cache import get_answer, save_answer
from llm_engineering.infrastructure.opik_utils import configure_opik
from llm_engineering.infrastructure.rate_limit import rate_limit
from llm_engineering.infrastructure.web_ui import PAGE, TWIN_PAGE
from llm_engineering.model.inference import (
    InferenceExecutor,
    LLMInferenceOpenAICompatible,
    LLMInferenceSagemakerEndpoint,
    TwinReplyExecutor,
)
from llm_engineering.model.inference.girl_check import prefer_neutral
from llm_engineering.model.inference.history import recent_turns
from llm_engineering.model.inference.modal_twin import modal_twin_reply
from llm_engineering.model.inference.name_guard import find_names
from llm_engineering.model.inference.reply_filter import safe_reply

configure_opik()

app = FastAPI()

# Returned instead of calling the model when retrieval finds nothing: without context the model would answer
# from memory, which is the problem RAG is there to solve.
NO_CONTEXT_ANSWER = "I couldn't find anything about this in the knowledge base, so I won't guess."
# What the RAG prompt tells the model to say when the retrieved chunks don't answer the question.
NOT_COVERED_ANSWER = "The context doesn't cover this."


def is_timeout(error: Exception) -> bool:
    """True when an outside service (LLM, Qdrant, MongoDB, SageMaker) took too long to answer."""

    if isinstance(error, openai.APITimeoutError):
        return True
    if isinstance(error, ResponseHandlingException):  # Qdrant wraps the HTTP error
        return isinstance(error.source, httpx.TimeoutException)
    if isinstance(error, PyMongoError):
        return error.timeout

    # botocore may be missing (it is optional), so its errors are matched by name.
    return type(error).__name__ in {"ReadTimeoutError", "ConnectTimeoutError"}


def error_response(error: Exception, detail: str) -> HTTPException:
    if is_timeout(error):
        return HTTPException(status_code=504, detail="This took too long. Please try again.")
    if isinstance(error, openai.RateLimitError):
        # The LLM provider's own limit (tokens a minute, shared by all visitors), not RATE_LIMIT_PER_MINUTE.
        return HTTPException(
            status_code=429,
            detail="The language model is at its usage limit. Please wait a minute and try again.",
            headers={"Retry-After": "60"},
        )

    return HTTPException(status_code=500, detail=detail)


class QueryRequest(BaseModel):
    query: str


class Source(BaseModel):
    """One retrieved chunk the answer may cite. `id` is the [n] the model writes in the answer."""

    id: int
    author: str
    platform: str
    link: str | None = None


class QueryResponse(BaseModel):
    answer: str
    sources: list[Source] = []


def normalize_citations(answer: str) -> str:
    # gpt-oss sometimes writes citations with CJK lenticular brackets, 【1】, instead of the [1] the prompt asks for.
    return answer.replace("【", "[").replace("】", "]")


def sources_from(documents: list[EmbeddedChunk]) -> list[Source]:
    # Numbered in the same order as EmbeddedChunk.to_context ("Chunk 1", "Chunk 2", ...), so [n] in the answer
    # points at sources[n - 1]. Posts have no link; articles and repositories do.
    return [
        Source(id=i + 1, author=chunk.author_full_name, platform=chunk.platform, link=getattr(chunk, "link", None))
        for i, chunk in enumerate(documents)
    ]


def is_not_covered(answer: str) -> bool:
    """True when the model says the chunks don't answer the question. An answer that covers a part of the question
    and cites a chunk is still an answer, so it keeps its sources."""

    says_not_covered = NOT_COVERED_ANSWER.rstrip(".").lower() in answer.replace("\u2019", "'").lower()

    return says_not_covered and not re.search(r"\[\d+\]", answer)


class Turn(BaseModel):
    """One earlier message: "user" is the other person, "assistant" is the twin. No other role is accepted, so a
    caller can't replace the system message."""

    role: Literal["user", "assistant"]
    content: str = Field(max_length=2000)


class ReplyRequest(BaseModel):
    message: str
    # Oldest first, without `message` itself. The caller keeps the chat: this API never stores it.
    history: list[Turn] = Field(default_factory=list, max_length=50)


class ReplyResponse(BaseModel):
    reply: str


@cache
def get_retriever() -> ContextRetriever:
    """One retriever for the whole app instead of a new one for every request."""

    return ContextRetriever(mock=False)


@opik.track
def call_llm_service(query: str, context: str | None) -> str:
    if settings.LLM_INFERENCE_BACKEND == "openai_compatible":
        llm = LLMInferenceOpenAICompatible()
    else:
        llm = LLMInferenceSagemakerEndpoint(
            endpoint_name=settings.SAGEMAKER_ENDPOINT_INFERENCE, inference_component_name=None
        )
        record_tokens("answer", None)  # SageMaker reports no token counts
    answer = InferenceExecutor(llm, query, context).execute()

    return answer


def rag(query: str) -> str:
    return rag_with_sources(query)[0]


@opik.track(name="rag")
def rag_with_sources(query: str) -> tuple[str, list[Source]]:
    with count_tokens() as usage:
        try:
            return _answer_with_sources(query)
        finally:
            # Also after an error: the calls that did succeed were billed.
            report_tokens(usage)


def report_tokens(usage: TokenUsage) -> None:
    """Writes the question's real input and output tokens to the log and to its Opik trace. Never the text."""

    logger.info(
        "RAG tokens: input={} output={} reasoning={} complete={} steps={}",
        usage.total("input"),
        usage.total("output"),
        usage.total("reasoning"),
        usage.complete,
        usage.steps,
    )
    opik_context.update_current_trace(
        metadata={
            "llm_input_tokens": usage.total("input"),
            "llm_output_tokens": usage.total("output"),
            "llm_reasoning_tokens": usage.total("reasoning"),
            "llm_tokens_complete": usage.complete,
            "llm_tokens_by_step": usage.steps,
        }
    )


def _answer_with_sources(query: str) -> tuple[str, list[Source]]:
    documents = get_retriever().search(query, k=3)
    if not documents:
        logger.warning("No context was retrieved for the query. Answering without calling the model.")
        opik_context.update_current_trace(tags=["rag", "no_context"])

        return NO_CONTEXT_ANSWER, []

    context = EmbeddedChunk.to_context(documents)

    answer = call_llm_service(query, context)

    opik_context.update_current_trace(
        tags=["rag"],
        metadata={
            "model_id": settings.OPENAI_MODEL_ID
            if settings.LLM_INFERENCE_BACKEND == "openai_compatible"
            else settings.HF_MODEL_ID,
            "embedding_model_id": settings.TEXT_EMBEDDING_MODEL_ID,
            "temperature": settings.TEMPERATURE_INFERENCE,
            "query_tokens": misc.compute_num_tokens(query),
            "context_tokens": misc.compute_num_tokens(context),
            "answer_tokens": misc.compute_num_tokens(answer),
        },
    )

    answer = normalize_citations(answer)
    # The search always returns its nearest chunks, even for an off-topic question. Listing them as sources under
    # "the context doesn't cover this" would suggest that they are relevant.
    sources = [] if is_not_covered(answer) else sources_from(documents)

    return answer, sources


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home() -> str:
    """The chat page: a browser UI for POST /rag on the same server."""
    return PAGE


@app.get("/twin", response_class=HTMLResponse, include_in_schema=False)
def twin_page() -> str:
    """Private chat page for the twin. Public HTML, but every message needs the owner's X-API-Key."""
    return TWIN_PAGE


# A plain `def`, not `async def`: rag() blocks for seconds (OpenAI, Qdrant, SageMaker). FastAPI runs plain
# endpoints in a thread pool, so one slow request no longer holds up every other request.
@app.post("/rag", response_model=QueryResponse, dependencies=[Depends(rate_limit)])
def rag_endpoint(request: QueryRequest):
    try:
        saved = get_answer(request.query)
        if saved:
            return saved

        answer, sources = rag_with_sources(query=request.query)
        response = {"answer": answer, "sources": [source.model_dump() for source in sources]}
        if sources:  # "I don't know" is not saved: a new article may answer it
            save_answer(request.query, response)

        return response
    except Exception as e:
        # The details stay in the server log; the caller must not see hosts, URLs or credentials.
        logger.exception("The RAG request failed.")

        raise error_response(e, "Internal error while answering the query.") from e


def twin_reply(message: str, history: list[dict] | None = None) -> str:
    """My WhatsApp twin's reply. No retrieval: the twin was fine-tuned on conversations, not on RAG context.

    `history` is the chat before `message`, oldest first; the twin sees its last TWIN_HISTORY_TURNS turns.
    Not traced with Opik: a trace would send the message and the reply to Comet, and the twin learned from private
    chats. Only timing, token counts and the filter's outcome are logged, never the text.
    """
    started = time.perf_counter()
    stats: dict = {}
    turns = recent_turns(history or [], settings.TWIN_HISTORY_TURNS)

    def generate() -> str:
        if settings.TWIN_BACKEND == "modal":
            result = modal_twin_reply(message, turns)
            for key in ("input_tokens", "output_tokens", "seconds"):
                if key in result:
                    stats[key] = stats.get(key, 0) + result[key]  # added up over all tries

            return result["reply"]
        llm = LLMInferenceSagemakerEndpoint(
            endpoint_name=settings.SAGEMAKER_ENDPOINT_INFERENCE, inference_component_name=None
        )

        return TwinReplyExecutor(llm, message, history=turns).execute()

    # Modal samples, so a rejected reply is worth another try. SageMaker is greedy: it would repeat the same reply.
    tries = settings.TWIN_REPLY_TRIES if settings.TWIN_BACKEND == "modal" else 1
    # find_names blocks name lists and full names (the 18 Dec leak); the filter then answers with a fallback.
    if settings.TWIN_AVOID_GIRL:
        reply, outcome = prefer_neutral(lambda: safe_reply(generate, find_names=find_names, tries=1), tries=tries)
    else:
        reply, outcome = safe_reply(generate, find_names=find_names, tries=tries)
    logger.info(
        "Twin reply: backend={} history_turns={} total_s={:.2f} gpu_s={} input_tokens={} output_tokens={} attempts={} "
        "fallback={} problems={} girl_tries={} still_girl={}",
        settings.TWIN_BACKEND,
        len(turns),
        time.perf_counter() - started,
        stats.get("seconds"),
        stats.get("input_tokens"),
        stats.get("output_tokens"),
        outcome["attempts"],
        outcome["fallback"],
        outcome["rejected"],
        outcome.get("girl_tries"),
        outcome.get("still_girl"),
    )

    return reply


def require_twin_key(x_api_key: str | None = Header(default=None)) -> None:
    """Only the owner may talk to the twin: it learned from private chats. Closed when no key is configured."""
    expected = settings.TWIN_API_KEY
    if not expected:
        raise HTTPException(status_code=503, detail="The twin is not available.")
    if not x_api_key or not secrets.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="A valid X-API-Key header is required.")


@app.post("/reply", response_model=ReplyResponse, dependencies=[Depends(require_twin_key), Depends(rate_limit)])
def reply_endpoint(request: ReplyRequest):
    try:
        history = [turn.model_dump() for turn in request.history]

        return {"reply": twin_reply(message=request.message, history=history)}
    except Exception as e:
        # Not logger.exception: loguru prints the variables of every frame, here the private chat itself.
        logger.error("The reply request failed.\n{}", traceback.format_exc())

        raise error_response(e, "Internal error while replying.") from e
