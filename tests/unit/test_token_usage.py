"""The real clients talk to a fake Groq server, so these tests also check where each library keeps the token counts."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import openai
import pytest

from llm_engineering.application.rag import retriever
from llm_engineering.application.utils.token_usage import count_tokens, record_tokens
from llm_engineering.infrastructure import inference_pipeline_api as api
from llm_engineering.settings import settings

# input, output, reasoning (a part of the output)
SELF_QUERY, EXPANSION, ANSWER = (216, 38, 28), (159, 147, 109), (1112, 309, 121)


class FakeGroq(BaseHTTPRequestHandler):
    report_usage = True
    answer_fails = False
    both_searching = threading.Barrier(2)

    def do_POST(self) -> None:
        prompt = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["messages"][0]["content"]
        if "<context>" in prompt:
            text, tokens = "Because [1].", ANSWER
        else:
            # Neither search step gets its reply before both have asked: they really overlap.
            self.both_searching.wait(timeout=10)
            is_expansion = "#next-question#" in prompt
            text, tokens = ("a#next-question#b", EXPANSION) if is_expansion else ("none", SELF_QUERY)

        failed = self.answer_fails and tokens is ANSWER
        reply = {
            "id": "1",
            "object": "chat.completion",
            "created": 1,
            "model": "fake",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
        }
        if self.report_usage:
            reply["usage"] = {
                "prompt_tokens": tokens[0],
                "completion_tokens": tokens[1],
                "total_tokens": tokens[0] + tokens[1],
                "completion_tokens_details": {"reasoning_tokens": tokens[2]},
            }
        body = json.dumps({"error": {"message": "limit"}} if failed else reply).encode()
        self.send_response(429 if failed else 200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass


@pytest.fixture
def groq(monkeypatch):
    class Handler(FakeGroq):
        both_searching = threading.Barrier(2)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(settings, "LLM_INFERENCE_BACKEND", "openai_compatible")
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "fake")
    monkeypatch.setattr(settings, "OPENAI_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setattr(settings, "LLM_MAX_RETRIES", 0)
    yield Handler
    server.shutdown()
    server.server_close()


@pytest.fixture
def ask(groq):
    """Asks one question and returns what was written to its Opik trace. Only the search in Qdrant is fake."""

    chunk = mock.Mock(author_full_name="An Author", platform="medium", link="https://example.com")
    metadata: dict = {}

    def _ask(found: bool = True) -> dict:
        with mock.patch.object(retriever.ContextRetriever, "_search", return_value=[chunk] if found else []):
            api.rag_with_sources("What is RAG?")

        return metadata

    with (
        mock.patch.object(retriever, "Reranker"),
        mock.patch.object(retriever.ContextRetriever, "rerank", return_value=[chunk]),
        mock.patch.object(api.EmbeddedChunk, "to_context", return_value="context"),
        mock.patch.object(api.misc, "compute_num_tokens", return_value=1),
        mock.patch.object(
            api.opik_context,
            "update_current_trace",
            side_effect=lambda **kwargs: metadata.update(kwargs.get("metadata") or {}),
        ),
    ):
        api.get_retriever.cache_clear()
        _ask.metadata = metadata
        yield _ask
    api.get_retriever.cache_clear()


def test_all_three_calls_are_counted_with_input_and_output_apart(ask) -> None:
    trace = ask()

    assert trace["llm_input_tokens"] == 216 + 159 + 1112
    assert trace["llm_output_tokens"] == 38 + 147 + 309
    assert trace["llm_reasoning_tokens"] == 28 + 109 + 121
    assert trace["llm_tokens_by_step"] == {
        step: dict(zip(("input", "output", "reasoning"), tokens, strict=True))
        for step, tokens in {"self_query": SELF_QUERY, "query_expansion": EXPANSION, "answer": ANSWER}.items()
    }
    assert trace["llm_tokens_complete"] is True


def test_tokens_are_counted_when_nothing_is_found(ask) -> None:
    assert set(ask(found=False)["llm_tokens_by_step"]) == {"self_query", "query_expansion"}


def test_tokens_already_used_are_counted_when_the_answer_fails(ask, groq) -> None:
    groq.answer_fails = True
    with pytest.raises(openai.RateLimitError):
        ask()

    assert ask.metadata["llm_input_tokens"] == 216 + 159


def test_missing_counts_are_marked_and_do_not_break_the_answer(ask, groq) -> None:
    groq.report_usage = False
    trace = ask()

    assert trace["llm_tokens_complete"] is False
    assert trace["llm_input_tokens"] == 0


@pytest.mark.parametrize("usage", [None, {}, {"prompt_tokens": 5}, {"prompt_tokens": 5, "completion_tokens": None}])
def test_a_partial_report_is_marked_and_raises_nothing(usage) -> None:
    with count_tokens() as counter:
        record_tokens("answer", usage)

    assert counter.complete is False
    assert counter.steps == {}


def test_two_visitors_at_once_do_not_share_a_count(ask) -> None:
    reports = []
    with mock.patch.object(api, "report_tokens", side_effect=reports.append), ThreadPoolExecutor(2) as visitors:
        list(visitors.map(lambda _: ask(), range(2)))

    assert [report.total("input") for report in reports] == [216 + 159 + 1112] * 2
