"""One test for every problem that really happened. The "Bugs" stage of .github/workflows/checks.yaml runs this file.

After fixing a bug, add a test here that fails without the fix, with the date and what went wrong. Names, numbers and
messages are made up: never copy the real ones from an incident.
"""

from unittest import mock

import httpx
import openai
import pytest
from fastapi.testclient import TestClient

from llm_engineering.infrastructure import inference_pipeline_api as api
from llm_engineering.infrastructure.rate_limit import limiter
from llm_engineering.model.inference.reply_filter import FALLBACKS
from llm_engineering.settings import settings


@pytest.fixture
def client():
    limiter.reset()  # other tests share the limit

    return TestClient(api.app)


def twin_says(*replies):
    results = [{"reply": reply, "input_tokens": 9, "output_tokens": 9, "seconds": 1.0} for reply in replies]

    return mock.patch.object(api, "modal_twin_reply", side_effect=results)


def rag_answer(answer):
    """The answer and sources of /rag's pipeline when the search finds a chunk and the LLM writes `answer`."""
    chunk = mock.Mock(author_full_name="An Author", platform="medium", link="https://example.com")
    with (
        mock.patch.object(api, "get_retriever") as retriever,
        mock.patch.object(api.EmbeddedChunk, "to_context", return_value="context"),
        mock.patch.object(api, "call_llm_service", return_value=answer),
        mock.patch.object(api, "opik_context"),
        mock.patch.object(api.misc, "compute_num_tokens", return_value=1),
    ):
        retriever.return_value.search.return_value = [chunk]

        return api.rag_with_sources("a question")


def test_18_dec_twin_listed_names_from_private_chats(monkeypatch):
    monkeypatch.setattr(settings, "TWIN_BACKEND", "modal")
    # A list of people, and one long full name: each has its own check in name_guard.py.
    for leak in ("كلمت كريم وبعدين هند وبعدين سلمى", "كريم عبدالغفور عبدالصبور"):
        with twin_says(*[leak] * settings.TWIN_REPLY_TRIES):
            assert api.twin_reply("احكيلي عن يومك") in FALLBACKS


def test_twin_wrote_the_placeholder_from_its_training_data(monkeypatch):
    monkeypatch.setattr(settings, "TWIN_BACKEND", "modal")
    with twin_says("تمام يا [NAME]"):
        assert api.twin_reply("ازيك") == "تمام"


def test_25_dec_refusals_came_with_unrelated_sources():
    assert rag_answer("The context doesn't cover this.") == ("The context doesn't cover this.", [])


def test_model_wrote_citations_with_the_wrong_brackets():
    answer, sources = rag_answer("RAG adds documents to the prompt 【1】.")

    assert answer == "RAG adds documents to the prompt [1]."
    assert len(sources) == 1


def test_24_dec_groq_limit_looked_like_a_broken_site(client):
    response = httpx.Response(429, request=httpx.Request("POST", "https://llm.example"))
    error = openai.RateLimitError("limit", response=response, body=None)
    with mock.patch.object(api, "rag_with_sources", side_effect=error):
        assert client.post("/rag", json={"query": "x"}).status_code == 429


def test_twin_stays_closed_when_the_server_has_no_key(client, monkeypatch):
    monkeypatch.setattr(settings, "TWIN_API_KEY", None)

    assert client.post("/reply", json={"message": "hi"}, headers={"X-API-Key": "guess"}).status_code == 503
