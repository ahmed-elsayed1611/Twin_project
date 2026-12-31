"""The cache of finished answers, with a small in-memory stand-in for Redis."""

from unittest import mock

import pytest
from fastapi.testclient import TestClient
from redis import ConnectionError as RedisConnectionError

from llm_engineering.infrastructure import answer_cache
from llm_engineering.infrastructure import inference_pipeline_api as api
from llm_engineering.infrastructure.rate_limit import limiter

SOURCE = api.Source(id=1, author="An Author", platform="medium", link="https://example.com")


class FakeRedis:
    def __init__(self) -> None:
        self.saved: dict[str, str] = {}
        self.seconds: int | None = None

    def get(self, key: str) -> str | None:
        return self.saved.get(key)

    def set(self, key: str, value: str, ex: int | None = None) -> None:
        self.saved[key] = value
        self.seconds = ex


class BrokenRedis:
    def get(self, *args, **kwargs):
        raise RedisConnectionError("down")

    set = get


def ask(redis, questions, result=("RAG is ... [1]", [SOURCE]), error=None):
    """Sends the questions to /rag. Returns the responses and how often the full search + Groq path ran."""

    limiter.reset()
    with (
        mock.patch.object(answer_cache, "get_redis", return_value=redis),
        mock.patch.object(api, "rag_with_sources", return_value=result, side_effect=error) as full_path,
    ):
        client = TestClient(api.app)
        responses = [client.post("/rag", json={"query": question}) for question in questions]
    limiter.reset()

    return responses, full_path.call_count


def test_a_repeated_question_is_answered_from_the_cache() -> None:
    (first, second), full_path_runs = ask(FakeRedis(), ["What is RAG?", "  what is  rag? "])

    assert full_path_runs == 1
    assert second.status_code == 200
    assert second.json() == first.json()
    assert second.json()["sources"][0]["link"] == "https://example.com"


def test_different_questions_do_not_share_an_answer() -> None:
    assert ask(FakeRedis(), ["What is RAG?", "What is DPO?"])[1] == 2


def test_saved_answers_expire() -> None:
    redis = FakeRedis()
    ask(redis, ["What is RAG?"])

    assert redis.seconds == answer_cache.settings.CACHE_SECONDS


@pytest.mark.parametrize("redis", [None, BrokenRedis()])
def test_without_a_working_redis_the_question_is_still_answered(redis) -> None:
    responses, full_path_runs = ask(redis, ["What is RAG?", "What is RAG?"])

    assert [response.status_code for response in responses] == [200, 200]
    assert full_path_runs == 2


def test_an_answer_without_sources_is_not_saved() -> None:
    redis = FakeRedis()
    ask(redis, ["Best pizza?"], result=(api.NOT_COVERED_ANSWER, []))

    assert not redis.saved


def test_errors_are_not_saved() -> None:
    redis = FakeRedis()
    (response,), _ = ask(redis, ["What is RAG?"], error=RuntimeError("Groq is down"))

    assert response.status_code == 500
    assert not redis.saved


def test_a_wrong_address_turns_the_cache_off(monkeypatch) -> None:
    monkeypatch.setattr(answer_cache.settings, "REDIS_URL", "https://not-a-redis-address")
    answer_cache.get_redis.cache_clear()

    assert answer_cache.get_redis() is None
    answer_cache.get_redis.cache_clear()
