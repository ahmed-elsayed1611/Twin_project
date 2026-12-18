from unittest import mock

import pytest

from llm_engineering.infrastructure import inference_pipeline_api as api
from llm_engineering.model.inference import name_guard
from llm_engineering.model.inference.reply_filter import FALLBACKS
from llm_engineering.settings import settings

# Public, made-up examples only: never names from the private chats.


@pytest.fixture(autouse=True)
def no_private_list(monkeypatch):
    monkeypatch.setattr(settings, "TWIN_PRIVATE_NAMES", None)
    name_guard._private_pattern.cache_clear()


@pytest.mark.parametrize(
    "reply",
    [
        "كريم هند سلمى مازن",  # a list of people
        "مريم ونور وسارة",  # with the "and" prefix
        "احمد السيد عبد الرحمن من القاهرة",  # a full name
    ],
)
def test_blocks_names(reply):
    assert name_guard.find_names(reply)


@pytest.mark.parametrize(
    "reply",
    ["الحمدلله بخير", "انا احمد", "يومي عادي الحمدلله", "روحت الشغل وتعبت شويه", "نعم", "انا ونور هننزل"],
)
def test_allows_normal_replies(reply):
    assert name_guard.find_names(reply) == []


def test_private_list_blocks_one_name(monkeypatch):
    monkeypatch.setattr(settings, "TWIN_PRIVATE_NAMES", "زيزو\nTestname")
    assert name_guard.find_names("كلم زيزو") == ["private_name"]
    assert name_guard.find_names("ask testname") == ["private_name"]
    assert name_guard.find_names("زيزوو") == []  # part of a longer word


def test_reasons_never_contain_the_names():
    reasons = name_guard.find_names("كريم هند سلمى مازن")

    assert all(r in {"name_list", "full_name", "private_name"} for r in reasons)


def test_twin_reply_replaces_a_name_list_with_a_fallback(monkeypatch):
    monkeypatch.setattr(settings, "TWIN_BACKEND", "modal")
    result = {"reply": "كريم هند سلمى مازن", "input_tokens": 9, "output_tokens": 9, "seconds": 1.0}
    with mock.patch.object(api, "modal_twin_reply", return_value=result):
        assert api.twin_reply("احكيلي عن يومك") in FALLBACKS


def test_replies_are_capped_at_25_tokens():
    assert settings.TWIN_MAX_NEW_TOKENS == 25
