"""The scorer decides whether a change to the RAG is an improvement, so its own mistakes must show up here."""

import json
from unittest import mock

import httpx
import pytest

from tools import eval_answers
from tools.eval_answers import QUESTIONS_PATH, ask, changes, has_fact, score

QUESTION = {"type": "specific", "facts": ["16"], "links": ["https://example.com/p/batch?r=abc"]}
SOURCES = [{"id": 1, "link": "https://example.com/p/other"}, {"id": 2, "link": "https://example.com/p/batch"}]


@pytest.mark.parametrize(
    ("answer", "fact", "found"),
    [
        ("A batch of **16** works [1]", "16", True),
        ("It takes 160 steps", "16", False),
        ("It is 3.16 times faster", "16", False),
        ("See the article [16]", "16", False),
        ("About 34,439 goes to ads", "34439", True),
        ("It uses all\u2011MiniLM\u2011L6", "MiniLM", True),
    ],
)
def test_facts_are_found_only_as_whole_words(answer, fact, found):
    assert has_fact(answer, [fact]) is found


def test_a_right_answer_passes_even_when_the_link_has_no_tracking_code():
    assert all(score(QUESTION, "The best batch size is 16 [2]", SOURCES).values())


def test_the_right_fact_with_the_wrong_article_is_not_all_right():
    result = score(QUESTION, "The best batch size is 16 [1]", SOURCES)

    assert result == {"answered": True, "right fact": True, "right article": False, "all right": False}


@pytest.mark.parametrize("answer", ["The context doesn\u2019t cover this.", " "])
def test_a_refusal_or_an_empty_answer_is_not_an_answer(answer):
    assert not any(score(QUESTION, answer, []).values())


def test_a_question_without_an_answer_must_be_refused_without_sources():
    question = {"type": "no_answer", "facts": [], "links": []}

    assert score(question, "The context doesn't cover this.", [])["all right"]
    assert not score(question, "The context doesn't cover this.", SOURCES)["all right"]
    assert not score(question, "Mix flour and water.", [])["all right"]


def test_a_comparison_lists_what_got_better_and_worse():
    good, bad = {"all right": True}, {"all right": False}

    assert changes({1: good, 2: bad, 3: good}, {1: bad, 2: good, 3: good, 4: bad}) == ([2], [1])


def test_waiting_for_the_limit_is_not_counted_as_answer_time():
    replies = iter([httpx.Response(429, headers={"Retry-After": "50"}), httpx.Response(200, json={"answer": "x"})])
    clock = iter([0.0, 0.1, 50.0, 52.0])
    with (
        httpx.Client(base_url="http://test", transport=httpx.MockTransport(lambda _: next(replies))) as client,
        mock.patch.object(eval_answers, "time", mock.Mock(perf_counter=lambda: next(clock))),
    ):
        assert ask(client, "x")["seconds"] == 2.0


def test_every_question_can_be_scored():
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))

    assert len({question["id"] for question in questions}) == len(questions)
    for question in questions:
        covered = question["type"] != "no_answer"
        assert bool(question["facts"]) is covered
        assert covered or not question["links"]
