"""The Twin tries again when a reply talks to a girl. Every message is made up."""

from pathlib import Path
from unittest import mock

import pytest

from llm_engineering.infrastructure import inference_pipeline_api as api
from llm_engineering.model.inference.reply_filter import FALLBACKS
from llm_engineering.settings import settings

ROOT = Path(__file__).resolve().parents[2]
GIRL, GIRL_2, NEUTRAL, UNSAFE = "انت عاوزه ايه", "ابعتي الملف", "تمام", "رقمي 01012345678"


@pytest.fixture(autouse=True)
def modal(monkeypatch):
    monkeypatch.setattr(settings, "TWIN_BACKEND", "modal")


def ask(*replies):
    """The reply shown, the number of tries, and the log line, when the model writes `replies` one after another."""
    results = [{"reply": reply, "input_tokens": 9, "output_tokens": 9, "seconds": 1.0} for reply in replies]
    with (
        mock.patch.object(api, "modal_twin_reply", side_effect=results) as remote,
        mock.patch.object(api.logger, "info") as info,
    ):
        reply = api.twin_reply("ازيك")

    return reply, remote.call_count, info.call_args.args[0].format(*info.call_args.args[1:])


def test_a_reply_to_a_girl_is_tried_again():
    reply, tries, line = ask(GIRL, NEUTRAL)

    assert (reply, tries) == (NEUTRAL, 2)
    assert "attempts=2 fallback=False problems=[] girl_tries=1 still_girl=False" in line


def test_the_last_one_is_shown_when_every_try_talks_to_a_girl():
    reply, tries, line = ask(GIRL, GIRL, GIRL_2)

    assert (reply, tries) == (GIRL_2, 3)
    assert "fallback=False problems=[] girl_tries=3 still_girl=True" in line


def test_an_unsafe_reply_is_never_shown():
    assert ask(GIRL, UNSAFE, UNSAFE)[0] == GIRL  # safe, so better than a stock answer
    assert ask(UNSAFE, UNSAFE, UNSAFE)[0] in FALLBACKS


def test_the_check_can_be_turned_off(monkeypatch):
    monkeypatch.setattr(settings, "TWIN_AVOID_GIRL", False)

    assert ask(GIRL)[:2] == (GIRL, 1)


def test_sagemaker_is_greedy_so_it_shows_its_only_try(monkeypatch):
    monkeypatch.setattr(settings, "TWIN_BACKEND", "sagemaker")
    with (
        mock.patch.object(api, "LLMInferenceSagemakerEndpoint"),
        mock.patch.object(api, "TwinReplyExecutor") as executor,
    ):
        executor.return_value.execute.return_value = GIRL
        assert api.twin_reply("ازيك") == GIRL

    assert executor.return_value.execute.call_count == 1


def test_the_api_copy_matches_the_original():
    original = (ROOT / "whatsapp-twin/tools/girl_check.py").read_text(encoding="utf-8")

    assert (ROOT / "llm_engineering/model/inference/girl_check.py").read_text(encoding="utf-8") == original
