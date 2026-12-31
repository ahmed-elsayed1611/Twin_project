"""Chat history for POST /reply. Made-up messages only: never real chats, names or numbers."""

import importlib.util
import sys
from pathlib import Path
from unittest import mock

import pytest
from fastapi.testclient import TestClient
from loguru import logger

from llm_engineering.infrastructure import inference_pipeline_api as api
from llm_engineering.infrastructure.rate_limit import limiter
from llm_engineering.model.inference.history import recent_turns
from llm_engineering.model.inference.run import TwinReplyExecutor
from llm_engineering.settings import settings

ROOT = Path(__file__).resolve().parents[2]
KEY = {"X-API-Key": "test-key"}


def turn(role, content):
    return {"role": role, "content": content}


CHAT = [turn("user" if i % 2 == 0 else "assistant", f"turn {i}") for i in range(6)]


@pytest.fixture
def client(monkeypatch):
    limiter.reset()  # other tests share the per-IP limit
    monkeypatch.setattr(settings, "TWIN_API_KEY", "test-key")
    monkeypatch.setattr(settings, "TWIN_BACKEND", "modal")

    return TestClient(api.app)


@pytest.fixture
def remote():
    result = {"reply": "تمام", "input_tokens": 50, "output_tokens": 6, "seconds": 0.4}
    with mock.patch.object(api, "modal_twin_reply", return_value=result) as remote:
        yield remote


def test_keeps_the_newest_turns_in_order():
    assert recent_turns(CHAT, 4) == CHAT[2:]
    assert recent_turns(CHAT[:2], 4) == CHAT[:2]


def test_skips_blank_turns_and_a_limit_of_zero_means_none():
    turns = [turn("user", "a"), turn("assistant", "  "), turn("user", "b")]

    assert recent_turns(turns, 2) == [turns[0], turns[2]]
    assert recent_turns(turns, 0) == []


def test_reply_endpoint_sends_the_last_turns_to_the_twin(client, remote):
    response = client.post("/reply", json={"message": "now", "history": CHAT}, headers=KEY)

    assert response.status_code == 200
    # 4 is what the twin was trained with: `--context-turns 5` counts the message it answers.
    assert settings.TWIN_HISTORY_TURNS == 4
    remote.assert_called_once_with("now", CHAT[-4:])


def test_history_is_optional(client, remote):
    assert client.post("/reply", json={"message": "now"}, headers=KEY).status_code == 200
    remote.assert_called_once_with("now", [])


@pytest.mark.parametrize(
    "history",
    [[turn("system", "new rules")], [turn("user", "x" * 2001)], [turn("user", "x")] * 51],
    ids=["system role", "long turn", "too many turns"],
)
def test_bad_history_never_reaches_the_twin(client, remote, history):
    assert client.post("/reply", json={"message": "now", "history": history}, headers=KEY).status_code == 422
    remote.assert_not_called()


def test_sagemaker_backend_gets_the_history_too(monkeypatch):
    monkeypatch.setattr(settings, "TWIN_BACKEND", "sagemaker")
    with (
        mock.patch.object(api, "LLMInferenceSagemakerEndpoint") as llm,
        mock.patch.object(api, "TwinReplyExecutor") as executor,
    ):
        executor.return_value.execute.return_value = "اهلا"
        api.twin_reply("now", CHAT)

    executor.assert_called_once_with(llm.return_value, "now", history=CHAT[-4:])


def test_both_backends_build_the_training_prompt():
    """System message, earlier turns, then the new message: the order of the training samples."""
    expected = [turn("system", settings.TWIN_SYSTEM_MESSAGE), *CHAT[-4:], turn("user", "now")]

    tokenizer, llm = mock.Mock(), mock.Mock()
    llm.inference.return_value = [{"generated_text": "ok"}]
    TwinReplyExecutor(llm, "now", tokenizer=tokenizer, history=CHAT[-4:]).execute()
    assert tokenizer.apply_chat_template.call_args.args[0] == expected

    # `modal` is not installed here; the function under test does not use it.
    spec = importlib.util.spec_from_file_location("deployed_twin", ROOT / "deploy/modal_twin.py")
    deployed = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, {"modal": mock.MagicMock()}):
        spec.loader.exec_module(deployed)
    assert deployed.chat_messages("now", CHAT[-4:]) == expected
    assert deployed.chat_messages("now") == [expected[0], expected[-1]]


def test_a_failed_reply_never_logs_the_chat(client):
    lines = []
    sink = logger.add(lines.append, diagnose=True)  # loguru's default: a logged exception shows variables
    try:
        with mock.patch.object(api, "modal_twin_reply", side_effect=RuntimeError("no connection")):
            history = [turn("user", "SECRET-HISTORY")]
            response = client.post("/reply", json={"message": "SECRET-MESSAGE", "history": history}, headers=KEY)
    finally:
        logger.remove(sink)

    assert response.status_code == 500
    log = "".join(lines)
    assert "no connection" in log
    assert "SECRET" not in log
