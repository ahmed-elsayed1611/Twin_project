import sys
import types
from pathlib import Path
from unittest import mock

import pytest
from fastapi.testclient import TestClient

from llm_engineering.infrastructure import inference_pipeline_api as api
from llm_engineering.infrastructure.rate_limit import limiter
from llm_engineering.model.inference import modal_twin
from llm_engineering.settings import settings

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def client(monkeypatch):
    limiter.reset()  # other tests share the per-IP limit
    monkeypatch.setattr(settings, "TWIN_API_KEY", "test-key")

    return TestClient(api.app)


def modal_result(reply="تمام الحمد لله"):
    return {"reply": reply, "input_tokens": 50, "output_tokens": 6, "seconds": 0.4}


def test_modal_backend_is_the_default():
    assert settings.TWIN_BACKEND == "modal"


def test_modal_backend_calls_the_modal_twin(monkeypatch):
    monkeypatch.setattr(settings, "TWIN_BACKEND", "modal")
    with (
        mock.patch.object(api, "modal_twin_reply", return_value=modal_result()) as remote,
        mock.patch.object(api, "LLMInferenceSagemakerEndpoint") as sagemaker,
    ):
        assert api.twin_reply("ازيك") == "تمام الحمد لله"

    remote.assert_called_once_with("ازيك", [])
    sagemaker.assert_not_called()


def test_sagemaker_backend_still_works(monkeypatch):
    monkeypatch.setattr(settings, "TWIN_BACKEND", "sagemaker")
    with (
        mock.patch.object(api, "modal_twin_reply") as remote,
        mock.patch.object(api, "LLMInferenceSagemakerEndpoint"),
        mock.patch.object(api, "TwinReplyExecutor") as executor,
    ):
        executor.return_value.execute.return_value = "اهلا"
        assert api.twin_reply("hi") == "اهلا"

    remote.assert_not_called()


def test_reply_filter_removes_placeholders(monkeypatch):
    monkeypatch.setattr(settings, "TWIN_BACKEND", "modal")
    with mock.patch.object(api, "modal_twin_reply", return_value=modal_result("اهلا يا [NAME]")):
        assert api.twin_reply("hi") == "اهلا"


def test_reply_filter_falls_back_on_an_unsafe_reply(monkeypatch):
    monkeypatch.setattr(settings, "TWIN_BACKEND", "modal")
    with mock.patch.object(api, "modal_twin_reply", return_value=modal_result("رقمي 01012345678")):
        reply = api.twin_reply("hi")

    assert "01012345678" not in reply
    assert reply in api_fallbacks()


def test_modal_retries_until_a_reply_is_safe(monkeypatch):
    monkeypatch.setattr(settings, "TWIN_BACKEND", "modal")
    replies = [modal_result("رقمي 01012345678"), modal_result("تمام")]
    with (
        mock.patch.object(api, "modal_twin_reply", side_effect=replies) as remote,
        mock.patch.object(api.logger, "info") as info,
    ):
        assert api.twin_reply("hi") == "تمام"

    assert remote.call_count == 2
    line = info.call_args.args[0].format(*info.call_args.args[1:])
    assert "gpu_s=0.8 input_tokens=100 output_tokens=12 attempts=2 fallback=False" in line


def test_modal_falls_back_after_the_last_try(monkeypatch):
    monkeypatch.setattr(settings, "TWIN_BACKEND", "modal")
    with mock.patch.object(api, "modal_twin_reply", return_value=modal_result("رقمي 01012345678")) as remote:
        assert api.twin_reply("hi") in api_fallbacks()

    assert remote.call_count == settings.TWIN_REPLY_TRIES


def test_sagemaker_is_greedy_so_it_tries_once(monkeypatch):
    monkeypatch.setattr(settings, "TWIN_BACKEND", "sagemaker")
    with (
        mock.patch.object(api, "LLMInferenceSagemakerEndpoint"),
        mock.patch.object(api, "TwinReplyExecutor") as executor,
    ):
        executor.return_value.execute.return_value = "رقمي 01012345678"
        assert api.twin_reply("hi") in api_fallbacks()

    assert executor.return_value.execute.call_count == 1


def api_fallbacks():
    from llm_engineering.model.inference.reply_filter import FALLBACKS

    return FALLBACKS


def test_twin_reply_is_not_traced_and_never_logs_text(monkeypatch):
    monkeypatch.setattr(settings, "TWIN_BACKEND", "modal")
    logged = []
    with (
        mock.patch.object(api, "modal_twin_reply", return_value=modal_result("سر خاص")),
        mock.patch.object(api.logger, "info", side_effect=lambda *a, **k: logged.append(" ".join(map(str, a)))),
    ):
        api.twin_reply("رسالة خاصة")

    assert not hasattr(api.twin_reply, "__wrapped__")  # no @opik.track decorator
    assert logged
    assert all("سر خاص" not in line and "رسالة خاصة" not in line for line in logged)


def test_reply_endpoint_uses_the_twin_with_the_key(client):
    with mock.patch.object(api, "modal_twin_reply", return_value=modal_result()):
        response = client.post("/reply", json={"message": "ازيك"}, headers={"X-API-Key": "test-key"})

    assert response.status_code == 200
    assert response.json() == {"reply": "تمام الحمد لله"}


def test_modal_client_calls_the_deployed_class(monkeypatch):
    remote = mock.Mock(return_value=modal_result())
    instance = types.SimpleNamespace(reply=types.SimpleNamespace(remote=remote))
    fake_modal = types.SimpleNamespace(Cls=types.SimpleNamespace(from_name=mock.Mock(return_value=lambda: instance)))
    monkeypatch.setitem(sys.modules, "modal", fake_modal)

    assert modal_twin.modal_twin_reply("hi") == modal_result()
    fake_modal.Cls.from_name.assert_called_once_with("twin-model", "Twin")
    remote.assert_called_once_with("hi", settings.TWIN_MAX_NEW_TOKENS, [])


def test_twin_page_is_served_and_safe(client):
    response = client.get("/twin")

    assert response.status_code == 200
    page = response.text
    assert 'fetch("/reply"' in page
    assert "sessionStorage" in page
    assert "localStorage" not in page
    assert "innerHTML" not in page
    assert "noindex" in page


def test_public_page_does_not_link_the_twin(client):
    assert "/twin" not in client.get("/").text


def test_twin_page_is_not_in_the_api_schema(client):
    assert "/twin" not in client.get("/openapi.json").json()["paths"]


def test_reply_filter_copy_matches_the_original():
    original = (ROOT / "whatsapp-twin/tools/reply_filter.py").read_text(encoding="utf-8")
    copy = (ROOT / "llm_engineering/model/inference/reply_filter.py").read_text(encoding="utf-8")

    assert copy == original


def test_modal_app_system_message_matches_settings():
    source = (ROOT / "deploy/modal_twin.py").read_text(encoding="utf-8")
    namespace: dict = {}
    start = source.index("SYSTEM_MESSAGE = (")
    exec(source[start : source.index(")", start) + 1], namespace)

    assert namespace["SYSTEM_MESSAGE"] == settings.TWIN_SYSTEM_MESSAGE
