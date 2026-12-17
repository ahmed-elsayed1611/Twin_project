from unittest import mock

import pytest
from fastapi.testclient import TestClient

from llm_engineering.infrastructure import inference_pipeline_api as api
from llm_engineering.infrastructure.rate_limit import limiter
from llm_engineering.settings import settings


@pytest.fixture
def client():
    limiter.reset()  # other tests share the per-IP limit
    return TestClient(api.app)


def test_reply_is_closed_when_no_key_is_configured(client, monkeypatch):
    monkeypatch.setattr(settings, "TWIN_API_KEY", None)
    with mock.patch.object(api, "twin_reply") as twin:
        response = client.post("/reply", json={"message": "hi"}, headers={"X-API-Key": "anything"})

    assert response.status_code == 503
    twin.assert_not_called()


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}])
def test_reply_rejects_a_missing_or_wrong_key(client, monkeypatch, headers):
    monkeypatch.setattr(settings, "TWIN_API_KEY", "test-key")
    with mock.patch.object(api, "twin_reply") as twin:
        response = client.post("/reply", json={"message": "hi"}, headers=headers)

    assert response.status_code == 401
    twin.assert_not_called()


def test_reply_works_with_the_right_key(client, monkeypatch):
    monkeypatch.setattr(settings, "TWIN_API_KEY", "test-key")
    with mock.patch.object(api, "twin_reply", return_value="ahlan"):
        response = client.post("/reply", json={"message": "hi"}, headers={"X-API-Key": "test-key"})

    assert response.status_code == 200
    assert response.json() == {"reply": "ahlan"}


def test_rag_needs_no_key(client, monkeypatch):
    monkeypatch.setattr(settings, "TWIN_API_KEY", "test-key")
    with mock.patch.object(api, "rag_with_sources", return_value=("answer", [])):
        response = client.post("/rag", json={"query": "q"})

    assert response.status_code == 200
