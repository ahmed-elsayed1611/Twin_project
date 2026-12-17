from fastapi.testclient import TestClient

from llm_engineering.infrastructure.inference_pipeline_api import app


def test_home_serves_the_chat_page():
    response = TestClient(app).get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert 'fetch("/rag"' in response.text


def test_chat_page_never_injects_model_text_as_html():
    page = TestClient(app).get("/").text

    assert "innerHTML" not in page
    assert "<script src=" not in page


def test_home_is_not_in_the_api_schema():
    assert "/" not in TestClient(app).get("/openapi.json").json()["paths"]
