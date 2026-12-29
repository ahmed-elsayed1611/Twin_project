from unittest import mock
from uuid import uuid4

import pytest
from qdrant_client import QdrantClient

from llm_engineering.domain.base import vector
from llm_engineering.domain.embedded_chunks import EmbeddedArticleChunk
from tools import reload_articles


def _chunk() -> EmbeddedArticleChunk:
    return EmbeddedArticleChunk(
        content="text",
        embedding=[0.1] * 384,
        platform="medium",
        document_id=uuid4(),
        author_id=uuid4(),
        author_full_name="Paul Iusztin",
        link="https://example.com",
    )


@pytest.fixture
def client():
    client = QdrantClient(":memory:")
    with mock.patch.object(vector, "connection", client), mock.patch.object(reload_articles, "connection", client):
        with mock.patch.object(vector, "EmbeddingModelSingleton", lambda: mock.Mock(embedding_size=384)):
            EmbeddedArticleChunk.create_collection()
        yield client


def test_new_chunks_replace_the_old_ones(client) -> None:
    same, old, new = _chunk(), _chunk(), _chunk()
    EmbeddedArticleChunk.bulk_insert([same, old])

    assert reload_articles.replace_chunks([same, new], apply=False) == (1, 1)
    assert reload_articles.stored_ids("embedded_articles") == {str(same.id), str(old.id)}

    assert reload_articles.replace_chunks([same, new], apply=True) == (1, 1)
    assert reload_articles.stored_ids("embedded_articles") == {str(same.id), str(new.id)}


def test_far_too_few_chunks_change_nothing(client) -> None:
    EmbeddedArticleChunk.bulk_insert([_chunk() for _ in range(4)])

    with pytest.raises(RuntimeError, match="Nothing was changed"):
        reload_articles.replace_chunks([_chunk()], apply=True)

    assert len(reload_articles.stored_ids("embedded_articles")) == 4
