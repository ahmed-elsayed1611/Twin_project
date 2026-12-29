"""Cleans, chunks and embeds the articles in MongoDB again, then replaces their chunks in Qdrant.

Usage: poetry run python -m tools.reload_articles           (shows what would change, writes nothing)
       poetry run python -m tools.reload_articles --apply   (needs USE_QDRANT_CLOUD=true to change the online copy)

Needed after a change to the cleaning or chunking. A chunk's id comes from its text, so the feature pipeline adds the new
chunks next to the old ones instead of replacing them. The new chunks are written first and the old ones are deleted
last, so the running API always has articles to search.
"""

import argparse

from loguru import logger
from qdrant_client.models import PointIdsList

from llm_engineering.application import utils
from llm_engineering.application.preprocessing import ChunkingDispatcher, CleaningDispatcher, EmbeddingDispatcher
from llm_engineering.domain.cleaned_documents import CleanedArticleDocument
from llm_engineering.domain.documents import ArticleDocument
from llm_engineering.domain.embedded_chunks import EmbeddedArticleChunk
from llm_engineering.infrastructure.db.qdrant import connection

# Fewer new chunks than this share of the old ones means that something went wrong, not that the articles got cleaner.
MIN_SHARE_OF_OLD_CHUNKS = 0.7


def stored_ids(collection_name: str) -> set[str]:
    ids: set[str] = set()
    offset = None
    while True:
        records, offset = connection.scroll(
            collection_name=collection_name, limit=1000, offset=offset, with_payload=False, with_vectors=False
        )
        ids.update(str(record.id) for record in records)
        if offset is None:
            return ids


def replace_chunks(chunks: list[EmbeddedArticleChunk], apply: bool) -> tuple[int, int]:
    """Returns how many chunks are new and how many are old."""

    collection_name = EmbeddedArticleChunk.get_collection_name()
    before = stored_ids(collection_name)
    after = {str(chunk.id) for chunk in chunks}
    if len(after) < MIN_SHARE_OF_OLD_CHUNKS * len(before):
        raise RuntimeError(f"Only {len(after)} new chunks for {len(before)} stored ones. Nothing was changed.")

    old = sorted(before - after)
    if apply:
        for batch in utils.misc.batch(chunks, size=50):
            if not EmbeddedArticleChunk.bulk_insert(batch):
                raise RuntimeError("Qdrant refused the new chunks. No old chunk was deleted.")
        if old:
            connection.delete(collection_name=collection_name, points_selector=PointIdsList(points=old))

    return len(after - before), len(old)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apply", action="store_true", help="write to Qdrant")
    args = parser.parse_args()

    articles = ArticleDocument.bulk_find()
    cleaned = [CleaningDispatcher.dispatch(article) for article in articles]
    chunks = [chunk for document in cleaned for chunk in ChunkingDispatcher.dispatch(document)]
    embedded = [chunk for batch in utils.misc.batch(chunks, 50) for chunk in EmbeddingDispatcher.dispatch(batch)]
    logger.info(f"{len(articles)} articles, {len(embedded)} chunks.")

    new, old = replace_chunks(embedded, apply=args.apply)
    if args.apply:
        CleanedArticleDocument.bulk_insert(cleaned)
        logger.info(f"Done: {new} new chunks written, {old} old chunks deleted.")
    else:
        logger.info(f"Would write {new} new chunks and delete {old} old ones. Run again with --apply to do it.")


if __name__ == "__main__":
    main()
