import re
import time

import opik
from loguru import logger
from pymongo.errors import PyMongoError

from llm_engineering.domain.documents import UserDocument
from llm_engineering.domain.queries import Query

from .base import RAGStep

# After MongoDB fails, wait this long before asking it again, so an outage doesn't slow down every question.
RETRY_AFTER_SECONDS = 60


class SelfQuery(RAGStep):
    """Finds the author a question names, so that the search reads only that author's chunks.

    An LLM call used to extract the name, and the name then had to match an author in MongoDB exactly. Looking for the
    known authors' names in the question gives the same filter without the call.
    """

    def __init__(self, mock: bool = False) -> None:
        super().__init__(mock=mock)

        self._authors: list[UserDocument] = []
        self._retry_at = 0.0

    @opik.track(name="SelfQuery.generate")
    def generate(self, query: Query) -> Query:
        if self._mock:
            return query

        named = [author for author in self._get_authors() if _is_named(author.full_name, query.content)]
        # A question about two authors needs the chunks of both, so it gets no filter.
        if len(named) == 1:
            query.author_id = named[0].id
            query.author_full_name = named[0].full_name

        return query

    def _get_authors(self) -> list[UserDocument]:
        """The authors in the data warehouse, read once and then kept in memory."""

        if not self._authors and time.monotonic() >= self._retry_at:
            try:
                self._authors = UserDocument.bulk_find()
            except PyMongoError:
                logger.exception("Could not read the authors from MongoDB.")
            if not self._authors:
                logger.warning("No authors are known. Searching without an author filter.")
                self._retry_at = time.monotonic() + RETRY_AFTER_SECONDS

        return self._authors


def _is_named(full_name: str, question: str) -> bool:
    words = r"\s+".join(re.escape(word) for word in full_name.split())

    return bool(words) and re.search(rf"\b{words}\b", question, flags=re.IGNORECASE) is not None


if __name__ == "__main__":
    query = Query.from_str("I am Paul Iusztin. Write an article about the best types of advanced RAG methods.")
    self_query = SelfQuery()
    query = self_query.generate(query)
    logger.info(f"Extracted author_id: {query.author_id}")
    logger.info(f"Extracted author_full_name: {query.author_full_name}")
