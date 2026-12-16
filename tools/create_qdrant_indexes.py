"""Creates the payload indexes that Qdrant needs for filtered search.

Local Qdrant filters on an unindexed field anyway; Qdrant Cloud refuses with "Index required but not found",
so the author filter (self-query finds an author -> search only that author's chunks) failed in the cloud.

    USE_QDRANT_CLOUD=true poetry run python -m tools.create_qdrant_indexes
"""

from loguru import logger
from qdrant_client.models import PayloadSchemaType

from llm_engineering.infrastructure.db.qdrant import connection

# Fields the RAG filters on. author_id holds a UUID string, which the keyword index matches exactly.
INDEXED_FIELDS = {"author_id": PayloadSchemaType.KEYWORD}


def main() -> None:
    for collection in connection.get_collections().collections:
        if not collection.name.startswith("embedded_"):
            continue  # only the searched collections; the cleaned_* ones are never filtered
        for field, schema in INDEXED_FIELDS.items():
            connection.create_payload_index(collection.name, field_name=field, field_schema=schema, wait=True)
            logger.info(f"Payload index on '{field}' is in place for '{collection.name}'.")


if __name__ == "__main__":
    main()
