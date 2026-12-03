from loguru import logger
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure

from llm_engineering.settings import settings


class MongoDatabaseConnector:
    _instance: MongoClient | None = None

    def __new__(cls, *args, **kwargs) -> MongoClient:
        if cls._instance is None:
            try:
                cls._instance = MongoClient(settings.DATABASE_HOST, timeoutMS=settings.DATABASE_TIMEOUT * 1000)
            except ConnectionFailure as e:
                logger.error(f"Couldn't connect to the database: {e!s}")

                raise

        # Never log settings.DATABASE_HOST: the Atlas URI contains the database password.
        logger.info("MongoDB client ready.")

        return cls._instance


connection = MongoDatabaseConnector()
