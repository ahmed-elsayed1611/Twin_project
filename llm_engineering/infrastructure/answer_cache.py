"""Saves finished RAG answers in Redis, so a repeated question skips Groq, MongoDB and Qdrant.

The cache is only a shortcut: without REDIS_URL, or when Redis is down, every question takes the normal path.
"""

import hashlib
import json
from functools import cache

from loguru import logger
from redis import Redis, RedisError
from redis.backoff import NoBackoff
from redis.retry import Retry

from llm_engineering.settings import settings


@cache
def get_redis() -> Redis | None:
    if not settings.REDIS_URL:
        return None

    # One second and no second try: a slow cache must not make the visitor wait longer than no cache.
    try:
        return Redis.from_url(
            settings.REDIS_URL,
            decode_responses=True,
            socket_timeout=1,
            socket_connect_timeout=1,
            retry=Retry(NoBackoff(), 0),
        )
    except ValueError:  # a typo in the address must not stop the answers. The address holds a password: never log it.
        logger.warning("REDIS_URL is not a valid Redis address (rediss://...). The cache is off.")

        return None


def cache_key(question: str) -> str:
    """The same key for "What is RAG?" and " what is  rag? ". A hash, so the question itself is not stored."""

    normalized = " ".join(question.lower().split())

    return "rag:v1:" + hashlib.sha256(normalized.encode()).hexdigest()


def get_answer(question: str) -> dict | None:
    redis = get_redis()
    if redis is None:
        return None
    try:
        saved = redis.get(cache_key(question))
    except RedisError as error:
        logger.warning("Cache not reachable, answering without it: {}", type(error).__name__)

        return None

    return json.loads(saved) if saved else None


def save_answer(question: str, response: dict) -> None:
    redis = get_redis()
    if redis is None:
        return
    try:
        redis.set(cache_key(question), json.dumps(response), ex=settings.CACHE_SECONDS)
    except RedisError as error:
        logger.warning("Answer not saved in the cache: {}", type(error).__name__)
