import math
import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request

from llm_engineering.settings import settings


class RateLimiter:
    """Allows each client at most `max_requests` requests in any `window_seconds` (a sliding window).

    The counts live in this process's memory: two copies of the API count separately, and a restart forgets them.
    That is enough for one small deployment; a bigger one keeps the counts in a shared store such as Redis.
    """

    def __init__(self, max_requests: int, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._requests: dict[str, deque[float]] = defaultdict(deque)
        # FastAPI runs plain `def` endpoints in a thread pool, so two requests can update the counts at once.
        self._lock = threading.Lock()

    def check(self, key: str) -> float | None:
        """Records one request from `key`. Returns None if it is allowed, else the seconds until a slot frees up."""

        now = time.monotonic()
        with self._lock:
            times = self._requests[key]
            # Forget requests older than the window: only the last `window_seconds` count.
            while times and now - times[0] >= self.window_seconds:
                times.popleft()

            if len(times) >= self.max_requests:
                return self.window_seconds - (now - times[0])

            times.append(now)

            return None

    def reset(self) -> None:
        with self._lock:
            self._requests.clear()


limiter = RateLimiter(max_requests=settings.RATE_LIMIT_PER_MINUTE)


def client_ip(request: Request) -> str:
    if settings.CLIENT_IP_HEADER:
        forwarded = request.headers.get(settings.CLIENT_IP_HEADER)
        if forwarded:
            return forwarded.split(",")[0].strip()

    return request.client.host if request.client else "unknown"


def rate_limit(request: Request) -> None:
    """FastAPI dependency: answers 429 before the endpoint runs, so a blocked request never reaches the LLM.

    Clients are told apart by IP address. Behind a proxy or load balancer every request comes from the proxy's
    address, so the real client IP is read from the proxy's header instead (CLIENT_IP_HEADER).
    """

    key = client_ip(request)
    wait = limiter.check(key)
    if wait is not None:
        raise HTTPException(
            status_code=429,
            detail="Too many requests. Please wait a minute and try again.",
            headers={"Retry-After": str(math.ceil(wait))},
        )
