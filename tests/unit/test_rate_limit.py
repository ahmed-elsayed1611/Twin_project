from llm_engineering.infrastructure.rate_limit import RateLimiter


def test_blocks_the_request_after_the_limit() -> None:
    limiter = RateLimiter(max_requests=5, window_seconds=60)

    results = [limiter.check("1.2.3.4") for _ in range(6)]

    assert results[:5] == [None] * 5  # the first 5 pass
    assert 0 < results[5] <= 60  # the 6th is told how long to wait


def test_each_ip_has_its_own_count() -> None:
    limiter = RateLimiter(max_requests=1, window_seconds=60)

    assert limiter.check("bot") is None
    assert limiter.check("bot") is not None
    assert limiter.check("me") is None  # a flooding bot does not block another user


def test_old_requests_stop_counting(monkeypatch) -> None:
    now = [1000.0]
    monkeypatch.setattr("llm_engineering.infrastructure.rate_limit.time.monotonic", lambda: now[0])
    limiter = RateLimiter(max_requests=1, window_seconds=60)

    assert limiter.check("me") is None
    now[0] += 61  # a minute later
    assert limiter.check("me") is None
