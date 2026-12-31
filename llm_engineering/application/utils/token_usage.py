"""Counts the tokens of every LLM call made for one question, as reported by the LLM provider itself.

One question makes three calls (self-query, query expansion, answer). Input and output are kept apart because the
provider charges different prices for them.
"""

import contextvars
import threading
from collections.abc import Iterator
from contextlib import contextmanager


class TokenUsage:
    """The input and output tokens of one question, per LLM step."""

    def __init__(self) -> None:
        self.steps: dict[str, dict[str, int]] = {}
        self.complete = True
        # Two LLM steps run in parallel threads, so they can add their tokens at the same time.
        self._lock = threading.Lock()

    def add(self, step: str, usage: dict | None) -> None:
        """`usage` is the block of that name in an OpenAI-compatible reply."""

        with self._lock:
            if not usage:
                self.complete = False  # the provider didn't report them: the totals are too low
                return

            tokens = self.steps.setdefault(step, {"input": 0, "output": 0, "reasoning": 0})
            tokens["input"] += usage["prompt_tokens"]
            tokens["output"] += usage["completion_tokens"]
            # The model's hidden thinking. It is billed as output and already included in completion_tokens.
            details = usage.get("completion_tokens_details") or {}
            tokens["reasoning"] += details.get("reasoning_tokens") or 0

    def total(self, kind: str) -> int:
        """All steps together. `kind` is "input", "output" or "reasoning" (a part of "output")."""

        return sum(tokens[kind] for tokens in self.steps.values())


_current: contextvars.ContextVar[TokenUsage | None] = contextvars.ContextVar("token_usage", default=None)


@contextmanager
def count_tokens() -> Iterator[TokenUsage]:
    """Collects the tokens of all LLM calls made inside the `with` block, also those in threads that were started
    with a copy of the context (contextvars.copy_context), because the copy points at the same TokenUsage."""

    usage = TokenUsage()
    token = _current.set(usage)
    try:
        yield usage
    finally:
        _current.reset(token)


def record_tokens(step: str, usage: dict | None) -> None:
    """Called after each LLM answer. Does nothing outside `count_tokens`."""

    current = _current.get()
    if current is not None:
        current.add(step, usage)
