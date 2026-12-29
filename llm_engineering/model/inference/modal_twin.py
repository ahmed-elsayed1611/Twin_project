"""My WhatsApp twin served by the private Modal app in deploy/modal_twin.py (L4 GPU, no public URL).

The prompt (ChatML with the fine-tuning system message) is built inside that app, next to the tokenizer, so the
API needs no tokenizer download. `modal` is imported here, not at module level: it is present in Modal containers
but not in the local test environment.
"""

from llm_engineering.settings import settings

APP_NAME = "twin-model"
CLASS_NAME = "Twin"


def modal_twin_reply(message: str, history: list[dict] | None = None) -> dict:
    """The twin's raw reply to `message` after the earlier turns in `history`, plus token counts and GPU seconds, from the deployed Modal class."""
    import modal

    twin = modal.Cls.from_name(APP_NAME, CLASS_NAME)()

    return twin.reply.remote(message, settings.TWIN_MAX_NEW_TOKENS, history or [])
