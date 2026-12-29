def recent_turns(history: list[dict], limit: int) -> list[dict]:
    """The newest `limit` non-blank turns, oldest first: what the twin sees before the message it answers.

    A turn is {"role": "user" (the other person) or "assistant" (me), "content": "..."}.
    """
    turns = [turn for turn in history if turn["content"].strip()]

    return turns[-limit:] if limit > 0 else []  # turns[-0:] would be the whole chat
