"""Chat with the Twin in Ollama, with every reply checked for real names before it is shown.

    python chat_twin.py --names private_names_v2.txt

"ollama run" shows whatever the model writes. This program asks Ollama itself, runs the live Twin's reply filter, and
shows only a reply that passed. A rejected reply is generated again, up to 3 times, then a stock answer is shown.
A reply that
talks to a girl is tried again too, within the same 3 tries (--allow-girl turns this off, for faster replies). Without a
names list it doesn't start. Nothing is written to disk, and a rejected reply is never printed.

Standard library only. It needs reply_filter.py, girl_check.py, private_names_lib.py and people_guard.py in the same folder.
"""

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

from girl_check import prefer_neutral
from people_guard import find_people
from private_names_lib import compile_name_patterns, find_private_names, load_private_names
from reply_filter import safe_reply

HISTORY_MESSAGES = 4   # the Twin saw at most 4 earlier messages in training
INVISIBLE = re.compile("[\u0610-\u061A\u0640\u064B-\u065F\u0670\u200B-\u200F\u202A-\u202E\u2060-\u2069\uFEFF]")
ONE_SPELLING = str.maketrans("إأآٱةى", "ااااهي")
# Everyday words ("what", "from me", "from him", "on", "to") that some names turn into once the spelling is made one.
# Such a name still counts when it is written exactly as in the list.
EVERYDAY = frozenset("ايه مني منه علي الي".split())


def one_spelling(text: str) -> str:
    """Hamzas, ة / ه, ى / ي, vowel marks, stretched letters and line breaks must not hide a name."""
    return " ".join(INVISIBLE.sub("", text).translate(ONE_SPELLING).split())


def name_finder(names: list[str]) -> Callable[[str], list[str]]:
    """A function that gives the reasons a reply names people. It never returns the names."""
    names = [name.strip() for name in names if one_spelling(name)]
    if not names:
        raise ValueError("the names list is empty")
    exact = compile_name_patterns(sorted(names, key=len, reverse=True))
    respelled = compile_name_patterns(sorted({one_spelling(name) for name in names} - EVERYDAY, key=len, reverse=True))

    def find_names(reply: str) -> list[str]:
        reasons = find_people(reply)
        if find_private_names(reply, exact) or find_private_names(one_spelling(reply), respelled):
            reasons.append("private_name")
        return reasons

    return find_names


def ask_ollama(messages: list[dict], model: str, url: str) -> str:
    request = urllib.request.Request(f"{url}/api/chat", json.dumps({"model": model, "messages": messages, "stream": False}).encode(),
                                     {"Content-Type": "application/json"})
    # No proxy: the chat must stay on this computer.
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=1800) as response:
        return json.load(response)["message"]["content"]


def answer(history: list[dict], message: str, ask: Callable[[list[dict]], str], find_names, tries: int = 3,
           avoid_girl: bool = True) -> tuple[str, dict]:
    """A safe reply to `message`, if possible one that doesn't talk to a girl. Adds both to `history`, so the model never sees its own rejected replies."""
    messages = history[-HISTORY_MESSAGES:] + [{"role": "user", "content": message}]

    def attempt(tries: int = 1) -> tuple[str, dict]:
        return safe_reply(lambda: ask(messages), find_names=find_names, tries=tries)

    reply, outcome = prefer_neutral(attempt, tries=tries) if avoid_girl else attempt(tries)
    history += [messages[-1], {"role": "assistant", "content": reply}]
    return reply, outcome


def main() -> int:
    parser = argparse.ArgumentParser(description="Chat with the Twin in Ollama, with real names filtered out.")
    parser.add_argument("--names", type=Path, default=Path(__file__).with_name("private_names.txt"))
    parser.add_argument("--model", default="twin-12b")
    parser.add_argument("--url", default="http://127.0.0.1:11434")
    parser.add_argument("--allow-girl", action="store_true", help="don't retry replies that talk to a girl (faster)")
    parser.add_argument("--once", help="answer this one message and stop")
    args = parser.parse_args()
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")

    try:
        find_names = name_finder(load_private_names(args.names))
    except (OSError, ValueError) as error:
        print(f"Not started: I can't use the names list {args.names} ({error}). Without it, real names could be shown.")
        return 1

    history: list[dict] = []
    if not args.once:
        print("Name filter on. The first reply takes about a minute. /new starts a new chat, /exit stops.")
    while True:
        try:
            message = args.once or input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            return 0
        if message == "/exit":
            return 0
        if message == "/new":
            history.clear()
            continue
        if not message:
            continue
        try:
            reply, outcome = answer(history, message, lambda messages: ask_ollama(messages, args.model, args.url), find_names,
                                    avoid_girl=not args.allow_girl)
        except KeyboardInterrupt:
            return 0
        except (OSError, KeyError, ValueError) as error:
            print(f"No reply from Ollama ({error}). Open the Ollama app and try again.")
            if args.once:
                return 1
            continue
        print(f"Twin: {reply}")
        if outcome["rejected"]:
            reasons = ", ".join(sorted({reason for found in outcome["rejected"] for reason in found}))
            print(f"[filter: stopped {len(outcome['rejected'])} replies ({reasons}){'; this is a stock answer' if outcome['fallback'] else ''}]")
        if outcome.get("girl_tries"):
            print(f"[girl check: flagged {outcome['girl_tries']} replies{'; showing the last one' if outcome['still_girl'] else ''}]")
        if args.once:
            return 0


if __name__ == "__main__":
    sys.exit(main())
