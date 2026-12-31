"""The filtered Twin chat (chat_twin.py) as a page in the browser instead of a terminal.

    python chat_page.py --names private_names_v2.txt

It opens the page by itself and stops a few minutes after the page is closed. Only this computer can reach it: it
listens on 127.0.0.1 and refuses requests that another website sends. The chat is kept in memory only.

Standard library only. It needs chat_twin.py and the files chat_twin.py needs in the same folder.
"""

import argparse
import json
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable

from chat_twin import answer, ask_ollama, name_finder
from private_names_lib import load_private_names

HOST, PORT = "127.0.0.1", 8765
MAX_BODY = 20_000
IDLE_SECONDS = 300   # the open page calls /ping every 20 s; browsers slow a hidden tab down to one call a minute
PAGE = Path(__file__).with_name("chat_page.html")


class Chat:
    """One chat, for one person. `ask` sends messages to the model; without `find_names` nothing is ever answered."""

    def __init__(self, ask: Callable[[list[dict]], str], find_names, problem: str = "", avoid_girl: bool = True):
        self.ask, self.find_names, self.problem, self.avoid_girl = ask, find_names, problem, avoid_girl
        self.history: list[dict] = []
        self.busy = threading.Lock()
        self.last_seen = time.monotonic()

    def new(self) -> None:
        self.history = []   # a new list, so a reply still being written goes to the old chat

    def reply(self, message: str) -> tuple[int, dict]:
        if self.find_names is None:
            return 503, {"error": self.problem}
        if not self.busy.acquire(blocking=False):
            return 409, {"error": "The Twin is still writing the last reply. Wait for it, then send again."}
        try:
            text, outcome = answer(self.history, message, self.ask, self.find_names, avoid_girl=self.avoid_girl)
        except (OSError, KeyError, ValueError):
            return 502, {"error": "No reply from Ollama. Open the Ollama app, then send again."}
        finally:
            self.last_seen = time.monotonic()
            self.busy.release()
        # Only counts and the filter's own reason words: never a rejected reply.
        return 200, {"reply": text, "stopped": len(outcome["rejected"]), "stock": outcome["fallback"],
                     "reasons": sorted({reason for found in outcome["rejected"] for reason in found}),
                     "girl": outcome.get("girl_tries", 0), "still_girl": outcome.get("still_girl", False)}


class Handler(BaseHTTPRequestHandler):
    def __init__(self, chat: Chat, *args):
        self.chat = chat
        super().__init__(*args)

    def log_message(self, *args) -> None:
        """No request log."""

    def send(self, status: int, body: bytes, kind: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status: int, data: dict) -> None:
        self.send(status, json.dumps(data).encode())

    def from_our_page(self) -> bool:
        """False for a request that another website makes the browser send."""
        ours = {f"{name}:{self.server.server_port}" for name in (HOST, "localhost")}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in ours and (origin is None or origin in {f"http://{host}" for host in ours})

    def do_GET(self) -> None:
        if not self.from_our_page():
            return self.send_json(403, {"error": "forbidden"})
        if self.path == "/":
            self.chat.new()
            self.chat.last_seen = time.monotonic()
            return self.send(200, PAGE.read_bytes(), "text/html")
        if self.path == "/ping":
            self.chat.last_seen = time.monotonic()
            return self.send_json(200, {"app": "twin-chat", "problem": self.chat.problem})
        return self.send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        length = self.headers.get("Content-Length", "")
        if not self.from_our_page() or self.headers.get("Content-Type") != "application/json":
            return self.send_json(403, {"error": "forbidden"})
        if not length.isdigit() or int(length) > MAX_BODY:
            return self.send_json(413, {"error": "This message is too long."})
        try:
            message = json.loads(self.rfile.read(int(length)) or b"{}").get("message", "")
        except (ValueError, AttributeError):
            return self.send_json(400, {"error": "bad request"})
        if self.path == "/new":
            self.chat.new()
            return self.send_json(200, {})
        if self.path == "/reply" and isinstance(message, str) and message.strip():
            return self.send_json(*self.chat.reply(message.strip()))
        return self.send_json(400, {"error": "Write a message first."})


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False   # on Windows, True would let two programs share the port


def already_open(url: str) -> bool:
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(f"{url}/ping", timeout=3) as response:
            return json.load(response).get("app") == "twin-chat"
    except (OSError, ValueError, AttributeError):
        return False


def stop_when_idle(server: Server, chat: Chat) -> None:
    while chat.busy.locked() or time.monotonic() - chat.last_seen < IDLE_SECONDS:
        time.sleep(5)
    server.shutdown()


def load_model(model: str, url: str) -> None:
    """An empty chat makes Ollama load the model, so the first reply doesn't have to wait for that."""
    try:
        ask_ollama([], model, url)
    except (OSError, KeyError, ValueError):
        pass   # the page says so at the first message


def main() -> int:
    parser = argparse.ArgumentParser(description="Chat with the Twin in the browser, with real names filtered out.")
    parser.add_argument("--names", type=Path, default=Path(__file__).with_name("private_names.txt"))
    parser.add_argument("--model", default="twin-12b")
    parser.add_argument("--url", default="http://127.0.0.1:11434")
    parser.add_argument("--allow-girl", action="store_true", help="don't retry replies that talk to a girl (faster)")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    find_names, problem = None, ""
    try:
        find_names = name_finder(load_private_names(args.names))
    except (OSError, ValueError):
        problem = f"The Twin can't answer: the names list is missing or empty ({args.names}). Without it, real names could be shown."
    chat = Chat(lambda messages: ask_ollama(messages, args.model, args.url), find_names, problem, not args.allow_girl)

    page = f"http://{HOST}:{args.port}"
    try:
        server = Server((HOST, args.port), partial(Handler, chat))
    except OSError:
        if already_open(page):
            return 0 if args.no_browser or webbrowser.open(page) else 1
        server = Server((HOST, 0), partial(Handler, chat))   # another program has our port: take any free one
        page = f"http://{HOST}:{server.server_port}"
    threading.Thread(target=stop_when_idle, args=(server, chat), daemon=True).start()
    if find_names:
        threading.Thread(target=load_model, args=(args.model, args.url), daemon=True).start()
    if not args.no_browser:
        webbrowser.open(page)
    server.serve_forever()
    server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
