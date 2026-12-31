"""Tests for tools/chat_page.py (made-up names, a fake model, no Ollama needed)."""

import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import chat_page  # noqa: E402
from chat_page import Chat, Handler, Server  # noqa: E402
from chat_twin import name_finder  # noqa: E402
from reply_filter import FALLBACKS  # noqa: E402

FIND = name_finder(["أسامة"])


class PageTests(unittest.TestCase):
    def open(self, ask, find_names=FIND, problem=""):
        self.chat = Chat(ask, find_names, problem)
        server = Server(("127.0.0.1", 0), partial(Handler, self.chat))
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.url = f"http://127.0.0.1:{server.server_port}"

    def call(self, path, data=None, **headers):
        body = None if data is None else json.dumps(data).encode()
        request = urllib.request.Request(self.url + path, body, {"Content-Type": "application/json", **headers})
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=5) as response:
                return response.status, response.read().decode()
        except urllib.error.HTTPError as error:
            with error:
                return error.code, error.read().decode()

    def test_a_name_never_reaches_the_page(self):
        self.open(lambda messages: "كنت مع اسامه")
        status, body = self.call("/reply", {"message": "كنت فين؟"})
        data = json.loads(body)
        self.assertEqual((status, data["stopped"], data["stock"]), (200, 3, True))
        self.assertIn(data["reply"], FALLBACKS)
        self.assertNotIn("اسامه", json.dumps(data, ensure_ascii=False))

    def test_the_chat_is_remembered_until_a_new_one(self):
        seen = []
        self.open(lambda messages: seen.append([m["content"] for m in messages]) or "تمام")
        for message in ("عندي امتحان", "انا خايف"):
            self.call("/reply", {"message": message})
        self.call("/new", {})
        self.call("/reply", {"message": "ازيك"})
        self.assertEqual(seen, [["عندي امتحان"], ["عندي امتحان", "تمام", "انا خايف"], ["ازيك"]])

    def test_no_names_list_means_no_reply(self):
        self.open(lambda messages: self.fail("the model was asked"), find_names=None, problem="no list")
        self.assertEqual(self.call("/reply", {"message": "ازيك"}), (503, '{"error": "no list"}'))

    def test_other_websites_are_refused(self):
        self.open(lambda messages: self.fail("the model was asked"))
        for headers in ({"Origin": "https://example.com"}, {"Host": "example.com"}, {"Content-Type": "text/plain"}):
            self.assertEqual(self.call("/reply", {"message": "ازيك"}, **headers)[0], 403, headers)
        self.assertEqual(self.call("/", Host="example.com")[0], 403)

    def test_one_reply_at_a_time_and_a_failed_one_is_not_remembered(self):
        def broken(messages):
            self.assertEqual(self.call("/reply", {"message": "تاني"})[0], 409)
            raise OSError("Ollama is closed")

        self.open(broken)
        self.assertEqual(self.call("/reply", {"message": "ازيك"})[0], 502)
        self.assertEqual((self.chat.history, self.chat.busy.locked()), ([], False))

    def test_it_stops_after_the_page_is_closed(self):
        self.open(lambda messages: "تمام")
        self.assertEqual(self.call("/")[0], 200)
        self.chat.last_seen -= chat_page.IDLE_SECONDS + 1
        stopped = []
        chat_page.stop_when_idle(type("Fake", (), {"shutdown": lambda self: stopped.append(True)})(), self.chat)
        self.assertEqual(stopped, [True])


if __name__ == "__main__":
    unittest.main()
