"""Tests for tools/chat_twin.py and tools/people_guard.py (made-up names, no Ollama needed)."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))

from chat_twin import answer, name_finder  # noqa: E402
from reply_filter import FALLBACKS  # noqa: E402

FIND = name_finder(["أسامة", "Zakaria", "نسرين هدى"])


class NameTests(unittest.TestCase):
    def test_a_private_name_is_found_however_it_is_spelled(self):
        for reply in ("كلم أسامة", "كلم اسامه؟", "يااسامة تعالي", "واسامه جه", "أُسَامة", "اســـامة", "نسرين\nهدي", "ask zakaria"):
            self.assertIn("private_name", FIND(reply), reply)

    def test_other_words_pass(self):
        for reply in ("الحمدلله بخير", "هكون ف البلد\nإن شاء الله", "سامسونج", "مبروك 🎊"):
            self.assertEqual(FIND(reply), [], reply)

    def test_a_name_that_looks_like_an_everyday_word_counts_only_as_written_in_the_list(self):
        find = name_finder(["على"])
        self.assertEqual(find("حطه علي الترابيزة"), [])
        self.assertEqual(find("كلم على"), ["private_name"])

    def test_a_list_of_people_or_a_full_name_is_found_without_the_list(self):
        self.assertIn("name_list", FIND("خرجت مع هاني وبعدين سمر وكمان وليد"))
        self.assertIn("full_name", FIND("اسمه هاني وليد كريم طارق عادل كمال"))

    def test_an_empty_list_is_refused(self):
        with self.assertRaises(ValueError):
            name_finder([" "])


class AnswerTests(unittest.TestCase):
    def test_a_leaking_reply_is_never_shown_or_kept(self):
        replies, history = iter(["كنت مع اسامه", "كنت ف البيت"]), []
        reply, outcome = answer(history, "كنت فين؟", lambda messages: next(replies), FIND)
        self.assertEqual((reply, outcome["rejected"]), ("كنت ف البيت", [["private_name"]]))
        self.assertNotIn("اسامه", str(history))

    def test_a_stock_answer_after_three_leaks(self):
        reply, outcome = answer([], "كنت مع مين؟", lambda messages: "كنت مع اسامه", FIND)
        self.assertIn(reply, FALLBACKS)
        self.assertEqual((outcome["attempts"], outcome["fallback"]), (3, True))

    def test_the_model_gets_the_last_four_messages_and_the_new_one(self):
        seen, history = [], []
        for number in range(4):
            answer(history, f"رسالة {number}", lambda messages: seen.append(messages) or "تمام", FIND)
        self.assertEqual([m["content"] for m in seen[-1]], ["رسالة 1", "تمام", "رسالة 2", "تمام", "رسالة 3"])

    def test_a_reply_that_talks_to_a_girl_is_tried_again(self):
        replies = iter(["انتي فين؟", "انت فين؟"])
        reply, outcome = answer([], "ازيك", lambda messages: next(replies), FIND)
        self.assertEqual((reply, outcome["girl_tries"], outcome["still_girl"]), ("انت فين؟", 1, False))

    def test_the_girl_check_never_lets_a_name_through(self):
        replies = iter(["انتي فين؟", "انتي مع اسامه؟", "كنت مع اسامه"])
        reply, outcome = answer([], "ازيك", lambda messages: next(replies), FIND)
        self.assertEqual((reply, outcome["still_girl"], len(outcome["rejected"])), ("انتي فين؟", True, 2))

    def test_the_girl_check_can_be_turned_off(self):
        replies = iter(["انتي مع اسامه؟", "انتي فين؟"])
        self.assertEqual(answer([], "ازيك", lambda messages: next(replies), FIND, avoid_girl=False)[0], "انتي فين؟")


class ProgramTests(unittest.TestCase):
    def test_it_does_not_start_without_names(self):
        with tempfile.TemporaryDirectory() as folder:
            empty = Path(folder, "names.txt")
            empty.write_text("# nothing\n", encoding="utf-8")
            for path in (empty, Path(folder, "missing.txt")):
                run = subprocess.run([sys.executable, TOOLS / "chat_twin.py", "--names", path, "--once", "x"], capture_output=True)
                self.assertEqual(run.returncode, 1)
                self.assertIn(b"Not started", run.stdout)

    def test_people_guard_is_the_live_code(self):
        live = (TOOLS.parents[1] / "llm_engineering/model/inference/name_guard.py").read_text(encoding="utf-8")
        copy = (TOOLS / "people_guard.py").read_text(encoding="utf-8")
        for start, end in (("ARABIC = ", "@cache"), ("    words = WORD.findall", "    pattern = _private_pattern")):
            self.assertIn(live[live.index(start):live.index(end)].strip(), copy)


if __name__ == "__main__":
    unittest.main()
