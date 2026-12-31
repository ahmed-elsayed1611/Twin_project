"""Tests for tools/girl_check.py (standard library only). Every sentence is made up.

    python -m unittest discover -s tools/tests -v
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from girl_check import talks_to_a_girl

TO_A_GIRL = """انت عاوزه حاجه
انت عاملة ايه؟
انت مش فاهمه
انتي فين
ابعتي الملف
نامي بدري
شوفي كده
سيبي ايه
هاتي معاكي عيش
قوليلهم عادي
متزعليش
متقوليش لحد
مش هتستفيدي حاجه
انت بتشتغلي ولا ايه
بتعملي ايه
ربنا معاكي
هتلاقيكي هناك
وحشتيني
انت زعلانه من حاجه
نمتي كويس؟
صحيتي امتى؟
عملتي ايه
معرفتيش توصلي
قولتيلي ايه
انت مذاكره؟
انت لسه سهرانه""".split("\n")
# to a man, about somebody else, or about the speaker
FINE = """انت عاوز ايه
عامل ايه يا صاحبي
ابعت الملف
متزعلش
ربنا معاك
وحشتني
دا الكتاب بتاعي
العربيه بتاعتي
هتيجي امتى
بتجري كل يوم
هتشتري ايه
متنساش تحكيلي
هتمشي دلوقتي ولا ايه
هتوريني الصور
متسيبنيش لوحدي
الساعه تاني يوم
حاجه تانيه
هي عاوزه تنام
اختي زعلانه مني
امي قالت حاضر
كنت نايم
معايا فلوس
الدكتوره جايه بكره
تقريبا كده
تلاتين جنيه
في التليفون
هكلمك كمان شويه
انا فاهمك
القهوه دي حلوه
هبعتهالك
مش عارف والله
ان شاء الله
بنتي نامت
صحتي كويسه
ذاكرتي ضعيفه
شغلتي صعبه
نمت كويس
انا عملت كده
جدتي تعبانه
انت مذاكر؟
هي مذاكره كويس
mashy ya sa7by
I'm at home
😂😂""".split("\n")


class GirlCheckTests(unittest.TestCase):
    def test_replies_to_a_girl_are_found(self):
        self.assertEqual([r for r in TO_A_GIRL if not talks_to_a_girl(r)], [])

    def test_a_question_on_its_own_line_is_found(self):
        self.assertTrue(talks_to_a_girl("حاضر\nعاوزه كام"))

    def test_other_replies_are_left_alone(self):
        self.assertEqual([r for r in FINE if talks_to_a_girl(r)], [])

    def test_an_empty_reply_is_not_a_girl(self):
        self.assertFalse(talks_to_a_girl(""))


if __name__ == "__main__":
    unittest.main()
