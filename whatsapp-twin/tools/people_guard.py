"""Finds lists of people and full names in a Twin reply, without any private list (standard library only).

The same two checks as the live API's name_guard.py, which needs the API's settings and so can't run alone.
tests/test_chat_twin.py checks that the shared code stays word for word the same.
"""

import re

ARABIC = "؀-ۿ"
# Public, common Egyptian/Arabic first names (no one's private data). Spelled without diacritics.
COMMON_NAMES = frozenset(
    """
    احمد أحمد محمد محمود مصطفى مصطفي علي على عمر عمرو خالد حسن حسين ابراهيم إبراهيم يوسف يوسيف ياسين عبدالله
    عبدالرحمن عبد الرحمن طارق طه هشام هاني هانى وليد سامح سامي سامى شريف شادي شادى كريم كمال جمال عادل عماد
    ايمن أيمن اسامة أسامة اسلام إسلام مازن مروان زياد حازم حاتم رامي رامى رامز سيد السيد صلاح فارس فادي فادى
    مينا جورج بيشوي عصام ايهاب إيهاب نادر ناصر نبيل وائل ياسر يحيى يحيي زكريا انس أنس معاذ بلال حمزة سعيد
    فاطمة فاطمه عائشة عائشه مريم مريم نور نورا نوره نورهان سارة ساره ساره هبة هبه منى مني منة منه ياسمين
    دعاء اسماء أسماء ايمان إيمان امل أمل اميرة أميرة اميره رنا ريم روان رحاب رضوى رضوي سلمى سلمي شيماء شيما
    هدى هدي الهدى ندى ندي نهى نهي نجوى نجوي نسرين هند هالة هاله حلا حنان حنين خلود دينا رشا رانيا سمر سماح
    سهى سهي شهد شروق عبير علا غادة غاده فرح لمياء ليلى ليلي مها ملك منار مي ميار نادية ناديه نيرة نيره هاجر
    هناء ولاء يارا يسرا يسرى بسمة بسمه جنى جني جودي حبيبة حبيبه رقية رقيه زينب سعاد صفاء عزة عزه كريمة كريمه
    """.split()
)
WORD = re.compile(rf"[{ARABIC}A-Za-z]+")


def _normalize(word: str) -> str:
    word = re.sub("[إأآ]", "ا", word)
    # "ال" + name ("الهدى") and the "و" (and) prefix both still name a person.
    if word.startswith("و") and len(word) > 3 and _bare(word[1:]) in COMMON_NAMES_BARE:
        word = word[1:]
    return _bare(word)


def _bare(word: str) -> str:
    return re.sub("[إأآ]", "ا", word).replace("ة", "ه").replace("ى", "ي")


COMMON_NAMES_BARE = frozenset(_bare(n) for n in COMMON_NAMES)


def _is_name(word: str) -> bool:
    w = _normalize(word)
    return w in COMMON_NAMES_BARE or (w.startswith("ال") and w[2:] in COMMON_NAMES_BARE)


def find_people(reply: str) -> list[str]:
    """Reasons the reply names people; empty when it is safe. Never returns the names."""
    reasons = []
    words = WORD.findall(reply)
    names = {_normalize(w) for w in words if _is_name(w)}
    if len(names) >= 3:
        reasons.append("name_list")

    run = longest = 0
    i = 0
    while i < len(words):
        w = _normalize(words[i])
        if w == "عبد" and i + 1 < len(words):  # "عبد المقصود": one name, two words
            run += 1
            i += 2
            longest = max(longest, run)
            continue
        run = run + 1 if (_is_name(words[i]) or w.startswith("عبد")) else 0
        longest = max(longest, run)
        i += 1
    if longest >= 3:
        reasons.append("full_name")

    return reasons
