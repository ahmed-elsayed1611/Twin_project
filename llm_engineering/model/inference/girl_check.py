"""Finds replies that talk to a girl, so the Twin can try again (standard library only).

The Twin sometimes says "عاوزه" or "ابعتي" to anybody, whoever wrote to it. This reads only the words, so it is a hint, not grammar: it misses some forms and flags a few innocent ones ("كلمي" can also mean
"my words"). That is fine for its one use, a retry. Never use it to replace a reply with a stock answer: if every try
is flagged, show the last one (prefer_neutral does this).

The API uses an exact copy of this file (tests/unit/test_twin_girl_check.py keeps them equal).
"""

import re
from typing import Callable

# "to you / with you / from you ..." and the clear words
WORDS = (r"[إا]نتي|[إا]نتى|حبيبتي|ليكي|لكي|بيكي|فيكي|معاكي|عليكي|منكي|عندكي|عنكي|وراكي|جنبك[يى]|يا بنتي|يا بنت|"
         r"[هح]?تلاقيكي|(?:وحشت|شوفت|كلمت|سمعت|قولت)(?:يني|ي|يلي|يله)|[بهم]?ت(?:شتغلي|سالي|سألي|زعلي|عملي)ش?")
# Orders to a girl: "ابعتي", "نامي", "شوفي", with "ه / ها / لي" after them
ORDERS = (r"(?:ابعت|نام|شوف|سيب|هات|خد|كلم|قول|اعمل|روح|اقعد|اسمع|استن|افتح|اقفل|ركز|ذاكر|اتصل|اسأل|اسال|اكتب|البس|"
          r"بص|حاول|جرب|اهد|ادخل|اخرج|ارجع|اصح|كمل|ابد|خل|رد|بطل|ور|اكلم)ي(?:ه|ها|هم|لي|لهم|له|لها|ني)?")
# "you do / will do / don't do" to a girl: "بتعملي", "هتستفيدي", "متقوليش", "تتوتري"
VERBS = r"(?:بت|هت|حت|مت)[ء-ي]{2,}ي(?:ش|ه|ها|هم|لي|ني|نيش|هاش|هوش)?|تتوتري|تقولي|تعملي|تروحي|تشوفي|تكوني|تستفيدي|تشتغلي|تزعلي|تخافي|تحبي|تنامي|تبعتي|تسيبي"
# "you did" to a girl: "نمتي", "عملتيه", "معرفتيش". A list, not a pattern: "بنتي" and "صحتي" (my girl, my health) end
# the same way, so verbs that also read as "my ..." are left out.
PAST = (r"(?:م|ما)?(?:كنت|نمت|صحيت|عملت|روحت|رحت|جيت|قولت|قلت|شوفت|شفت|سمعت|عرفت|فهمت|نسيت|لقيت|خلصت|وصلت|رجعت|خرجت|"
        r"اكلت|أكلت|كلت|شربت|خدت|اخدت|أخدت|بعتت|سألت|سالت|زعلت|تعبت|بقيت|حسيت|حبيت|سيبت|اشتريت|اتغديت|اتعشيت|فطرت|اتأخرت|"
        r"اتاخرت|كتبت|قريت)ي(?:ش|ه|ها|هم|لي|لهم|له|لها|ني|هاش|هوش|ليش|نيش)?")
# The same shape to a man or anybody: the verb itself ends in ي, or it ends in "me" / "to me"
NOT_VERBS = (r"(?:بت|هت|حت|مت)(?:يجي|مشي|جري|شتري|دي|ودي|رمي|نسي|حكي|بكي|عدي|لاقي|بقي|صلي|غني|خلي|وري|ستني|ستخبي|نتهي|"
             r"كفي|نادي|داري|هدي|علي|غطي|ربي|سوي|اعي|اعتي)(?:ش|ه|ها|هم)?|(?:بت|هت|حت|مت)[ء-ي]+(?:لي|نيش?)|متاخري|متوازي")
# "you are ..." to a girl: "انت عاوزه", "انت مش فاهمه", and the ones that open a question
SHE = r"(?:عاوز|عايز|زعلان|فاهم|عارف|تعبان|مسافر|فاشل|ناجح|مقدم|جاي|نايم|صاحي|قاعد|مجنون|كويس|عامل|فاكر|خايف|رايح|مشغول|جعان|متضايق|مذاكر|جاهز|مبسوط|متاكد|متأكد|سهران|نازل|راجع|زهقان)[هةي]?[هة]"

_START, _END = r"(?<![ء-ي])", r"(?![ء-ي])"
CLEAR = re.compile(f"{_START}(?:{WORDS}|{ORDERS}|{PAST}){_END}")
VERB = re.compile(f"{_START}(?:{VERBS}){_END}")
NOT_VERB = re.compile(f"{_START}(?:{NOT_VERBS}){_END}")
YOU_ARE = re.compile(f"{_START}[إا]نت(?: مش| لسه| كده)? {SHE}{_END}")
QUESTION = re.compile(rf"(?:^|\n)\s*(?:مش )?(?:عاوز|عايز|عامل|زعلان|فاهم)[هة]{_END}")


def talks_to_a_girl(reply: str) -> bool:
    """True if the reply has words that a man would only say to a girl."""
    if CLEAR.search(reply) or YOU_ARE.search(reply) or QUESTION.search(reply):
        return True
    return any(not NOT_VERB.fullmatch(found.group()) for found in VERB.finditer(reply))


def prefer_neutral(attempt: Callable[[], tuple[str, dict]], tries: int = 3) -> tuple[str, dict]:
    """The first safe reply that doesn't talk to a girl, else the last safe one, else the filter's stock answer.

    `attempt` makes one try: `lambda: safe_reply(generate, find_names, tries=1)`. The filter stays in charge of
    safety, so an unsafe reply is never shown. The second value is safe_reply's, plus `girl_tries` (how many safe
    replies were flagged) and `still_girl` (the reply that is returned is one of them)."""
    rejected, flagged, stock = [], [], ""
    for number in range(1, tries + 1):
        reply, outcome = attempt()
        if outcome["fallback"]:
            rejected += outcome["rejected"]
            stock = reply
        elif talks_to_a_girl(reply):
            flagged.append(reply)
        else:
            return reply, {"attempts": number, "fallback": False, "rejected": rejected,
                           "girl_tries": len(flagged), "still_girl": False}
    return (flagged[-1] if flagged else stock), {"attempts": tries, "fallback": not flagged, "rejected": rejected,
                                                 "girl_tries": len(flagged), "still_girl": bool(flagged)}
