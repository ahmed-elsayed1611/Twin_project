"""Removes what the websites put around an article: menus, share buttons, comments, "read next" lists and the
newsletter's fixed greeting and adverts. These lines are the same in up to 69 of the 76 articles, so in the search
they are chunks about nothing.

Every rule looks for a fixed text of one website. Text without it is returned unchanged.
"""

import re

# Substack prints this block three times: above the title, under it, and after the article. The numbers around it count
# likes and comments.
SUBSTACK_SHARE_BLOCK = re.compile(
    r"(?:^\d+\n+)?^Share this post\n+(?:.+\n+){1,6}?Copy link\n+Facebook\n+Email\n+Note\n+Other\b(?:\n+\d+$)?(?:\n+Share$)?",
    flags=re.MULTILINE,
)
# The block under the title starts this early, also with a long title and subtitle.
SUBSTACK_HEADER_LENGTH = 1000

MEDIUM_HEADER = re.compile(r"\A.{0,1000}?ListenShare", flags=re.DOTALL)
MEDIUM_FOOTER = "Sign up to discover human stories"

# mlabonne.github.io: the menu, then the article's own table of contents.
GITHUB_BLOG_HEADER = re.compile(r"\A[\s\S]{0,3000}?^## \*\*Sections\*\*\n+(?: *\* .*\n+)+", flags=re.MULTILINE)

FIXED_TEXTS = [
    re.compile(pattern, flags=re.MULTILINE)
    for pattern in (
        # Paul Iusztin's newsletter
        r"^\s*_Hello there, I am Paul Iusztin.*_\s+_Within this newsletter, I will help you decode[^_]*_$",
        r"^\s*_Decoding ML Notes_$",
        r"^That\u2019s it for today.*$",
        r"^See you next Thursday at 9:00.*$",
        r"^Have a fantastic weekend!.*$",
        r"^…and see you next week for[^🔥]*🔥$",
        r"^#### Whenever you\u2019re ready, here is how I can help you:$[\s\S]*\Z",  # adverts, always the last part
        r"^Paul$[\s*]*\Z",
        r"^(?:#+ Images\s+)?If not otherwise stated, all images are created by the author\.$",
        # Maxime Labonne's blog
        r"^Pre-order the \*\*LLM Engineer\u2019s Handbook\*\*[^👇]*👇$",
        r"^__Copyright \d{4}, Maxime Labonne$",
    )
]


def remove_boilerplate(text: str) -> str:
    text = _keep_substack_article(text)
    text = _keep_medium_article(text)
    text = GITHUB_BLOG_HEADER.sub("", text)
    for pattern in FIXED_TEXTS:
        text = pattern.sub("", text)

    return text.strip()


def _keep_substack_article(text: str) -> str:
    """The article is what stands between the share block under the title and the next one."""

    blocks = list(SUBSTACK_SHARE_BLOCK.finditer(text))
    header = [block for block in blocks[:2] if block.start() < SUBSTACK_HEADER_LENGTH]
    footer = blocks[len(header) :]

    start = header[-1].end() if header else 0
    end = footer[0].start() if footer else len(text)

    return text[start:end]


def _keep_medium_article(text: str) -> str:
    header = MEDIUM_HEADER.match(text)
    if header is None:
        return text

    return text[header.end() :].split(MEDIUM_FOOTER)[0]
