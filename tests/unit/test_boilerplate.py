import json
from pathlib import Path

import pytest

from llm_engineering.application.preprocessing.operations import remove_boilerplate

SHARE = "Share this post\n\n#### A title\nthat continues\n\nexample.substack.com\n\nCopy link\n\nFacebook\n\nEmail\n\nNote\n\nOther\n\n"
RAW_ARTICLES = Path("data/data_warehouse_raw_data/ArticleDocument.json")


def test_substack_keeps_only_the_article() -> None:
    page = (
        f"# An Author\n\nSubscribeSign in\n\n{SHARE}# A title\n\nAn Author\n\nJun 12, 2024\n\n14\n\n{SHARE}2\n\nShare\n\n"
        "Share this post with care: this sentence is the article.\n\n"
        "The batch size is 16.\n\n"
        f"14\n\n{SHARE}Share\n\n#### Discussion about this post\n\n| A reader: nice!\n\nStart WritingGet the app\n"
    )

    assert remove_boilerplate(page) == (
        "Share this post with care: this sentence is the article.\n\nThe batch size is 16."
    )


def test_medium_keeps_only_the_article() -> None:
    page = "TitleOpen in appSign up2.1K13ListenShareThe article.Sign up to discover human stories that deepen"

    assert remove_boilerplate(page) == "The article."


def test_github_blog_menu_is_removed_and_the_first_heading_stays() -> None:
    page = "Name\n\n  * __Menu\n\n## **Sections**\n\n  * One\n  * Two\n\nThe intro.\n\n## One\n\n  * A point\n"

    assert remove_boilerplate(page) == "The intro.\n\n## One\n\n  * A point"


def test_newsletter_greeting_and_adverts_are_removed() -> None:
    page = (
        "_Hello there, I am Paul Iusztin 👋🏼_\n\n_Within this newsletter, I will help you decode complex topics about ML &\n"
        "MLOps one week at a time 🔥_\n\nThe article.\n\nThat\u2019s it for today 👾\n\nPaul\n\n* * *\n\n"
        "#### Whenever you\u2019re ready, here is how I can help you:\n\n  1. A course\n"
    )

    assert remove_boilerplate(page) == "The article."


@pytest.mark.parametrize("text", ["", "A plain article.\n\nListen: share it.", "Paul\n\nwrote this."])
def test_other_text_is_unchanged(text) -> None:
    assert remove_boilerplate(text) == text


def test_every_stored_article_keeps_its_text() -> None:
    """The rules once emptied two articles completely, so each one must keep at least 60% of its characters."""

    for article in json.loads(RAW_ARTICLES.read_text(encoding="utf-8")):
        content = article["content"]["Content"]
        cleaned = remove_boilerplate(content)

        assert len(cleaned) > 0.6 * len(content), article["link"]
        assert "This site requires JavaScript" not in cleaned
        assert "Recommended from Medium" not in cleaned
