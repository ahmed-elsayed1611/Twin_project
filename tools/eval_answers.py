"""Ask a running RAG API real questions and score the whole answer, not only the search.

Usage: poetry run python -m tools.eval_answers --url https://twin-rag-api.vercel.app --out data/eval/answers_<date>.json

What it measures, without an LLM judge, so the same answers always get the same score:
- answered: a question the articles cover gets an answer, not "The context doesn't cover this."
- right fact: the answer contains the number or name from the article (questions with `facts` only)
- right article: for the same questions, the answer cites [n], and source n is an article that has that fact. Some
  articles are in the database twice (Medium and Substack), so a question can have two right links
- refused: a question the articles don't cover gets the refusal, with no sources

One question costs about 2,000 tokens, and Groq's free plan allows about 100 questions a day for the whole site, so
the set is small (30 questions, about 9 minutes). Don't run it on every pull request.
"""

import argparse
import json
import math
import re
import time
import unicodedata
from pathlib import Path

import httpx

QUESTIONS_PATH = Path("data/eval/answer_questions.json")
REFUSAL = "the context doesn't cover this"
SECONDS_BETWEEN = 17  # under the site's 5 questions a minute and Groq's 8,000 tokens a minute


def plain(text: str) -> str:
    """Same letters for the same thing: the model writes special hyphens, spaces and apostrophes."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub("[\u2010-\u2015\u2212]", "-", text).replace("\u2019", "'")

    return re.sub(r"(?<=\d)[, ](?=\d{3}(?!\d))", "", text)  # 35,476 -> 35476


def has_fact(answer: str, facts: list[str]) -> bool:
    answer = re.sub(r"\[\d+\]", " ", plain(answer))  # a citation [7] is not the fact "7"

    return any(re.search(rf"(?<![\w.]){re.escape(plain(fact))}(?!\w|\.\d)", answer) for fact in facts)


def score(question: dict, answer: str, sources: list[dict]) -> dict[str, bool]:
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    refused = REFUSAL in plain(answer) and not cited
    if question["type"] == "no_answer":
        return {"refused": refused and not sources}

    result = {"answered": not refused}
    if question["facts"]:
        result["right fact"] = has_fact(answer, question["facts"])
        result["right article"] = any(s["id"] in cited and s["link"] in question["links"] for s in sources)

    return result


def ask(client: httpx.Client, question: str) -> dict:
    for _ in range(4):
        response = client.post("/rag", json={"query": question})
        if response.status_code != 429:
            break
        time.sleep(int(response.headers.get("Retry-After", 60)))
    response.raise_for_status()

    return response.json()


def interval(good: int, total: int) -> str:
    """95% Wilson interval: how far the real score can be from this small sample."""
    z, p = 1.96, good / total
    middle = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)

    return f"{max(0, middle - half):.0%} to {min(1, middle + half):.0%}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    questions = {question["id"]: question for question in json.loads(QUESTIONS_PATH.read_text())}
    # A second run continues where the first one stopped, and scores the saved answers again without asking twice.
    rows = json.loads(args.out.read_text()) if args.out.exists() else []
    done = {row["id"] for row in rows}
    with httpx.Client(base_url=args.url, timeout=90) as client:
        for question in questions.values():
            if question["id"] in done:
                continue
            start = time.perf_counter()
            reply = ask(client, question["question"])
            seconds = round(time.perf_counter() - start, 1)
            rows.append({"id": question["id"], "seconds": seconds, **reply})
            args.out.write_text(json.dumps(rows, indent=2, ensure_ascii=False))
            print(f"{len(rows)} of {len(questions)}", flush=True)
            time.sleep(SECONDS_BETWEEN)

    rows = [row for row in rows if row["id"] in questions]
    results = {row["id"]: score(questions[row["id"]], row["answer"], row["sources"]) for row in rows}
    for name in ("answered", "right fact", "right article", "refused"):
        values = {id_: result[name] for id_, result in results.items() if name in result}
        good = sum(values.values())
        print(f"{name:14} {good:2} of {len(values):2}   real score probably {interval(good, len(values))}")
        for id_ in (id_ for id_, passed in values.items() if not passed):
            print(f"               missed {id_}: {questions[id_]['question']}")
    print(f"median time    {sorted(row['seconds'] for row in rows)[len(rows) // 2]} s")


if __name__ == "__main__":
    main()
