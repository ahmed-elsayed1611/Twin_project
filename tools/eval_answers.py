"""Ask a running RAG API real questions and score the whole answer, not only the search.

Usage: poetry run python -m tools.eval_answers --url https://twin-rag-api.vercel.app --out data/eval/answers_<date>.json

After a change to the RAG, add `--compare data/eval/answers_<earlier date>.json` to see which questions got better or
worse. Use a new --out file for every run: an existing file is continued, not asked again.

What it measures, without an LLM judge, so the same answers always get the same score:
- answered: a question the articles cover gets an answer, not "The context doesn't cover this."
- right fact: the answer contains the number or name from the article (questions with `facts` only)
- right article: the answer cites [n], and source n is an article that has that fact (questions with `links` only). Some
  articles are in the database twice (Medium and Substack), so a question can have two right links
- all right: every check of the question passed. This is the number to watch
- refused: a question the articles don't cover gets the refusal, with no sources

One question costs about 2,000 tokens, and Groq's free plan allows about 100 questions a day for the whole site, so
the set is small (31 questions, about 9 minutes). Don't run it on every pull request.
"""

import argparse
import json
import math
import re
import statistics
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


def same_article(link: str) -> str:
    """The address without what follows "?": Substack adds a tracking code there."""
    return link.split("?")[0].rstrip("/")


def score(question: dict, answer: str, sources: list[dict]) -> dict[str, bool]:
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    refused = REFUSAL in plain(answer) and not cited
    if question["type"] == "no_answer":
        result = {"refused": refused and not sources}
    else:
        result = {"answered": bool(answer.strip()) and not refused}
        if question["facts"]:
            result["right fact"] = has_fact(answer, question["facts"])
        if question["links"]:
            right = {same_article(link) for link in question["links"]}
            result["right article"] = any(s["id"] in cited and same_article(s["link"]) in right for s in sources)

    return {**result, "all right": all(result.values())}


def ask(client: httpx.Client, question: str) -> dict:
    for _ in range(4):
        start = time.perf_counter()  # again on every try: waiting for the limit is not the site's answer time
        response = client.post("/rag", json={"query": question})
        seconds = round(time.perf_counter() - start, 1)
        if response.status_code != 429:
            break
        time.sleep(int(response.headers.get("Retry-After", 60)))
    response.raise_for_status()

    return {"seconds": seconds, **response.json()}


def read_rows(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def score_all(questions: dict[int, dict], rows: list[dict]) -> dict[int, dict[str, bool]]:
    return {
        row["id"]: score(questions[row["id"]], row["answer"], row["sources"]) for row in rows if row["id"] in questions
    }


def changes(before: dict[int, dict[str, bool]], after: dict[int, dict[str, bool]]) -> tuple[list[int], list[int]]:
    """Questions that are all right now and were not before, and the other way round."""
    both = [id_ for id_ in after if id_ in before]
    better = [id_ for id_ in both if after[id_]["all right"] and not before[id_]["all right"]]
    worse = [id_ for id_ in both if before[id_]["all right"] and not after[id_]["all right"]]

    return better, worse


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
    parser.add_argument("--compare", type=Path, help="the file of an earlier run")
    args = parser.parse_args()

    questions = {question["id"]: question for question in json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))}
    # A second run continues where the first one stopped, and scores the saved answers again without asking twice.
    rows = read_rows(args.out) if args.out.exists() else []
    done = {row["id"] for row in rows}
    with httpx.Client(base_url=args.url, timeout=90) as client:
        for question in questions.values():
            if question["id"] in done:
                continue
            rows.append({"id": question["id"], **ask(client, question["question"])})
            args.out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"{len(rows)} of {len(questions)}", flush=True)
            time.sleep(SECONDS_BETWEEN)

    results = score_all(questions, rows)
    for name in ("answered", "right fact", "right article", "refused", "all right"):
        values = {id_: result[name] for id_, result in results.items() if name in result}
        good = sum(values.values())
        print(f"{name:14} {good:2} of {len(values):2}   real score probably {interval(good, len(values))}")
        if name != "all right":
            for id_ in (id_ for id_, passed in values.items() if not passed):
                print(f"               missed {id_}: {questions[id_]['question']}")
    print(f"median time    {statistics.median(row['seconds'] for row in rows):.1f} s")

    if args.compare:
        better, worse = changes(score_all(questions, read_rows(args.compare)), results)
        print(f"\nAgainst {args.compare.name}: {len(better)} better, {len(worse)} worse")
        for label, ids in (("better", better), ("WORSE", worse)):
            for id_ in ids:
                print(f"  {label:6} {id_}: {questions[id_]['question']}")


if __name__ == "__main__":
    main()
