"""Steps 3-4 of the faithfulness eval: an LLM judge grades each answer, then we measure agreement with the human labels.

Usage: poetry run python -m tools.faithfulness_judge
Written by Claude; judge prompt rules from Ahmed.
"""

import json
import time
from pathlib import Path

from openai import OpenAI

from llm_engineering import settings

EXAMPLES_PATH = Path("data/eval/faithfulness_examples.json")
# A different model from the one that wrote the answers (openai/gpt-oss-120b): a model tends to grade its own work too kindly.
JUDGE_MODEL = "qwen/qwen3.8-27b"

# BLANK 1: write the judge's instructions. It must:
#   - say what "faithful" means (every claim supported by the context; extra general explanation is OK)
#   - say that facts/tools/recommendations NOT in the context make it unfaithful, even if true in real life
#   - ask for ONLY a JSON object: {"faithful": true/false, "reason": "<one sentence>"}
JUDGE_PROMPT = """You are checking an AI answer against the CONTEXT it was given.

An answer is FAITHFUL if every fact, number, name and tool in it can be found in the CONTEXT.
An answer is NOT FAITHFUL if it states any fact, number, name or tool that is not in the CONTEXT,
even if that fact is true in real life.
General explanations are OK: describing in general terms what a concept from the CONTEXT means is FAITHFUL,
as long as the answer does not credit it to the source.
It is NOT FAITHFUL when the answer credits something to the source ("the article says", "based on X's notes",
"the author recommends") that the CONTEXT does not contain, or names specific tools, numbers or settings
that the CONTEXT never mentions.
If the answer says the CONTEXT does not contain the answer, instead of guessing, that is FAITHFUL.

Reply with ONLY this JSON, nothing else:
{{"faithful": true or false, "reason": "one sentence"}}

CONTEXT:
{context}

ANSWER:
{answer}
"""


def judge(client: OpenAI, context: str, answer: str) -> dict:
    response = client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(context=context, answer=answer)}],
        temperature=0,  # a judge should give the same verdict every time
    )
    text = response.choices[0].message.content

    # BLANK 2: turn the model's text into a Python dict (one line)
    # Keep only the {...} part, in case the model wraps the JSON in text or code fences
    verdict = json.loads(text[text.find("{") : text.rfind("}") + 1])

    return verdict


def main() -> None:
    examples = json.loads(EXAMPLES_PATH.read_text())
    client = OpenAI(api_key=settings.OPENAI_API_KEY, base_url=settings.OPENAI_BASE_URL)

    matches = 0
    for i, ex in enumerate(examples):
        verdict = judge(client, ex["context"], ex["answer"])
        ex["judge_label"] = verdict["faithful"]
        ex["judge_reason"] = verdict["reason"]

        # BLANK 3: if the judge agrees with the human label, add 1 to matches
        if ex["judge_label"] == ex["human_label"]:
            matches += 1

        print(f"{i}: human={ex['human_label']} judge={ex['judge_label']} | {ex['judge_reason']}")
        time.sleep(30)  # Groq free tier: 8k tokens/minute

    # BLANK 4: agreement = share of examples where judge and human agree (a number between 0 and 1)
    agreement = matches / len(examples)
    print(f"\nAgreement: {agreement:.0%} ({matches}/{len(examples)})")

    # The RAG's score (the judge was checked at 90% agreement, so its verdicts stand in for labels on new answers)
    faithful = sum(1 for ex in examples if ex["judge_label"] is True)
    print(f"Faithfulness (judge): {faithful / len(examples):.0%} ({faithful}/{len(examples)})")

    EXAMPLES_PATH.write_text(json.dumps(examples, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
