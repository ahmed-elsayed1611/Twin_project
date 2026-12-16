"""Step 1 of the faithfulness eval: run RAG on 10 questions and save question + context + answer.

Usage: poetry run python -m tools.collect_faithfulness
Written by Claude (step 1 plumbing, filled in at his request).
"""

import json
import time
from pathlib import Path

from llm_engineering.domain.embedded_chunks import EmbeddedChunk
from llm_engineering.infrastructure.inference_pipeline_api import call_llm_service, get_retriever

QUESTIONS_PATH = Path("data/eval/retrieval_questions.json")
OUTPUT_PATH = Path("data/eval/faithfulness_examples.json")
N = 10


def main() -> None:
    questions = json.loads(QUESTIONS_PATH.read_text())
    answerable = [q for q in questions if q["type"] != "no_answer"][:N]

    examples = []
    for q in answerable:
        query = q["question"]

        documents = get_retriever().search(query, k=3)

        context = EmbeddedChunk.to_context(documents)

        answer = None
        for _attempt in range(5):  # Groq free tier: 8k tokens/min, so wait and retry on 429
            try:
                answer = call_llm_service(query, context)
                break
            except Exception as e:
                if "429" not in str(e):
                    raise
                time.sleep(30)
        time.sleep(30)  # up to ~3.5k tokens per question with max_tokens=1500 -> 2 per minute under 8k/min

        examples.append(
            {
                "question": query,
                "context": context,
                "answer": answer,
                "human_label": None,  # step 2: you set True (faithful) or False
                "human_reason": "",
            }
        )
        print(f"done {len(examples)}/{len(answerable)}")

    OUTPUT_PATH.write_text(json.dumps(examples, indent=2, ensure_ascii=False))
    print(f"saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
