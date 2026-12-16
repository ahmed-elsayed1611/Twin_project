"""Temperature test: the same prompt 3 times at temperature 0, 0.7 and 1.2.

Usage: poetry run python -m tools.temperature_test
Written by Claude (at Ahmed's request).
"""

import time

from openai import OpenAI

from llm_engineering import settings

MODEL = "openai/gpt-oss-120b"
PROMPT = "Give me a name for a coffee shop in Cairo and one sentence why. Answer in one line."
TEMPERATURES = [0, 0.7, 1.2]
RUNS = 3


def main() -> None:
    client = OpenAI(api_key=settings.OPENAI_API_KEY, base_url=settings.OPENAI_BASE_URL)

    for t in TEMPERATURES:
        print(f"\n=== temperature {t} ===")
        for run in range(1, RUNS + 1):
            response = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": PROMPT}],
                temperature=t,
                max_tokens=600,  # gpt-oss "thinks" first, and thinking tokens count too
                reasoning_effort="low",
            )
            print(f"run {run}: {response.choices[0].message.content.strip()}")
            time.sleep(5)  # Groq free tier: 8k tokens per minute


if __name__ == "__main__":
    main()
