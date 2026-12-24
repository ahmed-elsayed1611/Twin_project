"""Counts the blind votes from notebooks/pick_base_model_kaggle.ipynb (standard library only).

    python score_blind_votes.py blind_votes_private.csv blind_key.json

Prints numbers only, never a message."""

import csv
import json
import sys
from collections import Counter

QUESTIONS = ("sounds_egyptian", "makes_sense")


def score(votes_path, key_path):
    with open(key_path, encoding="utf-8") as f:
        key = json.load(f)
    with open(votes_path, encoding="utf-8-sig", newline="") as f:
        header = f.readline()
        f.seek(0)
        rows = list(csv.DictReader(f, delimiter=";" if header.count(";") > header.count(",") else ","))   # Excel may save with ;
    counts = {question: Counter() for question in QUESTIONS}
    for row in rows:
        for question in QUESTIONS:
            vote = (row[question] or "").strip().upper()
            if vote in key[row["row"]]:
                counts[question][key[row["row"]][vote]] += 1
            elif vote in ("TIE", ""):
                counts[question]["tie" if vote else "not voted"] += 1
            else:
                raise ValueError(f"Row {row['row']}, {question}: write one of the letters or tie, not {vote!r}")
    return counts


if __name__ == "__main__":
    for question, count in score(sys.argv[1], sys.argv[2]).items():
        print(f"{question}: " + ", ".join(f"{name} {n}" for name, n in count.most_common()))
