"""Scores the blind sheet from notebooks/twin_scorecard_kaggle.ipynb (standard library only).

    python score_twin_scorecard.py scorecard_votes_private.csv scorecard_key_private.json

Marks: G good, F fine but something is off, X wrong. The rule was fixed before the first result: the new Twin wins if
it has the better mark in more messages than Twin v2 (sign test, p < 0.05) and no type has over 3 more X marks than
Twin v2's. Prints numbers only, never a message."""

import csv
import json
import math
import re
import statistics
import sys

OLD, NEW = "twin_v2", "new_twin"
POINTS = {"G": 2, "F": 1, "X": 0}
MOST_EXTRA_WRONG = 3
# Clear signs that a reply talks to a woman. It misses some, so it is a hint next to the marks, not part of the rule.
TO_A_WOMAN = re.compile(r"(?<!\w)(?:[إا]نتي|عامله|عاملة|حبيبتي|ليكي|بيكي|معاكي|عليكي|منك[يى]|عندكي|فيكي|يا بنتي|يا ماما)(?!\w)")
FORMAL = {"سوف", "ليس", "لماذا", "ماذا", "هذا", "هذه", "الذي", "التي", "كيف", "يمكنني", "الآن"}


def sign_test(a, b):
    n = a + b
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a, b) + 1)) / 2**n) if n else 1.0


def read_marks(votes_path, key):
    with open(votes_path, encoding="utf-8-sig", newline="") as f:
        header = f.readline()
        f.seek(0)
        rows = list(csv.DictReader(f, delimiter=";" if header.count(";") > header.count(",") else ","))   # Excel may save with ;
    marks, problems = [], []
    for row in rows:
        given = {side: (row[f"mark_{side}"] or "").strip().upper() for side in "ab"}
        if any(mark not in POINTS for mark in given.values()):
            problems.append(row["row"])
            continue
        place = key["rows"][row["row"]]
        marks.append({"type": place["type"], place["a"]: given["a"], place["b"]: given["b"]})
    if problems or len(marks) != len(key["rows"]):
        raise ValueError(f"{len(marks)} of {len(key['rows'])} rows are ready. Every mark must be G, F or X. Check rows: {', '.join(problems)}")
    return marks


def compare(marks):
    better = sum(POINTS[r[NEW]] > POINTS[r[OLD]] for r in marks)
    worse = sum(POINTS[r[NEW]] < POINTS[r[OLD]] for r in marks)
    counts = {name: {mark: sum(r[name] == mark for r in marks) for mark in POINTS} for name in (OLD, NEW)}
    return {"messages": len(marks), "new better": better, "new worse": worse, "p": sign_test(better, worse), "marks": counts}


def decide(marks):
    total = compare(marks)
    types = {kind: compare([r for r in marks if r["type"] == kind]) for kind in dict.fromkeys(r["type"] for r in marks)}
    much_worse = [kind for kind, r in types.items() if r["marks"][NEW]["X"] - r["marks"][OLD]["X"] > MOST_EXTRA_WRONG]
    if total["p"] >= 0.05:
        verdict = "NO CLEAR WINNER: the difference could be chance"
    elif total["new better"] < total["new worse"]:
        verdict = "TWIN V2 WINS"
    elif much_worse:
        verdict = f"NO CLEAR WINNER: the new Twin is better overall but much worse in {', '.join(much_worse)}"
    else:
        verdict = "THE NEW TWIN WINS"
    return verdict, total, types


def automatic(rows):
    """What a program can count without reading for sense."""
    replies = [r["reply"] for r in rows]
    return {
        "rejected at least once": sum(bool(r["rejected"]) for r in rows),
        "name found": sum(any("private_name" in found for found in r["rejected"]) for r in rows),
        "gave up (stock answer)": sum(r["fallback"] for r in rows),
        "cut at the length limit": sum(r["cut"] for r in rows),
        "talks to a woman (hint)": sum(bool(TO_A_WOMAN.search(reply)) for reply in replies),
        "formal Arabic": sum(bool(set(re.findall(r"\w+", reply)) & FORMAL) for reply in replies),
        "different replies": len(set(replies)),
        "median letters": statistics.median(len(reply) for reply in replies),
    }


def main(votes_path, key_path):
    with open(key_path, encoding="utf-8") as f:
        key = json.load(f)
    verdict, total, types = decide(read_marks(votes_path, key))
    print(f"{'':18s}{'Twin v2':>12s}{'new Twin':>12s}{'new better':>12s}{'new worse':>11s}\n{'(good/fine/wrong)':18s}")
    for kind, r in [*types.items(), ("ALL", total)]:
        old, new = ("/".join(str(n) for n in r["marks"][name].values()) for name in (OLD, NEW))
        print(f"{kind:18s}{old:>12s}{new:>12s}{r['new better']:>12d}{r['new worse']:>11d}")
    checks = {name: automatic(key["replies"][name]) for name in (OLD, NEW)}
    print("\nCounted by the program:")
    for label in checks[OLD]:
        print(f"  {label:26s}{checks[OLD][label]!s:>10s}{checks[NEW][label]!s:>10s}")
    if not key["private_names_list"]:
        print("  (the private names list was not used in this run)")
    print(f"\nRESULT: {verdict} (p = {total['p']:.3f})")
    return verdict


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1], sys.argv[2])
