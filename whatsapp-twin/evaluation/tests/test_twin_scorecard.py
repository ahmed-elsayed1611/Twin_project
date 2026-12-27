"""CPU test for notebooks/twin_scorecard_kaggle.ipynb and scripts/score_twin_scorecard.py: the real cells, tiny random models.

Unsloth, 4-bit loading, the two real models and the GPU are not tested here.

    python tests/test_twin_scorecard.py
"""

import contextlib
import csv
import io
import json
import random
import sys
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parents[1] / "supervised-fine-tuning" / "tests"))
sys.path.insert(0, str(HERE.parent / "scripts"))
import score_twin_scorecard as scorer  # noqa: E402
import test_sft_nile_chat_12b as sft_test  # noqa: E402
import torch  # noqa: E402
from harness import install_fakes, make_base, make_tokenizer  # noqa: E402

NOTEBOOK = HERE.parent / "notebooks" / "twin_scorecard_kaggle.ipynb"
check = sft_test.check
SOURCES = ["".join(c["source"]) for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]


def write_inputs(folder, names=None):
    model = sft_test.FastModel.get_peft_model(sft_test.FastModel.from_pretrained("Nile")[0], r=4, lora_alpha=4, lora_dropout=0.0, random_state=0,
                                              target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    for name, p in model.named_parameters():
        if "lora_B" in name:
            p.data = torch.randn_like(p) * 0.5
    model.save_pretrained(folder / "input" / "dpo" / "run" / "best_adapter")
    make_base().save_pretrained(folder / "old")
    make_tokenizer().save_pretrained(folder / "old")
    if names:
        (folder / "input" / "names").mkdir()
        (folder / "input" / "names" / "private_names.txt").write_text(names, encoding="utf-8")


def session(names=None):
    folder = Path(tempfile.mkdtemp())
    write_inputs(folder, names)
    (folder / "working").mkdir()
    install_fakes()
    sys.modules["unsloth"].FastModel = sft_test.FastModel
    replacements = {'"/kaggle/input"': repr(str(folder / "input")), '"/kaggle/working"': repr(str(folder / "working")), '"/tmp/hf"': repr(str(folder / "hf")),
                    'device_map={"": 0}': 'device_map="cpu"', "torch.float16": "torch.float32"}
    space, stdout, unused = {"__name__": "__main__"}, io.StringIO(), set(replacements)
    with contextlib.redirect_stdout(stdout):
        for source in SOURCES:
            source = "\n".join(line for line in source.split("\n") if not line.startswith("!") and '"No GPU' not in line)
            for old, new in replacements.items():
                if old in source:
                    unused.discard(old)
                source = source.replace(old, new)
            exec(compile(source, "<cell>", "exec"), space)
            if "import AutoModelForCausalLM" in source:
                real = space["AutoTokenizer"]
                space["AutoTokenizer"] = types.SimpleNamespace(
                    from_pretrained=lambda place: real.from_pretrained(place) if Path(place).exists() else sft_test.tokenizer_for(place))
                space["snapshot_download"] = lambda *args, **kwargs: str(folder / "old")
    assert not unused, f"the notebook no longer contains {unused}"
    return folder / "working", stdout.getvalue(), space


def fill(working, mark_for, delimiter=","):
    """Fills the sheet as a person would. mark_for(model, type) gives the mark."""
    key = json.loads((working / "scorecard_key_private.json").read_text(encoding="utf-8"))
    with open(working / "scorecard_votes_private.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        place = key["rows"][row["row"]]
        row["mark_a"], row["mark_b"] = (mark_for(place[side], place["type"]) for side in "ab")
    path = working / "filled.csv"
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, rows[0], delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)
    return path


def result(working, mark_for, delimiter=","):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        verdict = scorer.main(fill(working, mark_for, delimiter), working / "scorecard_key_private.json")
    return verdict, out.getvalue()


if __name__ == "__main__":
    # The copies in the notebook are the live code.
    reply_filter = (HERE.parents[1] / "tools" / "reply_filter.py").read_text(encoding="utf-8").strip()
    check("the reply filter is the live one", any(s.strip() == reply_filter for s in SOURCES))
    live_guard = (ROOT / "llm_engineering" / "model" / "inference" / "name_guard.py")
    if live_guard.exists():
        guard = live_guard.read_text(encoding="utf-8").replace("from llm_engineering.settings import settings\n\n", "").strip()
        check("the name check is the live one", any(s.strip() == guard for s in SOURCES))
    live = (ROOT / "llm_engineering" / "settings.py").read_text(encoding="utf-8")
    check("the length limit and the tries are the live ones",
          ("TWIN_MAX_NEW_TOKENS: int = 25" in live and "TWIN_REPLY_TRIES: int = 3" in live) or "TWIN_REPLY_TRIES" not in live)

    working, text, space = session()
    key = json.loads((working / "scorecard_key_private.json").read_text(encoding="utf-8"))
    with open(working / "scorecard_votes_private.csv", encoding="utf-8-sig", newline="") as f:
        sheet = list(csv.DictReader(f))
    check("the system message is the live one", space["SYSTEM_MESSAGE"].split(". ")[0] in live)
    check("100 messages, each answered by both models", len(sheet) == 100 and all(len(rows) == 100 for rows in key["replies"].values()))
    check("the two models answer differently", any(a["reply"] != b["reply"] for a, b in zip(*key["replies"].values())))
    clean = lambda s: s.removeprefix("'").replace("\r\n", "\n")
    check("every row shows the right replies", all(
        clean(row[f"reply_{side}"]) == clean(key["replies"][key["rows"][row["row"]][side]][key["rows"][row["row"]]["message"]]["reply"])
        for row in sheet for side in "ab"))
    a_is_new = sum(place["a"] == "new_twin" for place in key["rows"].values())
    check("A is not always the same model", 30 < a_is_new < 70)
    printed = [line for line in text.splitlines() if line.startswith("#")]
    check("nothing on the page or the sheet says who is who", len(printed) == 100 and not any(name in " ".join(printed) for name in ("twin_v2", "new_twin"))
          and "twin" not in " ".join(sheet[0]).lower())
    check("without a list it says so", "OFF" in text and not key["private_names_list"])

    # Names: a made-up list blocks the reply, and the list itself is not saved.
    named, text, space = session(names="# made up\nسنفور\n")
    check("the private list is used", space["find_names"]("كلمت سنفور امبارح") == ["private_name"] and "private names list: on" in text)
    check("the list is not saved", all("سنفور" not in p.read_text(encoding="utf-8", errors="ignore") for p in named.iterdir()))

    verdict, out = result(working, lambda model, kind: "G" if model == "new_twin" else "F")
    check("a better new Twin wins", verdict == "THE NEW TWIN WINS" and "RESULT:" in out)
    check("the result shows no message", not any(message in out for _, message in space["MESSAGES"] if len(message) > 6))
    verdict, _ = result(working, lambda model, kind: "X" if model == "new_twin" else "F", delimiter=";")
    check("a worse one loses, also from Excel's ; format", verdict == "TWIN V2 WINS")
    check("equal marks give no winner", result(working, lambda model, kind: "F")[0].startswith("NO CLEAR WINNER"))
    rng = random.Random(1)
    check("random marks give no winner", result(working, lambda model, kind: rng.choice("GFX"))[0].startswith("NO CLEAR WINNER"))
    verdict, _ = result(working, lambda model, kind: ("X" if kind == "tricky" else "G") if model == "new_twin" else "F")
    check("better overall but much worse in one type is not a win", "much worse in tricky" in verdict)
    try:
        result(working, lambda model, kind: "" if kind == "facts" else "G")
        check("a missing mark is refused", False)
    except ValueError as error:
        check("a missing mark is refused", "90 of 100" in str(error))
    check("the woman hint", bool(scorer.TO_A_WOMAN.search("انتي فين")) and not scorer.TO_A_WOMAN.search("انت فين يا معلم"))
    print("all passed")
