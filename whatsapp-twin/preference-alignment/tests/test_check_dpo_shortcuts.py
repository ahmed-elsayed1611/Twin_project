"""CPU test for notebooks/check_dpo_shortcuts_kaggle.ipynb: its real cells on a tiny model, after a real (tiny) SFT and DPO run.

It also plants shortcuts (short real replies, one reused conversation text) and checks that part 1 sees them.

    python tests/test_check_dpo_shortcuts.py
"""

import contextlib
import hashlib
import io
import json
import re
import shutil
import sys
import types

import test_dpo_nile_chat_12b as dpo_test
from test_dpo_nile_chat_12b import HERE, NEVER_STOP, check, keep_output, make_inputs, session, sft_test

NOTEBOOK = HERE.parent / "notebooks" / "check_dpo_shortcuts_kaggle.ipynb"


def run_check(inputs, gpu=True):
    replacements = {'"/kaggle/input"': repr(str(inputs)), '"/kaggle/working"': repr(dpo_test.WORKING), '"/tmp/hf"': repr(dpo_test.WORKING + "/../hf"),
                    "nile_chat_12b_dpo_full": "nile_chat_12b_dpo_test", "nile_chat_12b_sft_full": "nile_chat_12b_sft_test",
                    'subprocess.run("nvidia-smi", shell=True, capture_output=True).returncode == 0': str(gpu), "min_df=3": "min_df=1"}
    space, stdout = {"__name__": "__main__"}, io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
        for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
            if cell["cell_type"] != "code":
                continue
            source = re.sub(r"^ *subprocess.run\(\[sys.executable.*$", "    pass", "".join(cell["source"]), flags=re.M)
            for old, new in replacements.items():
                source = source.replace(old, new)
            exec(compile(source, "<cell>", "exec"), space)
            if gpu and "FastModel" in source and "import" in source:
                space["AutoTokenizer"] = types.SimpleNamespace(from_pretrained=sft_test.tokenizer_for)
    return stdout.getvalue(), space


def rule_share(text, name):
    return float(re.search(re.escape(name) + r"\s+([\d.]+)%", text)[1])


if __name__ == "__main__":
    inputs = make_inputs()
    summary, _, _ = session(inputs, {**NEVER_STOP, '"dev": 16, "test": 16': '"dev": 8, "test": None'})
    shutil.copytree(keep_output(), inputs / "dpo")
    shutil.copytree(inputs.parent / "sft_input" / "data", inputs / "data")
    text, space = run_check(inputs)
    check("it knows the run's pairs and SFT model", "exactly these pairs: True" in text and "from this SFT model: True" in text)
    kept = summary["test"]
    check("the right message gives the same result as the DPO notebook",
          f"SFT {kept['accuracy_sft']:.1%} -> DPO {kept['accuracy_dpo']:.1%} ({kept['fixed']} fixed, {kept['broken']} broken" in text and f"{kept['pairs']} pairs)" in text)
    rows, others = space["ROWS"]["right message"], space["ROWS"]["other message"]
    check("only the message changes", len(rows) == len(others) and all(a["real"] == b["real"] and a["messages"] != b["messages"] for a, b in zip(rows, others)))
    group = {json.dumps(p["prompt_messages"], ensure_ascii=False): p["group"] for p in space["test"]}
    check("the other message is from another conversation", all(group[json.dumps(a["messages"], ensure_ascii=False)] != group[json.dumps(b["messages"], ensure_ascii=False)] for a, b in zip(rows, others)))
    check("it finishes and saves numbers only", "RESULT: DPO gained" in text and "DONE" in text)
    check("nothing from a chat is printed", not any(p["chosen"] in text for p in space["test"] if len(p["chosen"]) > 8))

    # Plant shortcuts in the pairs, and let the run claim it used them.
    folder = inputs / "pairs" / "dpo_pairs"
    for split in ("train", "dev", "test"):
        pairs = [json.loads(line) for line in (folder / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]
        for p in pairs:
            p["rejected"] = p["rejected"] + " " + p["rejected"] + " كمان"
        if split == "train":
            first = pairs[0]
        if split == "test":
            pairs[0]["prompt_messages"] = first["prompt_messages"]
        (folder / f"{split}.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs), encoding="utf-8")
        summary["pairs"][split] = hashlib.sha256((folder / f"{split}.jsonl").read_bytes()).hexdigest()
    (inputs / "dpo" / dpo_test.RUN / "run_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    text, space = run_check(inputs, gpu=False)
    check("it sees planted lengths", rule_share(text, "shorter") > 90 and (space["CLASSIFIER"] > 0).mean() > 0.9)
    check("it sees a reused conversation", "same conversation text in a DPO training pair: 1" in text)
    check("without a GPU it stops after part 1", "part 2 is skipped" in text and "DONE" in text)
    sys.exit(0)
