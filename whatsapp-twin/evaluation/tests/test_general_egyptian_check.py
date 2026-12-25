"""CPU test for notebooks/general_egyptian_check_kaggle.ipynb: its real cells, a tiny random model and made-up rows.

Unsloth, 4-bit loading and the GPU are not tested here.

    python tests/test_general_egyptian_check.py
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "supervised-fine-tuning" / "tests"))
import pandas as pd  # noqa: E402
import test_sft_nile_chat_12b as sft_test  # noqa: E402
import torch  # noqa: E402

NOTEBOOK = HERE.parent / "notebooks" / "general_egyptian_check_kaggle.ipynb"
check = sft_test.check


def write_inputs(folder, scale):
    """An adapter of the tiny model's shape, and a table like the public one."""
    model = sft_test.FastModel.get_peft_model(sft_test.FastModel.from_pretrained("tiny")[0], r=4, lora_alpha=4, lora_dropout=0.0, random_state=0,
                                              target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    torch.manual_seed(1)
    for name, p in model.named_parameters():
        if "lora_B" in name:
            p.data = torch.randn_like(p) * scale
    adapter = folder / "input" / "sft" / "run" / "best_adapter"
    model.save_pretrained(adapter)
    rows = []
    for i in range(12):
        english, egyptian = f"this is made-up sentence number {i}", f"دي جملة متألفة رقم {i} خالص"
        rows += [("short-translation_arzen_test", f"ترجملي للانجليزي:\n{egyptian}", english), ("short-translation_arzen_test", f"ترجملي للمصري:\n{english}", egyptian),
                 ("transliteration_efc_test", f"ممكن تكتبلي بالمصري:\ndi gomla {i}", egyptian), ("short-translation_arzen_test", f"ترجملي للمصري:\nx{i}", "قصير")]
    pd.DataFrame({"dataset": [r[0] for r in rows], "messages": [[{"role": "user", "content": r[1]}, {"role": "assistant", "content": r[2]}] for r in rows]}).to_parquet(folder / "test.parquet")


def session(scale):
    folder = Path(tempfile.mkdtemp())
    write_inputs(folder, scale)
    working = folder / "working"
    working.mkdir()
    fake = types.ModuleType("unsloth")
    fake.FastModel = sft_test.FastModel
    sys.modules["unsloth"] = fake
    replacements = {'"/kaggle/input"': repr(str(folder / "input")), '"/kaggle/working"': repr(str(working)), '"/tmp/hf"': repr(str(folder / "hf")),
                    ", 200)": ", 10)", ", 100)": ", 10)", "MAX_NEW_TOKENS = 220": "MAX_NEW_TOKENS = 8", "BATCH = 8": "BATCH = 4"}
    cells = ["".join(c["source"]) for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    space, stdout, unused = {"__name__": "__main__"}, io.StringIO(), set(replacements)
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
        for source in cells:
            source = "\n".join(line for line in source.split("\n") if not line.startswith("!") and '"No GPU' not in line)
            for old, new in replacements.items():
                if old in source:
                    unused.discard(old)
                source = source.replace(old, new)
            exec(compile(source, "<cell>", "exec"), space)
            if "import AutoTokenizer" in source:
                space["AutoTokenizer"] = types.SimpleNamespace(from_pretrained=sft_test.tokenizer_for)
                space["hf_hub_download"] = lambda *a, **k: str(folder / "test.parquet")
    assert not unused, f"the notebook no longer contains {unused}"
    return json.loads((working / "general_egyptian_check.json").read_text(encoding="utf-8")), stdout.getvalue(), space


if __name__ == "__main__":
    output, text, space = session(scale=0.5)
    check("every task is scored", len(output["result"]) == 3 and all(len(rows) == 10 for rows in output["answers"].values()))
    check("too short references are left out", all(len(r["reference"]) >= 15 for rows in output["answers"].values() for r in rows))
    check("the adapter is on for one answer and off for the other", any(r["same answer"] < 10 for r in output["result"].values()))
    prompts = [prompt for prompt, _ in space["EXAMPLES"]["Egyptian to English"]]
    alone = [space["answer"]([p], True)[0] for p in prompts]
    check("answers come back in the order of the questions, and padding does not change them", alone == space["answer"](prompts, True))
    check("the end says what to do", "RESULT:" in text and text.count("untrained:") == len(space["QUESTIONS"]))

    verdict = space["verdict"]
    check("a large, steady fall is forgetting", bool(verdict([50.0, 60.0] * 20, [40.0, 49.0] * 20)["forgot"]))
    check("a small fall is not", not verdict([50.0, 60.0] * 20, [48.0, 58.0] * 20)["forgot"])
    check("a large fall that could be chance is not", not verdict([50.0] * 10, [100.0] * 4 + [0.0] * 6)["forgot"])
    check("a better score is not", not verdict([50.0] * 10, [80.0] * 10)["forgot"])
    check("a perfect answer scores 100", space["scores"](["جملة كاملة هنا"], [("", "جملة كاملة هنا")]) == [100.0])

    check("the chats' spelling is not punished", space["scores"](["انا جاي الساعه 5"], [("", "أنا جاي الساعة ٥.")]) == [100.0])
    check("a wrong word still is", space["scores"](["انا ماشي الساعه 5"], [("", "أنا جاي الساعة ٥.")])[0] < 90)

    tiny, text, _ = session(scale=1e-9)
    check("an adapter that changes almost nothing gives the same answers", all(r["same answer"] == 10 and not r["forgot"] for r in tiny["result"].values()) and "go on to DPO" in text)
    print("all passed")
