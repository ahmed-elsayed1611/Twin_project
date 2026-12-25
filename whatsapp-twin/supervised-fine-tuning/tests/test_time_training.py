"""CPU test for notebooks/time_training_kaggle.ipynb: runs its real cells on made-up chats and tiny random models.

Unsloth, 4-bit loading and the GPU are not tested here: the first Kaggle run is the real test for those.

    python tests/test_time_training.py
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.append(os.path.join(HERE, "..", "..", "evaluation", "tests"))   # last: it has its own harness.py
import torch  # noqa: E402
from harness import FastLanguageModel, write_project  # noqa: E402
from test_pick_base_model import model_for, tokenizer_for  # noqa: E402

NOTEBOOK = os.path.join(HERE, "..", "notebooks", "time_training_kaggle.ipynb")


class FastModel(FastLanguageModel):
    broken = ()

    @staticmethod
    def from_pretrained(model_name, **kwargs):
        if model_name in FastModel.broken:
            raise RuntimeError("made-up loading failure")
        return model_for({"id": model_name}), None


def run(broken=(), **project):
    folder = tempfile.mkdtemp()
    inputs, outputs = os.path.join(folder, "input"), os.path.join(folder, "working")
    os.makedirs(outputs)
    write_project(folder, names_file=False, data_dir=os.path.join(inputs, "data"), **project)
    FastModel.broken = broken
    fake = types.ModuleType("unsloth")
    fake.__version__, fake.FastModel, fake.is_bfloat16_supported = "fake", FastModel, lambda: True
    sys.modules["unsloth"] = fake
    torch.cuda.synchronize = torch.cuda.reset_peak_memory_stats = lambda *a: None
    with open(NOTEBOOK, encoding="utf-8") as f:
        cells = ["".join(c["source"]) for c in json.load(f)["cells"] if c["cell_type"] == "code"]
    space, stdout = {"__name__": "__main__"}, io.StringIO()
    with contextlib.redirect_stdout(stdout):
        for source in cells:
            source = "\n".join(line for line in source.split("\n") if not line.startswith("!") and '"No GPU' not in line)
            for old, new in {'"/kaggle/input"': repr(inputs), '"/kaggle/working"': repr(outputs), '"/tmp/hf"': repr(folder + "/hf"),
                             '"adamw_8bit"': '"adamw_torch"', "bf16=bf16, fp16=not bf16": "use_cpu=True",
                             "TIMED_STEPS = 20": "TIMED_STEPS = 5"}.items():
                source = source.replace(old, new)
            exec(compile(source, "<cell>", "exec"), space)
            if "AutoTokenizer" in source and "import" in source:
                space["AutoTokenizer"] = types.SimpleNamespace(from_pretrained=tokenizer_for)
    with open(os.path.join(outputs, "training_time.json"), encoding="utf-8") as f:
        return space, stdout.getvalue(), f.read()


def check(name, condition):
    print(("PASS  " if condition else "FAIL  ") + name)
    if not condition:
        sys.exit(1)


if __name__ == "__main__":
    space, text, saved = run()
    results = json.loads(saved)["results"]
    check("both models are timed", all("error" not in row and row["seconds_per_step"] > 0 for row in results.values()))
    check("every training sample is kept or counted", all(sum(row["train"].values()) == 60 for row in results.values()))
    check("nothing was saved but the numbers", not any("\u0600" <= letter <= "\u06ff" for letter in text + saved))

    tokenizer = tokenizer_for("MBZUAI-Paris/Nile-Chat-12B")
    end_id, m = space["find_end_id"](tokenizer), space["m"]
    example = space["build_example"](tokenizer, end_id, [m("system", "s"), m("assistant", "x"), m("user", "فينك"), m("user", "رد"), m("assistant", "ربع ساعة")])
    trained = tokenizer.decode([t for t, label in zip(example["input_ids"], example["labels"]) if label != -100])
    check("only the final reply and its end token are trained", trained == "ربع ساعة<|im_end|>")
    split_letter, joined = ([m("system", "s"), m("user", "a"), m("assistant", reply)] for reply in ("\u0627\u0653ه", "\u0622ه"))
    check("a letter stored in two parts is trained as one",
          space["build_example"](tokenizer, end_id, split_letter) == space["build_example"](tokenizer, end_id, joined))
    check("a reply after your own message is left out",
          space["build_example"](tokenizer, end_id, [m("system", "s"), m("user", "a"), m("assistant", "b"), m("assistant", "c")]) is None)
    check("the estimate adds up: 1,600 samples = 100 steps of 36 s = 1 h",
          space["estimate"](1600, 400, 36, 0.0) == {"steps": 100, "hours_training": 1.0, "hours_evaluating": 0.0, "hours_total": 1.0})

    space, text, saved = run(broken=("MBZUAI-Paris/Nile-Chat-12B",))
    results = json.loads(saved)["results"]
    check("one model failing keeps the other's numbers", "error" in results["nile"] and "hours_total" in results["allam"])
    try:
        run(private_names_count=0)
        check("data built without names redaction is refused", False)
    except ValueError:
        check("data built without names redaction is refused", True)
