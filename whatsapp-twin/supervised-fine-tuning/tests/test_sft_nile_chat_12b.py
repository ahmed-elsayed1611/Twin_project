"""CPU test for notebooks/sft_nile_chat_12b_kaggle.ipynb: its real cells, a tiny random model and made-up chats.

The main check is stop and continue: a run stopped halfway and continued in a second session must end with the
same weights as a run that was never stopped.

Unsloth, 4-bit loading and the GPU are not tested here: MODE = "test" on Kaggle is the real test for those.

    python tests/test_sft_nile_chat_12b.py
"""

import contextlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.append(os.path.join(HERE, "..", "..", "evaluation", "tests"))   # last: it has its own harness.py
import torch  # noqa: E402
from harness import FastLanguageModel, write_project  # noqa: E402
import pandas as pd  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from test_pick_base_model import model_for, tokenizer_for  # noqa: E402

NOTEBOOK = os.path.join(HERE, "..", "notebooks", "sft_nile_chat_12b_kaggle.ipynb")
RUN = "nile_chat_12b_sft_test"
WORKING = os.path.join(tempfile.mkdtemp(), "working")   # one path for every session, as /kaggle/working is on Kaggle


class FastModel(FastLanguageModel):
    @staticmethod
    def from_pretrained(model_name, **kwargs):
        return model_for({"id": model_name}), None


DOWNLOADS = []
SPACE = {}   # the last session's variables


def download(model_id):
    """The first attempt fails, as a short network cut would."""
    DOWNLOADS.append(model_id)
    if len(DOWNLOADS) == 1:
        raise ConnectionError("made-up network failure")
    return "/tmp/hf/snapshots/made-up-version"


def general_table(name):
    """Made-up general tasks. One of them is also in the test part, and one reply is too long."""
    split = "test" if name.startswith("test") else "train"
    tasks = [(f"ترجملي للانجليزي: كلمة {i}", f"word {i} is easy") for i in range(8 if split == "test" else 40)]
    tasks = [(f"{p} للاختبار", f"test {r}") for p, r in tasks[:-1]] + tasks[-1:] if split == "test" else tasks + [("سؤال طويل", "كلام " * 200)]
    return [{"dataset": source, "messages": [{"role": "user", "content": p}, {"role": "assistant", "content": r}]} for source in SOURCES for p, r in tasks]


SOURCES = ["short-translation_arzen", "tulu-arabic_gpt4_alpaca", "a source that is not used"]


def general_download(data, path, **kwargs):
    file = os.path.join(tempfile.mkdtemp(), "part.parquet")
    pd.DataFrame(general_table(os.path.basename(path))).to_parquet(file)
    return file


def session(inputs, changes=()):
    """One Kaggle session: an empty working folder, the inputs as they are."""
    shutil.rmtree(WORKING, ignore_errors=True)
    os.makedirs(WORKING)
    fake = types.ModuleType("unsloth")
    fake.__version__, fake.FastModel, fake.is_bfloat16_supported = "fake", FastModel, lambda: True
    sys.modules["unsloth"] = fake
    replacements = {'MODE = "full"  ': 'MODE = "test"  ', '"/kaggle/input"': repr(inputs), '"/kaggle/working"': repr(WORKING), '"/tmp/hf"': repr(WORKING + "/../hf"),
                    '"adamw_8bit"': '"adamw_torch"', "bf16=bf16, fp16=not bf16": "use_cpu=True",
                    "time.sleep(60 * attempt)": "pass", "0.85 * len": "0.5 * len", "12 * SAMPLES_PER_STEP": "48", "STOP_AT_STEP = 6": "STOP_AT_STEP = 4",
                    "eval_and_save_steps=3": "eval_and_save_steps=2", '"eval_samples": 100': '"eval_samples": 4',
                    '"per_device_train_batch_size": 2': '"per_device_train_batch_size": 1', **dict(changes)}
    with open(NOTEBOOK, encoding="utf-8") as f:
        cells = ["".join(c["source"]) for c in json.load(f)["cells"] if c["cell_type"] == "code"]
    space, stdout = {"__name__": "__main__"}, io.StringIO()
    with contextlib.redirect_stdout(stdout):
        for source in cells:
            source = "\n".join(line for line in source.split("\n") if not line.startswith("!") and '"No GPU' not in line)
            for old, new in replacements.items():
                source = source.replace(old, new)
            source = re.sub(r'"sources": \{.*?\}', f'"sources": {dict.fromkeys(SOURCES[:2], 500)}', source, flags=re.DOTALL)
            exec(compile(source, "<cell>", "exec"), space)
            if "AutoTokenizer" in source and "import" in source:
                space["AutoTokenizer"] = types.SimpleNamespace(from_pretrained=tokenizer_for)
                space["snapshot_download"], space["hf_hub_download"] = download, general_download
    run = RUN if space["MODE"] == "test" else RUN.replace("test", "full")
    with open(f"{WORKING}/{run}/run_summary.json", encoding="utf-8") as f:
        summary = json.load(f)
    SPACE.clear()
    SPACE.update(space)
    return summary, stdout.getvalue()


def new_inputs(earlier=None):
    folder = tempfile.mkdtemp()
    data = os.path.join(folder, "input", "data")
    write_project(folder, names_file=False, data_dir=data)
    with open(f"{data}/train.jsonl", encoding="utf-8") as f:   # two replies that must not be taught
        records = [json.loads(line) for line in f]
    records[0]["messages"][-1]["content"] = "كلمت [NAME] امبارح"
    records[1]["messages"][-1]["content"] = "كلام " * 100
    with open(f"{data}/train.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    if earlier:
        shutil.copytree(earlier, os.path.join(folder, "input", "notebooks", "earlier"))
    return os.path.join(folder, "input")


def keep_output():
    return shutil.copytree(WORKING, os.path.join(tempfile.mkdtemp(), "output"))


def last_weights(output):
    checkpoints = f"{output}/{RUN}/checkpoints"
    last = max(os.listdir(checkpoints), key=lambda name: int(name.rsplit("-", 1)[1]))
    return load_file(f"{checkpoints}/{last}/adapter_model.safetensors")


def check(name, condition):
    print(("PASS  " if condition else "FAIL  ") + name)
    if not condition:
        sys.exit(1)


if __name__ == "__main__":
    inputs = new_inputs()
    whole, text = session(inputs, {"STOP_AT_STEP = 6": "STOP_AT_STEP = None"}.items())
    unbroken = keep_output()
    check("a run that is never stopped finishes", whole["finished"] and "FINISHED: the best adapter" in text)
    check("validation starts before any training", whole["eval_history"][0][0] == 0)
    adapter = os.listdir(f"{unbroken}/{RUN}/best_adapter")
    check("the best adapter is saved without the optimizer", "adapter_model.safetensors" in adapter and "optimizer.pt" not in adapter)

    check("replies with a placeholder or over 300 characters are left out",
          whole["train"]["placeholder in the reply"] >= 1 and whole["train"]["reply too long"] == 1)
    check("a failed download is tried again", len(DOWNLOADS) == 2)
    check("the best adapter gives the same loss after loading it from the disk",
          abs(whole["best_loss_after_reload"] - min(loss for _, loss in whole["eval_history"][1:])) < 1e-3 and "WARNING: the two" not in text)

    general = SPACE["pick_general"](10)
    prompts = {split: {x[0]["content"] for x in rows} for split, rows in general.items()}
    check("general tasks: the asked number, from the listed sources, validation kept apart",
          len(general["train"]) == 10 and len(general["validation"]) == 4 and all(x[0]["role"] == "user" for x in general["train"]))
    everything = SPACE["pick_general"](70)   # nearly all there is: 39 usable tasks a source
    texts = {x["content"] for rows in everything.values() for messages in rows for x in messages}
    check("tasks from the test part and long replies are left out", "word 7 is easy" not in texts and max(map(len, texts)) <= 350)
    example = SPACE["general"]["train"][0]
    shown = SPACE["tokenizer"].decode(example["input_ids"])
    check("a general task is taught without a system message", "ترجملي" in shown and "system" not in shown.lower())
    check("general Egyptian is one sample in ten, and has its own loss at every validation",
          abs(whole["general"]["train"] / (len(SPACE["train"])) - 0.10) < 0.03
          and [step for step, _ in whole["general_history"]][:len(whole["eval_history"])] == [step for step, _ in whole["eval_history"]])

    first, text = session(inputs)
    stopped = keep_output()
    check("the run stops halfway and says so", not first["finished"] and first["step"] == 4 and "NOT FINISHED" in text)

    second, text = session(new_inputs(stopped))
    continued = keep_output()
    check("the next session continues instead of starting again", "Continuing from checkpoint-4" in text and second["finished"])
    check("the validation history covers both sessions", second["eval_history"] == whole["eval_history"])
    a, b = last_weights(unbroken), last_weights(continued)
    check("stopped and continued = never stopped, weight for weight",
          a.keys() == b.keys() and all(torch.allclose(a[k], b[k], atol=1e-6) for k in a))

    timed, text = session(inputs, {"TRAIN_HOURS = 11": "TRAIN_HOURS = 0"}.items())
    check("running out of time saves and stops", timed["step"] == 1 and timed["error"] is None and os.path.isdir(f"{WORKING}/{RUN}/checkpoints/checkpoint-1"))

    try:
        session(new_inputs(stopped), {'"learning_rate": 3e-4': '"learning_rate": 1e-4'}.items())
        check("continuing with other settings is refused", False)
    except AssertionError as error:
        check("continuing with other settings is refused", "other settings" in str(error))

    # A session cut off while saving: the newest checkpoint has a weights file that cannot be read.
    broken = shutil.copytree(unbroken, os.path.join(tempfile.mkdtemp(), "output"))
    newest = max(os.listdir(f"{broken}/{RUN}/checkpoints"), key=lambda name: int(name.rsplit("-", 1)[1]))
    with open(f"{broken}/{RUN}/checkpoints/{newest}/adapter_model.safetensors", "wb") as f:
        f.write(b"cut off")
    repaired, text = session(new_inputs(broken))
    check("a broken last save is skipped for the one before it", f"Skipping {newest}" in text and "Continuing from" in text and repaired["finished"])

    def fail_at(step, error):
        return {"        out_of_time = time.time()": f"        if state.global_step == {step}: raise {error}\n        out_of_time = time.time()"}.items()

    session(new_inputs(broken), fail_at(7, "RuntimeError('made-up')"))
    check("and the broken one is removed", newest not in os.listdir(f"{WORKING}/{RUN}/checkpoints"))

    failed, text = session(inputs, fail_at(3, "torch.cuda.OutOfMemoryError('made-up')"))
    check("an error in training keeps the last save and the notebook still ends",
          "made-up" in failed["error"] and not failed["finished"] and failed["best_checkpoint"] == "checkpoint-2" and "because of an error" in text)
    after, text = session(new_inputs(keep_output()), {"STOP_AT_STEP = 6": "STOP_AT_STEP = None"}.items())
    check("and the next session continues from it", "Continuing from checkpoint-2" in text and after["finished"])

    failed, text = session(inputs, {"STOP_AT_STEP = 6": "STOP_AT_STEP = None", "model.load_adapter(ADAPTER_DIR": "model.load_adapter(ADAPTER_DIR + 'x'"}.items())
    check("a failed reload is reported and the output is kept", failed["finished"] and failed["best_loss_after_reload"] is None and "WARNING: the two" in text)

    odd, text = session(inputs, {"STOP_AT_STEP = 6": "STOP_AT_STEP = None", "eval_and_save_steps=3": "eval_and_save_steps=4"}.items())
    check("the last step is validated even between two regular ones", odd["eval_history"][-1][0] == odd["planned_steps"] == 7)

    stuck, text = session(inputs, {"STOP_AT_STEP = 6": "STOP_AT_STEP = None", '"learning_rate": 3e-4': '"learning_rate": 0.0'}.items())
    check("a run that changes nothing is caught at its first full save", "did not change" in stuck["error"])

    failed, text = session(inputs, fail_at(1, "RuntimeError('made-up')"))
    check("an error before the first save says there is nothing to continue", not failed["best_checkpoint"] and "no save to continue" in text)

    nan, text = session(inputs, {"raise ValueError(f": "raise ValueError(f", "math.isfinite(float(logs[name]))": "math.isfinite(float('nan') if state.global_step == 3 else float(logs[name]))"}.items())
    check("a broken loss stops the run and keeps the save before it", "at step 3" in nan["error"] and nan["best_checkpoint"] == "checkpoint-2")

    worse, text = session(inputs, {"STOP_AT_STEP = 6": "STOP_AT_STEP = None", 'round(h["eval_chats_loss"], 4)': 'round(h["eval_chats_loss"] + h["step"], 4)'}.items())
    check("training that makes the model worse is reported", worse["finished"] and "not better than the untrained model" in text)

    full, text = session(inputs, {'MODE = "full"  ': 'MODE = "full"  '}.items())
    check("the full mode trains on every kept sample and never stops itself",
          full["finished"] and full["train_samples"] is None and full["planned_steps"] == -(-(full["train"]["kept"] + full["general"]["train"]) // 8))
