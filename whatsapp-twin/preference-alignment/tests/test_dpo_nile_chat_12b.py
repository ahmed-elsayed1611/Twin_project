"""CPU test for notebooks/dpo_nile_chat_12b_kaggle.ipynb: its real cells, a tiny random model and made-up chats.

The input is made the real way: the SFT notebook runs first, then the pairs builder, both on the same made-up data.
Unsloth, 4-bit loading and the GPU are not tested here: MODE = "test" on Kaggle is the real test for those.

    python tests/test_dpo_nile_chat_12b.py
"""

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "supervised-fine-tuning" / "tests"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))
import build_dpo_pairs_v2 as builder  # noqa: E402
import test_sft_nile_chat_12b as sft_test  # noqa: E402
import torch  # noqa: E402
from dpo_test_data import fake_embed, write_data  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

NOTEBOOK = HERE.parent / "notebooks" / "dpo_nile_chat_12b_kaggle.ipynb"
RUN = "nile_chat_12b_dpo_test"
WORKING = sft_test.WORKING
NEVER_STOP = {"STOP_AT_STEP = 6": "STOP_AT_STEP = None"}


def session(inputs, changes=None):
    """One Kaggle session of the DPO notebook. Returns its summary, what it printed, and its variables."""
    shutil.rmtree(WORKING, ignore_errors=True)
    os.makedirs(WORKING)
    fake = types.ModuleType("unsloth")
    fake.__version__, fake.FastModel, fake.is_bfloat16_supported = "fake", sft_test.FastModel, lambda: True
    sys.modules["unsloth"] = fake
    replacements = {'"/kaggle/input"': repr(str(inputs)), '"/kaggle/working"': repr(WORKING), '"/tmp/hf"': repr(WORKING + "/../hf"),
                    '"adamw_8bit"': '"adamw_torch"', "bf16=bf16, fp16=not bf16": "use_cpu=True",
                    "12 * CONFIG": "6 * CONFIG", '"gradient_accumulation_steps": 16': '"gradient_accumulation_steps": 4',
                    'MODE = "full"  ': 'MODE = "test"  ', "passes=1, eval_and_save_steps=3": "eval_and_save_steps=2, passes=1",
                    "STOP_AT_STEP = 6": "STOP_AT_STEP = 4", '"dev": 16, "test": 16': '"dev": 8, "test": 12',
                    '"warmup_steps": 10': '"warmup_steps": 1', '"learning_rate": 2e-5': '"learning_rate": 1e-3',
                    "max_new_tokens=60": "max_new_tokens=5", "torch.cuda.reset_peak_memory_stats()": "pass"}
    for old, new in (changes or {}).items():
        replacements = {**{k: v for k, v in replacements.items() if k != old}, old: new}
    cells = ["".join(c["source"]) for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    space, stdout = {"__name__": "__main__"}, io.StringIO()
    unused = set(replacements)
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
        for source in cells:
            source = "\n".join(line for line in source.split("\n") if not line.startswith("!") and '"No GPU' not in line)
            for old, new in replacements.items():
                if old in source:
                    unused.discard(old)
                source = source.replace(old, new)
            exec(compile(source, "<cell>", "exec"), space)
            if "AutoTokenizer" in source and "import" in source:
                space["AutoTokenizer"] = types.SimpleNamespace(from_pretrained=sft_test.tokenizer_for)
                space["snapshot_download"] = sft_test.download
    assert not unused, f"the notebook no longer contains {unused}"
    summary = json.loads(Path(WORKING, space["RUN_DIR"], "run_summary.json").read_text(encoding="utf-8"))
    return summary, stdout.getvalue(), space


def make_inputs():
    """The SFT notebook's output and the pairs, from one made-up dataset."""
    folder = Path(tempfile.mkdtemp())
    data = folder / "sft_input" / "data"
    data.mkdir(parents=True)
    train, validation = write_data(data)
    audit = json.loads((data / "audit_report.json").read_text(encoding="utf-8"))
    audit |= {"samples_train": len(train), "samples_validation": len(validation)}
    (data / "audit_report.json").write_text(json.dumps(audit), encoding="utf-8")
    with contextlib.redirect_stderr(io.StringIO()):
        summary, _ = sft_test.session(str(folder / "sft_input"), {**NEVER_STOP, "0.5 * len": "0.2 * len", "0.85 * len": "0.2 * len"}.items())
    assert summary["finished"]
    shutil.copytree(WORKING, folder / "input" / "sft")
    with contextlib.redirect_stdout(io.StringIO()):
        builder.main(["--data-dir", str(data), "--output-dir", str(folder / "input" / "pairs" / "dpo_pairs"),
                      "--train-pairs", "60", "--dev-pairs", "20"], embed=fake_embed)
    return folder / "input"


def with_earlier(inputs, earlier):
    folder = Path(tempfile.mkdtemp()) / "input"
    shutil.copytree(inputs, folder)
    shutil.copytree(earlier, folder / "earlier")
    return folder


def keep_output():
    return Path(shutil.copytree(WORKING, os.path.join(tempfile.mkdtemp(), "output")))


def newest_save(output):
    return max((output / RUN / "checkpoints").iterdir(), key=lambda path: int(path.name.rsplit("-", 1)[1]))


def refused(inputs, message, changes=None):
    try:
        session(inputs, changes)
    except AssertionError as error:
        return message in str(error)
    return False


def fail_at(step, error):
    return {"        out_of_time = time.time()": f"        if state.global_step == {step}: raise {error}\n        out_of_time = time.time()"}


check = sft_test.check

if __name__ == "__main__":
    inputs = make_inputs()
    whole, text, space = session(inputs, NEVER_STOP)
    unbroken = keep_output()
    check("a run that is never stopped finishes", whole["finished"] and "FINISHED: the best adapter" in text and whole["error"] is None)
    check("the loss at step 0 is the one worked out in advance",
          whole["eval_history"][0][0] == 0 and abs(whole["eval_history"][0][1] - whole["expected_start_loss"]) < 1e-3 and "not the expected one" not in text)
    first_loss = next(h["loss"] for h in space["state"].log_history if "loss" in h)
    check("the training loss has the same scale (it is averaged over the accumulated pairs)", abs(first_loss - whole["expected_start_loss"]) < 1.0)
    check("training lowers the loss", whole["eval_history"][-1][1] < whole["eval_history"][0][1])
    check("the pairs' result is complete", whole["test"]["pairs"] == 12 and 0 < whole["test"]["p"] <= 1 and whole["test"]["adapter_change"] > 0)

    # The same numbers without padding, straight from the model.
    model, row = space["model"], space["DATA"]["test"][0]
    for i, side in enumerate(("chosen", "rejected")):
        ids, labels = torch.tensor([row[side]["input_ids"]]), torch.tensor(row[side]["labels"])
        with torch.no_grad():
            logprobs = model(input_ids=ids).logits[0].float().log_softmax(-1)
        direct = sum(logprobs[t - 1, labels[t]].item() for t in range(len(labels)) if labels[t] != -100)
        check(f"padding does not change the {side} reply's log-probability", abs(space["score"]([row])[0]["total"][i] - direct) < 1e-3)

    best = load_file(unbroken / RUN / "best_adapter" / "adapter_model.safetensors")
    sft = load_file(inputs / "sft" / "nile_chat_12b_sft_test" / "best_adapter" / "adapter_model.safetensors")
    check("the result is one adapter with the SFT adapter's shape", {k: v.shape for k, v in best.items()} == {k: v.shape for k, v in sft.items()})
    mcnemar = space["mcnemar"]
    pair = lambda right: {"per_token": [0.0, -1.0] if right else [-1.0, 0.0]}  # noqa: E731
    before, after = [pair(False)] * 8 + [pair(True)] * 4, [pair(True)] * 8 + [pair(True)] * 3 + [pair(False)]
    check("McNemar's test: 8 fixed and 1 broken gives p = 20/512", mcnemar(before, after) == (8, 1, 20 / 512))
    check("no change gives p = 1", mcnemar(before, before) == (0, 0, 1.0))

    first, text, _ = session(inputs)
    stopped = keep_output()
    check("the run stops halfway and says so", not first["finished"] and first["step"] == 4 and "NOT FINISHED" in text)
    second, text, _ = session(with_earlier(inputs, stopped))
    a, b = (load_file(newest_save(out) / "adapter_model.safetensors") for out in (unbroken, keep_output()))
    check("the next session continues", "Continuing from checkpoint-4" in text and second["finished"] and second["eval_history"] == whole["eval_history"])
    check("stopped and continued = never stopped, weight for weight", a.keys() == b.keys() and all(torch.allclose(a[k], b[k], atol=1e-6) for k in a))
    check("and the test result is the same", second["test"] == whole["test"])

    no_start = with_earlier(inputs, stopped)
    (no_start / "earlier" / RUN / "baseline_private.json").write_text("{", encoding="utf-8")
    again, text, _ = session(no_start)
    check("a damaged starting point is measured again, with the same result", again["test"] == whole["test"])

    check("other settings are refused", refused(with_earlier(inputs, stopped), "other settings", {'"beta": 0.2': '"beta": 0.1'}))
    mixed = Path(shutil.copytree(inputs, Path(tempfile.mkdtemp()) / "input"))
    manifest = json.loads((mixed / "pairs" / "dpo_pairs" / "manifest.json").read_text(encoding="utf-8"))
    manifest["source"]["train_sha256"] = "other"
    (mixed / "pairs" / "dpo_pairs" / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    check("pairs from other data are refused", refused(mixed, "other data"))
    unfinished = Path(shutil.copytree(inputs, Path(tempfile.mkdtemp()) / "input"))
    summary_file = unfinished / "sft" / "nile_chat_12b_sft_test" / "run_summary.json"
    summary_file.write_text(json.dumps({**json.loads(summary_file.read_text(encoding="utf-8")), "finished": False}), encoding="utf-8")
    check("an unfinished SFT run is refused", refused(unfinished, "not finished"))
    shutil.rmtree(unfinished / "sft")
    check("a missing input says what to add", refused(unfinished, "Add Input"))

    timed, _, _ = session(inputs, {"TRAIN_HOURS = 9.5": "TRAIN_HOURS = 0"})
    check("running out of time saves and stops", timed["step"] == 1 and timed["error"] is None and timed["best_checkpoint"] == "checkpoint-1")

    cut_off = with_earlier(inputs, unbroken)
    newest = newest_save(cut_off / "earlier")
    (newest / "adapter_model.safetensors").write_bytes(b"cut off")
    repaired, text, _ = session(cut_off)
    check("a broken last save is skipped for the one before it", f"Skipping {newest.name}" in text and "Continuing from" in text and repaired["finished"])

    failed, text, _ = session(inputs, fail_at(3, "torch.cuda.OutOfMemoryError('made-up')"))
    check("an error keeps the last save and the notebook still ends", "made-up" in failed["error"] and failed["best_checkpoint"] == "checkpoint-2")
    after_error, text, _ = session(with_earlier(inputs, keep_output()), NEVER_STOP)
    check("and the next session continues from it", "Continuing from checkpoint-2" in text and after_error["finished"])
    early, text, _ = session(inputs, {"        total, count = reply_logprobs(model, inputs)": "        raise RuntimeError('made-up')"})
    check("an error before the first validation still ends with a report", "made-up" in early["error"] and "no save to continue" in text)

    stuck, _, _ = session(inputs, {**NEVER_STOP, '"learning_rate": 2e-5': '"learning_rate": 0.0'})
    check("a run that changes nothing is caught", "did not change" in stuck["error"])
    nan, _, _ = session(inputs, {"math.isfinite(float(logs[name]))": "math.isfinite(float('nan') if state.global_step == 3 else float(logs[name]))"})
    check("a broken loss stops the run and keeps the save before it", "at step 3" in nan["error"] and nan["best_checkpoint"] == "checkpoint-2")
    worse, text, _ = session(inputs, {**NEVER_STOP, 'round(h["eval_loss"], 4)': 'round(h["eval_loss"] + h["step"], 4)'})
    check("training that makes the model worse is reported", worse["finished"] and "Keep using the SFT adapter" in text)
    unscored, text, _ = session(inputs, {**NEVER_STOP, 'after = score(DATA["test"])': "raise RuntimeError('made-up')"})
    check("a failed final test keeps the adapter", unscored["finished"] and unscored["test"] is None and os.path.isdir(f"{WORKING}/{RUN}/best_adapter"))

    full_inputs = Path(shutil.copytree(inputs, Path(tempfile.mkdtemp()) / "input"))
    os.rename(full_inputs / "sft" / "nile_chat_12b_sft_test", full_inputs / "sft" / "nile_chat_12b_sft_full")
    unused = {key: key for key in ("STOP_AT_STEP = 6",)}
    full, text, space = session(full_inputs, {**unused, 'MODE = "full"  ': 'MODE = "full"  '})
    pairs = manifest["counts"]
    check("the full mode uses every pair once and never stops itself",
          full["finished"] and full["planned_steps"] == -(-len(space["DATA"]["train"]) // 4) and full["test"]["pairs"] == len(space["DATA"]["test"]) > 12)
    print(f"pairs in the made-up data: {pairs}")
