"""CPU test for notebooks/pick_base_model_kaggle.ipynb: runs its real cells on made-up chats.

The four models are tiny random ones of the real families (Llama, Qwen3, Gemma 4, Gemma 3) with stand-in chat formats.
It needs the two functions in Section 2 of the notebook to be written: until then it stops at their checks.

    python tests/test_pick_base_model.py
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
sys.path.insert(0, str(HERE.parents[1] / "supervised-fine-tuning" / "tests"))
sys.path.insert(0, str(HERE.parent / "scripts"))
import torch  # noqa: E402
import transformers  # noqa: E402
from harness import make_tokenizer  # noqa: E402  (also installs the fake kaggle_secrets)
from score_blind_votes import score  # noqa: E402

NOTEBOOK = sys.argv[1] if len(sys.argv) > 1 else HERE.parent / "notebooks" / "pick_base_model_kaggle.ipynb"
SIZES = dict(vocab_size=300, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
             num_key_value_heads=2, max_position_embeddings=4096)
LLAMA_FORMAT = (   # like ALLaM's: refuses two messages in a row from the same role, and repeats the start token every turn
    "{% set system = messages[0]['content'] %}{% for x in messages[1:] %}"
    "{% if (x['role'] == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('roles must alternate') }}{% endif %}"
    "{% if x['role'] == 'user' %}{{ '<|endoftext|> [INST] ' + (system + '\n' if loop.first else '') + x['content'] + ' [/INST]' }}"
    "{% else %}{{ ' ' + x['content'] + ' <|im_end|>' }}{% endif %}{% endfor %}")
GEMMA_FORMAT = (
    "{{ '<|endoftext|>' }}{% for x in messages %}{{ '<|im_start|>' + ('model' if x['role'] == 'assistant' else x['role'])"
    " + '\n' + x['content'] + '<|im_end|>\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>model\n' }}{% endif %}")


def tokenizer_for(model_id):
    tokenizer = make_tokenizer()
    if "ALLaM" in model_id:
        tokenizer.chat_template = LLAMA_FORMAT
    elif "gemma" in model_id or "Nile" in model_id:
        tokenizer.chat_template = GEMMA_FORMAT
    return tokenizer


def model_for(spec):
    torch.manual_seed(0)
    if "ALLaM" in spec["id"]:
        return transformers.LlamaForCausalLM(transformers.LlamaConfig(**SIZES)).eval()
    if "Karnak" in spec["id"]:
        return transformers.Qwen3ForCausalLM(transformers.Qwen3Config(**SIZES, head_dim=8)).eval()
    if "Nile" in spec["id"]:
        return transformers.Gemma3ForCausalLM(transformers.Gemma3TextConfig(**SIZES, head_dim=8)).eval()
    from transformers.models.gemma4 import Gemma4ForCausalLM, Gemma4TextConfig
    return Gemma4ForCausalLM(Gemma4TextConfig(**SIZES, head_dim=8, global_head_dim=8, vocab_size_per_layer_input=300,
                                              hidden_size_per_layer_input=8, num_kv_shared_layers=0,
                                              layer_types=["sliding_attention", "full_attention"])).eval()


def make_records(n):
    rng = random.Random(0)
    words = ["تمام", "ماشي", "انت فين", "في الطريق", "ايه الاخبار", "بكرة", "[NAME]", "ok"]
    text = lambda: " ".join(rng.choice(words) for _ in range(rng.randint(1, 4)))
    records = []
    for i in range(n):
        roles = [rng.choice(["user", "assistant"]) for _ in range(rng.randint(0, 4))] + ["user"]   # repeats and own-first happen
        records.append({"id": f"r{i}", "real": text(), "negative": text(), "group": f"g{i}",
                        "messages": [{"role": "system", "content": "Made-up system message."}]
                        + [{"role": role, "content": text()} for role in roles]})
    return records


def run(folder, records):
    inputs, outputs = Path(folder, "input"), Path(folder, "working")
    inputs.mkdir(exist_ok=True)
    outputs.mkdir(exist_ok=True)
    (inputs / "eval_sample_private.json").write_text(json.dumps({"generation": records, "preference": []}), encoding="utf-8")
    loads = []

    def load_model(spec):
        loads.append(spec["id"])
        return model_for(spec)

    space, stdout = {"__name__": "__main__"}, io.StringIO()
    with open(NOTEBOOK, encoding="utf-8") as f:
        cells = ["".join(c["source"]) for c in json.load(f)["cells"] if c["cell_type"] == "code"]
    with contextlib.redirect_stdout(stdout):
        for source in cells:
            source = "\n".join(line for line in source.split("\n") if not line.startswith("!") and '"No GPU' not in line)
            source = source.replace('"/kaggle/input"', repr(str(inputs))).replace('"/kaggle/working"', repr(str(outputs)))
            source = source.replace('"/tmp/hf"', repr(str(Path(folder, "hf")))).replace("max_new_tokens=60", "max_new_tokens=5")
            exec(compile(source, "<cell>", "exec"), space)
            if "import AutoModelForCausalLM" in source:
                space["AutoTokenizer"] = types.SimpleNamespace(from_pretrained=tokenizer_for)
            if "def load_model" in source:
                space["load_model"] = load_model
    return space, stdout.getvalue(), loads, outputs


def check(name, condition):
    print(("PASS  " if condition else "FAIL  ") + name)
    if not condition:
        sys.exit(1)


if __name__ == "__main__":
    records = make_records(24)
    folder = tempfile.mkdtemp()
    space, text, loads, outputs = run(folder, records)
    check("all four models answered every conversation", len(loads) == 4 and all(len(rows) == 24 for rows in space["OUT"].values()))
    check("some chats needed preparing, and the strict format accepted all", any(r["prepared"] != r["messages"] for r in space["RECORDS"]))
    summary = (outputs / "base_model_summary.json").read_text(encoding="utf-8")
    results = json.loads(summary)["results"]
    check("the summary has a score for each model", all(row["loss_per_char"] > 0 for row in results.values()))
    check("the summary holds no message", not any("\u0600" <= letter <= "\u06ff" for letter in summary))

    before = {name: dict(rows) for name, rows in space["OUT"].items()}
    path = Path(space["outputs_path"]("gemma"))
    path.write_text("".join(path.read_text(encoding="utf-8").splitlines(True)[:10]), encoding="utf-8")   # an interrupted run
    space, text, loads, outputs = run(folder, records)
    check("a second run loads only the unfinished model", loads == [space["MODELS"]["gemma"]["id"]])
    check("the continued run gives the same answers", {k: dict(v) for k, v in space["OUT"].items()} == before)

    key = json.loads((outputs / "blind_key.json").read_text())
    with open(outputs / "blind_votes_private.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    check("the blind sheet has 20 rows and no model name", len(rows) == 20 and not any(n in str(rows) for n in space["MODELS"]))
    for row in rows:   # vote for Karnak every time, wherever it was shuffled to
        letter = next(k for k, name in key[row["row"]].items() if name == "karnak")
        row["sounds_egyptian"], row["makes_sense"] = letter.lower(), "tie"
    voted = Path(folder, "voted.csv")
    for delimiter in ",;":
        with open(voted, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, rows[0].keys(), delimiter=delimiter)
            writer.writeheader()
            writer.writerows(rows)
        counts = score(voted, outputs / "blind_key.json")
        check(f"votes are counted for the right model (separator {delimiter!r})",
              counts["sounds_egyptian"] == {"karnak": 20} and counts["makes_sense"] == {"tie": 20})
    print("All checks passed")
