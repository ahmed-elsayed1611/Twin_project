"""Serves my WhatsApp twin (NileChat-3B, LoRA SFT + DPO) on Modal. Private: no web endpoint.

    ~/.venvs/modal/bin/modal deploy deploy/modal_twin.py      # run from the repo root
    ~/.venvs/modal/bin/modal run deploy/modal_twin.py         # timing check on neutral sample messages

Only code with Modal credentials (the RAG API's POST /reply, behind its X-API-Key check) can call `Twin.reply`;
there is no public URL. The twin learned from private chats and NileChat's licence allows research use only.

Why Modal and not SageMaker: SageMaker billed per hour while the endpoint was up, so it was deleted after every
session. Modal bills per second and sleeps when idle. It runs on CPU (DEVICE = "cpu"): Modal needs a card on file
for GPUs, and none was accepted (18 Dec). With a card, set DEVICE = "L4" for a GPU; nothing else changes.

The weights come from the private Hub repo in MODEL_ID, downloaded once into a Modal Volume with the token in
the "twin-rag" secret. Generation matches evaluation_v2: sampling at temperature 0.4, no
repetition penalties, and it stops at the end of my turn (<|im_end|>). Message text is never logged.
"""

import modal

MODEL_ID = "ahmed2002111622/nilechat-twin-dpo-v2"
MODEL_DIR = "/weights"
CHATML_END = "<|im_end|>"
# Must match TWIN_SYSTEM_MESSAGE in llm_engineering/settings.py (the system message the twin was fine-tuned with).
SYSTEM_MESSAGE = (
    "Continue the conversation as Ahmed. Match the language, tone, and context of the "
    "conversation. Do not claim to know facts that are not supported by the dialogue."
)

# "cpu" or a Modal GPU type such as "L4".
DEVICE = "cpu"
ON_GPU = DEVICE != "cpu"

image = (
    modal.Image.debian_slim(python_version="3.11")
    # The CPU wheel avoids about 3 GB of CUDA libraries; the GPU build comes from the default index.
    .pip_install("torch==2.5.1", index_url=None if ON_GPU else "https://download.pytorch.org/whl/cpu")
    .pip_install(
        "transformers==4.51.3",
        "peft==0.15.2",
        "accelerate==1.6.0",
        "huggingface_hub==0.30.2",
        "sentencepiece==0.2.0",
    )
)
weights = modal.Volume.from_name("twin-weights", create_if_missing=True)

app = modal.App("twin-model", image=image)


def chat_messages(message: str, history: list[dict] | None = None) -> list[dict]:
    """The prompt's turns in the training order: system message, earlier turns (oldest first), the new message."""
    return [
        {"role": "system", "content": SYSTEM_MESSAGE},
        *(history or []),
        {"role": "user", "content": message},
    ]


@app.cls(
    gpu=DEVICE if ON_GPU else None,
    cpu=None if ON_GPU else 8.0,
    memory=None if ON_GPU else 16384,
    secrets=[modal.Secret.from_name("twin-rag")],
    volumes={MODEL_DIR: weights},
    # Sleep after 2 idle minutes: billed per second only while awake.
    scaledown_window=120,
    # One container at most: caps the cost.
    max_containers=1,
    timeout=300,
)
class Twin:
    @modal.enter()
    def load(self) -> None:
        import os
        from pathlib import Path

        import torch
        from huggingface_hub import snapshot_download

        DEVICE_MAP = "cuda" if ON_GPU else "cpu"
        from transformers import AutoModelForCausalLM, AutoTokenizer

        path = Path(MODEL_DIR) / MODEL_ID.replace("/", "--")
        if not (path / "config.json").exists() and not (path / "adapter_config.json").exists():
            token = os.environ.get("HUGGINGFACE_ACCESS_TOKEN") or os.environ.get("HF_TOKEN")
            snapshot_download(MODEL_ID, local_dir=path, token=token)
            weights.commit()

        self.tokenizer = AutoTokenizer.from_pretrained(path)
        if (path / "adapter_config.json").exists():
            # LoRA adapter only: load its base model, then the adapter on top.
            from peft import AutoPeftModelForCausalLM

            self.model = AutoPeftModelForCausalLM.from_pretrained(
                path, torch_dtype=torch.bfloat16 if ON_GPU else torch.float32, device_map=DEVICE_MAP
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                path, torch_dtype=torch.bfloat16 if ON_GPU else torch.float32, device_map=DEVICE_MAP
            )
        self.model.eval()
        if not ON_GPU:
            torch.set_num_threads(8)
        self.end_id = self.tokenizer.convert_tokens_to_ids(CHATML_END)

    @modal.method()
    def reply(self, message: str, max_new_tokens: int = 25, history: list[dict] | None = None) -> dict:
        """My reply to `message` after the earlier turns in `history`, plus timing and token counts (never logged) for the caller."""
        import time

        import torch

        started = time.perf_counter()
        prompt = self.tokenizer.apply_chat_template(
            chat_messages(message, history),
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.4,
                eos_token_id=self.end_id,
                pad_token_id=self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.end_id,
            )
        new_tokens = output[0, inputs["input_ids"].shape[1] :]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=False)

        return {
            "reply": text.split(CHATML_END, 1)[0].strip(),
            "input_tokens": int(inputs["input_ids"].shape[1]),
            "output_tokens": int(new_tokens.shape[0]),
            "seconds": round(time.perf_counter() - started, 3),
        }


# Neutral test messages only: never real chat messages.
SAMPLES = [
    "ازيك عامل ايه",
    "صباح الخير",
    "انت فين دلوقتي",
    "هتيجي النهارده؟",
    "عملت ايه في الشغل",
    "اكلت ولا لسه",
    "الجو حر اوي النهارده",
    "شفت الماتش امبارح؟",
    "هننزل امتى",
    "تمام ولا ايه",
    "بتعمل ايه دلوقتي",
    "فاضي بكره؟",
    "عايز حاجة من برا؟",
    "نمت كويس؟",
    "ايه رأيك في الفيلم",
    "خلصت المذاكرة؟",
    "كلمني لما توصل",
    "انا زهقان",
    "ايه الاخبار",
    "يلا بينا",
]


@app.local_entrypoint()
def measure() -> None:
    """Cold start, then warm latency (p50/p95) and GPU time per reply. Prints numbers only, never text."""
    import statistics
    import time

    twin = Twin()
    started = time.perf_counter()
    twin.reply.remote(SAMPLES[0])
    cold = time.perf_counter() - started

    totals, gpu, tokens = [], [], []
    for message in SAMPLES:
        started = time.perf_counter()
        result = twin.reply.remote(message)
        totals.append(time.perf_counter() - started)
        gpu.append(result["seconds"])
        tokens.append(result["output_tokens"])

    quantiles = statistics.quantiles(totals, n=20)
    print(f"cold start (first reply): {cold:.1f} s")
    print(f"warm round trip: p50 {statistics.median(totals):.2f} s, p95 {quantiles[18]:.2f} s, n={len(totals)}")
    print(f"generation ({DEVICE}): mean {statistics.mean(gpu):.2f} s, mean new tokens {statistics.mean(tokens):.1f}")
