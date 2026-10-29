# Study guide 10 — Inference pipeline deployment (book chapter 10)

The book's chapter and my own setup side by side. Parts 1–4 are the ideas, parts 5–8 walk through the code, and the
end is my AWS account's story (free plan, quota) and what I do next.

## The one-sentence version

Chapter 10 takes the fine-tuned model from chapters 5–6 and the RAG code from chapter 9 and turns them into two
running services: an **LLM service** on a GPU (a SageMaker endpoint) that only generates text, and a **business
service** on a CPU (FastAPI) that retrieves context, builds the prompt and calls the LLM service.

## Where it picks up

| Chapter | What it gave me | What chapter 10 does with it |
|---|---|---|
| 4 (feature pipeline) | Cleaned, chunked, embedded documents in Qdrant | The business service reads them at request time |
| 5–6 (SFT, DPO) | A fine-tuned model on the Hugging Face Hub (`HF_MODEL_ID`) | SageMaker downloads it and serves it |
| 9 (RAG inference) | `ContextRetriever`: self-query, query expansion, filtered search, reranking | Wrapped in a `/rag` API endpoint |

This is the **I** of the FTI architecture (feature / training / inference): the inference pipeline. It reads from the
feature store (Qdrant) and the model registry (Hugging Face Hub), and never trains anything.

## Part 1 — Three things decide how you deploy

| Question | Term | For the LLM Twin |
|---|---|---|
| How fast must one answer come back? | **Latency**: time from request to answer | Seconds, a person is waiting |
| How many answers per second? | **Throughput**: requests (or tokens) per second | Low: a demo with a few users |
| How does the data arrive? | One request at a time, a queue, or a big dataset | One request at a time |

And a fourth one that is always there: **cost**. A GPU that runs 24 hours costs the same whether anyone uses it.

## Part 2 — The four ways to serve a model on SageMaker

| Type | How it works | Good for | Limits worth knowing |
|---|---|---|---|
| **Real-time** | An always-on HTTPS endpoint; you call it, it answers | Chat, APIs, anything a person waits for | Answer within **60 seconds**; you pay while it runs, even idle |
| **Asynchronous** | Requests go into a queue, results land in S3 | Long jobs, big inputs | You collect the answer later; can scale to zero |
| **Batch transform** | Runs the model over a whole dataset in S3, then shuts down | Nightly scoring, evaluation runs | No live endpoint at all |
| **Serverless** | Starts on the first request, scales to zero when idle | Rare, small requests | **CPU only**, max 6 GB memory, slow cold starts |

The book picks **real-time**: someone types a question and waits. (My account story at the end is why serverless and
CPU real-time matter to me too.)

## Part 3 — Monolith or microservices

| | Monolith | Microservices (the book's choice) |
|---|---|---|
| Shape | One app: retrieval + prompt + model, on one GPU machine | LLM service on a GPU, business service on a CPU |
| Scaling | Scale everything together | Scale each part on its own |
| Cost | The GPU also runs the cheap work (HTTP, retrieval) | The GPU only generates text |
| Price | Simple, fast (no network hop) | One extra network call, two things to deploy and monitor |

Why it is worth it here: **the GPU is the expensive part**. Retrieval, reranking and building prompts run fine on CPU.
Splitting them also means I can change the RAG logic without redeploying the model, or swap the model without touching
the API.

## Part 4 — What actually runs on the GPU: TGI

SageMaker runs a model inside a **Docker container**. The book uses Hugging Face's **TGI (Text Generation Inference)**
container, a server built only for LLMs:

- **Continuous batching**: new requests join a batch while others are still generating, instead of waiting for the
  whole batch to finish. More throughput from the same GPU.
- **Paged attention / KV cache management**: keeps the attention memory of many requests without wasting GPU memory.
- **Quantization**: the book sets `HF_MODEL_QUANTIZE=bitsandbytes`, so the 8B model loads in 8-bit (~9 GB instead of
  ~16 GB in 16-bit) and fits a 24 GB A10G with room for the KV cache.

The token limits are TGI settings, set as environment variables in
`infrastructure/aws/deploy/huggingface/config.py`:

| Setting | Value | Meaning |
|---|---|---|
| `MAX_INPUT_LENGTH` | 2048 | Longest prompt TGI accepts |
| `MAX_TOTAL_TOKENS` | 4096 | Prompt + generated tokens, per request |
| `MAX_BATCH_TOTAL_TOKENS` | 4096 | All requests in one batch together |
| `MAX_NEW_TOKENS_INFERENCE` (client side) | 600 | How much I ask it to generate; 2048 + 600 stays under 4096 |

If a request breaks these, TGI refuses it instead of crashing, which is the reason they exist.

## Part 5 — The pieces of a SageMaker endpoint

Deploying creates three AWS objects, in this order:

```
Model            = container image (TGI) + HF_MODEL_ID and settings + the execution role
  ↓
Endpoint config  = which model, on which instance type (ml.g5.2xlarge), how many instances
  ↓
Endpoint         = the running machine(s) with an HTTPS address, named "twin"
```

And two IAM things it needs (I created both on 26 Oct):

| | What it is | Mine |
|---|---|---|
| **IAM user** for deploying | Who runs the deploy code; its keys are in `.env` | `ahmed-admin` (the book also creates `sagemaker-deployer` with only the policies it needs) |
| **Execution role** | What SageMaker itself may do: pull the image from ECR, download the model, write logs to CloudWatch | `SageMakerExecutionRoleLLM` (`AWS_ARN_ROLE`) |

A user is a person or my code; a role is borrowed by an AWS service. The role's "trust relationship" says
`sagemaker.amazonaws.com` may borrow it.

**Model-based vs inference-component endpoints.** `run.py` deploys `EndpointType.MODEL_BASED`: one model per
endpoint. The other type, `INFERENCE_COMPONENT_BASED`, puts one or more models on an endpoint as "components", each with
its own CPU/GPU/memory (`model_resource_config`) and number of copies. Autoscaling in this repo works on components.

## Part 6 — The deploy code (`infrastructure/aws/deploy/huggingface/`)

| File | What it does |
|---|---|
| `run.py` | Entry point (`poe deploy-inference-endpoint`): finds the TGI image for my region, builds the strategy, deploys |
| `sagemaker_huggingface.py` | `SagemakerHuggingfaceStrategy` → `DeploymentService` → `HuggingFaceModel(...).deploy(...)` |
| `config.py` | The TGI environment (model ID, HF token, token limits, quantization) and the component resources |
| `model/utils.py` | `ResourceManager`: does the endpoint / endpoint config exist already? |

Design patterns to name: **Strategy** (`DeploymentStrategy` in `domain/inference.py`, so another way of deploying can
be added without changing the caller) and a service class that holds the AWS client.

`container_startup_health_check_timeout=900` gives the container 15 minutes to download and load the model before
SageMaker gives up; an 8B model needs most of that.

**My change (26 Oct):** the book's code builds `HuggingFaceModel` and finds the image with the default AWS session,
which reads `~/.aws/` from `aws configure`. I never ran that, so the deploy would have failed with "no credentials".
I added `sagemaker_session()` in `sagemaker_huggingface.py`, built from the `.env` settings, and passed it to both
`HuggingFaceModel` and `get_huggingface_llm_image_uri`. Now every AWS setting comes from one place.

## Part 7 — One request, end to end

```
POST /rag {"query": "..."}                       infrastructure/inference_pipeline_api.py (FastAPI, CPU)
  → rag(query)
      → ContextRetriever.search(query, k=3)       chapter 9: self-query + expansion (OpenAI), Qdrant, rerank
      → no documents? return a fixed answer        my change: never let the model answer from memory
      → EmbeddedChunk.to_context(documents)
      → call_llm_service(query, context)
          → InferenceExecutor.execute()            model/inference/run.py
              → instruction = prompt.format(query, context)
              → Alpaca template: ### Instruction / ### Response
              → LLMInferenceSagemakerEndpoint      model/inference/inference.py
                  → boto3 "sagemaker-runtime".invoke_endpoint("twin", JSON payload)
                  ← [{"generated_text": "..."}]
  ← {"answer": "..."}   (Opik logs the trace: tokens, model id, temperature)
```

The payload TGI expects:

```json
{"inputs": "<the whole prompt>",
 "parameters": {"max_new_tokens": 600, "temperature": 0.01, "top_p": 0.9,
                "repetition_penalty": 1.1, "return_full_text": false}}
```

`return_full_text: false` = give back only the new text, not the prompt again.

**The template must match training.** `InferenceExecutor` wraps the prompt in Alpaca because the book's
`TwinLlama-3.1-8B-DPO` was trained on Alpaca (my fix 9.12; `tests/unit/test_rag.py` checks the two copies match). My
NileChat twin was trained with **ChatML** (`<|im_start|>user ... <|im_end|>`, study guide 5, part 5). Deploying my own
model means changing the template too, or it will get prompts in a format it never saw.

**My addition: `LLM_INFERENCE_BACKEND`.** `"sagemaker"` calls the endpoint; `"openai_compatible"` sends the same
instruction to any OpenAI-style API (`model/inference/openai_compatible.py`). It has the same interface (`Inference`),
so the RAG service runs before any endpoint exists. Another use of the same Strategy idea.

## Part 8 — Autoscaling and deleting

**Autoscaling** (`infrastructure/aws/deploy/autoscaling_sagemaker_endpoint.py`) uses AWS Application Auto Scaling:

1. **Register a scalable target**: "the number of copies of this inference component may go from 1 to 6".
2. **Put a target-tracking policy**: "keep about 4 invocations per copy (`SageMakerInferenceComponentInvocationsPerCopy`)".
   Above the target, add copies; below it, remove them.
3. **Cooldowns**: wait this long after scaling out / in before scaling again, so it does not flap.

Worth knowing: it targets an **inference component** (`resource_id = inference-component/...`), so it does nothing for
the `MODEL_BASED` endpoint that `run.py` deploys. To try it, deploy with `INFERENCE_COMPONENT_BASED`.

**Deleting** (`poe delete-inference-endpoint`) removes the endpoint, the endpoint config and the model. This is the
step that stops the bill. Small thing I noticed: it looks up the config with the *endpoint* name; that works only
because both are called `twin`.

## Run it (once a GPU is allowed)

```bash
poetry poe deploy-inference-endpoint     # 10–20 min; wait for InService
poetry poe test-sagemaker-endpoint       # one prompt straight to the endpoint
poetry poe local-infrastructure-up       # Qdrant + MongoDB for retrieval
poetry poe run-inference-ml-service      # FastAPI on :8000
poetry poe call-inference-ml-service     # one RAG request
poetry poe delete-inference-endpoint     # stop paying
```

Settings I need in `.env`: `AWS_REGION`, `AWS_ACCESS_KEY`, `AWS_SECRET_KEY`, `AWS_ARN_ROLE`, `HUGGINGFACE_ACCESS_TOKEN`,
`OPENAI_API_KEY` (query expansion and self-query in retrieval).

## My AWS account's story (26–28 Oct)

| Step | What happened | Lesson |
|---|---|---|
| First `create-sagemaker-role` | `InvalidClientTokenId` | `.env` still had `str` from `.env.example` |
| Frankfurt quota page | "Region unavailable" | New accounts on the **free plan** get one region: mine is **eu-north-1** (Stockholm) |
| Second try | `AccessDenied` on `iam:CreateUser` | The new IAM user had **no policies**; attached AdministratorAccess |
| Roles | Created `sagemaker-deployer` and `SageMakerExecutionRoleLLM` | |
| GPU quota | `ml.g5.2xlarge for endpoint usage` = 0; asked for 1 | **Rejected 28 Oct**: AWS wants a history of usage first |
| What I may run | Up to 8 of each **CPU** type (`ml.m5`, `ml.c5`, `ml.r5`, …), serverless endpoints, **no GPUs** | |

Quotas exist so a new or hacked account cannot run up a huge bill overnight. AWS's advice: use the current quotas, then
ask again after a full billing cycle (early December for me).

## Part 9 — What I built: my DPO twin on a CPU endpoint (29 Oct)

**Decision first.** My twin is not the book's twin. The book's model learned the authors' writing and answers from RAG
context (LinkedIn posts from their articles). Mine learned **my WhatsApp replies**: a fixed system message, Contact's
message as `user`, my reply as `assistant`, in ChatML, with no context. So I deployed it for that job, behind a new
`POST /reply`, and left the book's `/rag` on the `openai_compatible` backend (Cerebras `gpt-oss-120b`). The RAG index
holds the book authors' articles, not my messages, which were only ever training data.

```
POST /reply {"message": "عامل ايه النهاردة؟"}          FastAPI, my laptop (CPU)
  → TwinReplyExecutor                                    model/inference/run.py
      → my system message + Contact's message → ChatML (the twin's own chat_template.jinja)
      → invoke_endpoint("twin", greedy, repetition_penalty 1.1, no_repeat_ngram_size 4, 40 tokens, stop at <|im_end|>)
  ← {"reply": "الحمدلله بخير"}                            SageMaker ml.m5.2xlarge, Hugging Face CPU container
```

### The steps

| # | Step | Where |
|---|---|---|
| 1 | Merge the DPO adapter (`dpo_v7_rpo`, the evaluated run) into the SFT model and upload it to a **private** repo `ahmed2002111622/nilechat-twin-dpo` (6.2 GB). SageMaker cannot read Google Drive. | `whatsapp-twin/deployment/notebooks/upload_model_to_hub.ipynb` (Colab, CPU) |
| 2 | `DEPLOYMENT_TARGET` (`gpu` = book's TGI, `cpu` = mine), `CPU_INSTANCE_TYPE`, `CPU_INFERENCE_IMAGE_TAG`, the twin's system message and length | `settings.py`, `.env` |
| 3 | CPU container settings: `HF_MODEL_ID`, `HF_TASK=text-generation`, token, one worker | `aws/deploy/huggingface/config.py` |
| 4 | Pick image + instance by target; the CPU image is AWS's `huggingface-pytorch-inference:2.6.0-transformers4.51.3-cpu` | `aws/deploy/huggingface/run.py` |
| 5 | `TwinReplyExecutor` + `TwinChatTemplate` (training prompt, stop token, evaluation's decoding) | `model/inference/run.py` |
| 6 | `POST /reply` | `infrastructure/inference_pipeline_api.py` |
| 7 | `poe test-twin-endpoint` (3 messages, timed), `poe call-twin-reply-service`, 7 unit tests | `model/inference/test_twin.py`, `pyproject.toml`, `tests/unit/test_twin_reply.py` |

### Container (TGI) vs container (CPU)

| | TGI (book, GPU) | Hugging Face CPU inference container (mine) |
|---|---|---|
| Inside | Rust LLM server: continuous batching, paged KV cache | Multi Model Server + a plain transformers `pipeline` |
| Settings | `MAX_INPUT_LENGTH`, `MAX_TOTAL_TOKENS`, quantization | `HF_TASK`, `SAGEMAKER_MODEL_SERVER_WORKERS` |
| Stop token | `"stop": ["<|im_end|>"]` | `"eos_token_id": 151645` (passed to `generate()`) |
| Repetition | `repetition_penalty` | also `no_repeat_ngram_size` |

### What went wrong, and what each one taught me

| Problem | What I saw | Cause | Fix | Lesson |
|---|---|---|---|---|
| `InvalidClientTokenId` | role script failed | `.env` still had `str` | real keys (typed hidden) | read the config before the code |
| `AccessDenied: iam:CreateUser` | | IAM user had 0 policies | attach AdministratorAccess | a new IAM user can do nothing |
| No GPU | quota 0, request **rejected** | new account, no usage | CPU endpoint now, ask again in Dec | quotas protect against surprise bills |
| Deploy would have failed | no `~/.aws` | book code needs `aws configure` | `sagemaker_session()` from `.env` | one source of settings |
| SDK too old | knew CPU images only up to transformers 4.37 | `sagemaker` 2.232 | ask ECR which tags exist; pass the image URI | the image is just a URI |
| Colab merge failed | `ImportError` torchao | Colab's torchao 0.10 vs peft | `pip uninstall torchao` | |
| **InService but broken** | "Worker died … Cannot allocate memory" | **8 workers** (1 per vCPU) × 12 GB copies on 32 GB | `SAGEMAKER_MODEL_SERVER_WORKERS=1` | **InService ≠ working**: `/ping` only checks the server, test a real request |
| Local tokenizer failed | `untagged enum ModelWrapper` | project's old `tokenizers` vs Colab's new `tokenizer.json` | read `chat_template.jinja` + `added_tokens` as files (`TwinChatTemplate`) | the prompt needs a template and an id, not a tokenizer |
| `'list' object has no attribute 'keys'` | 400 from the endpoint | transformers 5 saves `extra_special_tokens` as a list; 4.51 wants a dict | rename to `additional_special_tokens` on the Hub, redeploy | files saved by a newer library may not load in an older one |
| Timeout | "احكيلي عن نفسك" > 60 s | ~1 token/s on CPU × 100 tokens | 40 tokens | real-time endpoints have a 60 s limit |
| Loop | "انا احمد احمد احمد …" | sampling, no repetition guard | evaluation's decoding: greedy, 1.1, no-repeat 4 | serve with the settings you evaluated with |

### Result

| Contact | Twin | Time |
|---|---|---|
| عامل ايه النهاردة؟ | الحمدلله بخير | 12.5 s |
| معلش هو انت فاضي دلوقتي؟ | اه الحمد لله | 10.1 s |
| احكيلي عن نفسك | انا احمد السيد من محافظة المنوفيه مواليد 1987 … | 42.8 s |
| `POST /reply` (full path) | `{"reply": "الحمدلله بخير"}` | 13 s |

- Speed: about **1 token per second** on 8 vCPUs in 32-bit. A GPU with TGI would be tens of times faster.
- The third reply **invents facts about me** (place, year, age, height). The style is mine, the facts are not. That
  is a model problem (no grounding, and real personal details in the training data), not a deployment one: the
  system message asks it not to, and it still does. Worth saying in an interview.
- Cost: about 50 minutes of `ml.m5.2xlarge` over three deploys, under $1. Deleted after testing.

### Run it again

```bash
# .env: DEPLOYMENT_TARGET=cpu, HF_MODEL_ID=ahmed2002111622/nilechat-twin-dpo, a Read HF token
poetry poe deploy-inference-endpoint     # ~5 min; then check the logs say "Model ... loaded"
poetry poe test-twin-endpoint            # 3 messages, timed
poetry poe run-inference-ml-service      # FastAPI on :8000 (needs the local Docker infrastructure)
poetry poe call-twin-reply-service       # POST /reply
poetry poe delete-inference-endpoint     # always
```

## Part 10 — Doing it again without help: the exact steps

The order I actually did it in, with what to type and what to check. Every step ends with a **check**: do not go on
until it passes.

### A. AWS account (console, once)

1. **Root user**: turn on MFA. **Billing → Budgets**: a monthly budget with an email alert (e.g. $20).
2. **Region**: the top-right menu. On the free plan only one region works (mine: **eu-north-1**, Stockholm).
   Everything (quota, roles, endpoint) lives in that region.
3. **IAM → Users → Create user** `ahmed-admin` → **Attach policies directly → AdministratorAccess** → Create.
   Then the user → **Security credentials → Create access key → Command Line Interface**. Copy both values.
   *Check*: the user's Permissions tab shows the policy (mine had 0 at first → `AccessDenied`).
4. **Service Quotas → Amazon SageMaker →** search `<instance> for endpoint usage`. GPU ones start at 0; request 1.
   CPU ones (`ml.m5.*`, `ml.c5.*`) are already 8. *Check*: **Quota request history** shows the status.

### B. Keys into `.env` (terminal, never in chat or code)

```bash
cd ~/Twin_project && for k in AWS_ACCESS_KEY AWS_SECRET_KEY HUGGINGFACE_ACCESS_TOKEN; do read -rsp "$k: " v; echo; sed -i "s|^$k=.*|$k=$v|" .env; done
```
Then set the non-secret ones by hand: `AWS_REGION=eu-north-1`.
*Check*: `poetry run python -c "import boto3; from llm_engineering.settings import settings as s; print(boto3.client('sts', aws_access_key_id=s.AWS_ACCESS_KEY, aws_secret_access_key=s.AWS_SECRET_KEY, region_name=s.AWS_REGION).get_caller_identity()['Account'])"`
prints the account id (not `InvalidClientTokenId`).

### C. The two IAM pieces the book's scripts create

```bash
poetry install --with aws
poetry poe create-sagemaker-role             # user "sagemaker-deployer" → sagemaker_user_credentials.json
poetry poe create-sagemaker-execution-role   # role "SageMakerExecutionRoleLLM" → sagemaker_execution_role.json
```
Copy the `RoleArn` from `sagemaker_execution_role.json` into `.env` as `AWS_ARN_ROLE`. Both JSON files are in
`.gitignore` (`sagemaker_*.json`): *check* with `git check-ignore -v sagemaker_user_credentials.json`.

### D. The model somewhere SageMaker can read

SageMaker downloads the model from the Hugging Face Hub (or S3), never from Google Drive.
1. Hugging Face → Settings → Access Tokens: a **Write** token for uploading, a **Read** token for the endpoint.
2. Colab → **File → Upload notebook** → `whatsapp-twin/deployment/notebooks/upload_model_to_hub.ipynb`.
   🔑 Secrets → `HF_TOKEN` (the write token), Notebook access on. **Runtime → Run all**.
3. *Check*: the last cell prints `private: True`, `missing: none | size mismatch: none`.
4. `.env`: `HF_MODEL_ID=ahmed2002111622/nilechat-twin-dpo`, `HUGGINGFACE_ACCESS_TOKEN=` the read token.

### E. The code changes, in the order I made them

| # | Question I asked first | Change |
|---|---|---|
| 1 | Does the book's deploy code read my keys? (It read `~/.aws`, which I don't have.) | `sagemaker_session()` built from `.env`; pass it to `HuggingFaceModel(..., sagemaker_session=)` and `get_huggingface_llm_image_uri(..., session=)` |
| 2 | Which machine can I run? (no GPU quota) | Settings `DEPLOYMENT_TARGET`, `CPU_INSTANCE_TYPE`; `run.py` picks image + instance by target |
| 3 | Which container image, for which transformers? | Listed tags in ECR (`ecr.batch_get_image`, registry `763104351884`, repo `huggingface-pytorch-inference`); picked the newest CPU one → `CPU_INFERENCE_IMAGE_TAG` |
| 4 | What does that container need to start? | `hugging_face_cpu_deploy_config`: `HF_MODEL_ID`, `HF_TASK`, token, `SAGEMAKER_MODEL_SERVER_WORKERS=1` |
| 5 | What exactly did the model see in training? (read the SFT and evaluation notebooks) | `TwinReplyExecutor`: system message + message → ChatML, stop at `<|im_end|>`, the evaluation's decoding |
| 6 | How do callers reach it? | `POST /reply` in `inference_pipeline_api.py` |
| 7 | How do I prove each part? | `tests/unit/test_twin_reply.py` (fakes, no AWS), `test_twin.py` (real endpoint), two poe commands |

How I worked each one: read the existing code first and copy its style; write the smallest change; run
`poetry run ruff check <files>` and `poetry run pytest tests/unit/test_twin_reply.py`; then a **dry run** that builds
everything without creating anything in AWS (call `create_endpoint()` with the strategy mocked and print the image,
instance and settings).

### F. Deploy, prove it works, delete

```bash
poetry poe deploy-inference-endpoint     # 5–15 min until "Deployment completed successfully"
```
1. **Logs before tests.** CloudWatch → Log groups → `/aws/sagemaker/Endpoints/twin` (or the scratch script that reads
   them). Look for `Default workers per model: 1` and `Model ... loaded`. `InService` alone proves nothing.
2. `poetry poe test-twin-endpoint` → three replies with times.
3. `poetry poe run-inference-ml-service` in one terminal, `poetry poe call-twin-reply-service` in another.
4. **Always:** `poetry poe delete-inference-endpoint`, then *check* SageMaker → Inference → Endpoints is empty.

### G. When it fails: where to look

| Symptom | Look at | It was |
|---|---|---|
| Error from a `poe` command before AWS | the Python traceback, the `.env` values | placeholders, missing permissions |
| `InService` but requests fail | CloudWatch container logs | memory (workers), tokenizer file version |
| `ModelError ... (400)` | the `"message"` in the error, then CloudWatch | `'list' object has no attribute 'keys'` |
| `ReadTimeoutError` | reply length × tokens/second vs 60 s | 100 tokens on CPU |
| Strange text (loops, made-up turns) | the decoding settings and stop token vs the evaluation notebook | sampling without repetition guard |

## What I do next

1. **November:** a few short deploy → test → delete sessions, so the account shows steady usage.
2. **Chapter 11:** Opik monitoring on `/reply` (it fails with 401 now: no `OPIK_API_KEY` in `.env`), GitHub Actions CI.
3. **December:** paid plan, a budget alert, and ask for **1 × ml.g5.xlarge** with a short use-case note. Then run the
   book's GPU version (TGI) and compare speed with the CPU one.

## Explain-back questions

1. What are latency and throughput, and which one matters most for the LLM Twin?
2. Name the four SageMaker serving types. Why real-time here, and when would you pick asynchronous or batch instead?
3. Why split the system into an LLM service and a business service? What does the split cost?
4. What do continuous batching and quantization buy you in TGI?
5. Why must `MAX_INPUT_LENGTH` + `max_new_tokens` stay under `MAX_TOTAL_TOKENS`?
6. What are the three AWS objects a deploy creates, and what does each one hold?
7. IAM user vs execution role: who uses each, and for what?
8. Follow one `/rag` request from the HTTP call to the answer. Where does each chapter's work show up?
9. Why does the prompt template at inference have to match the one used in training? What breaks with my NileChat model?
10. How does target-tracking autoscaling decide to add a copy, and what are cooldowns for?
11. Why did AWS refuse my GPU quota, and what did I do instead?
12. A CPU endpoint answers in 40 seconds. What limit are you close to, and what would you change?
13. Why does my twin sit behind `/reply` and not behind `/rag`?
14. The endpoint said InService but every request failed. What happened, and how do you check an endpoint really works?
15. Why does the CPU container take `eos_token_id` while TGI takes `stop`?
16. A model saved by transformers 5 fails to load in transformers 4.51. What broke, and what are two ways to fix it?
17. Why should the endpoint use the same decoding settings as the evaluation?
