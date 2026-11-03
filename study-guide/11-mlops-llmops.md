# Study guide 11 — MLOps and LLMOps (book chapter 11)

The book's chapter and my repo side by side. Parts 1–4 are the ideas, parts 5–8 what my repo already has and what is
broken (30 Oct), and the end is the plan.

## The one-sentence version

Chapter 11 makes the LLM Twin run **without me pressing buttons**: every change is checked automatically (CI),
shipped automatically (CD), the pipelines run in the cloud, and the running system is watched (monitoring and alerts),
with a few things only LLMs need (prompt monitoring, guardrails, human feedback).

## Part 1 — DevOps → MLOps → LLMOps

| | Adds | Because |
|---|---|---|
| **DevOps** | Automate build, test, release, deploy, monitor for **code** | People forget steps; machines don't |
| **MLOps** | The same for **code + data + models** | A model changes when the data changes, even if no code changed |
| **LLMOps** | The same for **prompts, LLM outputs, huge models** | Outputs are free text: you cannot unit-test "a good answer" |

The DevOps loop the book starts from: plan → code → build → test → release → deploy → operate → monitor → back to plan.

## Part 2 — The four building blocks of MLOps

| Block | What it stores / does | In my project |
|---|---|---|
| **Feature store** | Features ready for training and inference | Qdrant (embedded chunks), MongoDB (raw data) |
| **Model registry** | Versioned models | Hugging Face Hub (`ahmed2002111622/nilechat-twin-dpo`) |
| **ML metadata store** | Which data, settings and code made which artifact | ZenML (artifacts, run metadata), Comet (training metrics) |
| **Orchestrator** | Runs pipelines in order, on a schedule or a trigger | ZenML (local today; SageMaker in the book) |

## Part 3 — The six MLOps principles

| Principle | Meaning | Example |
|---|---|---|
| **Automation** | Manual → scripted → triggered pipelines | `poe` commands → GitHub Actions |
| **Versioning** | Code (git), data (artifact versions), models (registry) | Why I could find `dpo_v7_rpo` again |
| **Experiment tracking** | Compare runs, keep the best | Comet during SFT/DPO |
| **Testing** | Code tests, **data** tests, **model** tests (behaviour, not just accuracy) | My unit tests; the evaluation notebook |
| **Monitoring** | Logs, system metrics (latency, memory), model metrics, **drift** | CloudWatch logs that showed "Cannot allocate memory" |
| **Reproducibility** | Same inputs → same outputs | Fixed seeds, pinned versions (the tokenizer-version bug was a reproducibility bug) |

**Drift** (the reason monitoring exists for ML): *data drift* = the inputs change (people start writing in
Franco-Arabic), *target drift* = the answers change, *concept drift* = the link between them changes. The model was
right once and quietly stops being right.

## Part 4 — What LLMOps adds

- **Prompt monitoring**: log every prompt, context, answer, latency, token count and cost, so you can read what the
  model actually did. The book uses **Opik** (by Comet). My `/rag` and `/reply` are already decorated with
  `@opik.track`.
- **Guardrails**: checks on the **input** (prompt injection, private data) and the **output** (toxicity, leaked
  data, made-up facts) before anything reaches the user. My twin inventing my age is what an output guardrail is for.
- **Human feedback**: thumbs up/down or preferred answers, collected in production and fed back (that is how
  preference data for DPO is made at scale).
- **Big-model problems**: GPUs, quantization, cost per token (chapter 10).

## Part 5 — CI/CD/CT

| | Runs when | Does | My file |
|---|---|---|---|
| **CI** (continuous integration) | Every **pull request** | Secret scan (gitleaks), lint (ruff), format check, tests | `.github/workflows/ci.yaml` |
| **CD** (continuous delivery) | Every push to **main** | Build the Docker image, push it to **ECR** (AWS's image registry) | `.github/workflows/cd.yaml` |
| **CT** (continuous training) | New data, a schedule, or a drop in quality | Re-run feature → training → evaluation pipelines | ZenML triggers (not set up) |

Why a **Docker image**: the pipelines then run the same way on my laptop, in GitHub, and on SageMaker. It holds the code
and every dependency (the `Dockerfile` installs Python 3.11, Poetry, the project, and Chrome for the crawlers).

Why CI on **pull requests**: problems are caught before they reach `main`. Branch → PR → CI green → merge.

**GitHub secrets**: CD needs AWS keys to push to ECR. They go in the repo's *Settings → Secrets and variables →
Actions*, never in the YAML; the workflow reads `${{ secrets.AWS_ACCESS_KEY_ID }}`.

## Part 6 — Running the pipelines in the cloud (the book's setup)

| Local (mine today) | Cloud (book) |
|---|---|
| MongoDB in Docker | **MongoDB Atlas** (free tier) |
| Qdrant in Docker | **Qdrant Cloud** (free tier) |
| ZenML server on my laptop | **ZenML Pro** server (paid, free trial) |
| Pipelines run on my laptop | **AWS stack**: SageMaker runs each step, **S3** stores artifacts, **ECR** stores the image |

`poe set-aws-stack` switches ZenML to that stack. The settings move from `.env` into a **ZenML secret**
(`poe export-settings-to-zenml`), because a SageMaker machine cannot read my `.env`.

## Part 7 — Alerts

ZenML **alerters** (Slack, email) post a message when a pipeline fails or finishes, so nobody has to watch it.

## Part 8 — My repo on 30 Oct: what exists, what is broken

| Piece | State | Why |
|---|---|---|
| CI (`ci.yaml`) | ❌ last PR failed | **Lint**: `ruff check .` also checks `whatsapp-twin/` scripts, which have many ruff errors. Tests ✅, gitleaks ✅ |
| CD (`cd.yaml`) | ❌ every push to `main` since July | **No AWS secrets in GitHub** (and no ECR repository). Has never pushed an image |
| WhatsApp twin tests | ✅ | its own workflow |
| Opik monitoring | ❌ `401: API key should be provided` | `COMET_API_KEY` is set but Opik does not accept it (to check) |
| Dockerfile | exists | never built in CI |
| ZenML AWS stack | commands exist | needs a ZenML Pro server + cloud MongoDB/Qdrant |
| Alerts, guardrails, CT | none | |

## Part 9 — What I did (30 Oct)

### Step 1: CI green (PR #2, merged)

| Finding | Fix | Lesson |
|---|---|---|
| All 369 lint errors were in `whatsapp-twin/` (a sub-project with its own workflow); my main code was clean | `ruff.toml`: `extend-exclude = ["whatsapp-twin"]` | Decide **what** a check is for before fixing hundreds of warnings |
| Excluding it would hide real bugs too | A **pyflakes-only** step (`ruff check whatsapp-twin --isolated --select F`) in its own workflow | Style checks and bug checks are different tools |
| Removing "unused" imports in the evaluation harness would have broken `test_full.py` (it uses `tempfile` through `from harness import *`), and CI never runs those tests | Kept them, marked `# noqa: F401 (re-exported)` | A linter's "unused" is not always unused; check who imports the module |
| Local tests used the project venv, CI uses a clean one | Ran every step in a **fresh Python 3.11 venv** with only what the workflow installs | Reproduce CI's environment, not your laptop's |

Way of working: a **clean branch from `origin/main`** in a separate folder (`git worktree add`), so the fix did not carry 30 unrelated local commits.

### Step 2: Opik prompt monitoring

| Symptom | Cause | Fix |
|---|---|---|
| `401: API key should be provided` | `COMET_API_KEY=str` (placeholder) | Real key, typed hidden |
| Every trace `400 … timestamp '2202-10-09' … too_far_future` | opik 0.2.2's `uuid7` library made ids dated 2202 | Upgrade to opik 1.11 (`poetry add "opik@^1.0"`, checked with `--dry-run` first) |
| Traces in "Opik Demo Agent Observability" | opik 1.x: the project stored by `opik.configure()` wins over `OPIK_PROJECT_NAME` | `opik.configure(..., project_name=settings.COMET_PROJECT)` |
| `/rag` broke with 401 after chapter 10 | token counting loaded `HF_MODEL_ID`, now my private twin | Count with the tokenizer of the model that answers (tiktoken for the OpenAI-compatible backend) |

**The first thing monitoring showed me**: of 65.9 s per `/rag` request, `SelfQuery.generate` (one small LLM call) took
**61.2 s**; query expansion 0.8 s, reranking 1.6 s, writing the answer 0.7 s. ~60 s on one call smells like a request
that hung, hit a 60 s timeout and was retried. Without traces: "RAG is slow". With traces: which call to fix.
Also: steps that run in **threads** show up as separate traces, not inside `rag` (Opik loses the parent across threads).

### Step 3: CD (Docker image → ECR)

| # | What | Who |
|---|---|---|
| 1 | ECR repository `llm-twin` (eu-north-1), scan on push, **lifecycle: keep newest 3 images** (caps the cost) | script (`boto3`) |
| 2 | IAM user **`github-ci`** with only policy **`ECRPushLlmTwin`**: `ecr:GetAuthorizationToken` + push/pull on that one repository | me, in the console |
| 3 | GitHub secrets `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, `AWS_ECR_NAME` | me, in repo settings |
| 4 | First run: login ✅ (failed since July), **build ❌**: `python:3.11-slim-bullseye` is Debian 11, end-of-life, apt-get 404 | |
| 5 | `python:3.11-slim-bookworm`; reproduced and checked the Chrome layer locally with `docker build`; updated actions (`amazon-ecr-login@v2` masks the password); free disk space; layer cache | PR, merged |

**Least privilege**: GitHub gets a key that can push to one repository and nothing else. If it leaks, the damage is
one image registry, not my account.

Found on the way: the image installs **GPU PyTorch** (CUDA libraries such as `nvidia-cublas-cu12`, several GB) that a
CPU pipeline image never uses. Slimming it (CPU-only PyTorch) is the next improvement.

## The plan

1. ~~**CI green**~~ ✅ PR #2.
2. ~~**Opik working**~~ ✅ (branch `chapter-11-monitoring`, local).
3. **CD working**: login ✅, build on Debian 12 → watching the first push.
4. Next: fix the 61 s self-query call (now visible in Opik); a CPU-only image; an output guardrail on `/reply`; a
   failure alert. The cloud pipelines (ZenML AWS stack) need a paid ZenML server.

## Explain-back questions

1. What does MLOps add to DevOps, and what does LLMOps add to MLOps?
2. Name the four MLOps building blocks and where each one lives in my project.
3. What are data, target and concept drift? Give an example for my WhatsApp twin.
4. CI vs CD vs CT: when does each run and what does it do?
5. Why build a Docker image at all?
6. Why do the AWS keys go into GitHub secrets and not the workflow file?
7. What does prompt monitoring record that normal logs do not?
8. Which guardrail would have caught my twin inventing my age?
9. Why must settings move into a ZenML secret when pipelines run on SageMaker?
10. My CD failed at "Configure AWS credentials" for three months. What does that tell you, and what would have warned me
    sooner?
11. Why did I exclude `whatsapp-twin/` from the main lint instead of fixing 369 warnings, and what replaced it?
12. Why was removing "unused" imports from the evaluation harness wrong?
13. What does the `github-ci` user's policy allow, and why not reuse my admin key?
14. Opik showed 61 of 66 seconds in one step. What would you look at next?
15. Why does a base image's Debian version matter years after it was written?
