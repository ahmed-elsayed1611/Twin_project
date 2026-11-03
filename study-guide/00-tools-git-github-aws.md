# Tools course: Git, GitHub, tokens, AWS and the rest

A short course on every tool the project uses outside the Python code, in the order to learn
them. Each lesson says: **what it is**, **an everyday comparison**, **where it is in my
project**, **the commands or clicks**, and **the mistakes to avoid**. Quiz at the end.

Order: Git → GitHub → secrets and tokens → Docker → CI/CD → AWS basics → AWS services →
Hugging Face and Opik → how everything connects.

---

## Lesson 1 — Git: saving versions of code

**What it is.** Git records the history of a folder. Each saved point is a **commit**: a
snapshot of the files plus a message saying what changed and why.

**Comparison.** Save points in a video game. You can always go back to one, and you can see
what changed between two of them.

**The words**

| Word | Meaning |
| --- | --- |
| Repository (repo) | A folder whose history Git tracks (`~/Twin_project`) |
| Commit | One saved snapshot, with an ID like `37b5f62` and a message |
| Branch | A separate line of commits, so work can happen without touching the main version |
| `main` | The official branch: the version others see and use |
| Merge | Bringing a branch's commits into another branch (usually into `main`) |
| Working tree | The files as they are on disk right now, including unsaved changes |
| Staging (`git add`) | Choosing which changes go into the next commit |
| Worktree | A second folder for the same repo, on another branch (I used `~/Twin_project_ci`) |

**In my project.** One branch per piece of work: `chapter-10-sagemaker-cpu`,
`chapter-11-monitoring`, `ci-lint-scope`, `cd-docker-bookworm`. The last two were merged
into `main` through pull requests; the others are still only on my laptop.

**Commands**

```bash
git status                    # what changed, which branch I am on
git log --oneline -10         # the last 10 commits
git switch -c my-branch       # create a new branch and move to it
git switch main               # go back to main
git add file.py               # stage a change
git commit -m "Fix chunk length"   # save the snapshot
git diff                      # see unstaged changes
```

**Mistakes to avoid**
- Working directly on `main`. Make a branch first.
- One commit with ten unrelated changes. One commit = one idea, so it can be explained and undone.
- Committing secrets (Lesson 3). Git keeps history forever, so deleting the file later does not remove it.

---

## Lesson 2 — GitHub: Git on the internet, and pull requests

**What it is.** Git works on my laptop. GitHub stores a copy of the repo online (the
**remote**, called `origin`), so others can see it and machines can run checks on it.

**Comparison.** Git is my notebook; GitHub is the shared library where the notebook is
published and reviewed.

**The words**

| Word | Meaning |
| --- | --- |
| Remote / `origin` | The copy of the repo on GitHub |
| Push | Send my local commits to GitHub (`git push -u origin my-branch`) |
| Pull | Get new commits from GitHub (`git pull`) |
| Pull request (PR) | A request to merge one branch into another, with a page for review and checks |
| Checks | Automatic tests GitHub runs on a PR (Lesson 5). Green = passed, red = failed |
| Merge (on GitHub) | The button that brings the PR into `main` once checks are green |

**In my project.** PR "ci-lint-scope" fixed the failing lint check; PR "cd-docker-bookworm"
fixed the deploy workflow. Both were opened and merged by me, after CI went green.

**The flow for every change**
1. `git switch -c fix-something` on my laptop.
2. Change code, run tests, `git commit`.
3. `git push -u origin fix-something`.
4. On GitHub: **Compare & pull request** → write what and why → **Create pull request**.
5. Wait for the checks. Red: read the log, fix, push again (the PR updates itself).
6. Green: **Merge pull request**, then `git switch main && git pull` on my laptop.

**Why companies work this way.** Nothing reaches `main` without passing the checks, and every
change has a written reason. In an interview, "I work through PRs with CI" is a real skill.

---

## Lesson 3 — Secrets: keys, tokens and `.env`

**What it is.** A **secret** is anything that proves who I am to a service: a password, an
API key, an access token. Whoever has it can act as me.

**Comparison.** A house key. It does not matter who made the copy; whoever holds it gets in.

**The secrets in my project**

| Secret | What it opens | Where it lives |
| --- | --- | --- |
| AWS access key (ID + secret key) | My AWS account, with the rights of one IAM user | `.env` (`AWS_ACCESS_KEY`, `AWS_SECRET_KEY`) |
| Hugging Face token | My private model `nilechat-twin-dpo` | `.env` (`HUGGINGFACE_ACCESS_TOKEN`) |
| OpenAI / Comet keys | The LLM API, Opik monitoring | `.env` |
| GitHub personal access token | My GitHub account from the command line | Not used now (all 8 expired) |
| GitHub Actions secrets | AWS keys for CD | GitHub → repo Settings → Secrets |

**`.env`.** A plain text file with `NAME=value` lines that the code reads at start
(`llm_engineering/settings.py`). It is listed in `.gitignore`, so Git never commits it.
`.env.example` is the safe copy with empty values, which *is* committed.

**GitHub tokens.** A personal access token (PAT) is a password for programs. **Classic**
tokens have broad scopes (like `repo`); **fine-grained** tokens can be limited to one repo and
specific permissions. Both should have an **expiry date**. All 8 of mine had expired, so the
one in the old Notion page could no longer be used.

**Rules**
- Never paste a secret in a chat, a Notion page, a screenshot or a commit.
- Type secrets with hidden input: `read -rsp "Key: " K` (nothing shows on screen).
- Give each secret the smallest rights it needs (least privilege) and an expiry.
- If one leaks: **create a new one, switch to it, check it works, then delete the old one.**
  That is exactly what I did on 3 Nov with the `ahmed-admin` key.
- CI scans for leaks: the `gitleaks` step fails a PR that contains something that looks like a key.

---

## Lesson 4 — Docker: packing the app with everything it needs

**What it is.** Docker packs code plus its exact environment (Python version, libraries,
system packages) into an **image**. Running an image gives a **container**.

**Comparison.** An image is a frozen ready meal; a container is that meal heated and served.
It tastes the same on any stove.

| Word | Meaning |
| --- | --- |
| Dockerfile | The recipe for an image (`FROM python:3.11-slim-bookworm`, then install, copy, run) |
| Image | The built result; has a name and a **tag** (a version label like `latest` or a commit ID) |
| Container | A running copy of an image |
| Layer | Each Dockerfile step is cached; unchanged steps are not rebuilt |
| Registry | A store for images: Docker Hub, or Amazon **ECR** in my project |
| `docker-compose.yml` | Runs several containers together: MongoDB and Qdrant on my laptop |

**In my project.** `docker-compose.yml` starts MongoDB and Qdrant locally. The `Dockerfile`
builds the whole project into one image (3.69 GB), which CD pushes to ECR. The book's
Dockerfile used Debian **bullseye**, whose package servers were shut down, so the build
failed for months; switching to **bookworm** fixed it.

---

## Lesson 5 — CI/CD with GitHub Actions

**What it is.**
- **CI (continuous integration):** on every PR, a machine checks the code: tests, style, secrets.
- **CD (continuous delivery/deployment):** on every merge to `main`, a machine builds and
  ships the result (my Docker image to ECR).

**Comparison.** CI is the quality inspector on the production line; CD is the truck that
takes approved products to the warehouse.

**The words**

| Word | Meaning |
| --- | --- |
| Workflow | A YAML file in `.github/workflows/` (`ci.yaml`, `cd.yaml`) |
| Trigger (`on:`) | When it runs: `pull_request` for CI, `push` to `main` for CD |
| Job / step | A job runs on one machine; steps are its commands, in order |
| Runner | The temporary GitHub machine (`ubuntu-latest`) that runs the job |
| Action | A ready-made step, like `actions/checkout@v4` or `aws-actions/amazon-ecr-login@v2` |
| Secrets in Actions | `${{ secrets.AWS_ACCESS_KEY_ID }}`: values stored on GitHub, hidden in logs |

**In my project**
- `ci.yaml`: gitleaks (secrets) → ruff (lint and format) → pytest. Was red because of 369
  style errors in `whatsapp-twin`; fixed by giving that folder its own check.
- `cd.yaml`: checkout → free disk → AWS login with the `github-ci` user → log in to ECR →
  build and push the image (with layer cache, `provenance: false`).

---

## Lesson 6 — AWS basics: accounts, users, roles, regions, money

**What it is.** Amazon Web Services rents computers and services by the hour or by use.

**Root user vs IAM users**

| | Root user | IAM user |
| --- | --- | --- |
| Sign in with | The account's email | Account ID `551169295283` + user name |
| Power | Everything, cannot be limited | Only what its policies allow |
| Use for | Billing and account settings, rarely, with MFA | Daily work |

**IAM (Identity and Access Management)** decides *who* can do *what*.

| Word | Meaning | In my project |
| --- | --- | --- |
| IAM user | A person or program with its own credentials | `ahmed-admin`, `sagemaker-deployer`, `github-ci` |
| Policy | A JSON list of allowed actions | `AdministratorAccess`; my own `ECRPushLlmTwin` (only push to one ECR repo) |
| Access key | ID + secret for programs (not for the website) | In `.env`, and in GitHub secrets for `github-ci` |
| Role | A set of rights a **service** takes on temporarily; no password or keys | `SageMakerExecutionRoleLLM`: lets SageMaker read the model and write logs |
| Least privilege | Give only the rights needed | `github-ci` can push images and nothing else |

**User vs role, simply:** a user is *me* (or my program) calling AWS; a role is the badge
AWS gives to *its own service* so it can work on my behalf.

**Regions.** AWS runs in many places (`eu-north-1` = Stockholm). Resources live in one
region. My free plan only allows `eu-north-1`, so everything is there.

**Money**
- **Budget alert:** an email when spending passes a limit. Set first, always.
- **Quotas:** limits per account, like "0 GPU instances of type ml.g5". Raising one needs a
  request; mine was rejected because the account was new.
- **The big rule:** an endpoint bills every hour it exists, used or not. Delete it at the end
  of every session and check the console.

---

## Lesson 7 — The AWS services I used

| Service | What it is | What I did with it |
| --- | --- | --- |
| **SageMaker** | Managed machine learning: training and serving models | Served my twin on a real-time endpoint |
| **ECR** (Elastic Container Registry) | A private store for Docker images | CD pushes the project image to the `llm-twin` repo; a lifecycle rule keeps the newest 3 |
| **IAM** | Users, roles, policies (Lesson 6) | 3 users, 1 role, 1 custom policy |
| **STS** | "Who am I?" and temporary credentials | `get_caller_identity` to check which user a key belongs to |
| **CloudWatch** | Logs and metrics | Where the endpoint's error logs appear ("Worker died", out of memory) |
| **Billing / Budgets** | Costs and alerts | The budget alert |

**A SageMaker deployment has three parts**
1. **Model:** which container image to run (Hugging Face's ready-made image, a "DLC") and
   which model to load (`HF_MODEL_ID` from the Hub).
2. **Endpoint configuration:** which machine (`ml.m5.2xlarge`, CPU) and how many.
3. **Endpoint:** the running service with a URL that `invoke_endpoint` calls.

**Lessons from my deployment**
- "InService" means the machine is up, not that the model works. Always send a test request.
- A real-time endpoint must answer within 60 seconds, so replies were limited to 40 tokens.
- One model worker instead of eight, or the machine ran out of memory.

---

## Lesson 8 — Hugging Face Hub and Opik

**Hugging Face Hub.** GitHub for models. My model `ahmed2002111622/nilechat-twin-dpo` is a
**private** repo, so loading it needs my HF token. SageMaker downloads it from there when the
endpoint starts. I fixed one file in it (`tokenizer_config.json`) because the serving
container used an older `transformers` version.

**Opik (by Comet).** Records every LLM request as a **trace**: the input, the output, each
step inside (spans), the time and the tokens. It showed that one call (`SelfQuery.generate`)
took 61 of 66 seconds, a problem invisible without it. That is **monitoring**: seeing what
the system does in real use.

---

## Lesson 9 — How it all connects

```
my laptop                         GitHub                          AWS (eu-north-1)
---------                         ------                          ----------------
code + .env (secrets)  --push-->  branch --PR--> CI checks
                                      | merge (green)
                                      v
                                    main  --CD--> build image --> ECR (llm-twin)

Hugging Face Hub (private model) ------------------------------> SageMaker endpoint
                                                                   (role: SageMakerExecutionRoleLLM)
FastAPI /reply on my laptop --invoke_endpoint (ahmed-admin key)--> endpoint --> reply
FastAPI /rag on my laptop --> Qdrant + MongoDB (Docker, local) --> LLM --> answer
                     every request traced in Opik
```

Still missing (in the plan): the FastAPI service and the databases in the cloud.

---

## Quiz (answer out loud, without looking)

1. What is the difference between a commit, a branch and a pull request?
2. Why do I never work directly on `main`?
3. What happens on GitHub between "Create pull request" and "Merge"?
4. Why is `.env` in `.gitignore`, and what is `.env.example` for?
5. A key leaked. What are the four steps, in order?
6. What is the difference between a Docker image and a container? Where is my image stored?
7. What is the difference between CI and CD? What triggers each in my project?
8. Root user vs IAM user: which do I use daily, and why?
9. IAM user vs IAM role: who uses `github-ci`, and who uses `SageMakerExecutionRoleLLM`?
10. What are the three parts of a SageMaker deployment?
11. Why does "InService" not prove the endpoint works?
12. Why must the endpoint be deleted after each session?
13. What did Opik show that I could not see before?
