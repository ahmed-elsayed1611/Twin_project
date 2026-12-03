"""Deploys the RAG API (tools/ml_service.py) to Modal as a public HTTPS endpoint.

    ~/.venvs/modal/bin/modal deploy deploy/modal_app.py      # run from the repo root

The image is built for the API only: CPU PyTorch instead of the CUDA build, and only the packages the API
imports (deploy/requirements_api.txt, 130 pins taken from the working local environment), so it is a few GB
smaller than the full project image. Secrets are not in the image: they come from the Modal secret "twin-rag"
when a container starts.
"""

import modal

MODELS = ("sentence-transformers/all-MiniLM-L6-v2", "cross-encoder/ms-marco-MiniLM-L-4-v2")

image = (
    modal.Image.debian_slim(python_version="3.11")
    # CPU-only wheel: the default PyPI torch pulls in about 3 GB of CUDA libraries the API never uses.
    .pip_install("torch==2.2.2", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install_from_requirements("deploy/requirements_api.txt")
    .env({"HF_HOME": "/models"})
    # Download the embedder and the reranker once, at build time, so a cold start does not download them.
    .run_commands(
        "python -c \"from sentence_transformers import SentenceTransformer, CrossEncoder; "
        f"SentenceTransformer('{MODELS[0]}'); CrossEncoder('{MODELS[1]}')\""
    )
    .env({"HF_HUB_OFFLINE": "1"})
    .add_local_python_source("llm_engineering", "tools")
)

app = modal.App("twin-rag-api", image=image)


@app.function(
    secrets=[modal.Secret.from_name("twin-rag")],
    cpu=1.0,
    memory=4096,
    # Sleep after 2 idle minutes: the free credit pays only for minutes a container is awake.
    scaledown_window=120,
    # One copy at most: caps the cost, and keeps the in-memory rate limiter counting all requests.
    max_containers=1,
    timeout=300,
)
@modal.asgi_app()
def api():
    from tools.ml_service import app as fastapi_app

    return fastapi_app
