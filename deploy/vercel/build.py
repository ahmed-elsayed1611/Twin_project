"""Prepares the online copy. Vercel runs this after installing the packages; it also works on a PC:

    poetry run python deploy/vercel/build.py      # downloads the models only once (about 110 MB)

1. Downloads the two search models as ONNX files into deploy/vercel/models.
2. On Vercel, copies the llm_engineering package next to app.py, because only this folder is deployed.
"""

import os
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]

# The embedder is the full-precision export, so questions get the same vectors as the chunks already in Qdrant.
# The reranker is the 8-bit export: with both at full precision Vercel's build fails on its 500 MB limit.
MODELS = {
    "embedder": ("sentence-transformers/all-MiniLM-L6-v2", "onnx/model.onnx"),
    "reranker": ("cross-encoder/ms-marco-MiniLM-L4-v2", "onnx/model_quint8_avx2.onnx"),
}


def download_models() -> None:
    for name, (repo_id, model_file) in MODELS.items():
        target = HERE / "models" / name
        target.mkdir(parents=True, exist_ok=True)
        for source, saved_as in ((model_file, "model.onnx"), ("tokenizer.json", "tokenizer.json")):
            if not (target / saved_as).is_file():
                shutil.copyfile(hf_hub_download(repo_id, source), target / saved_as)


def copy_package() -> None:
    shutil.copytree(
        REPO_ROOT / "llm_engineering",
        HERE / "llm_engineering",
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__"),
    )


if __name__ == "__main__":
    download_models()
    if os.environ.get("VERCEL"):
        copy_package()
