"""Start file of the RAG API on Vercel. Vercel looks for `app` here.

These two settings describe this deployment, not a choice, so they are set here instead of in Vercel's
settings page. They must be set before llm_engineering is imported. Keys are entered on Vercel, never here.
"""

import os
from pathlib import Path

os.environ["RAG_MODEL_BACKEND"] = "onnx"
os.environ["ONNX_MODELS_DIR"] = str(Path(__file__).parent / "models")
# Vercel writes the visitor's IP into this header itself, so a client cannot fake it.
os.environ["CLIENT_IP_HEADER"] = "x-vercel-forwarded-for"

from llm_engineering.infrastructure.inference_pipeline_api import app  # noqa: E402

__all__ = ["app"]
