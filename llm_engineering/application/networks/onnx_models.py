"""The two search models on ONNX Runtime instead of PyTorch, for the online API (deploy/vercel).

They are the same models, exported to ONNX files, and have the same methods the PyTorch versions are used through
(`encode` and `predict`), so the rest of the RAG code does not know which one is running.
"""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

# Texts per model run. One run with all 27 candidate chunks needed about twice the memory and was not faster.
BATCH_SIZE = 8


class _OnnxModel:
    def __init__(self, model_dir: Path, max_length: int) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        for name in ("model.onnx", "tokenizer.json"):
            if not (model_dir / name).is_file():
                raise FileNotFoundError(f"{model_dir / name} is missing. Run `python deploy/vercel/build.py` first.")

        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=max_length)
        self.tokenizer.enable_padding()

        options = ort.SessionOptions()
        # The arena keeps the largest amount of memory ever used; without it memory is given back after each run.
        options.enable_cpu_mem_arena = False
        self._session = ort.InferenceSession(str(model_dir / "model.onnx"), options, providers=["CPUExecutionProvider"])
        self._input_names = {model_input.name for model_input in self._session.get_inputs()}

    def run(self, texts: list) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
        """Returns the model's first output and the attention mask (1 = real token, 0 = padding)."""

        encodings = self.tokenizer.encode_batch(texts)
        inputs = {
            "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
            "token_type_ids": np.array([e.type_ids for e in encodings], dtype=np.int64),
        }
        output = self._session.run(None, {k: v for k, v in inputs.items() if k in self._input_names})[0]

        return output, inputs["attention_mask"]


class OnnxSentenceEncoder:
    """all-MiniLM-L6-v2: text in, one vector of length 1 out."""

    max_seq_length = 256

    def __init__(self, model_dir: Path) -> None:
        self._model = _OnnxModel(model_dir, max_length=self.max_seq_length)

    @property
    def tokenizer(self):
        return self._model.tokenizer

    def encode(self, input_text: str | list[str]) -> NDArray[np.float32]:
        texts = [input_text] if isinstance(input_text, str) else input_text
        if not texts:
            return np.empty((0,), dtype=np.float32)

        vectors = np.concatenate(
            [self._encode_batch(texts[i : i + BATCH_SIZE]) for i in range(0, len(texts), BATCH_SIZE)]
        )

        return vectors[0] if isinstance(input_text, str) else vectors

    def _encode_batch(self, texts: list[str]) -> NDArray[np.float32]:
        token_vectors, attention_mask = self._model.run(texts)

        # The same two steps SentenceTransformer does after the model: average the vectors of the real tokens
        # (mean pooling), then scale to length 1 so that cosine similarity is a plain dot product.
        mask = attention_mask[..., None].astype(np.float32)
        pooled = (token_vectors * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)

        return (pooled / np.clip(norms, 1e-12, None)).astype(np.float32)


class OnnxCrossEncoder:
    """ms-marco-MiniLM-L-4-v2: (question, chunk) pairs in, one relevance score (logit) per pair out."""

    def __init__(self, model_dir: Path) -> None:
        self._model = _OnnxModel(model_dir, max_length=512)

    def predict(self, pairs: list[tuple[str, str]]) -> NDArray[np.float32]:
        if not pairs:
            return np.empty((0,), dtype=np.float32)

        # Similar lengths together, so that a short chunk is not padded to the length of the longest one.
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        scores = np.empty(len(pairs), dtype=np.float32)
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start : start + BATCH_SIZE]
            logits, _ = self._model.run([tuple(pairs[i]) for i in batch])
            scores[batch] = logits[:, 0]

        return scores
