import subprocess
import sys

import numpy as np
import pytest
from fastapi import Request

from llm_engineering.application.networks import onnx_models
from llm_engineering.infrastructure.rate_limit import client_ip
from llm_engineering.settings import settings


class _FakeModel:
    """Stands in for ONNX Runtime: remembers the batches and answers with numbers made from the text lengths."""

    def __init__(self, output) -> None:
        self.output = output
        self.batches: list[list] = []

    def run(self, texts: list):
        self.batches.append(texts)

        return self.output(texts)


def _encoder(model: _FakeModel) -> onnx_models.OnnxSentenceEncoder:
    encoder = object.__new__(onnx_models.OnnxSentenceEncoder)
    encoder._model = model

    return encoder


def test_encoder_ignores_padding_and_returns_unit_vectors() -> None:
    # Two real tokens, then one padding token with a huge vector that must not reach the result.
    tokens = np.array([[[3.0, 0.0], [3.0, 8.0], [999.0, 999.0]]], dtype=np.float32)
    encoder = _encoder(_FakeModel(lambda texts: (tokens, np.array([[1, 1, 0]]))))

    vector = encoder.encode("a question")

    assert vector.shape == (2,)  # one text gives one vector, not a list with one vector
    assert vector == pytest.approx([0.6, 0.8])  # the average is (3, 4), whose length is 5


def test_encoder_keeps_the_order_across_batches() -> None:
    def output(texts):
        return np.array([[[float(t), 1.0]] for t in texts], dtype=np.float32), np.ones((len(texts), 1))

    model = _FakeModel(output)
    texts = [str(i) for i in range(onnx_models.BATCH_SIZE + 3)]

    vectors = _encoder(model).encode(texts)

    assert [len(batch) for batch in model.batches] == [onnx_models.BATCH_SIZE, 3]
    assert vectors[:, 0] / vectors[:, 1] == pytest.approx(range(len(texts)))


def test_cross_encoder_returns_scores_in_the_order_of_the_pairs() -> None:
    model = _FakeModel(lambda pairs: (np.array([[float(len(chunk))] for _, chunk in pairs]), None))
    cross_encoder = object.__new__(onnx_models.OnnxCrossEncoder)
    cross_encoder._model = model
    lengths = [50, 3, 700, 8, 1, 90, 12, 6, 33, 2, 400]

    scores = cross_encoder.predict([("question", "x" * n) for n in lengths])

    assert scores.tolist() == lengths
    assert max(len(batch) for batch in model.batches) <= onnx_models.BATCH_SIZE


def test_missing_model_file_says_how_to_get_it(tmp_path) -> None:
    pytest.importorskip("onnxruntime")

    with pytest.raises(FileNotFoundError, match=r"build\.py"):
        onnx_models.OnnxSentenceEncoder(tmp_path)


def test_settings_load_without_zenml() -> None:
    # A new process, because this one has already imported ZenML. None in sys.modules makes an import fail.
    code = "import sys; sys.modules['zenml'] = None; import runpy; runpy.run_path('llm_engineering/settings.py')"

    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

    assert result.returncode == 0, result.stderr


def _request(headers: dict[str, str]) -> Request:
    raw = [(name.encode(), value.encode()) for name, value in headers.items()]

    return Request({"type": "http", "headers": raw, "client": ("10.0.0.1", 1234)})


def test_client_ip_uses_the_header_only_when_it_is_configured(monkeypatch) -> None:
    request = _request({"x-vercel-forwarded-for": "1.2.3.4, 5.6.7.8"})

    monkeypatch.setattr(settings, "CLIENT_IP_HEADER", None)
    assert client_ip(request) == "10.0.0.1"  # otherwise anyone could invent an IP

    monkeypatch.setattr(settings, "CLIENT_IP_HEADER", "x-vercel-forwarded-for")
    assert client_ip(request) == "1.2.3.4"
    assert client_ip(_request({})) == "10.0.0.1"
