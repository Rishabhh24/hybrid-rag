"""The PyTorch-free models, with a stand-in for the ONNX session so nothing is downloaded."""

import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from hybrid_rag import Document, build_pipeline
from tests.helpers import make_results

onnxruntime = pytest.importorskip("onnxruntime")
tokenizers = pytest.importorskip("tokenizers")

VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "alpha", "beta", "gamma", "query"]


class FakeSession:
    """Token vectors are one-hot-ish and depend on the ids, so outputs can be predicted."""

    def __init__(self, path, providers=None):
        self.feeds = []

    def get_outputs(self):
        return [SimpleNamespace(shape=["batch", "sequence", 2])]

    def run(self, names, feeds):
        self.feeds.append(feeds)
        ids, mask = feeds["input_ids"], feeds["attention_mask"]
        assert ids.shape == mask.shape == feeds["token_type_ids"].shape
        out = np.zeros((*ids.shape, 2), dtype=np.float32)
        out[:, 0, 0], out[:, 0, 1] = 3.0, ids[:, 1]     # first token: [3, id of first word]
        out[:, 1:] = 99.0                               # the rest must be ignored
        return [out]


@pytest.fixture
def model_dir(tmp_path, monkeypatch):
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(
        {word: i for i, word in enumerate(VOCAB)}, unk_token="[UNK]"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tok.post_processor = tokenizers.processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    tok.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "model_quantized.onnx").touch()
    monkeypatch.setattr(onnxruntime, "InferenceSession", FakeSession)
    return tmp_path


def test_onnx_embedder_uses_the_first_token_and_normalises(model_dir):
    from hybrid_rag.onnx_models import OnnxEmbedder

    e = OnnxEmbedder(model_dir, query_prefix="query ", batch_size=2)
    vectors = e.embed_documents(["alpha", "beta beta gamma", "gamma"])
    assert e.dim == 2 and vectors.shape == (3, 2)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert np.allclose(vectors[0], np.array([3, 4]) / 5)            # alpha has id 4
    assert [len(f["input_ids"]) for f in e.model.session.feeds] == [2, 1]
    # the shorter text is padded, and the padding is masked out
    assert e.model.session.feeds[0]["attention_mask"].tolist() == [[1, 1, 1, 0, 0], [1] * 5]
    assert e.embed_documents([]).shape == (0, 2)

    e.embed_query("alpha")                                          # only queries get the prefix
    assert e.model.session.feeds[-1]["input_ids"].tolist() == [[2, 7, 4, 3]]


def test_onnx_cross_encoder_reads_query_and_passage_together(model_dir, monkeypatch):
    from hybrid_rag.onnx_models import OnnxCrossEncoderReranker

    r = OnnxCrossEncoderReranker(model_dir)
    seen = []

    def run(names, feeds):
        seen.append(feeds)
        return [(feeds["input_ids"] == VOCAB.index("beta")).sum(axis=1, keepdims=True) * 2.0 - 1]

    monkeypatch.setattr(r.model.session, "run", run)
    out = r.rerank("query", make_results("alpha", "beta", "gamma"))
    assert out[0].id == "d1" and out[0].ranks["cross_encoder"] == 1
    assert out[0].score == pytest.approx(1 / (1 + np.exp(-1.0)))    # sigmoid of the logit
    assert seen[0]["input_ids"][0].tolist() == [2, 7, 3, 4, 3]      # [CLS] query [SEP] alpha [SEP]
    assert seen[0]["token_type_ids"][0].tolist() == [0, 0, 0, 1, 1]
    r.score("query", [Document("t", "alpha", {"title": "gamma"})])  # the title is read too
    assert seen[1]["input_ids"][0].tolist() == [2, 7, 3, 6, 1, 4, 3]
    assert r.score("query", []) == []


def test_onnx_input_is_capped_at_max_length(model_dir):
    from hybrid_rag.onnx_models import OnnxEmbedder

    e = OnnxEmbedder(model_dir, max_length=8)
    e.embed_documents(["alpha " * 500])
    assert e.model.session.feeds[0]["input_ids"].shape == (1, 8)


def test_onnx_models_build_from_config(model_dir):
    path = str(model_dir)
    pipe = build_pipeline({
        "retriever": {"type": "dense", "embedder": {"type": "onnx", "path": path}},
        "reranker": {"type": "onnx_cross_encoder", "path": path, "max_length": 32}})
    assert type(pipe.retriever.embedder).__name__ == "OnnxEmbedder"
    assert pipe.reranker.name == "cross_encoder"


def test_onnx_runtime_telemetry_is_off_before_it_is_imported(tmp_path):
    code = ("import os, sys\nfrom hybrid_rag.onnx_models import OnnxModel\n"
            "assert 'onnxruntime' not in sys.modules\n"
            f"try: OnnxModel({str(tmp_path)!r})\nexcept FileNotFoundError: pass\n"
            "assert 'onnxruntime' in sys.modules\nprint(os.environ['ORT_DISABLE_TELEMETRY'])")
    env = {k: v for k, v in os.environ.items() if k != "ORT_DISABLE_TELEMETRY"}
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert done.stdout.strip() == "1", done.stderr


def test_onnx_missing_files_say_how_to_get_them(tmp_path):
    from hybrid_rag.onnx_models import OnnxEmbedder

    with pytest.raises(FileNotFoundError, match=r"not found: .*model_quantized.*download_models"):
        OnnxEmbedder(tmp_path)
