"""The neural models without PyTorch, for small servers and serverless hosts.

:class:`OnnxEmbedder` and :class:`OnnxCrossEncoderReranker` run 8-bit ONNX exports of the same
models on ONNX Runtime, which needs a fraction of the disk and memory. This is what lets the
live demo (``app.py``) run on a free host.

Both take a folder holding ``model_quantized.onnx`` and ``tokenizer.json``;
``scripts/download_models.py`` fetches the two folders the demo uses.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np

from .embeddings import KNOWN_PREFIXES, l2_normalize
from .rerankers.base import Reranker
from .types import Document


class OnnxModel:
    """A transformer and its tokenizer. Safe to share between threads."""

    def __init__(self, path: str | Path, max_length: int = 512, batch_size: int = 32):
        # ONNX Runtime reports usage to Microsoft unless this is set before it is imported
        os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
        try:
            import onnxruntime
            from tokenizers import Tokenizer
        except ImportError as e:  # pragma: no cover
            raise ImportError("pip install 'hybrid-rag[onnx]' to run ONNX models") from e
        model, tokenizer = Path(path) / "model_quantized.onnx", Path(path) / "tokenizer.json"
        for file in (model, tokenizer):
            if not file.is_file():
                raise FileNotFoundError(f"model file not found: {file} "
                                        "(run `python scripts/download_models.py`)")
        self.tokenizer = Tokenizer.from_file(str(tokenizer))
        self.tokenizer.enable_truncation(max_length)
        self.tokenizer.enable_padding()
        self.session = onnxruntime.InferenceSession(str(model),
                                                    providers=["CPUExecutionProvider"])
        self.batch_size = batch_size

    def batches(self, inputs: Sequence[str] | Sequence[tuple[str, str]]) -> Iterator[np.ndarray]:
        """Yield the model's first output for each batch of texts or text pairs."""
        for start in range(0, len(inputs), self.batch_size):
            encoded = self.tokenizer.encode_batch(list(inputs[start:start + self.batch_size]))
            feeds = {"input_ids": [e.ids for e in encoded],
                     "attention_mask": [e.attention_mask for e in encoded],
                     "token_type_ids": [e.type_ids for e in encoded]}
            yield self.session.run(
                None, {name: np.array(rows, dtype=np.int64) for name, rows in feeds.items()})[0]


class OnnxEmbedder:
    """Bi-encoder for models that use the first ([CLS]) token's vector, such as BGE."""

    def __init__(self, path: str | Path, query_prefix: str = KNOWN_PREFIXES["bge"][0], **kwargs):
        self.model = OnnxModel(path, **kwargs)
        self.query_prefix = query_prefix
        self.dim = int(self.model.session.get_outputs()[0].shape[-1])

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return l2_normalize(np.concatenate([out[:, 0] for out in self.model.batches(texts)]))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([self.query_prefix + text])[0]


class OnnxCrossEncoderReranker(Reranker):
    """Same stage and score scale as ``CrossEncoderReranker``."""

    name = "cross_encoder"

    def __init__(self, path: str | Path, top_k: int | None = None,
                 min_score: float | None = None, **kwargs):
        super().__init__(top_k, min_score)
        self.model = OnnxModel(path, **kwargs)

    def score(self, query: str, documents: Sequence[Document]) -> list[float]:
        if not documents:
            return []
        pairs = [(query, f"{d.title}. {d.text}" if d.title else d.text) for d in documents]
        logits = np.concatenate([out.reshape(-1) for out in self.model.batches(pairs)])
        return (1.0 / (1.0 + np.exp(-logits.astype(np.float64)))).tolist()
