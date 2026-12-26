"""The live demo, end to end with its real models: what a visitor clicks has to work.

Skipped until the models are there: python scripts/download_models.py (57 MB)."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "public" / "index.html").read_text(encoding="utf-8")

# every example on the page -> the article it must find (None: not in the library)
EXAMPLES = {
    "Customers are being billed twice": "Idempotency keys for safe retries",
    "exit code 137": "Kubernetes OOMKilled and memory limits",
    "kuberntes autoscalr": "Horizontal Pod Autoscaler",
    "Best pizza in New York": None,
}


@pytest.fixture(scope="module")
def client():
    pytest.importorskip("fastapi")
    pytest.importorskip("tokenizers")
    pytest.importorskip("onnxruntime", minversion="1.32")     # see the onnx extra in pyproject.toml
    if not (ROOT / "models").is_dir():
        pytest.skip("run `python scripts/download_models.py` first")
    from fastapi.testclient import TestClient

    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(ROOT)                    # configs/demo.yaml has paths relative to the root
        from app import app
    return TestClient(app)


def ask(client, q):
    response = client.get("/ask", params={"q": q})
    assert response.status_code == 200, response.text
    return response.json()


def test_page_offers_exactly_the_examples_tested_here():
    assert set(re.findall(r'data-q="([^"]+)"', PAGE)) == set(EXAMPLES)


@pytest.mark.parametrize("question, expected", EXAMPLES.items())
def test_every_example_finds_the_right_article(client, question, expected):
    final = ask(client, question)["final"]
    assert (final[0]["title"] if final else None) == expected


@pytest.mark.parametrize("shift", [-0.01, 0.01])
def test_examples_stay_clear_of_the_similarity_limits(client, monkeypatch, shift):
    """Scores differ a little between processors, so no example may depend on a hair's breadth."""
    import app as demo

    monkeypatch.setattr(demo, "MIN_BEST", demo.MIN_BEST + shift)
    monkeypatch.setattr(demo, "MIN_OTHERS", demo.MIN_OTHERS + shift)
    for question, expected in EXAMPLES.items():
        final = ask(client, question)["final"]
        assert (final[0]["title"] if final else None) == expected, question


def test_examples_show_what_each_part_adds(client):
    billing = ask(client, "Customers are being billed twice")   # meaning beats keywords
    assert billing["final"][0]["meaning_rank"] == 1 < billing["final"][0]["keyword_rank"]
    assert ask(client, "kuberntes autoscalr")["keyword"] == []  # keywords can't handle typos
    code = ask(client, "exit code 137")["final"][0]             # the reranker beats both
    assert code["keyword_rank"] > 1 and code["meaning_rank"] > 1


def test_demo_is_read_only(client):
    before = client.get("/health").json()["documents"]
    wipe = client.post("/index", json={"documents": [{"id": "x", "text": "defaced"}]})
    assert wipe.status_code == 404
    assert client.get("/health").json()["documents"] == before
    assert f"{before} short articles" in PAGE


def test_demo_serves_the_page_and_checks_input(client):
    assert client.get("/").text == PAGE
    assert client.get("/ask", params={"q": ""}).status_code == 422
    assert client.get("/ask", params={"q": "x" * 301}).status_code == 422
    assert "s-maxage" in client.get("/ask", params={"q": "docker"}).headers["cache-control"]


def test_demo_limits_the_work_one_request_can_cause(client):
    """With the default limits, two oversized requests at once can use up a 2 GB host."""
    from app import pipeline

    for part in (pipeline.reranker, pipeline.retriever.retrievers["dense"].embedder):
        assert part.model.tokenizer.truncation["max_length"] <= 192
        assert part.model.batch_size <= 4
    huge = {"query": ("why does my database restart " * 200)[:4000], "retrieve_k": 1000,
            "rerank_k": 100}
    assert client.post("/search", json=huge).status_code == 200
