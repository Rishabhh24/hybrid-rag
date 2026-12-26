import pytest

from hybrid_rag import BM25Retriever, Document, ExtractiveGenerator, RAGPipeline, load_documents
from hybrid_rag.mock import generate_mock_dataset, write_markdown
from hybrid_rag.rerankers import HeuristicReranker


def test_api_endpoints(sample):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from hybrid_rag.api import create_app

    pipe = RAGPipeline(BM25Retriever(), HeuristicReranker(), ExtractiveGenerator()).index(
        sample.corpus)
    client = TestClient(create_app(pipe))
    assert client.get("/health").json()["documents"] == len(sample.corpus)
    r = client.post("/search", json={"query": "redis maxmemory eviction", "rerank_k": 2}).json()
    assert r["results"][0]["id"] == "d09" and len(r["results"]) == 2
    assert client.post("/answer", json={"query": "allkeys-lru"}).json()["answer"]["text"]
    assert client.post("/search", json={"query": ""}).status_code == 422
    n = client.post("/index", json={"documents": [{"id": "x", "text": "hello world"}]}).json()
    assert n == {"indexed": 1}



def test_api_index_endpoint_accepts_ingested_documents(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from hybrid_rag.api import create_app

    ds = generate_mock_dataset(n_services=3, n_problems=2, n_queries=6)
    write_markdown(ds, tmp_path)
    pipe = RAGPipeline(BM25Retriever(), HeuristicReranker())
    client = TestClient(create_app(pipe))
    docs = load_documents(tmp_path)
    r = client.post("/index", json={"documents": [
        {"id": d.id, "text": d.text, "metadata": d.metadata} for d in docs]})
    assert r.json() == {"indexed": 18}
    target = ds.corpus[5]
    res = client.post("/search", json={"query": target.metadata["error_code"],
                                       "rerank_k": 3}).json()
    assert res["results"][0]["metadata"]["error_code"] == target.metadata["error_code"]


def _client(pipe, **kw):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from hybrid_rag.api import create_app

    return TestClient(create_app(pipe, **kw))


def test_api_serves_search_page_and_describes_pipeline(sample):
    client = _client(RAGPipeline(BM25Retriever(), HeuristicReranker(), ExtractiveGenerator())
                     .index(sample.corpus))
    page = client.get("/")
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
    assert "hybrid-rag" in page.text and 'fetch("health")' in page.text
    health = client.get("/health").json()
    assert health["status"] == "ok" and health["version"]
    assert health["retriever"] == "bm25" and health["reranker"] == "heuristic"
    assert health["generator"] == "extractive"
    spec = client.get("/openapi.json").json()
    assert "/" not in spec["paths"]
    for path in ("/search", "/answer", "/index"):
        assert spec["paths"][path]["post"]["summary"]


def test_api_empty_index_returns_503_and_missing_generator_400():
    client = _client(RAGPipeline(BM25Retriever(), generator=ExtractiveGenerator()))
    r = client.post("/search", json={"query": "anything"})
    assert r.status_code == 503 and "/index" in r.json()["detail"]
    assert client.post("/answer", json={"query": "anything"}).status_code == 503
    no_gen = _client(RAGPipeline(BM25Retriever()).index([Document("a", "alpha")]))
    r = no_gen.post("/answer", json={"query": "alpha"})
    assert r.status_code == 400 and "generator" in r.json()["detail"]


def test_api_index_append_mode_and_validation():
    client = _client(RAGPipeline(BM25Retriever()))
    docs = [{"id": "a", "text": "alpha apples"}, {"id": "b", "text": "beta bananas"}]
    assert client.post("/index", json={"documents": docs}).json() == {"indexed": 2}
    r = client.post("/index", json={"mode": "append", "documents": [
        {"id": "b", "text": "beta blueberries"}, {"id": "c", "text": "gamma grapes"}]})
    assert r.json() == {"indexed": 3}
    top = client.post("/search", json={"query": "blueberries"}).json()["results"][0]
    assert top["id"] == "b" and top["text"] == "beta blueberries"
    # replace is still the default
    assert client.post("/index", json={"documents": [docs[0]]}).json() == {"indexed": 1}

    dup = client.post("/index", json={"documents": [{"id": "x", "text": "1"},
                                                    {"id": "x", "text": "2"}]})
    assert dup.status_code == 422 and "duplicate" in dup.json()["detail"]
    assert client.post("/index", json={"documents": []}).status_code == 422
    assert client.post("/index", json={"mode": "merge",
                                       "documents": docs}).status_code == 422
    assert client.get("/health").json()["documents"] == 1   # failed requests changed nothing


def test_api_cors_is_opt_in():
    pipe = RAGPipeline(BM25Retriever()).index([Document("a", "alpha")])
    preflight = {"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"}
    closed = _client(pipe).options("/search", headers=preflight)
    assert "access-control-allow-origin" not in closed.headers
    opened = _client(pipe, cors_origins=["http://localhost:3000"]).options(
        "/search", headers=preflight)
    assert opened.headers["access-control-allow-origin"] == "http://localhost:3000"


def test_api_read_only_leaves_out_the_write_endpoint(sample):
    client = _client(RAGPipeline(BM25Retriever()).index(sample.corpus), read_only=True,
                     page="<h1>my page</h1>")
    r = client.post("/index", json={"documents": [{"id": "x", "text": "replaced"}]})
    assert r.status_code == 404
    assert client.get("/health").json()["documents"] == len(sample.corpus)
    spec = client.get("/openapi.json").json()
    assert "/index" not in spec["paths"] and "/index" not in spec["info"]["description"]
    assert client.post("/search", json={"query": "redis"}).json()["results"]
    assert client.get("/").text == "<h1>my page</h1>"
