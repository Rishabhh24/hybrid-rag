from hybrid_rag import BM25Retriever, ExtractiveGenerator, RAGPipeline
from hybrid_rag.rerankers import HeuristicReranker


def test_pipeline_search_and_answer(sample):
    pipe = RAGPipeline(BM25Retriever(), HeuristicReranker(), ExtractiveGenerator(),
                       retrieve_k=20, rerank_k=3).index(sample.corpus)
    resp = pipe.answer("what does exit code 137 mean in kubernetes")
    assert len(resp.results) == 3
    assert resp.candidates >= 3
    assert {"retrieve", "rerank", "generate", "total"} <= set(resp.timings_ms)
    assert resp.answer and resp.answer.citations
    assert resp.to_dict()["answer"]["citations"]


def test_pipeline_add_upserts_without_rechunking():
    from hybrid_rag import Document, FixedSizeChunker

    long_text = " ".join(f"w{i}" for i in range(30))
    pipe = RAGPipeline(BM25Retriever(), chunker=FixedSizeChunker(chunk_size=10, overlap=0))
    pipe.index([Document("a", long_text), Document("b", "beta gamma")])
    assert len(pipe.retriever) == 4          # 3 chunks of "a" + "b"
    pipe.add([Document("b", "beta updated"), Document("c", "gamma delta")])
    assert [d.id for d in pipe.documents] == ["a", "b", "c"]
    assert len(pipe.retriever) == 5          # "a" chunked once, not re-chunked from chunks
    assert pipe.search("updated").results[0].text == "beta updated"
