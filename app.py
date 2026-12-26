"""The live demo: a read-only site around the pipeline in configs/demo.yaml.

    pip install -e ".[api,onnx]"
    python scripts/download_models.py
    uvicorn app:app                     # http://127.0.0.1:8000/

Vercel runs this same file (settings in vercel.json) and serves public/ from its CDN.
"""

from pathlib import Path
from time import perf_counter
from typing import Annotated, Any

from fastapi import Query, Response

from hybrid_rag import SearchResult, build_pipeline, load_config, load_dataset
from hybrid_rag.api import create_app

ROOT = Path(__file__).resolve().parent
TOP = 3
# The library covers a question if its most similar article reaches MIN_BEST. The reranker then
# reads every article that reaches MIN_OTHERS. Chosen on 74 real and 43 off-topic questions: no real
# one is refused, and 36 or 37 of the others are. The same article can score 0.02 higher or lower on
# another processor, so the page's examples have to stay clear of both limits.
MIN_BEST, MIN_OTHERS = 0.58, 0.55

pipeline = build_pipeline(load_config(ROOT / "configs" / "demo.yaml"))
pipeline.index(load_dataset("sample").corpus)

# On Vercel the CDN serves the page and leaves public/ out of the function, so it may be absent.
page = ROOT / "public" / "index.html"
app = create_app(pipeline, read_only=True,
                 page=page.read_text(encoding="utf-8") if page.is_file() else None)


def _top(results: list[SearchResult], method: str) -> list[dict[str, Any]]:
    ranked = sorted((r for r in results if method in r.ranks), key=lambda r: r.ranks[method])
    return [{"id": r.id, "title": r.document.title} for r in ranked[:TOP]]


@app.get("/ask", summary="Search, and show what each method would have found alone")
def ask(q: Annotated[str, Query(min_length=1, max_length=300, description="The question.")],
        response: Response) -> dict[str, Any]:
    """What the demo page calls. `final` is the pipeline's answer; `keyword` and `meaning` are
    the top articles by BM25 and by embeddings alone. `final` is empty when nothing in the
    library is close enough to the question."""
    started = perf_counter()
    # every article with its rank from each method; the reranker then reads only the best few
    articles = pipeline.retriever.search(q, len(pipeline.retriever))
    covered = any(r.scores["dense"] >= MIN_BEST for r in articles)
    close = [r for r in articles if covered and r.scores["dense"] >= MIN_OTHERS]
    final = pipeline.reranker.rerank(q, close[:pipeline.retrieve_k], TOP)
    # answers only change with a new deploy, so let the CDN answer repeated questions
    response.headers["Cache-Control"] = "public, max-age=0, s-maxage=86400"
    return {
        "articles": len(articles),
        "ms": round((perf_counter() - started) * 1000),
        "keyword": _top(articles, "bm25"),
        "meaning": _top(articles, "dense"),
        "final": [{"id": r.id, "title": r.document.title, "text": r.text,
                   "keyword_rank": r.ranks.get("bm25"), "meaning_rank": r.ranks["dense"]}
                  for r in final],
    }
