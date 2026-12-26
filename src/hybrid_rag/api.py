"""FastAPI service exposing search / answer / indexing over a configured pipeline.

``GET /`` serves a small built-in search page; ``GET /docs`` is the interactive API
reference.
"""

# No `from __future__ import annotations` here: FastAPI must resolve the request models,
# which live in create_app's closure, at route-registration time.

from collections.abc import Sequence
from importlib.resources import files
from typing import Any, Literal

from . import __version__
from .pipeline import RAGPipeline
from .types import Document

API_DESCRIPTION = """
Hybrid retrieval (BM25 + dense) with multi-stage reranking and grounded answers.

* **POST /search** - ranked passages; every result carries its score and rank from every
  stage (`ranks: {"bm25": 3, "dense": 1, "rrf": 1, "heuristic": 1}`).
* **POST /answer** - the same search, plus a generated answer with citations.
* **POST /index** - replace the index, or add/update documents with `mode: "append"`.
* **GET /health** - liveness plus a description of the configured pipeline.

A browser search page is served at **[/](/)**.
"""


def _describe(component: Any) -> str | None:
    if component is None:
        return None
    return str(getattr(component, "name", None) or type(component).__name__)


def pipeline_info(pipeline: RAGPipeline) -> dict[str, Any]:
    """Static description of a pipeline (what /health reports and the web page shows)."""
    retriever = pipeline.retriever
    return {
        "retriever": _describe(retriever),
        "components": list(getattr(retriever, "retrievers", {}) or []),
        "fusion": getattr(retriever, "fusion", None),
        "reranker": _describe(pipeline.reranker),
        "generator": _describe(pipeline.generator),
        "chunker": _describe(pipeline.chunker),
        "retrieve_k": pipeline.retrieve_k,
        "rerank_k": pipeline.rerank_k,
    }


def create_app(pipeline: RAGPipeline, cors_origins: Sequence[str] | None = None,
               read_only: bool = False, page: str | None = None):
    """Build the FastAPI app around an (optionally already indexed) pipeline.

    ``cors_origins`` - browser origins allowed to call the API from another site
    (e.g. ``["http://localhost:3000"]``, or ``["*"]``). Off by default; the built-in
    page at ``/`` is same-origin and never needs it.

    ``read_only`` - leave out ``POST /index``. Use it for any public deployment: the
    endpoint has no login, so otherwise every visitor can replace the content.

    ``page`` - HTML to serve at ``/`` instead of the built-in search page.
    """
    try:
        from fastapi import FastAPI, HTTPException
        from fastapi.responses import HTMLResponse
        from pydantic import BaseModel, Field
    except ImportError as e:  # pragma: no cover
        raise ImportError("pip install 'hybrid-rag[api]'") from e

    from .llm import LLMError

    class SearchRequest(BaseModel):
        query: str = Field(min_length=1, max_length=4000, description="Natural-language query.")
        retrieve_k: int | None = Field(
            default=None, ge=1, le=1000,
            description="First-stage candidates to fetch (recall budget). "
                        "Defaults to the pipeline config.")
        rerank_k: int | None = Field(
            default=None, ge=1, le=100,
            description="Results to return after reranking. Defaults to the pipeline config.")
        include_text: bool = Field(default=True,
                                   description="Include each passage's full text.")

        model_config = {"json_schema_extra": {"examples": [
            {"query": "redis eviction policy for caches", "rerank_k": 3}]}}

    class DocIn(BaseModel):
        id: str = Field(min_length=1, description="Unique document id.")
        text: str = Field(description="Document body.")
        metadata: dict[str, Any] = Field(
            default_factory=dict,
            description="Free-form metadata; `title` is used for display and boosting.")

    class IndexRequest(BaseModel):
        documents: list[DocIn] = Field(min_length=1)
        mode: Literal["replace", "append"] = Field(
            default="replace",
            description="`replace` discards the current index. `append` keeps it and adds "
                        "the documents, overwriting any existing document with the same id.")

        model_config = {"json_schema_extra": {"examples": [{
            "mode": "append",
            "documents": [{"id": "runbook-42", "text": "Rotate TLS certs with ...",
                           "metadata": {"title": "Certificate rotation"}}]}]}}

    description = "\n".join(line for line in API_DESCRIPTION.splitlines()
                            if not (read_only and "/index" in line))
    app = FastAPI(title="hybrid-rag", version=__version__, description=description)
    if cors_origins:
        from fastapi.middleware.cors import CORSMiddleware

        app.add_middleware(CORSMiddleware, allow_origins=list(cors_origins),
                           allow_methods=["GET", "POST"], allow_headers=["*"])

    if page is None:
        page = files("hybrid_rag").joinpath("web/index.html").read_text(encoding="utf-8")

    def require_index() -> None:
        if len(pipeline.retriever) == 0:
            raise HTTPException(503, "the index is empty: POST documents to /index first")

    @app.get("/", include_in_schema=False)
    def home() -> HTMLResponse:
        return HTMLResponse(page)

    @app.get("/health", summary="Liveness and pipeline description")
    def health() -> dict[str, Any]:
        return {"status": "ok", "version": __version__,
                "documents": len(pipeline.retriever), **pipeline_info(pipeline)}

    @app.post("/search", summary="Retrieve and rerank passages",
              responses={503: {"description": "Nothing has been indexed yet"}})
    def search(req: SearchRequest) -> dict[str, Any]:
        """Hybrid retrieval followed by the configured reranker. Each result includes
        `scores` and `ranks` from every stage, so you can see why it ranked where it did."""
        require_index()
        resp = pipeline.search(req.query, req.retrieve_k, req.rerank_k)
        return resp.to_dict(req.include_text)

    @app.post("/answer", summary="Search, then generate a cited answer",
              responses={400: {"description": "No generator is configured"},
                         502: {"description": "The LLM call failed"},
                         503: {"description": "Nothing has been indexed yet"}})
    def answer(req: SearchRequest) -> dict[str, Any]:
        """Runs `/search`, then the configured generator over the top `rerank_k` passages.
        `answer.citations` ties each claim to the passage (`doc_id`) and span that supports
        it."""
        if pipeline.generator is None:
            raise HTTPException(400, "no generator configured: add a `generator:` section "
                                     "to the pipeline config")
        require_index()
        try:
            resp = pipeline.answer(req.query, retrieve_k=req.retrieve_k, rerank_k=req.rerank_k)
        except LLMError as e:
            raise HTTPException(502, f"generation failed: {e}") from e
        return resp.to_dict(req.include_text)

    if read_only:
        return app

    @app.post("/index", summary="Replace the index or add documents",
              responses={422: {"description": "Invalid request, e.g. duplicate ids"}})
    def index(req: IndexRequest) -> dict[str, Any]:
        """**`mode: "replace"` (default) discards everything currently indexed.** Use
        `mode: "append"` to add or update documents. Both rebuild every retriever, so
        prefer one large request over many small ones."""
        ids = [d.id for d in req.documents]
        if len(set(ids)) != len(ids):
            dupes = sorted({i for i in ids if ids.count(i) > 1})
            raise HTTPException(422, f"duplicate document ids: {', '.join(dupes[:10])}")
        docs = [Document(d.id, d.text, d.metadata) for d in req.documents]
        if req.mode == "append":
            pipeline.add(docs)
        else:
            pipeline.index(docs)
        return {"indexed": len(pipeline.retriever)}

    return app
