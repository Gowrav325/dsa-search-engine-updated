"""FastAPI service for dense semantic retrieval, cross-encoder reranking, and RAG generation."""

from __future__ import annotations

import time
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from rag.generation.generator import generate_grounded_response
from rag.retrieval.reranker import rerank_candidates
from rag.retrieval.semantic_search import get_semantic_index, semantic_search

app = FastAPI(title="DSA Hybrid RAG Python Service", version="1.0.0")


class SemanticSearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=30, ge=1, le=100)


class RerankCandidate(BaseModel):
    id: str
    title: str = ""
    description: str = ""
    retrieval_text: str = ""


class RerankRequest(BaseModel):
    query: str = Field(..., min_length=1)
    candidates: list[RerankCandidate]
    top_k: int = Field(default=10, ge=1, le=50)


class GenerateCandidate(BaseModel):
    id: str
    title: str = ""
    platform: str = ""
    url: str = ""
    description: str = ""
    difficulty: str | None = None
    tags: list[str] | None = None


class GenerateRequest(BaseModel):
    query: str = Field(..., min_length=1)
    candidates: list[GenerateCandidate]


@app.on_event("startup")
def warmup_index() -> None:
    """Preload the dense semantic index on service startup."""
    get_semantic_index()


@app.get("/health")
def health() -> dict[str, Any]:
    index = get_semantic_index()
    return {
        "status": "ok",
        "num_problems": len(index.problem_ids),
        "model_name": index.model_name,
    }


@app.post("/semantic-search")
async def semantic_search_endpoint(req: SemanticSearchRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        results = await run_in_threadpool(semantic_search, req.query, req.top_k)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    return {"results": results, "latency_ms": latency_ms}


@app.post("/rerank")
async def rerank_endpoint(req: RerankRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        candidates_dicts = [c.model_dump() for c in req.candidates]
        results = await run_in_threadpool(
            rerank_candidates, req.query, candidates_dicts, req.top_k
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    return {"results": results, "latency_ms": latency_ms}


@app.post("/generate")
async def generate_endpoint(req: GenerateRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        candidates_dicts = [c.model_dump() for c in req.candidates]
        generation = await run_in_threadpool(
            generate_grounded_response, req.query, candidates_dicts
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    return {"generation": generation, "latency_ms": latency_ms}
