"""Retrieval and generation evaluation script for the Hybrid RAG DSA Search Engine."""

from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

from rag.generation.generator import generate_grounded_response
from rag.retrieval.reranker import get_reranker
from rag.retrieval.semantic_search import get_semantic_index


def reciprocal_rank_fusion(
    tfidf_results: list[dict[str, Any]],
    dense_results: list[dict[str, Any]],
    k: int = 60,
    top_k: int = 30,
) -> list[dict[str, Any]]:
    """Python mirror of RRF for offline benchmarking."""
    merged: dict[str, dict[str, Any]] = {}
    for item in tfidf_results:
        pid = item["id"]
        rank = item["tfidf_rank"]
        entry = merged.setdefault(
            pid,
            {"id": pid, "rrf_score": 0.0, "tfidf_rank": None, "dense_rank": None},
        )
        if entry["tfidf_rank"] is None or rank < entry["tfidf_rank"]:
            if entry["tfidf_rank"] is not None:
                entry["rrf_score"] -= 1.0 / (k + entry["tfidf_rank"])
            entry["tfidf_rank"] = rank
            entry["rrf_score"] += 1.0 / (k + rank)

    for item in dense_results:
        pid = item["id"]
        rank = item["dense_rank"]
        entry = merged.setdefault(
            pid,
            {"id": pid, "rrf_score": 0.0, "tfidf_rank": None, "dense_rank": None},
        )
        if entry["dense_rank"] is None or rank < entry["dense_rank"]:
            if entry["dense_rank"] is not None:
                entry["rrf_score"] -= 1.0 / (k + entry["dense_rank"])
            entry["dense_rank"] = rank
            entry["rrf_score"] += 1.0 / (k + rank)

    ranked = sorted(merged.values(), key=lambda x: (-x["rrf_score"], x["id"]))
    return ranked[:top_k]


def precision_at_k(ranked_ids: list[str], rel_map: dict[str, int], k: int) -> float:
    top = ranked_ids[:k]
    if not top:
        return 0.0
    hits = sum(1 for pid in top if rel_map.get(pid, 0) > 0)
    return hits / k


def recall_at_k(ranked_ids: list[str], rel_map: dict[str, int], k: int) -> float:
    total_rel = sum(1 for v in rel_map.values() if v > 0)
    if total_rel == 0:
        return 0.0
    hits = sum(1 for pid in ranked_ids[:k] if rel_map.get(pid, 0) > 0)
    return hits / total_rel


def mrr(ranked_ids: list[str], rel_map: dict[str, int]) -> float:
    for idx, pid in enumerate(ranked_ids, start=1):
        if rel_map.get(pid, 0) > 0:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(ranked_ids: list[str], rel_map: dict[str, int], k: int) -> float:
    def dcg(gains: list[int]) -> float:
        return sum((2**g - 1) / math.log2(idx + 2) for idx, g in enumerate(gains) if g > 0)

    actual_gains = [rel_map.get(pid, 0) for pid in ranked_ids[:k]]
    ideal_gains = sorted((v for v in rel_map.values() if v > 0), reverse=True)[:k]
    idcg = dcg(ideal_gains)
    if idcg == 0:
        return 0.0
    return dcg(actual_gains) / idcg


def summarize_metrics(
    per_query: list[dict[str, float]],
) -> dict[str, float]:
    n = len(per_query)
    if n == 0:
        return {}
    keys = ["p5", "p10", "r10", "mrr", "ndcg10", "latency_ms"]
    return {k: round(sum(q[k] for q in per_query) / n, 4) for k in keys}


def run_evaluation(
    queries_path: Path = Path("evaluation/queries.json"),
    problems_path: Path = Path("data/processed/problems.json"),
    output_path: Path = Path("evaluation/results.json"),
) -> dict[str, Any]:
    with queries_path.open("r", encoding="utf-8") as f:
        queries = json.load(f)
    with problems_path.open("r", encoding="utf-8") as f:
        problems = json.load(f)
    problems_by_id = {p["id"]: p for p in problems}

    # 1. Batch TF-IDF from Node.js
    proc = subprocess.run(
        ["node", "evaluation/run_tfidf_batch.js", str(queries_path), "30"],
        capture_output=True,
        text=True,
        check=True,
    )
    tfidf_batch = json.loads(proc.stdout)

    # 2. Preload Dense & Reranker models
    semantic_index = get_semantic_index()
    reranker = get_reranker()

    configs: dict[str, list[dict[str, float]]] = {
        "A_tfidf": [],
        "B_dense": [],
        "C_hybrid_rrf": [],
        "D_hybrid_rerank": [],
    }

    for q in queries:
        qid = q["id"]
        query_text = q["query"]
        rel_map = q["relevance"]

        # A. TF-IDF
        tf_entry = tfidf_batch[qid]
        tf_results = tf_entry["results"]
        tf_lat = float(tf_entry["latency_ms"])
        tf_ids = [r["id"] for r in tf_results]
        configs["A_tfidf"].append(
            {
                "p5": precision_at_k(tf_ids, rel_map, 5),
                "p10": precision_at_k(tf_ids, rel_map, 10),
                "r10": recall_at_k(tf_ids, rel_map, 10),
                "mrr": mrr(tf_ids, rel_map),
                "ndcg10": ndcg_at_k(tf_ids, rel_map, 10),
                "latency_ms": tf_lat,
            }
        )

        # B. Dense
        t0 = time.perf_counter()
        dense_results = semantic_index.search(query_text, top_k=30)
        dense_lat = (time.perf_counter() - t0) * 1000
        dense_ids = [r["id"] for r in dense_results]
        configs["B_dense"].append(
            {
                "p5": precision_at_k(dense_ids, rel_map, 5),
                "p10": precision_at_k(dense_ids, rel_map, 10),
                "r10": recall_at_k(dense_ids, rel_map, 10),
                "mrr": mrr(dense_ids, rel_map),
                "ndcg10": ndcg_at_k(dense_ids, rel_map, 10),
                "latency_ms": dense_lat,
            }
        )

        # C. Hybrid RRF
        t1 = time.perf_counter()
        rrf_results = reciprocal_rank_fusion(tf_results, dense_results, k=60, top_k=30)
        rrf_lat = tf_lat + dense_lat + (time.perf_counter() - t1) * 1000
        rrf_ids = [r["id"] for r in rrf_results]
        configs["C_hybrid_rrf"].append(
            {
                "p5": precision_at_k(rrf_ids, rel_map, 5),
                "p10": precision_at_k(rrf_ids, rel_map, 10),
                "r10": recall_at_k(rrf_ids, rel_map, 10),
                "mrr": mrr(rrf_ids, rel_map),
                "ndcg10": ndcg_at_k(rrf_ids, rel_map, 10),
                "latency_ms": rrf_lat,
            }
        )

        # D. Hybrid RRF + Cross-Encoder Rerank
        t2 = time.perf_counter()
        rerank_input = [
            {
                "id": r["id"],
                "title": problems_by_id[r["id"]]["title"],
                "description": problems_by_id[r["id"]]["description"],
                "retrieval_text": problems_by_id[r["id"]]["retrieval_text"],
            }
            for r in rrf_results
            if r["id"] in problems_by_id
        ]
        reranked = reranker.rerank(query_text, rerank_input, top_k=10)
        rerank_lat = rrf_lat + (time.perf_counter() - t2) * 1000
        rerank_ids = [r["id"] for r in reranked]
        configs["D_hybrid_rerank"].append(
            {
                "p5": precision_at_k(rerank_ids, rel_map, 5),
                "p10": precision_at_k(rerank_ids, rel_map, 10),
                "r10": recall_at_k(rerank_ids, rel_map, 10),
                "mrr": mrr(rerank_ids, rel_map),
                "ndcg10": ndcg_at_k(rerank_ids, rel_map, 10),
                "latency_ms": rerank_lat,
            }
        )

    summary = {name: summarize_metrics(rows) for name, rows in configs.items()}

    # Generation check on first 3 queries (only calls LLM if API key is configured)
    gen_sample = []
    for q in queries[:3]:
        dense_res = semantic_index.search(q["query"], top_k=5)
        cands = [problems_by_id[r["id"]] for r in dense_res if r["id"] in problems_by_id]
        gen = generate_grounded_response(q["query"], cands)
        recs = gen.get("recommendations", [])
        id_valid = all(r["problem_id"] in problems_by_id for r in recs)
        url_valid = all(
            r["url"] == problems_by_id[r["problem_id"]]["url"]
            for r in recs
            if r["problem_id"] in problems_by_id
        )
        gen_sample.append(
            {
                "query_id": q["id"],
                "llm_configured": gen.get("llm_configured", False),
                "num_recommendations": len(recs),
                "all_ids_valid": id_valid,
                "all_urls_valid": url_valid,
            }
        )

    report = {
        "num_queries": len(queries),
        "retrieval_comparison": summary,
        "generation_validation_sample": gen_sample,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    result = run_evaluation()
    print(json.dumps(result, indent=2))
