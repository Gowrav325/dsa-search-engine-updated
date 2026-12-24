"""Pytest suite for dataset normalization, embeddings, retrieval, reranking, and generation validation."""

import json
from pathlib import Path

import numpy as np
import pytest

from rag.data.prepare_dataset import (
    build_retrieval_text,
    detect_platform,
    generate_stable_id,
    normalize_record,
)
from rag.embeddings.generate_embeddings import validate_embeddings
from rag.generation.generator import validate_generation_output


def test_dataset_normalization_and_missing_description():
    raw = {
        "title": "Two Sum",
        "url": "https://leetcode.com/problems/two-sum",
        "description": "",
    }
    norm = normalize_record(raw)
    assert norm["id"] == "leetcode:two-sum"
    assert norm["platform"] == "LeetCode"
    assert norm["description"] == ""
    assert norm["retrieval_text"] == "Two Sum"

    cf_raw = {
        "title": "Watermelon",
        "url": "https://codeforces.com/problemset/problem/4/A",
        "description": "Divide watermelon into two even parts.",
    }
    cf_norm = normalize_record(cf_raw)
    assert cf_norm["id"] == "codeforces:4_A"
    assert cf_norm["platform"] == "Codeforces"
    assert "Watermelon" in cf_norm["retrieval_text"]
    assert "even parts" in cf_norm["retrieval_text"]


def test_stable_id_uniqueness_across_processed_corpus():
    path = Path("data/processed/problems.json")
    assert path.exists(), "data/processed/problems.json must exist"
    with path.open("r", encoding="utf-8") as f:
        problems = json.load(f)
    assert len(problems) == 3738
    ids = [p["id"] for p in problems]
    assert len(set(ids)) == len(ids)


def test_validate_embeddings_alignment():
    emb = np.ones((2, 384), dtype=np.float32)
    validate_embeddings(emb, ["a", "b"], expected_dim=384)

    with pytest.raises(ValueError):
        validate_embeddings(emb, ["a"], expected_dim=384)


def test_embeddings_artifacts_if_generated():
    emb_path = Path("data/embeddings/problem_embeddings.npy")
    ids_path = Path("data/embeddings/problem_ids.json")
    if not emb_path.exists():
        pytest.skip("Embeddings not generated yet")
    emb = np.load(emb_path)
    with ids_path.open("r", encoding="utf-8") as f:
        ids = json.load(f)
    validate_embeddings(emb, ids, expected_dim=384)


def test_llm_output_validation_rejects_fabricated_ids_and_urls():
    candidates = [
        {
            "id": "leetcode:two-sum",
            "title": "Two Sum",
            "url": "https://leetcode.com/problems/two-sum",
        }
    ]
    llm_output = {
        "answer": "Here is a match.",
        "recommendations": [
            {
                "problem_id": "leetcode:two-sum",
                "reason": "Classic hash map lookup.",
                "concepts": ["Hash Map"],
                "url": "https://leetcode.com/problems/two-sum",
            },
            {
                "problem_id": "leetcode:fake-problem",
                "reason": "Fabricated.",
                "concepts": ["Array"],
                "url": "https://leetcode.com/problems/fake-problem",
            },
            {
                "problem_id": "leetcode:two-sum",
                "reason": "Wrong URL.",
                "concepts": ["Array"],
                "url": "https://evil.example.com/phish",
            },
        ],
    }
    validated = validate_generation_output(llm_output, candidates)
    assert len(validated["recommendations"]) == 1
    assert validated["recommendations"][0]["problem_id"] == "leetcode:two-sum"
    assert validated["recommendations"][0]["url"] == "https://leetcode.com/problems/two-sum"

def test_semantic_search_returns_ranked_results():
    from rag.retrieval.semantic_search import semantic_search

    results = semantic_search("shortest path in weighted graph", top_k=10)
    assert len(results) == 10
    assert results[0]["dense_rank"] == 1
    assert all(
        results[i]["dense_score"] >= results[i + 1]["dense_score"]
        for i in range(len(results) - 1)
    )


def test_reranker_orders_by_descending_score():
    from rag.retrieval.reranker import rerank_candidates

    candidates = [
        {
            "id": "c1",
            "title": "Watermelon",
            "description": "Divide a watermelon into two even weights.",
        },
        {
            "id": "c2",
            "title": "Network Delay Time",
            "description": "Find shortest path in a weighted directed graph using Dijkstra.",
        },
    ]
    reranked = rerank_candidates("shortest path weighted graph dijkstra", candidates, top_k=2)
    assert len(reranked) == 2
    assert reranked[0]["id"] == "c2"
    assert reranked[0]["rerank_score"] >= reranked[1]["rerank_score"]
