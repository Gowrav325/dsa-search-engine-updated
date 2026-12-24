"""Cross-encoder reranking for hybrid retrieval candidates."""

from __future__ import annotations

from typing import Any

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderReranker:
    """Reranks candidate problems using a HuggingFace CrossEncoder."""

    def __init__(self, model_name: str = DEFAULT_RERANKER_MODEL) -> None:
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        """Score (query, document) pairs and return top_k sorted by descending score."""
        clean_query = (query or "").strip()
        if not clean_query or not candidates or top_k <= 0:
            return []

        pairs: list[tuple[str, str]] = []
        valid_candidates: list[dict[str, Any]] = []

        for c in candidates:
            cid = c.get("id")
            if not cid:
                continue
            title = (c.get("title") or "").strip()
            desc = (c.get("description") or "").strip()
            doc_text = (c.get("retrieval_text") or "").strip()
            if not doc_text:
                doc_text = f"{title}\n\n{desc}".strip() if desc else title
            pairs.append((clean_query, doc_text))
            valid_candidates.append(c)

        if not pairs:
            return []

        raw_scores = self.model.predict(pairs, show_progress_bar=False)
        scored = [
            {
                "id": valid_candidates[i]["id"],
                "rerank_score": float(raw_scores[i]),
            }
            for i in range(len(valid_candidates))
        ]
        scored.sort(key=lambda x: (-x["rerank_score"], x["id"]))
        return scored[:top_k]


_DEFAULT_RERANKER: CrossEncoderReranker | None = None


def get_reranker(model_name: str = DEFAULT_RERANKER_MODEL) -> CrossEncoderReranker:
    """Return a cached CrossEncoderReranker singleton."""
    global _DEFAULT_RERANKER
    if _DEFAULT_RERANKER is None or _DEFAULT_RERANKER.model_name != model_name:
        _DEFAULT_RERANKER = CrossEncoderReranker(model_name=model_name)
    return _DEFAULT_RERANKER


def rerank_candidates(
    query: str,
    candidates: list[dict[str, Any]],
    top_k: int = 10,
    model_name: str = DEFAULT_RERANKER_MODEL,
) -> list[dict[str, Any]]:
    """Rerank candidate problems using the configured cross-encoder."""
    return get_reranker(model_name=model_name).rerank(
        query=query,
        candidates=candidates,
        top_k=top_k,
    )
