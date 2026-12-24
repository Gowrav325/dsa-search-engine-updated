"""Dense embedding generation for normalized DSA problems."""

from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

DEFAULT_PROBLEMS_PATH = Path("data/processed/problems.json")
DEFAULT_EMBEDDINGS_DIR = Path("data/embeddings")
DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EXPECTED_DIM = 384


def set_deterministic_seed(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_corpus_hash(problems: list[dict[str, Any]]) -> str:
    """Compute a deterministic SHA-256 hash of problem IDs and retrieval texts."""
    h = hashlib.sha256()
    for p in problems:
        h.update(p["id"].encode("utf-8"))
        h.update(b"\0")
        h.update(p["retrieval_text"].encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def validate_embeddings(
    embeddings: np.ndarray,
    problem_ids: list[str],
    expected_dim: int = EXPECTED_DIM,
) -> None:
    """Validate embedding matrix shape, dtype, finiteness, and ID alignment."""
    if embeddings.ndim != 2:
        raise ValueError(f"Expected 2D embeddings array, got shape {embeddings.shape}")
    if embeddings.shape[0] != len(problem_ids):
        raise ValueError(
            f"Row count mismatch: {embeddings.shape[0]} embeddings vs {len(problem_ids)} problem IDs"
        )
    if embeddings.shape[1] != expected_dim:
        raise ValueError(
            f"Expected embedding dimension {expected_dim}, got {embeddings.shape[1]}"
        )
    if embeddings.dtype != np.float32:
        raise ValueError(f"Expected float32 embeddings, got {embeddings.dtype}")
    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain NaN or Inf values")


def generate_embeddings(
    problems_path: Path = DEFAULT_PROBLEMS_PATH,
    embeddings_dir: Path = DEFAULT_EMBEDDINGS_DIR,
    model_name: str = DEFAULT_MODEL_NAME,
    batch_size: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate normalized float32 embeddings and save artifacts with metadata."""
    set_deterministic_seed(seed)

    with problems_path.open("r", encoding="utf-8") as f:
        problems = json.load(f)

    if not problems:
        raise ValueError(f"No problems found in {problems_path}")

    problem_ids = [p["id"] for p in problems]
    texts = [p["retrieval_text"] for p in problems]

    model = SentenceTransformer(model_name)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)

    validate_embeddings(embeddings, problem_ids, expected_dim=embeddings.shape[1])

    embeddings_dir.mkdir(parents=True, exist_ok=True)
    emb_path = embeddings_dir / "problem_embeddings.npy"
    ids_path = embeddings_dir / "problem_ids.json"
    meta_path = embeddings_dir / "metadata.json"

    np.save(emb_path, embeddings)
    with ids_path.open("w", encoding="utf-8") as f:
        json.dump(problem_ids, f, indent=2)

    metadata = {
        "model_name": model_name,
        "embedding_dim": int(embeddings.shape[1]),
        "num_problems": len(problem_ids),
        "normalized": True,
        "dtype": "float32",
        "batch_size": batch_size,
        "seed": seed,
        "corpus_sha256": compute_corpus_hash(problems),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


if __name__ == "__main__":
    meta = generate_embeddings()
    print(json.dumps(meta, indent=2))
