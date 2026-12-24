"""Dense semantic retrieval using Sentence Transformers or lightweight ONNX Runtime."""

from __future__ import annotations

import json
import os
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_EMBEDDINGS_DIR = Path("data/embeddings")
DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class _BertWordPieceTokenizer:
    """Pure-Python BERT WordPiece tokenizer reading HuggingFace tokenizer.json."""

    def __init__(self, tokenizer_json_path: str, max_length: int = 256) -> None:
        with open(tokenizer_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.vocab: dict[str, int] = data["model"]["vocab"]
        self.unk_token = data["model"].get("unk_token", "[UNK]")
        self.unk_id = self.vocab.get(self.unk_token, 100)
        self.cls_id = self.vocab.get("[CLS]", 101)
        self.sep_id = self.vocab.get("[SEP]", 102)
        self.prefix = data["model"].get("continuing_subword_prefix", "##")
        self.max_input_chars = data["model"].get("max_input_chars_per_word", 100)
        self.max_length = max_length

    @staticmethod
    def _is_punctuation(ch: str) -> bool:
        cp = ord(ch)
        if (33 <= cp <= 47) or (58 <= cp <= 64) or (91 <= cp <= 96) or (123 <= cp <= 126):
            return True
        return unicodedata.category(ch).startswith("P")

    def _clean_and_split(self, text: str) -> list[str]:
        text = text.lower()
        text = unicodedata.normalize("NFD", text)
        out: list[str] = []
        for ch in text:
            if unicodedata.category(ch) == "Mn":
                continue
            if ch.isspace() or ord(ch) in (0, 0xFFFD):
                out.append(" ")
            elif self._is_punctuation(ch):
                out.append(f" {ch} ")
            else:
                out.append(ch)
        return "".join(out).split()

    def _wordpiece(self, token: str) -> list[int]:
        if len(token) > self.max_input_chars:
            return [self.unk_id]
        ids: list[int] = []
        start = 0
        while start < len(token):
            end = len(token)
            cur_id = None
            while start < end:
                sub = token[start:end]
                if start > 0:
                    sub = self.prefix + sub
                if sub in self.vocab:
                    cur_id = self.vocab[sub]
                    break
                end -= 1
            if cur_id is None:
                return [self.unk_id]
            ids.append(cur_id)
            start = end
        return ids

    def encode_ids(self, text: str) -> tuple[list[int], list[int], list[int]]:
        tokens: list[int] = []
        for word in self._clean_and_split(text):
            tokens.extend(self._wordpiece(word))
        tokens = tokens[: self.max_length - 2]
        ids = [self.cls_id] + tokens + [self.sep_id]
        attn = [1] * len(ids)
        tids = [0] * len(ids)
        return ids, attn, tids


class _OnnxQueryEncoder:
    """Lightweight ONNX Runtime query encoder matching SentenceTransformer output."""

    def __init__(self, model_name: str) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download

        model_path = hf_hub_download(model_name, "onnx/model.onnx")
        tok_path = hf_hub_download(model_name, "tokenizer.json")

        self.tokenizer = _BertWordPieceTokenizer(tok_path, max_length=256)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            model_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_names = {inp.name for inp in self.session.get_inputs()}

    def encode_query(self, query: str) -> np.ndarray:
        ids, attn, tids = self.tokenizer.encode_ids(query)
        input_ids = np.array([ids], dtype=np.int64)
        attention_mask = np.array([attn], dtype=np.int64)
        inputs: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in self.input_names:
            inputs["token_type_ids"] = np.array([tids], dtype=np.int64)

        token_emb = self.session.run(None, inputs)[0]
        mask = attention_mask[:, :, None].astype(np.float32)
        pooled = (token_emb * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
        vec = pooled[0].astype(np.float32, copy=False)
        norm = float(np.linalg.norm(vec)) or 1.0
        return vec / norm


class _SentenceTransformerQueryEncoder:
    """Standard SentenceTransformer query encoder."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def encode_query(self, query: str) -> np.ndarray:
        return self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )[0].astype(np.float32, copy=False)


def _create_encoder(model_name: str):
    use_onnx = os.getenv("USE_ONNX_EMBEDDER", "").strip().lower() in ("1", "true", "yes")
    if use_onnx:
        return _OnnxQueryEncoder(model_name)
    try:
        import sentence_transformers  # noqa: F401
        return _SentenceTransformerQueryEncoder(model_name)
    except ImportError:
        return _OnnxQueryEncoder(model_name)


class SemanticSearchIndex:
    """In-memory dense vector index for cosine similarity search."""

    def __init__(
        self,
        embeddings_dir: Path = DEFAULT_EMBEDDINGS_DIR,
        model_name: str | None = None,
    ) -> None:
        self.embeddings_dir = Path(embeddings_dir)
        emb_path = self.embeddings_dir / "problem_embeddings.npy"
        ids_path = self.embeddings_dir / "problem_ids.json"
        meta_path = self.embeddings_dir / "metadata.json"

        if not emb_path.exists() or not ids_path.exists():
            raise FileNotFoundError(
                f"Embeddings not found in {self.embeddings_dir}. Run generate_embeddings.py first."
            )

        self.embeddings: np.ndarray = np.load(emb_path).astype(np.float32, copy=False)
        with ids_path.open("r", encoding="utf-8") as f:
            self.problem_ids: list[str] = json.load(f)

        if self.embeddings.shape[0] != len(self.problem_ids):
            raise ValueError(
                f"Index integrity error: {self.embeddings.shape[0]} embeddings != {len(self.problem_ids)} IDs"
            )

        resolved_model = model_name
        if resolved_model is None and meta_path.exists():
            with meta_path.open("r", encoding="utf-8") as f:
                meta = json.load(f)
                resolved_model = meta.get("model_name", DEFAULT_MODEL_NAME)
        self.model_name = resolved_model or DEFAULT_MODEL_NAME
        self.encoder = _create_encoder(self.model_name)

    def search(self, query: str, top_k: int = 30) -> list[dict[str, Any]]:
        """Encode query and return top_k problems ranked by cosine similarity."""
        clean_query = (query or "").strip()
        if not clean_query or top_k <= 0:
            return []

        query_vec = self.encoder.encode_query(clean_query)

        scores = self.embeddings @ query_vec
        k = min(top_k, len(self.problem_ids))
        if k == 0:
            return []

        top_indices = np.argpartition(scores, -k)[-k:]
        sorted_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        results: list[dict[str, Any]] = []
        for rank, idx in enumerate(sorted_indices, start=1):
            results.append(
                {
                    "id": self.problem_ids[int(idx)],
                    "dense_score": float(scores[int(idx)]),
                    "dense_rank": rank,
                }
            )
        return results


_DEFAULT_INDEX: SemanticSearchIndex | None = None


def get_semantic_index(
    embeddings_dir: Path = DEFAULT_EMBEDDINGS_DIR,
) -> SemanticSearchIndex:
    """Return a cached SemanticSearchIndex singleton."""
    global _DEFAULT_INDEX
    if _DEFAULT_INDEX is None:
        _DEFAULT_INDEX = SemanticSearchIndex(embeddings_dir=embeddings_dir)
    return _DEFAULT_INDEX


def semantic_search(query: str, top_k: int = 30) -> list[dict[str, Any]]:
    """Run dense semantic search for a natural-language query."""
    return get_semantic_index().search(query=query, top_k=top_k)
