# Hybrid RAG DSA Problem Search Engine

A Hybrid Retrieval-Augmented Generation (RAG) search engine for Data Structures and Algorithms (DSA) problems across **LeetCode** and **Codeforces**, built on top of the existing Node.js/Express + Natural.js TF-IDF search engine.

## Live Demo

- **Web App:** [https://dsa-search-web.onrender.com](https://dsa-search-web.onrender.com)
- **Python RAG Service Health:** [https://dsa-rag-python.onrender.com/health](https://dsa-rag-python.onrender.com/health)

> *Note: Hosted on Render's free tier; the first request after 15 minutes of inactivity may take ~20–30 seconds to wake up.*

## Architecture

1. **Sparse Retrieval (`retrieval/tfidf.js`)**: Preserves the original `natural` TF-IDF + cosine similarity pipeline mapped to stable problem IDs.
2. **Dense Retrieval (`rag/retrieval/semantic_search.py`)**: Encodes queries with `sentence-transformers/all-MiniLM-L6-v2` (384-dim normalized float32 embeddings) and computes cosine similarity via NumPy.
3. **Hybrid Fusion (`retrieval/hybrid.js`)**: Combines top-30 sparse and top-30 dense candidates using Reciprocal Rank Fusion (`k = 60`).
4. **Cross-Encoder Reranking (`rag/retrieval/reranker.py`)**: Optional, switchable reranking of top-30 hybrid candidates using `cross-encoder/ms-marco-MiniLM-L-6-v2`.
5. **Grounded RAG Generation (`rag/generation/generator.py`, `rag/generation/prompt.py`)**: Configurable LLM provider (`OPENAI_API_KEY`, `GEMINI_API_KEY`, or `LLM_API_KEY`) that produces structured JSON recommendations strictly validated against retrieved problem IDs and URLs.
6. **Express + FastAPI Integration (`index.js`, `rag/service.py`)**: Express orchestrates the pipeline with configurable timeouts and graceful TF-IDF fallback if the Python service is unavailable.

## Setup & Installation

### 1. Install Dependencies
```bash
npm install
pip install -r requirements.txt
```

### 2. Prepare Normalized Corpus & Generate Embeddings
```bash
npm run prepare-data
npm run generate-embeddings
```
This creates derived artifacts in `data/processed/problems.json` and `data/embeddings/` without modifying `corpus/all_problems.json`.

### 3. Configure Optional LLM Provider (No Hardcoded Keys)
Set environment variables as needed:
- `LLM_PROVIDER`: `auto`, `openai`, or `gemini`
- `LLM_API_KEY` (or `OPENAI_API_KEY` / `GEMINI_API_KEY`)
- `LLM_MODEL`: e.g. `gpt-4o-mini` or `gemini-2.5-flash`
- `ENABLE_RERANKER`: `true` (default) or `false`
- `ENABLE_GENERATION`: `true` (default) or `false`
- `PYTHON_RAG_URL`: `http://127.0.0.1:8001` (default)

### 4. Run the Services
Start the Python FastAPI service:
```bash
npm run rag-service
```
In another terminal, start the Express server:
```bash
npm start
```
Open `http://localhost:3000`.

## Testing & Evaluation

Run Node.js tests:
```bash
npm test
```

Run Python tests:
```bash
pytest tests/test_rag.py
```

Run retrieval & generation benchmark across 51 labelled queries:
```bash
npm run evaluate
```
Results are saved to `evaluation/results.json`.
