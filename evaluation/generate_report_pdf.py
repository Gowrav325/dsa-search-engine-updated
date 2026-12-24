"""Generate a detailed PDF report consolidating pipeline, implementations, and results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from fpdf import FPDF


def create_benchmark_chart(results: dict, out_path: Path) -> None:
    comp = results["retrieval_comparison"]
    configs = ["A_tfidf", "B_dense", "C_hybrid_rrf", "D_hybrid_rerank"]
    labels = ["TF-IDF\n(Baseline)", "Dense\n(MiniLM-L6)", "Hybrid RRF\n(k=60)", "Hybrid RRF +\nCross-Encoder"]
    metrics = ["p5", "p10", "r10", "mrr", "ndcg10"]
    metric_names = ["P@5", "P@10", "Recall@10", "MRR", "NDCG@10"]

    x = np.arange(len(labels))
    width = 0.15

    fig, ax = plt.subplots(figsize=(8.5, 4.0), dpi=180)
    for i, (m, m_label) in enumerate(zip(metrics, metric_names)):
        vals = [comp[c][m] for c in configs]
        offset = (i - 2) * width
        bars = ax.bar(x + offset, vals, width, label=m_label)
        for b in bars:
            h = b.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(b.get_x() + b.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=6.5,
            )

    ax.set_ylabel("Score")
    ax.set_title("Retrieval Benchmark Across 51 DSA Queries (17 Topics)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", ncol=5, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


class ReportPDF(FPDF):
    def header(self) -> None:
        if self.page_no() > 1:
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(110, 110, 110)
            self.cell(0, 6, "Hybrid RAG-Based DSA Problem Search Engine - Technical Report", align="R")
            self.ln(8)

    def footer(self) -> None:
        self.set_y(-13)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 8, f"Page {self.page_no()}", align="C")

    def section_title(self, title: str) -> None:
        self.ln(3)
        self.set_font("Helvetica", "B", 13)
        self.set_text_color(15, 76, 129)
        self.cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(15, 76, 129)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(3)
        self.set_text_color(30, 30, 30)

    def sub_title(self, title: str) -> None:
        self.ln(1.5)
        self.set_font("Helvetica", "B", 10.5)
        self.set_text_color(35, 35, 35)
        self.cell(0, 6.5, title, new_x="LMARGIN", new_y="NEXT")

    def body_text(self, text: str) -> None:
        self.set_font("Helvetica", "", 9.5)
        self.set_text_color(40, 40, 40)
        self.multi_cell(0, 5.2, text)
        self.ln(1)

    def bullet(self, lead: str, text: str) -> None:
        self.set_font("Helvetica", "B", 9.5)
        self.set_text_color(30, 30, 30)
        self.write(5.2, f"  - {lead}: ")
        self.set_font("Helvetica", "", 9.5)
        self.set_text_color(45, 45, 45)
        self.multi_cell(0, 5.2, text)

    def code_block(self, code: str) -> None:
        self.set_font("Courier", "", 8.2)
        self.set_fill_color(244, 246, 249)
        self.set_text_color(30, 30, 30)
        self.multi_cell(0, 4.4, code, border=1, fill=True)
        self.ln(2)


def build_pdf() -> Path:
    with open("evaluation/results.json", "r", encoding="utf-8") as f:
        eval_results = json.load(f)
    with open("data/embeddings/metadata.json", "r", encoding="utf-8") as f:
        emb_meta = json.load(f)
    with open("data/processed/problems.json", "r", encoding="utf-8") as f:
        problems = json.load(f)

    chart_path = Path("evaluation/retrieval_comparison.png")
    create_benchmark_chart(eval_results, chart_path)

    total_probs = len(problems)
    cf_count = sum(1 for p in problems if p["platform"] == "Codeforces")
    lc_count = sum(1 for p in problems if p["platform"] == "LeetCode")
    empty_desc = sum(1 for p in problems if not p["description"].strip())

    pdf = ReportPDF()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()

    # Cover / Header banner
    pdf.set_fill_color(15, 76, 129)
    pdf.rect(0, 0, pdf.w, 38, "F")
    pdf.set_y(10)
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 9, "Hybrid RAG-Based DSA Problem Search Engine", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10.5)
    pdf.cell(0, 6, "Architecture, Implementation Details, Benchmark Evaluation & Grounded Generation Report", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(14)

    # Executive Summary
    pdf.section_title("1. Executive Summary")
    pdf.body_text(
        "The existing Node.js/Express + Natural.js TF-IDF DSA problem search engine was extended into a "
        "modular Hybrid Retrieval-Augmented Generation (RAG) system without rewriting the baseline application "
        "or modifying the original corpus (corpus/all_problems.json). The system combines sparse TF-IDF retrieval, "
        "dense semantic retrieval (all-MiniLM-L6-v2), Reciprocal Rank Fusion (RRF), optional cross-encoder reranking "
        "(ms-marco-MiniLM-L-6-v2), and strictly grounded LLM generation (gemini-3.5-flash-lite)."
    )
    pdf.bullet("Corpus Coverage", f"{total_probs} normalized problems ({cf_count} Codeforces, {lc_count} LeetCode; {empty_desc} empty descriptions safely preserved using title as retrieval_text).")
    pdf.bullet("Retrieval Improvement", "Recall@10 improved from 0.8333 (TF-IDF baseline) to 0.8824 (Dense / Hybrid RRF) and 0.8922 (Hybrid RRF + Cross-Encoder) across 51 queries.")
    pdf.bullet("Resilience", "If the Python FastAPI service is unavailable or times out, Express gracefully falls back to TF-IDF without crashing.")
    pdf.bullet("Verification", "11/11 automated tests passed (7 Python pytest + 4 Node.js tests) and live Gemini generation passed 100% ID/URL grounding validation.")

    # Section 2: Pipeline Architecture
    pdf.section_title("2. Target Architecture & End-to-End Pipeline")
    pdf.code_block(
        "User Query\n"
        "   |\n"
        "   v\n"
        "Express Backend (index.js, POST /search)\n"
        "   |\n"
        "   +------------------------------+------------------------------+\n"
        "   |                                                             |\n"
        "   v                                                             v\n"
        "Sparse TF-IDF (retrieval/tfidf.js)             Python FastAPI (rag/service.py)\n"
        "Natural.js + stopword preprocessing            POST /semantic-search (all-MiniLM-L6-v2)\n"
        "Top 30 candidates + tfidf_score/rank           Top 30 candidates + dense_score/rank\n"
        "   |                                                             |\n"
        "   +------------------------------+------------------------------+\n"
        "                                  |\n"
        "                                  v\n"
        "                   Reciprocal Rank Fusion (retrieval/hybrid.js, k=60)\n"
        "                                  |\n"
        "                                  v\n"
        "                   Top 30 Hybrid Candidates (or TF-IDF fallback)\n"
        "                                  |\n"
        "                                  v\n"
        "                   Optional Cross-Encoder Rerank (POST /rerank)\n"
        "                   cross-encoder/ms-marco-MiniLM-L-6-v2 -> Top 10\n"
        "                                  |\n"
        "                                  v\n"
        "                   Grounded LLM Generation (POST /generate)\n"
        "                   Structured JSON + ID/URL validation against corpus\n"
        "                                  |\n"
        "                                  v\n"
        "                   Frontend UI (index.html, script.js, styles.css)"
    )

    # Section 3: Dataset & Implementation Breakdown
    pdf.section_title("3. Implementation Breakdown by Stage")

    pdf.sub_title("3.1 Dataset Preparation (rag/data/prepare_dataset.py)")
    pdf.body_text(
        "Reads corpus/all_problems.json without modifying it and outputs data/processed/problems.json. "
        "Each record receives a deterministic stable ID derived from platform and URL (e.g., leetcode:two-sum, "
        "codeforces:2124_I) with a SHA-256 fallback, avoiding fragile array-index identifiers. Retrieval text "
        "combines title and description without appending irrelevant metadata; missing descriptions fall back to title."
    )

    pdf.sub_title("3.2 Dense Embedding Pipeline (rag/embeddings/generate_embeddings.py)")
    pdf.body_text(
        f"Uses {emb_meta['model_name']} (dim={emb_meta['embedding_dim']}, batch_size={emb_meta['batch_size']}, "
        f"seed={emb_meta['seed']}, dtype={emb_meta['dtype']}, normalized={emb_meta['normalized']}) to encode "
        f"all {emb_meta['num_problems']} records offline. Saves data/embeddings/problem_embeddings.npy, "
        "problem_ids.json, and metadata.json (including corpus_sha256). Includes validate_embeddings() to enforce "
        "exact row-to-ID alignment, 384 dimensions, float32 dtype, and finite values."
    )

    pdf.sub_title("3.3 Semantic Retrieval & Cross-Encoder Reranking (rag/retrieval/)")
    pdf.bullet("semantic_search.py", "Loads normalized float32 embeddings once into SemanticSearchIndex, encodes queries with the same model, computes NumPy dot-product cosine similarity, and returns top_k results with dense_score and dense_rank.")
    pdf.bullet("reranker.py", "Uses cross-encoder/ms-marco-MiniLM-L-6-v2 to score (query, document) pairs on the top-30 RRF candidates and returns top 10 sorted by raw descending rerank_score (no uncalibrated sigmoid/percentages). Switchable via ENABLE_RERANKER or request body.")

    pdf.sub_title("3.4 Sparse TF-IDF & Hybrid RRF (retrieval/tfidf.js, retrieval/hybrid.js)")
    pdf.bullet("tfidf.js", "Preserves the existing Natural.js TfIdf + stopword pipeline (title boosted by duplication) mapped to stable IDs, plus a guard returning [] for stopword-only queries.")
    pdf.bullet("hybrid.js", "Implements RRF(d) = SUM [1 / (k + rank(d))] with k=60. Deduplicates candidates (retaining best rank), preserves individual ranks/scores, and sorts by descending rrf_score.")

    pdf.sub_title("3.5 FastAPI, Express & Grounded Generation (rag/service.py, index.js, rag/generation/)")
    pdf.bullet("rag/service.py", "Exposes /health, /semantic-search, /rerank, and /generate using run_in_threadpool so CPU inference does not block FastAPI's event loop.")
    pdf.bullet("rag/generation/prompt.py & generator.py", "Supports configurable OpenAI-compatible or Gemini APIs via environment variables (no hardcoded keys). Enforces strict JSON output and validates every recommended problem_id and url against the retrieved candidates.")
    pdf.bullet("index.js", "Orchestrates TF-IDF -> Python Dense -> RRF -> Optional Rerank -> Optional Generation with configurable timeouts, optional debug telemetry, and automatic TF-IDF fallback.")
    pdf.bullet("Frontend (index.html, script.js, styles.css)", "Separates AI-Generated Explanation from Retrieved Problems, adds rerank and debug toggles, escapes HTML to prevent XSS, and displays fallback warnings cleanly.")

    # Section 4: Quantitative Benchmark Results
    pdf.add_page()
    pdf.section_title("4. Quantitative Retrieval Benchmark (51 Queries, 17 Topics)")
    pdf.body_text(
        "Evaluated via evaluation/evaluate.py against 51 manually labelled natural-language DSA queries "
        "(evaluation/queries.json) covering Arrays, Strings, Hash Maps, Sliding Window, Two Pointers, Binary Search, "
        "Linked Lists, Trees, Graphs, BFS/DFS, Shortest Paths, DP, Greedy, Heaps, Stacks/Queues, Backtracking, "
        "and Segment Trees."
    )

    # Metrics Table
    comp = eval_results["retrieval_comparison"]
    rows = [
        ("A. TF-IDF (Baseline)", comp["A_tfidf"]),
        ("B. Dense (all-MiniLM-L6-v2)", comp["B_dense"]),
        ("C. Hybrid RRF (k=60)", comp["C_hybrid_rrf"]),
        ("D. Hybrid RRF + Cross-Encoder", comp["D_hybrid_rerank"]),
    ]

    col_widths = [58, 20, 20, 22, 20, 22, 28]
    headers = ["Configuration", "P@5", "P@10", "Recall@10", "MRR", "NDCG@10", "Avg Lat (ms)"]

    pdf.set_font("Helvetica", "B", 8.8)
    pdf.set_fill_color(230, 238, 248)
    for w, h in zip(col_widths, headers):
        pdf.cell(w, 7, h, border=1, fill=True, align="C")
    pdf.ln()

    pdf.set_font("Helvetica", "", 8.8)
    for name, m in rows:
        vals = [
            name,
            f"{m['p5']:.4f}",
            f"{m['p10']:.4f}",
            f"{m['r10']:.4f}",
            f"{m['mrr']:.4f}",
            f"{m['ndcg10']:.4f}",
            f"{m['latency_ms']:.2f}",
        ]
        for idx, (w, v) in enumerate(zip(col_widths, vals)):
            pdf.cell(w, 6.5, v, border=1, align="L" if idx == 0 else "C")
        pdf.ln()

    pdf.ln(4)
    pdf.image(str(chart_path), x=12, w=186)
    pdf.ln(2)

    pdf.sub_title("Key Observations from the Benchmark")
    pdf.bullet("Recall & Precision Gains", "Dense and Hybrid RRF raise Recall@10 from 0.8333 to 0.8824, and Cross-Encoder reranking reaches the highest Recall@10 (0.8922), P@5 (0.2431), and P@10 (0.1255).")
    pdf.bullet("Latency vs. MRR Trade-off", "Hybrid RRF achieves 0.9199 MRR and 0.8973 NDCG@10 in 27.16 ms average latency, whereas Cross-Encoder reranking adds ~2.15 s on CPU and lowers MRR to 0.8693. Making the reranker switchable allows fast Hybrid RRF by default with optional reranking.")

    # Section 5: Live Generation & Test Verification
    pdf.section_title("5. Live Grounded Generation & Test Verification")
    pdf.sub_title("5.1 Live Gemini Generation (gemini-3.5-flash-lite)")
    pdf.body_text(
        "Tested live against the Gemini API on representative queries (q01-q03) using top-5 retrieved candidates:"
    )
    pdf.bullet("q01 ('find contiguous subarray with the largest sum')", "Returned 3 valid recommendations (leetcode:maximum-subarray, maximum-subarray-sum-with-one-deletion, partition-array-for-maximum-sum) with a logical solving order. id_valid=True, url_valid=True.")
    pdf.bullet("q02 ('merge overlapping intervals in an array')", "Returned 3 valid recommendations (leetcode:merge-intervals, insert-interval, non-overlapping-intervals). id_valid=True, url_valid=True.")
    pdf.bullet("q03 ('product of all elements except self without division')", "Returned 1 valid recommendation (leetcode:product-of-array-except-self) and explicitly excluded unrelated retrieved candidates rather than fabricating relevance. id_valid=True, url_valid=True.")

    pdf.sub_title("5.2 Automated Test Suite")
    pdf.bullet("Python (python -m pytest tests/test_rag.py -v)", "7/7 passed (dataset normalization, missing descriptions, 3,738 unique IDs, embedding alignment, semantic search, reranker ordering, and LLM output validation).")
    pdf.bullet("Node.js (npm test)", "4/4 passed (TF-IDF search & stopword guard, RRF & duplicate merging, graceful TF-IDF fallback on Python outage, and end-to-end Express orchestration).")

    # Section 6: Execution Guide
    pdf.section_title("6. Setup & Execution Commands")
    pdf.code_block(
        "# 1. Install dependencies\n"
        "npm install\n"
        "pip install -r requirements.txt\n\n"
        "# 2. Prepare dataset & embeddings (already generated in data/)\n"
        "npm run prepare-data\n"
        "npm run generate-embeddings\n\n"
        "# 3. Start Python RAG service (Terminal 1)\n"
        "set GEMINI_API_KEY=<your-key>   # PowerShell: $env:GEMINI_API_KEY=\"<your-key>\"\n"
        "npm run rag-service\n\n"
        "# 4. Start Express backend (Terminal 2)\n"
        "npm start\n"
        "# Open http://localhost:3000"
    )

    out_pdf = Path("Hybrid_RAG_DSA_Search_Engine_Report.pdf")
    pdf.output(str(out_pdf))
    return out_pdf


if __name__ == "__main__":
    out = build_pdf()
    print(f"Generated PDF report: {out.resolve()} ({out.stat().st_size} bytes)")
