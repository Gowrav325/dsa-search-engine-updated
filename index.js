import express from "express";
import path from "path";
import { fileURLToPath } from "url";
import { initTfIdf, tfidf_search, getProblemById } from "./retrieval/tfidf.js";
import { reciprocalRankFusion } from "./retrieval/hybrid.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));

const DEFAULT_PYTHON_RAG_URL = process.env.PYTHON_RAG_URL || "http://127.0.0.1:8001";
const DEFAULT_TIMEOUT_MS = Number(process.env.PYTHON_TIMEOUT_MS || 15000);
const DEFAULT_GENERATE_TIMEOUT_MS = Number(process.env.PYTHON_GENERATE_TIMEOUT_MS || 30000);
const DEFAULT_RRF_K = Number(process.env.RRF_K || 60);
const DEFAULT_TOP_K_RETRIEVAL = Number(process.env.TOP_K_RETRIEVAL || 30);
const DEFAULT_TOP_K_FINAL = Number(process.env.TOP_K_FINAL || 10);

async function postJsonWithTimeout(url, body, timeoutMs) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: controller.signal,
    });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    return await res.json();
  } finally {
    clearTimeout(timer);
  }
}

export function createApp(options = {}) {
  const app = express();
  const pythonUrl = options.pythonUrl || DEFAULT_PYTHON_RAG_URL;
  const timeoutMs = options.timeoutMs || DEFAULT_TIMEOUT_MS;
  const generateTimeoutMs = options.generateTimeoutMs || DEFAULT_GENERATE_TIMEOUT_MS;
  const rrfK = options.rrfK || DEFAULT_RRF_K;
  const topKRetrieval = options.topKRetrieval || DEFAULT_TOP_K_RETRIEVAL;
  const topKFinal = options.topKFinal || DEFAULT_TOP_K_FINAL;
  const fetcher = options.fetcher || postJsonWithTimeout;

  app.use(express.json());
  app.use("/assets", express.static(path.join(__dirname, "assets")));

  app.get("/", (_req, res) => {
    res.sendFile(path.join(__dirname, "index.html"));
  });
  app.get("/script.js", (_req, res) => {
    res.sendFile(path.join(__dirname, "script.js"));
  });
  app.get("/styles.css", (_req, res) => {
    res.sendFile(path.join(__dirname, "styles.css"));
  });

  app.get("/health", (_req, res) => {
    res.json({ status: "ok", service: "express-dsa-search" });
  });

  app.post("/search", async (req, res) => {
    const totalStart = performance.now();
    const rawQuery = req.body?.query;

    if (!rawQuery || typeof rawQuery !== "string" || !rawQuery.trim()) {
      return res.status(400).json({ error: "Missing or invalid 'query'" });
    }

    const query = rawQuery.trim();
    const useRerank =
      req.body?.rerank !== undefined
        ? Boolean(req.body.rerank)
        : process.env.ENABLE_RERANKER !== "false";
    const useGenerate =
      req.body?.generate !== undefined
        ? Boolean(req.body.generate)
        : process.env.ENABLE_GENERATION !== "false";
    const includeDebug =
      Boolean(req.body?.debug) || process.env.DEBUG_RAG === "true";

    // 1. Sparse TF-IDF retrieval
    const tTfidf0 = performance.now();
    const tfidfResults = tfidf_search(query, topKRetrieval);
    const tfidfMs = Number((performance.now() - tTfidf0).toFixed(2));

    // 2. Dense semantic retrieval (with graceful fallback)
    const tDense0 = performance.now();
    let denseResults = [];
    let pythonAvailable = true;
    let fallbackReason = null;

    try {
      const denseRes = await fetcher(
        `${pythonUrl}/semantic-search`,
        { query, top_k: topKRetrieval },
        timeoutMs
      );
      denseResults = Array.isArray(denseRes?.results) ? denseRes.results : [];
    } catch (err) {
      pythonAvailable = false;
      fallbackReason = `Semantic service unavailable (${err.message})`;
      console.warn(`[RAG] ${fallbackReason}; falling back to TF-IDF.`);
    }
    const denseMs = Number((performance.now() - tDense0).toFixed(2));

    // 3. Hybrid RRF or TF-IDF fallback
    const tRrf0 = performance.now();
    let mode = "tfidf_fallback";
    let candidates = [];

    if (pythonAvailable) {
      candidates = reciprocalRankFusion(tfidfResults, denseResults, {
        k: rrfK,
        topK: topKRetrieval,
      });
      mode = "hybrid_rrf";
    } else {
      candidates = tfidfResults.slice(0, topKFinal).map((item) => ({
        id: item.id,
        rrf_score: null,
        tfidf_rank: item.tfidf_rank,
        tfidf_score: item.tfidf_score,
        dense_rank: null,
        dense_score: null,
      }));
    }
    const rrfMs = Number((performance.now() - tRrf0).toFixed(2));

    // 4. Optional cross-encoder reranking
    const tRerank0 = performance.now();
    let rerankUsed = false;
    if (pythonAvailable && useRerank && candidates.length > 0) {
      try {
        const rerankPayload = candidates.map((c) => {
          const p = getProblemById(c.id);
          return {
            id: c.id,
            title: p?.title || "",
            description: p?.description || "",
            retrieval_text: p?.retrieval_text || "",
          };
        });
        const rerankRes = await fetcher(
          `${pythonUrl}/rerank`,
          { query, candidates: rerankPayload, top_k: topKFinal },
          timeoutMs
        );
        const reranked = Array.isArray(rerankRes?.results) ? rerankRes.results : [];
        if (reranked.length > 0) {
          const candidateById = new Map(candidates.map((c) => [c.id, c]));
          candidates = reranked
            .filter((r) => candidateById.has(r.id))
            .map((r) => ({
              ...candidateById.get(r.id),
              rerank_score: r.rerank_score,
            }));
          rerankUsed = true;
          mode = "hybrid_reranked";
        }
      } catch (err) {
        console.warn(`[RAG] Reranker failed (${err.message}); using RRF ordering.`);
      }
    }
    const rerankMs = Number((performance.now() - tRerank0).toFixed(2));

    // Slice to final topKFinal and hydrate with corpus metadata
    const finalCandidates = candidates.slice(0, topKFinal).map((c) => {
      const p = getProblemById(c.id);
      return {
        id: c.id,
        title: p?.title || "",
        url: p?.url || "",
        platform: p?.platform || "Unknown",
        description: p?.description || "",
        tfidf_rank: c.tfidf_rank ?? null,
        tfidf_score: c.tfidf_score ?? null,
        dense_rank: c.dense_rank ?? null,
        dense_score: c.dense_score ?? null,
        rrf_score: c.rrf_score ?? null,
        rerank_score: c.rerank_score ?? null,
      };
    });

    // 5. Optional grounded LLM generation
    const tGen0 = performance.now();
    let generation = null;
    if (pythonAvailable && useGenerate && finalCandidates.length > 0) {
      try {
        const genRes = await fetcher(
          `${pythonUrl}/generate`,
          { query, candidates: finalCandidates },
          generateTimeoutMs
        );
        generation = genRes?.generation || null;
      } catch (err) {
        console.warn(`[RAG] Generation failed (${err.message}); returning retrieval results only.`);
        generation = {
          llm_configured: false,
          answer: "AI explanation unavailable right now. Showing retrieved problems below.",
          recommendations: [],
        };
      }
    }
    const generationMs = Number((performance.now() - tGen0).toFixed(2));
    const totalMs = Number((performance.now() - totalStart).toFixed(2));

    const payload = {
      results: finalCandidates,
      mode,
      rerank_used: rerankUsed,
      generation,
    };

    if (fallbackReason) {
      payload.warning = fallbackReason;
    }

    if (includeDebug) {
      payload.debug = {
        latencies_ms: {
          tfidf: tfidfMs,
          dense: denseMs,
          rrf: rrfMs,
          rerank: rerankMs,
          generation: generationMs,
          total: totalMs,
        },
        counts: {
          tfidf: tfidfResults.length,
          dense: denseResults.length,
          final: finalCandidates.length,
        },
        final_ordering: finalCandidates.map((c, idx) => ({
          rank: idx + 1,
          id: c.id,
          tfidf_rank: c.tfidf_rank,
          tfidf_score: c.tfidf_score,
          dense_rank: c.dense_rank,
          dense_score: c.dense_score,
          rrf_score: c.rrf_score,
          rerank_score: c.rerank_score,
        })),
      };
    }

    return res.json(payload);
  });

  return app;
}

const isMain =
  process.argv[1] &&
  path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url));

if (isMain) {
  const PORT = process.env.PORT || 3000;
  initTfIdf().then(() => {
    const app = createApp();
    app.listen(PORT, () => {
      console.log(`Server running on port ${PORT}`);
    });
  });
}
