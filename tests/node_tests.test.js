import test from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import { initTfIdf, tfidf_search, getProblemById } from "../retrieval/tfidf.js";
import { reciprocalRankFusion } from "../retrieval/hybrid.js";
import { createApp } from "../index.js";

test("TF-IDF search returns stable IDs and handles stopword-only queries", async () => {
  await initTfIdf();
  const results = tfidf_search("binary tree traversal", 10);
  assert.ok(results.length > 0 && results.length <= 10);
  assert.equal(results[0].tfidf_rank, 1);
  assert.ok(typeof results[0].tfidf_score === "number" && results[0].tfidf_score > 0);
  assert.ok(getProblemById(results[0].id) !== null);

  const empty = tfidf_search("the and is", 10);
  assert.deepEqual(empty, []);
});

test("RRF score calculation and duplicate candidate merging", () => {
  const tfidf = [
    { id: "p1", tfidf_score: 0.9, tfidf_rank: 1 },
    { id: "p2", tfidf_score: 0.8, tfidf_rank: 2 },
    // duplicate p1 with worse rank should not double-count
    { id: "p1", tfidf_score: 0.5, tfidf_rank: 5 },
  ];
  const dense = [
    { id: "p2", dense_score: 0.95, dense_rank: 1 },
    { id: "p3", dense_score: 0.85, dense_rank: 2 },
  ];

  const fused = reciprocalRankFusion(tfidf, dense, { k: 60, topK: 10 });
  assert.equal(fused.length, 3);
  // p2 has rank 2 in tfidf and rank 1 in dense -> 1/62 + 1/61
  assert.equal(fused[0].id, "p2");
  const expectedP2 = 1 / 62 + 1 / 61;
  assert.ok(Math.abs(fused[0].rrf_score - expectedP2) < 1e-12);

  // p1 has only tfidf rank 1 -> 1/61
  const p1 = fused.find((x) => x.id === "p1");
  assert.ok(Math.abs(p1.rrf_score - 1 / 61) < 1e-12);
  assert.equal(p1.dense_rank, null);
});

test("Express /search gracefully falls back to TF-IDF when Python service is unavailable", async () => {
  await initTfIdf();
  const app = createApp({
    pythonUrl: "http://127.0.0.1:59999",
    fetcher: async () => {
      throw new Error("ECONNREFUSED");
    },
  });

  const server = http.createServer(app);
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address();

  try {
    const res = await fetch(`http://127.0.0.1:${port}/search`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: "shortest path dijkstra", debug: true }),
    });
    assert.equal(res.status, 200);
    const data = await res.json();
    assert.equal(data.mode, "tfidf_fallback");
    assert.ok(data.warning);
    assert.ok(Array.isArray(data.results) && data.results.length > 0);
    for (const r of data.results) {
      const corpusRec = getProblemById(r.id);
      assert.ok(corpusRec, `Missing corpus record for ${r.id}`);
      assert.equal(r.url, corpusRec.url);
    }
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }
});

test("Express /search orchestrates hybrid + rerank + generate end-to-end with mocked Python", async () => {
  await initTfIdf();
  const tfidfTop = tfidf_search("dynamic programming", 5);
  const firstId = tfidfTop[0].id;
  const firstRec = getProblemById(firstId);

  const app = createApp({
    fetcher: async (url) => {
      if (url.endsWith("/semantic-search")) {
        return {
          results: [{ id: firstId, dense_score: 0.91, dense_rank: 1 }],
        };
      }
      if (url.endsWith("/rerank")) {
        return {
          results: [{ id: firstId, rerank_score: 5.42 }],
        };
      }
      if (url.endsWith("/generate")) {
        return {
          generation: {
            llm_configured: true,
            answer: "Recommended DP problem.",
            recommendations: [
              {
                problem_id: firstId,
                reason: "Matches dynamic programming.",
                concepts: ["DP"],
                url: firstRec.url,
              },
            ],
          },
        };
      }
      throw new Error(`Unexpected URL: ${url}`);
    },
  });

  const server = http.createServer(app);
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address();

  try {
    const res = await fetch(`http://127.0.0.1:${port}/search`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: "dynamic programming", debug: true }),
    });
    assert.equal(res.status, 200);
    const data = await res.json();
    assert.equal(data.mode, "hybrid_reranked");
    assert.equal(data.rerank_used, true);
    assert.equal(data.results[0].id, firstId);
    assert.equal(data.results[0].rerank_score, 5.42);
    assert.equal(data.generation.recommendations[0].problem_id, firstId);
    assert.ok(data.debug.latencies_ms.total >= 0);
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }
});
