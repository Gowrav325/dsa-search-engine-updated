/**
 * Hybrid retrieval using Reciprocal Rank Fusion (RRF).
 * RRF(d) = SUM [1 / (k + rank(d))]
 */

export function reciprocalRankFusion(
  tfidfResults = [],
  denseResults = [],
  { k = 60, topK = 30 } = {}
) {
  const merged = new Map();

  for (const item of tfidfResults) {
    if (!item || !item.id || typeof item.tfidf_rank !== "number") continue;
    const existing = merged.get(item.id) || {
      id: item.id,
      rrf_score: 0,
      tfidf_rank: null,
      tfidf_score: null,
      dense_rank: null,
      dense_score: null,
    };

    // Keep best rank if duplicate candidate appears
    if (existing.tfidf_rank === null || item.tfidf_rank < existing.tfidf_rank) {
      if (existing.tfidf_rank !== null) {
        existing.rrf_score -= 1 / (k + existing.tfidf_rank);
      }
      existing.tfidf_rank = item.tfidf_rank;
      existing.tfidf_score = item.tfidf_score ?? null;
      existing.rrf_score += 1 / (k + item.tfidf_rank);
    }

    merged.set(item.id, existing);
  }

  for (const item of denseResults) {
    if (!item || !item.id || typeof item.dense_rank !== "number") continue;
    const existing = merged.get(item.id) || {
      id: item.id,
      rrf_score: 0,
      tfidf_rank: null,
      tfidf_score: null,
      dense_rank: null,
      dense_score: null,
    };

    if (existing.dense_rank === null || item.dense_rank < existing.dense_rank) {
      if (existing.dense_rank !== null) {
        existing.rrf_score -= 1 / (k + existing.dense_rank);
      }
      existing.dense_rank = item.dense_rank;
      existing.dense_score = item.dense_score ?? null;
      existing.rrf_score += 1 / (k + item.dense_rank);
    }

    merged.set(item.id, existing);
  }

  return Array.from(merged.values())
    .sort((a, b) => b.rrf_score - a.rrf_score || a.id.localeCompare(b.id))
    .slice(0, topK);
}
