import { initTfIdf, tfidf_search } from "../retrieval/tfidf.js";
import fs from "fs/promises";

async function main() {
  const queriesPath = process.argv[2] || "evaluation/queries.json";
  const topK = Number(process.argv[3] || 30);
  const queries = JSON.parse(await fs.readFile(queriesPath, "utf-8"));

  await initTfIdf();

  const output = {};
  for (const q of queries) {
    const t0 = performance.now();
    const results = tfidf_search(q.query, topK);
    const latencyMs = performance.now() - t0;
    output[q.id] = { results, latency_ms: latencyMs };
  }

  process.stdout.write(JSON.stringify(output));
}

main();
