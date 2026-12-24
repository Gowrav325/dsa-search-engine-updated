import fs from "fs/promises";
import path from "path";
import pkg from "natural";
import preprocess from "../utils/preprocess.js";

const { TfIdf } = pkg;

export class TfIdfRetriever {
  constructor() {
    this.problems = [];
    this.problemsById = new Map();
    this.tfidf = new TfIdf();
    this.docVectors = [];
    this.docMagnitudes = [];
    this.ready = false;
  }

  async load(problemsPath = path.resolve("data/processed/problems.json")) {
    const data = await fs.readFile(problemsPath, "utf-8");
    this.problems = JSON.parse(data);
    this.problemsById = new Map(this.problems.map((p) => [p.id, p]));

    this.tfidf = new TfIdf();
    this.problems.forEach((problem, idx) => {
      const text = preprocess(
        `${problem.title} ${problem.title} ${problem.description || ""}`
      );
      this.tfidf.addDocument(text, idx.toString());
    });

    this.docVectors = [];
    this.docMagnitudes = [];
    this.problems.forEach((_, idx) => {
      const vector = {};
      let sumSquares = 0;

      this.tfidf.listTerms(idx).forEach(({ term, tfidf: weight }) => {
        vector[term] = weight;
        sumSquares += weight * weight;
      });

      this.docVectors[idx] = vector;
      this.docMagnitudes[idx] = Math.sqrt(sumSquares);
    });

    this.ready = true;
  }

  search(rawQuery, topK = 30) {
    if (!this.ready) {
      throw new Error("TfIdfRetriever is not loaded. Call load() first.");
    }
    if (!rawQuery || typeof rawQuery !== "string" || topK <= 0) {
      return [];
    }

    const query = preprocess(rawQuery);
    const tokens = query.split(" ").filter(Boolean);
    if (tokens.length === 0) {
      return [];
    }

    const termFreq = {};
    tokens.forEach((t) => {
      termFreq[t] = (termFreq[t] || 0) + 1;
    });

    const queryVector = {};
    let sumSqQ = 0;
    const N = tokens.length;
    Object.entries(termFreq).forEach(([term, count]) => {
      const tf = count / N;
      const idf = this.tfidf.idf(term);
      const w = tf * idf;
      queryVector[term] = w;
      sumSqQ += w * w;
    });
    const queryMag = Math.sqrt(sumSqQ) || 1;

    const scores = this.problems.map((problem, idx) => {
      const docVec = this.docVectors[idx];
      const docMag = this.docMagnitudes[idx] || 1;
      let dot = 0;

      for (const [term, wq] of Object.entries(queryVector)) {
        if (docVec[term]) {
          dot += wq * docVec[term];
        }
      }

      const cosine = dot / (queryMag * docMag);
      return { id: problem.id, score: cosine };
    });

    return scores
      .filter((s) => s.score > 0)
      .sort((a, b) => b.score - a.score || a.id.localeCompare(b.id))
      .slice(0, topK)
      .map((item, index) => ({
        id: item.id,
        tfidf_score: item.score,
        tfidf_rank: index + 1,
      }));
  }
}

const defaultRetriever = new TfIdfRetriever();

export async function initTfIdf(problemsPath) {
  await defaultRetriever.load(problemsPath);
  return defaultRetriever;
}

export function tfidf_search(query, top_k = 30) {
  return defaultRetriever.search(query, top_k);
}

export function getProblemById(id) {
  return defaultRetriever.problemsById.get(id) || null;
}

export function getAllProblems() {
  return defaultRetriever.problems;
}
