const form = document.getElementById("search-form");
const input = document.getElementById("query-input");
const searchBtn = document.getElementById("search-btn");
const rerankToggle = document.getElementById("rerank-toggle");
const debugToggle = document.getElementById("debug-toggle");
const spinner = document.getElementById("spinner");
const statusBanner = document.getElementById("status-banner");
const aiSection = document.getElementById("ai-section");
const aiContent = document.getElementById("ai-content");
const resultsSection = document.getElementById("results-section");
const resultsDiv = document.getElementById("results");
const modeBadge = document.getElementById("retrieval-mode-badge");
const debugSection = document.getElementById("debug-section");
const debugContent = document.getElementById("debug-content");

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function formatScore(val) {
  return typeof val === "number" && Number.isFinite(val) ? val.toFixed(4) : "—";
}

function renderGeneration(generation, resultsById) {
  if (!generation) {
    aiSection.classList.add("hidden");
    return;
  }

  aiSection.classList.remove("hidden");
  const answerHtml = `<p class="ai-answer">${escapeHtml(generation.answer || "")}</p>`;

  const recs = Array.isArray(generation.recommendations) ? generation.recommendations : [];
  let recsHtml = "";
  if (recs.length > 0) {
    recsHtml = `
      <ol class="ai-recs">
        ${recs
          .map((rec) => {
            const matched = resultsById.get(rec.problem_id);
            const title = matched ? matched.title : rec.problem_id;
            const concepts = Array.isArray(rec.concepts) && rec.concepts.length > 0
              ? `<div class="concept-chips">${rec.concepts
                  .map((c) => `<span class="chip">${escapeHtml(c)}</span>`)
                  .join("")}</div>`
              : "";
            return `
              <li class="ai-rec-item">
                <a href="${escapeHtml(rec.url)}" target="_blank" rel="noopener noreferrer" class="rec-link">
                  ${escapeHtml(title)}
                </a>
                <p class="rec-reason">${escapeHtml(rec.reason || "")}</p>
                ${concepts}
              </li>
            `;
          })
          .join("")}
      </ol>
    `;
  }

  aiContent.innerHTML = answerHtml + recsHtml;
}

function renderResults(results, mode, showDebug) {
  resultsSection.classList.remove("hidden");
  const modeLabels = {
    hybrid_reranked: "Hybrid RRF + Cross-Encoder",
    hybrid_rrf: "Hybrid RRF (TF-IDF + Dense)",
    tfidf_fallback: "TF-IDF Fallback",
  };
  modeBadge.textContent = modeLabels[mode] || mode || "";

  if (!results || results.length === 0) {
    resultsDiv.innerHTML = "<p>No matches found.</p>";
    return;
  }

  resultsDiv.innerHTML = results
    .map((r, i) => {
      const desc = (r.description || "").trim();
      const snippet = desc.length > 220 ? `${desc.slice(0, 220)}...` : desc;
      const logoName = (r.platform || "unknown").toLowerCase();

      const metaBadges = [];
      if (r.difficulty) {
        metaBadges.push(`<span class="chip">${escapeHtml(r.difficulty)}</span>`);
      }
      if (Array.isArray(r.tags)) {
        r.tags.forEach((t) => metaBadges.push(`<span class="chip">${escapeHtml(t)}</span>`));
      }

      const debugMetrics = showDebug
        ? `
          <div class="card-debug">
            <span>TF-IDF: ${r.tfidf_rank ? `#${r.tfidf_rank} (${formatScore(r.tfidf_score)})` : "—"}</span>
            <span>Dense: ${r.dense_rank ? `#${r.dense_rank} (${formatScore(r.dense_score)})` : "—"}</span>
            <span>RRF: ${formatScore(r.rrf_score)}</span>
            <span>Rerank: ${formatScore(r.rerank_score)}</span>
          </div>
        `
        : "";

      return `
        <div class="card${i === 0 ? " featured" : ""}">
          <div class="card-header">
            <img
              src="assets/logos/${escapeHtml(logoName)}.png"
              alt="${escapeHtml(r.platform)} logo"
              class="platform-logo"
            />
            <div class="card-title-wrap">
              <a href="${escapeHtml(r.url)}" target="_blank" rel="noopener noreferrer" class="card-title">
                [${escapeHtml(r.platform)}] ${escapeHtml(r.title)}
              </a>
              <div class="card-id">${escapeHtml(r.id)}</div>
            </div>
          </div>
          ${metaBadges.length ? `<div class="concept-chips">${metaBadges.join("")}</div>` : ""}
          ${snippet ? `<p class="card-desc">${escapeHtml(snippet)}</p>` : ""}
          ${debugMetrics}
        </div>
      `;
    })
    .join("");
}

function renderDebug(debug) {
  if (!debug) {
    debugSection.classList.add("hidden");
    debugContent.innerHTML = "";
    return;
  }
  debugSection.classList.remove("hidden");
  const lat = debug.latencies_ms || {};
  const counts = debug.counts || {};
  debugContent.innerHTML = `
    <div class="debug-grid">
      <div><strong>Latencies (ms):</strong> TF-IDF ${lat.tfidf ?? "—"} | Dense ${lat.dense ?? "—"} | RRF ${lat.rrf ?? "—"} | Rerank ${lat.rerank ?? "—"} | Gen ${lat.generation ?? "—"} | Total ${lat.total ?? "—"}</div>
      <div><strong>Candidate Counts:</strong> TF-IDF ${counts.tfidf ?? 0} | Dense ${counts.dense ?? 0} | Final ${counts.final ?? 0}</div>
    </div>
  `;
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();

  const query = input.value.trim();
  if (!query) return;

  resultsDiv.innerHTML = "";
  aiContent.innerHTML = "";
  debugContent.innerHTML = "";
  aiSection.classList.add("hidden");
  resultsSection.classList.add("hidden");
  debugSection.classList.add("hidden");
  statusBanner.classList.add("hidden");
  spinner.classList.remove("hidden");
  searchBtn.disabled = true;

  const showDebug = debugToggle.checked;

  try {
    const res = await fetch("/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        rerank: rerankToggle.checked,
        generate: true,
        debug: showDebug,
      }),
    });

    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.error || `Server error: ${res.status}`);
    }

    const data = await res.json();
    spinner.classList.add("hidden");
    searchBtn.disabled = false;

    if (data.warning) {
      statusBanner.textContent = data.warning;
      statusBanner.classList.remove("hidden");
    }

    const results = Array.isArray(data.results) ? data.results : [];
    const resultsById = new Map(results.map((r) => [r.id, r]));

    renderGeneration(data.generation, resultsById);
    renderResults(results, data.mode, showDebug);
    renderDebug(showDebug ? data.debug : null);
  } catch (err) {
    spinner.classList.add("hidden");
    searchBtn.disabled = false;
    console.error(err);
    statusBanner.textContent = `Search failed: ${err.message}`;
    statusBanner.classList.remove("hidden");
  }
});
