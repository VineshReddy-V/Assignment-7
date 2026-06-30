// ── Evaluation queries (loaded inline, also in rag_queries.json) ──────────
const EVAL_QUERIES = [
  {
    id: "semantic-plague-trade-routes",
    query: "What devastating illness traveled along medieval commercial pathways and eliminated roughly one-third of Europeans?",
    semantic_recall: true,
  },
  {
    id: "semantic-nomadic-horseback-empire",
    query: "Which nomadic horseback warriors from the Asian steppes forged the largest connected territorial dominion in human history?",
    semantic_recall: true,
  },
  {
    id: "direct-berlin-wall-fall",
    query: "What year did the Berlin Wall fall, and what event triggered the opening of the border crossings?",
    semantic_recall: false,
  },
  {
    id: "direct-printing-press-inventor",
    query: "Who invented the movable-type printing press in Europe and in which German city?",
    semantic_recall: false,
  },
  {
    id: "direct-moon-landing-date",
    query: "What was the exact date of the Apollo 11 Moon landing and who were the three astronauts on the mission?",
    semantic_recall: false,
  },
];

// ── Init ──────────────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  refreshStatus();
  renderPresets();

  document.getElementById("queryInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      askQuestion();
    }
  });
});

// ── Status ────────────────────────────────────────────────────────────────
async function refreshStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    const el = document.getElementById("indexStatus");
    if (data.index_exists) {
      el.textContent = "Ready";
      el.className = "status-value ready";
    } else {
      el.textContent = "Not Built";
      el.className = "status-value empty";
    }
    document.getElementById("docCount").textContent = data.documents || "-";
    document.getElementById("chunkCount").textContent = data.chunks || "-";
    document.getElementById("builtAt").textContent = data.built_at
      ? new Date(data.built_at).toLocaleString()
      : "-";
  } catch {
    document.getElementById("indexStatus").textContent = "Error";
  }
}

// ── Build Index ───────────────────────────────────────────────────────────
async function buildIndex() {
  const btn = document.getElementById("buildBtn");
  btn.disabled = true;
  btn.textContent = "Building...";
  try {
    const res = await fetch("/api/index", { method: "POST" });
    const data = await res.json();
    if (data.ok) {
      btn.textContent = "Rebuild Index";
      refreshStatus();
    } else {
      alert("Error: " + (data.error || "unknown"));
      btn.textContent = "Build Index";
    }
  } catch (err) {
    alert("Request failed: " + err.message);
    btn.textContent = "Build Index";
  } finally {
    btn.disabled = false;
  }
}

// ── Presets ────────────────────────────────────────────────────────────────
function renderPresets() {
  const grid = document.getElementById("presetsGrid");
  grid.innerHTML = "";
  EVAL_QUERIES.forEach((q) => {
    const card = document.createElement("div");
    card.className = "preset-card";
    card.onclick = () => {
      document.getElementById("queryInput").value = q.query;
      document.getElementById("useIndex").checked = true;
      askQuestion();
    };
    const badgeClass = q.semantic_recall ? "semantic" : "direct";
    const badgeText = q.semantic_recall ? "Semantic" : "Direct";
    card.innerHTML = `
      <span class="preset-badge ${badgeClass}">${badgeText}</span>
      <span class="preset-text">${q.query}</span>
    `;
    grid.appendChild(card);
  });
}

// ── Ask ───────────────────────────────────────────────────────────────────
async function askQuestion() {
  const query = document.getElementById("queryInput").value.trim();
  if (!query) return;

  const useIndex = document.getElementById("useIndex").checked;
  const loading = document.getElementById("loading");
  const answerSection = document.getElementById("answerSection");
  const askBtn = document.getElementById("askBtn");

  askBtn.disabled = true;
  loading.style.display = "block";
  answerSection.style.display = "none";

  try {
    const res = await fetch("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, use_index: useIndex }),
    });
    const data = await res.json();

    if (data.error) {
      alert("Error: " + data.error);
      return;
    }

    renderAnswer(data);
  } catch (err) {
    alert("Request failed: " + err.message);
  } finally {
    loading.style.display = "none";
    askBtn.disabled = false;
  }
}

// ── Render Answer ─────────────────────────────────────────────────────────
function renderAnswer(data) {
  const section = document.getElementById("answerSection");
  const meta = document.getElementById("answerMeta");
  const text = document.getElementById("answerText");
  const sourcesList = document.getElementById("sourcesList");

  // Meta tags
  const indexTag = data.used_index
    ? '<span class="meta-tag with-index">&#x2705; Using Index</span>'
    : '<span class="meta-tag no-index">&#x26A0; No Index</span>';
  const sourceCount = data.sources ? data.sources.length : 0;
  meta.innerHTML = `${indexTag} <span class="meta-tag">${sourceCount} source${sourceCount !== 1 ? "s" : ""} retrieved</span>`;

  // Answer text
  text.textContent = data.answer;

  // Sources
  sourcesList.innerHTML = "";
  if (data.sources && data.sources.length > 0) {
    const heading = document.createElement("h3");
    heading.className = "section-subtitle";
    heading.textContent = "Retrieved Sources";
    sourcesList.appendChild(heading);

    data.sources.forEach((src, i) => {
      const card = document.createElement("div");
      card.className = "source-card";
      card.innerHTML = `
        <div class="source-header">
          <span class="source-title">${src.title || src.source_path}</span>
          <span class="source-score">${(src.similarity * 100).toFixed(1)}%</span>
        </div>
        <div class="source-file">${src.source_path} &mdash; chunk ${src.chunk_index + 1}/${src.total_chunks}</div>
        <div class="source-preview">${escapeHtml(src.preview)}</div>
      `;
      sourcesList.appendChild(card);
    });
  }

  section.style.display = "block";
  section.scrollIntoView({ behavior: "smooth", block: "start" });
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}
