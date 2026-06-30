# World History RAG — Session 7 Assignment

A localhost RAG application built over 30 world-history documents using the Session 7 four-layer cognitive architecture, FAISS vector search, and a modern dark-themed UI.

## Architecture

```
┌─────────────────┐    HTTP     ┌──────────────────────┐
│  Browser UI     │ ──────────> │  rag_app.py (stdlib)  │
│  index.html     │             │  /api/index  /api/query│
└─────────────────┘             └──────────┬───────────┘
                                           │ in-proc
                                           v
                                ┌──────────────────────┐
                                │  history_rag.py       │
                                │  build_index / search │
                                │  answer_question      │
                                └──────────┬───────────┘
                                           │
                       ┌───────────────────┼───────────────────┐
                       v                   v                   v
              ┌────────────────┐  ┌────────────────┐  ┌────────────────┐
              │ vector_index   │  │ gateway.py     │  │ llm_gatewayV7  │
              │ FAISS IndexFlat│  │ embed() / LLM  │  │ /v1/embed      │
              │ state/*.faiss  │  │                │  │ /v1/chat       │
              └────────────────┘  └────────────────┘  └────────────────┘
```

## Project Structure

| File | Description |
|---|---|
| `generate_corpus.py` | Creates 30 world-history .txt files in `sandbox/world_history/` |
| `history_rag.py` | Standalone RAG engine: chunk, embed, index, search, answer |
| `rag_app.py` | HTTP server serving the UI and API endpoints |
| `rag_queries.json` | 5 evaluation queries (2 semantic recall + 3 direct lookup) |
| `static/` | UI files (index.html, styles.css, app.js) |
| `agent7.py` | Base agent orchestrator (unchanged from Session 7) |
| `perception.py` | Goal decomposition (zero MCP tool names in SYSTEM) |
| `decision.py` | Tool selection / direct answer |
| `action.py` | MCP dispatch with artifact threshold |
| `memory.py` | FAISS vector + keyword fallback memory service |
| `vector_index.py` | FAISS IndexFlatIP wrapper |
| `mcp_server.py` | 11 MCP tools including index_document and search_knowledge |

## Setup & Run

```bash
# 1. Install dependencies
uv sync

# 2. Generate the corpus (30 documents)
uv run python generate_corpus.py

# 3. Start the LLM Gateway V7 in a separate terminal
cd ../Session7/llm_gatewayV7 && uv run main.py

# 4. Run the RAG app
uv run python rag_app.py
```

Open `http://127.0.0.1:8117`, click **Build Index**, then try the evaluation queries.

## Evaluation Queries

| # | Type | Query |
|---|---|---|
| 1 | **Semantic** | What devastating illness traveled along medieval commercial pathways and eliminated roughly one-third of Europeans? |
| 2 | **Semantic** | Which nomadic horseback warriors from the Asian steppes forged the largest connected territorial dominion in human history? |
| 3 | Direct | What year did the Berlin Wall fall, and what event triggered the opening of the border crossings? |
| 4 | Direct | Who invented the movable-type printing press in Europe and in which German city? |
| 5 | Direct | What was the exact date of the Apollo 11 Moon landing and who were the three astronauts? |

### Why the semantic queries work

- **Query 1** uses "devastating illness", "commercial pathways", "eliminated" — the document uses "bubonic plague", "Yersinia pestis", "merchant ships", "killing". Zero keyword overlap; only vector similarity retrieves it.
- **Query 2** uses "nomadic horseback warriors", "territorial dominion" — the document uses "Genghis Khan", "mounted archers", "contiguous land empire". Again zero keyword overlap.

## Grep Test

```bash
grep -iE "web_search|fetch_url|get_time|currency_convert|read_file|list_dir|create_file|update_file|edit_file|index_document|search_knowledge" perception.py
```

Returns zero matches inside the SYSTEM prompt — Perception speaks in intents, not tool names.
