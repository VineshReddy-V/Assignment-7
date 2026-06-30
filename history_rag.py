"""Standalone RAG engine for the world-history localhost app.

This module is a narrower, UI-facing RAG path over ``sandbox/world_history``:
parse the local text corpus, build a separate FAISS index, retrieve chunks, and
answer with citations.  The cognitive agent keeps its Memory/Perception/Decision/
Action loop unchanged — this is a parallel RAG path with its own index.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Callable

from gateway import LLM, embed as gateway_embed, ensure_gateway
from vector_index import VectorIndex

PROJECT_ROOT = Path(__file__).resolve().parent
CORPUS_DIR = PROJECT_ROOT / "sandbox" / "world_history"
STORE_DIR = PROJECT_ROOT / "state" / "history_rag"
CHUNKS_PATH = STORE_DIR / "chunks.json"
MANIFEST_PATH = STORE_DIR / "manifest.json"
QUERIES_PATH = PROJECT_ROOT / "rag_queries.json"

DEFAULT_CHUNK_WORDS = 320
DEFAULT_OVERLAP_WORDS = 60

Embedder = Callable[[str, str], list[float]]
AnswerGenerator = Callable[[str, list["RetrievedChunk"]], str]


# ── data classes ────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class HistoryDocument:
    path: str
    title: str
    text: str

    def label(self) -> str:
        return self.title


@dataclass(frozen=True)
class IndexedChunk:
    id: str
    source_path: str
    title: str
    chunk_index: int
    total_chunks: int
    text: str


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: IndexedChunk
    similarity: float


@dataclass
class IndexStats:
    documents: int
    chunks: int
    built_at: str


@dataclass
class AnswerResult:
    query: str
    answer: str
    sources: list[dict]
    used_index: bool


# ── corpus parsing ──────────────────────────────────────────────────────────

def _parse_corpus(corpus_dir: Path | None = None) -> list[HistoryDocument]:
    d = corpus_dir or CORPUS_DIR
    docs: list[HistoryDocument] = []
    if not d.exists():
        return docs
    for f in sorted(d.glob("*.txt")):
        text = f.read_text(encoding="utf-8").strip()
        if not text:
            continue
        first_line = text.split("\n", 1)[0].strip()
        title = first_line if first_line else f.stem.replace("_", " ").title()
        docs.append(HistoryDocument(path=f.name, title=title, text=text))
    return docs


# ── chunking ────────────────────────────────────────────────────────────────

def _chunk_text(
    text: str, size: int = DEFAULT_CHUNK_WORDS, overlap: int = DEFAULT_OVERLAP_WORDS
) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks: list[str] = []
    stride = max(1, size - overlap)
    i = 0
    while i < len(words):
        chunks.append(" ".join(words[i : i + size]))
        if i + size >= len(words):
            break
        i += stride
    return chunks


def _chunk_id(source_path: str, chunk_index: int, text: str) -> str:
    raw = f"{source_path}:{chunk_index}:{text[:64]}"
    return hashlib.sha256(raw.encode()).hexdigest()[:12]


# ── embedding helpers ───────────────────────────────────────────────────────

def _default_embed(text: str, task_type: str) -> list[float]:
    resp = gateway_embed(text, task_type=task_type)
    return list(resp["embedding"])


# ── index management ───────────────────────────────────────────────────────

def _load_chunks() -> list[IndexedChunk]:
    if not CHUNKS_PATH.exists():
        return []
    raw = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    return [
        IndexedChunk(
            id=c["id"],
            source_path=c["source_path"],
            title=c["title"],
            chunk_index=c["chunk_index"],
            total_chunks=c["total_chunks"],
            text=c["text"],
        )
        for c in raw
    ]


def _save_chunks(chunks: list[IndexedChunk]) -> None:
    STORE_DIR.mkdir(parents=True, exist_ok=True)
    data = [asdict(c) for c in chunks]
    CHUNKS_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _load_manifest() -> dict | None:
    if not MANIFEST_PATH.exists():
        return None
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def _save_manifest(stats: IndexStats) -> None:
    STORE_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(asdict(stats), indent=2), encoding="utf-8")


def build_index(
    chunk_size: int = DEFAULT_CHUNK_WORDS,
    overlap: int = DEFAULT_OVERLAP_WORDS,
    embedder: Embedder | None = None,
) -> IndexStats:
    """Parse corpus, chunk, embed, and build a FAISS index."""
    ensure_gateway()
    embed_fn = embedder or _default_embed
    docs = _parse_corpus()
    if not docs:
        raise RuntimeError(f"No .txt files found in {CORPUS_DIR}. Run generate_corpus.py first.")

    # Clear old index
    idx = VectorIndex(STORE_DIR)
    idx.clear()
    all_chunks: list[IndexedChunk] = []

    for doc in docs:
        raw_chunks = _chunk_text(doc.text, size=chunk_size, overlap=overlap)
        for ci, chunk_text in enumerate(raw_chunks):
            cid = _chunk_id(doc.path, ci, chunk_text)
            ic = IndexedChunk(
                id=cid,
                source_path=doc.path,
                title=doc.title,
                chunk_index=ci,
                total_chunks=len(raw_chunks),
                text=chunk_text,
            )
            all_chunks.append(ic)
            vec = embed_fn(chunk_text, "retrieval_document")
            idx.add(cid, vec)
        print(f"  indexed {doc.path}: {len(raw_chunks)} chunks")

    idx.persist()
    _save_chunks(all_chunks)
    stats = IndexStats(
        documents=len(docs),
        chunks=len(all_chunks),
        built_at=datetime.now(UTC).isoformat(),
    )
    _save_manifest(stats)
    print(f"Index built: {stats.documents} docs, {stats.chunks} chunks")
    return stats


def get_status() -> dict:
    """Return current index stats for the API."""
    manifest = _load_manifest()
    chunks = _load_chunks()
    idx = VectorIndex(STORE_DIR)
    return {
        "corpus_dir": str(CORPUS_DIR),
        "documents": manifest["documents"] if manifest else 0,
        "chunks": len(chunks),
        "faiss_vectors": idx.size,
        "built_at": manifest["built_at"] if manifest else None,
        "index_exists": idx.size > 0,
    }


# ── retrieval ───────────────────────────────────────────────────────────────

SEARCH_MIN_SCORE = 0.45


def search(
    query: str,
    top_k: int = 5,
    embedder: Embedder | None = None,
) -> list[RetrievedChunk]:
    """Embed query, search FAISS, return ranked chunks above threshold."""
    embed_fn = embedder or _default_embed
    idx = VectorIndex(STORE_DIR)
    if idx.size == 0:
        return []

    qvec = embed_fn(query, "retrieval_query")
    hits = idx.search(qvec, k=top_k * 2)
    if not hits:
        return []

    chunks_by_id = {c.id: c for c in _load_chunks()}
    results: list[RetrievedChunk] = []
    for cid, score in hits:
        if score < SEARCH_MIN_SCORE:
            continue
        chunk = chunks_by_id.get(cid)
        if chunk is None:
            continue
        results.append(RetrievedChunk(chunk=chunk, similarity=score))
        if len(results) >= top_k:
            break
    return results


# ── answer generation ───────────────────────────────────────────────────────

def _default_answer_generator(query: str, chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "I could not find any relevant information in the knowledge base for that question."

    context_parts: list[str] = []
    for i, rc in enumerate(chunks):
        context_parts.append(
            f"--- Source {i+1}: {rc.chunk.title} ({rc.chunk.source_path}, "
            f"chunk {rc.chunk.chunk_index + 1}/{rc.chunk.total_chunks}, "
            f"similarity: {rc.similarity:.3f}) ---\n{rc.chunk.text}"
        )
    context = "\n\n".join(context_parts)

    prompt = (
        "You are a world-history expert assistant. Answer the question ONLY "
        "using the provided context passages. Cite sources by name when possible. "
        "If the context does not contain enough information to answer, say so.\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {query}\n\n"
        "ANSWER:"
    )

    reply = LLM().chat(
        prompt=prompt,
        auto_route="decision",
        temperature=0,
        max_tokens=1024,
    )
    return (reply.get("text") or "").strip()


def answer_question(
    query: str,
    use_index: bool = True,
    top_k: int = 5,
    answer_fn: AnswerGenerator | None = None,
) -> AnswerResult:
    """Full RAG pipeline: search -> augment -> generate."""
    ensure_gateway()
    gen = answer_fn or _default_answer_generator

    if not use_index:
        answer = gen(query, [])
        return AnswerResult(
            query=query,
            answer=answer,
            sources=[],
            used_index=False,
        )

    retrieved = search(query, top_k=top_k)
    answer = gen(query, retrieved)
    sources = [
        {
            "source_path": rc.chunk.source_path,
            "title": rc.chunk.title,
            "chunk_index": rc.chunk.chunk_index,
            "total_chunks": rc.chunk.total_chunks,
            "similarity": round(rc.similarity, 4),
            "preview": rc.chunk.text[:300],
        }
        for rc in retrieved
    ]
    return AnswerResult(
        query=query,
        answer=answer,
        sources=sources,
        used_index=True,
    )


# ── evaluation helper ──────────────────────────────────────────────────────

def run_evaluation() -> list[dict]:
    """Run all queries from rag_queries.json and return results."""
    if not QUERIES_PATH.exists():
        print("No rag_queries.json found.")
        return []
    queries = json.loads(QUERIES_PATH.read_text(encoding="utf-8")).get("queries", [])
    results: list[dict] = []
    for q in queries:
        print(f"\n{'─'*60}")
        print(f"Query [{q['id']}]: {q['query']}")

        # Without index
        no_idx = answer_question(q["query"], use_index=False)
        print(f"  WITHOUT INDEX: {no_idx.answer[:120]}...")

        # With index
        with_idx = answer_question(q["query"], use_index=True)
        print(f"  WITH INDEX:    {with_idx.answer[:120]}...")
        print(f"  Sources: {[s['source_path'] for s in with_idx.sources]}")

        results.append({
            "id": q["id"],
            "query": q["query"],
            "semantic_recall": q.get("semantic_recall", False),
            "without_index": no_idx.answer,
            "with_index": with_idx.answer,
            "sources_found": [s["source_path"] for s in with_idx.sources],
            "expected_sources": q.get("expected_sources", []),
        })
    return results


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--eval":
        build_index()
        run_evaluation()
    elif len(sys.argv) > 1 and sys.argv[1] == "--build":
        build_index()
    else:
        print("Usage:")
        print("  python history_rag.py --build   Build the FAISS index")
        print("  python history_rag.py --eval    Build index + run evaluation queries")
