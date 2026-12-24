#!/usr/bin/env python3
"""System A (RAG) ingestion pipeline: Markdown chunking + ChromaDB + BM25 index.

Usage:
  python -m rag_pipeline.ingest                      # baseline index (raw_docs/)
  python -m rag_pipeline.ingest --collection updated # freshness index (raw_docs + updated_docs)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from rag_pipeline.text_utils import chunk_markdown_document, tokenize_for_bm25

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DOCS_DIR = ROOT_DIR / "data" / "raw_docs"
UPDATED_DOCS_DIR = ROOT_DIR / "data" / "updated_docs"
NOISE_DOCS_DIR = ROOT_DIR / "data" / "noise_docs"
DEFAULT_DB_DIR = os.getenv("CHROMA_DB_DIR", str(ROOT_DIR / "chroma_db"))
DEFAULT_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

COLLECTION_NAMES = {
    "baseline": "heliosgrid_baseline",
    "updated": "heliosgrid_updated",
    "noisy": "heliosgrid_noisy",
}


def load_corpus_files(collection: str = "baseline") -> list[tuple[str, str]]:
    """Return sorted `(rel_path, markdown_text)` pairs for `baseline`, `updated`, or `noisy`."""
    if collection not in COLLECTION_NAMES:
        raise ValueError(f"Unknown collection {collection!r}; choose 'baseline', 'updated', or 'noisy'.")

    docs: dict[str, str] = {}
    for md_path in sorted(RAW_DOCS_DIR.rglob("*.md")):
        rel = md_path.relative_to(RAW_DOCS_DIR).as_posix()
        docs[rel] = md_path.read_text(encoding="utf-8")

    if collection == "updated" and UPDATED_DOCS_DIR.exists():
        for md_path in sorted(UPDATED_DOCS_DIR.rglob("*.md")):
            rel = md_path.relative_to(UPDATED_DOCS_DIR).as_posix()
            docs[rel] = md_path.read_text(encoding="utf-8")

    if collection == "noisy" and NOISE_DOCS_DIR.exists():
        for md_path in sorted(NOISE_DOCS_DIR.rglob("*.md")):
            rel = f"noise/{md_path.relative_to(NOISE_DOCS_DIR).as_posix()}"
            docs[rel] = md_path.read_text(encoding="utf-8")

    return sorted(docs.items(), key=lambda kv: kv[0])


def bm25_index_path(db_dir: str | Path, collection: str) -> Path:
    return Path(db_dir) / f"bm25_{collection}.json"


def _get_embedding_function(model_name: str):
    """Build ChromaDB embedding function using sentence-transformers."""
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

    return SentenceTransformerEmbeddingFunction(model_name=model_name)


def build_index(
    collection: str = "baseline",
    db_dir: str | Path = DEFAULT_DB_DIR,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Chunk docs and build BOTH ChromaDB vector store and BM25 lexical index."""
    import chromadb

    start = time.perf_counter()
    db_path = Path(db_dir)
    db_path.mkdir(parents=True, exist_ok=True)

    files = load_corpus_files(collection=collection)
    all_chunks: list[dict[str, Any]] = []
    for rel_path, content in files:
        all_chunks.extend(
            chunk_markdown_document(
                raw_text=content,
                rel_path=rel_path,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )

    chroma_name = COLLECTION_NAMES[collection]
    client = chromadb.PersistentClient(path=str(db_path))

    # Recreate cleanly so ingestion is idempotent with zero stale chunks
    existing = [c.name for c in client.list_collections()]
    if chroma_name in existing:
        client.delete_collection(name=chroma_name)

    embed_fn = _get_embedding_function(embedding_model)
    chroma_col = client.create_collection(
        name=chroma_name,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine", "embedding_model": embedding_model},
    )

    for i in range(0, len(all_chunks), batch_size):
        batch = all_chunks[i : i + batch_size]
        chroma_col.add(
            ids=[c["chunk_id"] for c in batch],
            documents=[c["text"] for c in batch],
            metadatas=[
                {
                    "doc_id": c["doc_id"],
                    "title": c["title"],
                    "source_path": c["source_path"],
                    "category": c["category"],
                    "owner_team": c["owner_team"],
                    "last_updated": c["last_updated"],
                    "status": c["status"],
                    "related_docs": c["related_docs"],
                    "section": c["section"],
                }
                for c in batch
            ],
        )

    # Save transparent JSON BM25 corpus (fast rebuild, no unsafe pickle)
    bm25_payload = {
        "collection": collection,
        "embedding_model": embedding_model,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "chunks": [
            {
                **c,
                "tokens": tokenize_for_bm25(c["text"]),
            }
            for c in all_chunks
        ],
    }
    bm25_path = bm25_index_path(db_path, collection)
    bm25_path.write_text(json.dumps(bm25_payload, ensure_ascii=False), encoding="utf-8")

    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
    return {
        "collection": collection,
        "chroma_collection": chroma_name,
        "doc_count": len(files),
        "chunk_count": len(all_chunks),
        "db_dir": str(db_path),
        "bm25_path": str(bm25_path),
        "embedding_model": embedding_model,
        "elapsed_ms": elapsed_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ChromaDB + BM25 hybrid index for HeliosGrid Wiki.")
    parser.add_argument(
        "--collection",
        choices=["baseline", "updated", "noisy", "both"],
        default="both",
        help="Which corpus view to index (default: both).",
    )
    parser.add_argument("--db-dir", default=DEFAULT_DB_DIR, help="Directory for ChromaDB & BM25 JSON files.")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL, help="SentenceTransformer model name.")
    parser.add_argument("--chunk-size", type=int, default=900, help="Max chunk size in characters.")
    parser.add_argument("--chunk-overlap", type=int, default=150, help="Overlap size in characters.")
    args = parser.parse_args()

    targets = ["baseline", "updated"] if args.collection == "both" else [args.collection]
    for target in targets:
        stats = build_index(
            collection=target,
            db_dir=args.db_dir,
            embedding_model=args.embedding_model,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        )
        print(
            f"[RAG Ingest] collection={stats['collection']} "
            f"docs={stats['doc_count']} chunks={stats['chunk_count']} "
            f"model={stats['embedding_model']} elapsed={stats['elapsed_ms']:.0f}ms "
            f"bm25={stats['bm25_path']}"
        )


if __name__ == "__main__":
    main()
