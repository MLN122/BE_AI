"""Document ingestion pipeline: load → chunk → embed → store in ChromaDB."""
import hashlib
import json
from pathlib import Path
from typing import List, Dict, Generator

import chromadb
from .config import (
    DATA_DIR,
    CHROMA_DIR,
    COLLECTION_NAME,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)

CHUNKS_DIR = DATA_DIR.parent / "chunks"

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".rst"}


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def _load_pdf(path: Path) -> str:
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)


def _load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def load_document(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _load_pdf(path)
    elif suffix in (".txt", ".md", ".rst"):
        return _load_text(path)
    return ""


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

_SEPARATORS = [
    "\n\n\n",   # triple blank line (major section break)
    "\n\n",     # blank line (paragraph / section break)
    "\n# ",     # markdown H1
    "\n## ",    # markdown H2
    "\n### ",   # markdown H3
    "\n#### ",  # markdown H4
    "\n- ",     # markdown / plain-text bullet
    "\n* ",     # alternate bullet
    "\n",       # single newline
    ". ",       # sentence boundary
    " ",        # word boundary
    "",         # character fallback
]


def _split_by(text: str, separator: str) -> List[str]:
    if separator == "":
        return list(text)
    return text.split(separator)


def _recursive_chunks(
    text: str,
    chunk_size: int,
    overlap: int,
    separators: List[str],
) -> List[str]:
    """Recursively split text using the first separator that produces pieces
    small enough, then merge small pieces back up to chunk_size with overlap."""
    sep = separators[0]
    remaining_seps = separators[1:]

    splits = [s for s in _split_by(text, sep) if s.strip()]

    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    for split in splits:
        split_len = len(split)

        # If a single split exceeds chunk_size, recurse with the next separator
        if split_len > chunk_size and remaining_seps:
            if current:
                merged = (sep if sep != "" else "").join(current).strip()
                if len(merged) > 50:
                    chunks.append(merged)
                current, current_len = [], 0
            chunks.extend(_recursive_chunks(split, chunk_size, overlap, remaining_seps))
            continue

        join_len = len(sep) if sep and current else 0
        if current_len + join_len + split_len > chunk_size and current:
            merged = (sep if sep != "" else "").join(current).strip()
            if len(merged) > 50:
                chunks.append(merged)
            # Carry over tail for overlap
            tail_len = 0
            tail: List[str] = []
            for piece in reversed(current):
                tail_len += len(piece) + (len(sep) if sep else 0)
                if tail_len >= overlap:
                    break
                tail.insert(0, piece)
            current, current_len = tail, sum(len(p) for p in tail)

        current.append(split)
        current_len += join_len + split_len

    if current:
        merged = (sep if sep != "" else "").join(current).strip()
        if len(merged) > 50:
            chunks.append(merged)

    return chunks


def iter_chunks(
    text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> Generator[str, None, None]:
    for chunk in _recursive_chunks(text.strip(), chunk_size, overlap, _SEPARATORS):
        yield chunk


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    return list(iter_chunks(text, chunk_size, overlap))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _chunk_id(source: str, idx: int, text: str) -> str:
    payload = f"{source}::{idx}::{text[:80]}"
    return hashlib.md5(payload.encode()).hexdigest()


def _get_collection(client: chromadb.PersistentClient) -> chromadb.Collection:
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def _iter_all_metadatas(collection: chromadb.Collection, page_size: int = 500) -> Generator[Dict, None, None]:
    """Paginate through all metadatas to avoid SQLite variable-limit errors."""
    offset = 0
    while True:
        batch = collection.get(include=["metadatas"], limit=page_size, offset=offset)
        metas = batch.get("metadatas") or []
        for m in metas:
            yield m
        if len(metas) < page_size:
            break
        offset += page_size


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def chunk_documents(force: bool = False) -> int:
    """Chunk all documents in DATA_DIR and save to CHUNKS_DIR as JSON.

    Returns:
        Number of documents chunked.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

    doc_paths = [
        p for p in DATA_DIR.glob("**/*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    chunked = 0
    for doc_path in doc_paths:
        out_path = CHUNKS_DIR / (doc_path.stem + ".json")
        if out_path.exists() and not force:
            continue

        text = load_document(doc_path)
        if not text.strip():
            continue

        chunks = [
            {"chunk_idx": i, "text": c, "source": doc_path.name, "doc_path": str(doc_path)}
            for i, c in enumerate(iter_chunks(text))
        ]
        out_path.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
        chunked += 1

    return chunked


def _flush_batch(
    model,
    collection: chromadb.Collection,
    batch_chunks: List[str],
    batch_meta: List[Dict],
) -> int:
    if not batch_chunks:
        return 0
    emb = model.encode(batch_chunks, show_progress_bar=False).tolist()
    collection.add(
        ids=[_chunk_id(m["source"], m["chunk_idx"], c) for m, c in zip(batch_meta, batch_chunks)],
        embeddings=emb,
        documents=batch_chunks,
        metadatas=batch_meta,
    )
    return len(batch_chunks)


def ingest_documents(force: bool = False) -> int:
    """Chunk (if needed), embed, and store documents in ChromaDB.

    Args:
        force: Re-chunk and re-index every document even if already present.

    Returns:
        Number of new chunks added.
    """
    chunk_documents(force=force)

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = _get_collection(client)

    already_indexed: set[str] = set()
    if not force:
        for meta in _iter_all_metadatas(collection):
            already_indexed.add(meta.get("source", ""))

    chunk_files = list(CHUNKS_DIR.glob("*.json")) if CHUNKS_DIR.exists() else []
    if not chunk_files:
        return 0

    from .retrieval import _resources
    model, _ = _resources()

    BATCH_SIZE = 32
    total_added = 0

    for chunk_file in chunk_files:
        records: List[Dict] = json.loads(chunk_file.read_text(encoding="utf-8"))
        if not records:
            continue

        source = records[0]["source"]
        if source in already_indexed and not force:
            continue

        # Purge all existing chunks for this source before re-adding so that
        # stale entries from previous runs with different chunk text don't accumulate.
        if force:
            existing = collection.get(where={"source": source}, include=[])
            if existing.get("ids"):
                collection.delete(ids=existing["ids"])

        batch_chunks: List[str] = []
        batch_meta: List[Dict] = []

        for record in records:
            batch_chunks.append(record["text"])
            batch_meta.append({
                "source": record["source"],
                "chunk_idx": record["chunk_idx"],
                "doc_path": record["doc_path"],
            })
            if len(batch_chunks) >= BATCH_SIZE:
                total_added += _flush_batch(model, collection, batch_chunks, batch_meta)
                batch_chunks, batch_meta = [], []

        total_added += _flush_batch(model, collection, batch_chunks, batch_meta)

    return total_added


def list_indexed_sources() -> List[str]:
    """Return a sorted list of source filenames currently in the index."""
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = _get_collection(client)
    sources = {m.get("source", "") for m in _iter_all_metadatas(collection)}
    return sorted(sources)


def delete_source(filename: str) -> int:
    """Remove all chunks belonging to *filename* from the index."""
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = _get_collection(client)
    results = collection.get(where={"source": filename}, include=["metadatas"])
    ids = results.get("ids") or []
    if ids:
        collection.delete(ids=ids)
    return len(ids)
