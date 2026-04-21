"""Vector retrieval: embed a query and return the most relevant document chunks."""
import logging
from typing import List, Dict, Optional

import chromadb
from sentence_transformers import SentenceTransformer

logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)

from .config import CHROMA_DIR, EMBEDDING_MODEL, EMBEDDING_MODEL_DIR, EMBEDDING_DEVICE, COLLECTION_NAME, TOP_K_RESULTS

# Module-level singletons — initialised once on first call
_model: Optional[SentenceTransformer] = None
_client: Optional[chromadb.PersistentClient] = None
_collection: Optional[chromadb.Collection] = None


def _resources():
    global _model, _client, _collection
    if _model is None:
        if EMBEDDING_MODEL_DIR.exists():
            _model = SentenceTransformer(str(EMBEDDING_MODEL_DIR), device=EMBEDDING_DEVICE)
        else:
            _model = SentenceTransformer(EMBEDDING_MODEL, device=EMBEDDING_DEVICE)
            EMBEDDING_MODEL_DIR.mkdir(parents=True, exist_ok=True)
            _model.save(str(EMBEDDING_MODEL_DIR))
    if _client is None:
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _collection = _client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return _model, _collection


def retrieve(query: str, top_k: int = TOP_K_RESULTS) -> List[Dict]:
    """Return the *top_k* most relevant chunks for *query*.

    Each item in the returned list is a dict with keys:
        text   – the chunk content
        source – filename the chunk came from
        score  – cosine similarity in [0, 1]
    """
    model, collection = _resources()

    if collection.count() == 0:
        return []

    query_vec = model.encode([query]).tolist()
    results = collection.query(
        query_embeddings=query_vec,
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    chunks: List[Dict] = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append(
            {
                "text": doc,
                "source": meta.get("source", "unknown"),
                "score": round(1.0 - dist, 4),  # distance → similarity
            }
        )

    # Sort by descending similarity (ChromaDB already does this, but be explicit)
    chunks.sort(key=lambda c: c["score"], reverse=True)
    return chunks
