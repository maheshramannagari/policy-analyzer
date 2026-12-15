"""Local Sentence Transformers embeddings and persistent ChromaDB vector store.

Optimized for 8 GB RAM Windows 11 machines:
- Lazy-loads and caches `all-MiniLM-L6-v2` (~90 MB model footprint, CPU-friendly).
- Persists embeddings on disk in `storage/vector_db/` via `chromadb.PersistentClient`
  so indexed knowledge survives backend restarts with zero re-indexing.
- Stage 4 Version-Aware Indexing:
  - Stores `version_id` and `is_active` (bool) metadata on every chunk.
  - Preserves archived version chunks for HR historical audit while excluding
    archived and pending-approval versions from normal employee retrieval.
"""

from __future__ import annotations

from typing import Any

from backend.config.settings import settings
from backend.pdf_processing.extractor import PolicyChunk

COLLECTION_NAME = "policymind_company_policies"

_embedding_model_cache: dict[str, Any] = {}
_chroma_client_cache: Any = None


def _get_embedding_model(model_name: str | None = None) -> Any:
    """Load and cache the local SentenceTransformer model once per process."""
    resolved_name = model_name or settings.EMBEDDING_MODEL
    if resolved_name in _embedding_model_cache:
        return _embedding_model_cache[resolved_name]

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "sentence-transformers is not installed. Run `pip install -r requirements.txt`."
        ) from exc

    model = SentenceTransformer(resolved_name, device="cpu")
    _embedding_model_cache[resolved_name] = model
    return model


def _get_collection() -> Any:
    """Return the persistent ChromaDB collection stored under storage/vector_db/."""
    global _chroma_client_cache
    try:
        import chromadb
    except ImportError as exc:
        raise RuntimeError(
            "chromadb is not installed. Run `pip install -r requirements.txt`."
        ) from exc

    settings.CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)
    if _chroma_client_cache is None:
        _chroma_client_cache = chromadb.PersistentClient(
            path=str(settings.CHROMA_PERSIST_DIR)
        )
    return _chroma_client_cache.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def generate_embeddings(texts: list[str], model_name: str | None = None) -> list[list[float]]:
    """Generate normalized dense vector embeddings locally using Sentence Transformers."""
    if not texts:
        return []
    model = _get_embedding_model(model_name)
    vectors = model.encode(
        texts,
        batch_size=16,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    return vectors.tolist()


def upsert_policy_chunks(
    policy_id: int,
    policy_code: str,
    policy_title: str,
    category: str,
    department: str,
    version: str,
    chunks: list[PolicyChunk],
    embeddings: list[list[float]],
    version_id: int | None = None,
    is_active: bool = True,
) -> list[str]:
    """Store chunk text, metadata, and embeddings persistently in ChromaDB.

    When `version_id` is provided, only prior vectors for that specific version are
    replaced—preserving all historical versions for HR review without mixing versions.
    """
    collection = _get_collection()

    if version_id is not None:
        delete_policy_version_chunks(version_id)
    else:
        delete_policy_chunks(policy_id)

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []

    for chunk in chunks:
        if version_id is not None:
            vec_id = f"policy_{policy_id}_ver_{version_id}_chunk_{chunk.chunk_index}"
        else:
            vec_id = f"policy_{policy_id}_v{version}_chunk_{chunk.chunk_index}"
        ids.append(vec_id)
        documents.append(chunk.content)
        metadatas.append(
            {
                "policy_id": int(policy_id),
                "version_id": int(version_id) if version_id is not None else 0,
                "is_active": bool(is_active),
                "policy_code": policy_code,
                "policy_title": policy_title,
                "category": category,
                "department": department,
                "version": version,
                "page_number": int(chunk.page_number),
                "section_heading": chunk.section_heading,
                "chunk_index": int(chunk.chunk_index),
            }
        )

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )
    return ids


def set_active_policy_version_vectors(policy_id: int, active_version_id: int) -> None:
    """Mark only `active_version_id` chunks as `is_active=True` for a given policy."""
    try:
        collection = _get_collection()
        existing = collection.get(
            where={"policy_id": int(policy_id)},
            include=["metadatas"],
        )
        ids = existing.get("ids") or []
        metas = existing.get("metadatas") or []
        if not ids:
            return
        updated_metas: list[dict[str, Any]] = []
        for meta in metas:
            m = dict(meta or {})
            m["is_active"] = int(m.get("version_id", -1)) == int(active_version_id)
            updated_metas.append(m)
        collection.update(ids=ids, metadatas=updated_metas)
    except Exception:
        pass


def delete_policy_version_chunks(version_id: int) -> None:
    """Remove persisted ChromaDB vectors for a single policy version."""
    try:
        collection = _get_collection()
        collection.delete(where={"version_id": int(version_id)})
    except Exception:
        pass


def delete_policy_chunks(policy_id: int) -> None:
    """Remove all persisted ChromaDB vectors associated with a policy."""
    try:
        collection = _get_collection()
        collection.delete(where={"policy_id": int(policy_id)})
    except Exception:
        pass


def check_embedding_model_health(model_name: str | None = None, load_if_missing: bool = False) -> dict[str, Any]:
    """Inspect local Sentence Transformers embedding model status without breaking on offline errors."""
    resolved_name = model_name or settings.EMBEDDING_MODEL
    if resolved_name in _embedding_model_cache:
        return {
            "status": "ready",
            "model": resolved_name,
            "loaded_in_memory": True,
            "device": "cpu",
            "detail": f"Embedding model '{resolved_name}' is loaded and cached in memory.",
        }
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        return {
            "status": "unavailable",
            "model": resolved_name,
            "loaded_in_memory": False,
            "device": "cpu",
            "error_code": "EMBEDDING_PACKAGE_MISSING",
            "detail": "sentence-transformers is not installed. Run `pip install -r requirements.txt`.",
        }

    if not load_if_missing:
        return {
            "status": "standby",
            "model": resolved_name,
            "loaded_in_memory": False,
            "device": "cpu",
            "detail": f"Embedding model '{resolved_name}' is configured (lazy-loaded on first query/index to save RAM).",
        }

    try:
        _get_embedding_model(resolved_name)
        return {
            "status": "ready",
            "model": resolved_name,
            "loaded_in_memory": True,
            "device": "cpu",
            "detail": f"Embedding model '{resolved_name}' loaded successfully.",
        }
    except Exception as exc:
        return {
            "status": "error",
            "model": resolved_name,
            "loaded_in_memory": False,
            "device": "cpu",
            "error_code": "EMBEDDING_MODEL_LOAD_FAILED",
            "detail": f"Failed to load or download embedding model '{resolved_name}': {exc}",
        }


def check_vector_store_health() -> dict[str, Any]:
    """Verify persistent ChromaDB connectivity and persisted chunk count."""
    try:
        collection = _get_collection()
        total_vectors = int(collection.count())
        active_result = collection.get(where={"is_active": True}, include=[])
        active_vectors = len(active_result.get("ids") or [])
        return {
            "status": "ready",
            "engine": "ChromaDB PersistentClient",
            "collection": COLLECTION_NAME,
            "persist_dir": "storage/vector_db",
            "total_vectors": total_vectors,
            "active_vectors": active_vectors,
            "archived_or_draft_vectors": max(0, total_vectors - active_vectors),
            "detail": f"ChromaDB operational with {active_vectors} active vectors ({total_vectors} total).",
        }
    except Exception as exc:
        return {
            "status": "error",
            "engine": "ChromaDB PersistentClient",
            "collection": COLLECTION_NAME,
            "persist_dir": "storage/vector_db",
            "total_vectors": 0,
            "active_vectors": 0,
            "archived_or_draft_vectors": 0,
            "error_code": "CHROMADB_UNAVAILABLE",
            "detail": f"ChromaDB connection failure: {exc}",
        }


def query_policy_chunks(
    query_text: str,
    top_k: int = 5,
    model_name: str | None = None,
    active_only: bool = True,
    allowed_version_ids: list[int] | None = None,
    policy_id: int | None = None,
) -> list[dict[str, Any]]:
    """Semantic similarity search over indexed company policies.

    Pre-filters strictly inside ChromaDB using `allowed_version_ids` and `is_active`
    before any chunk is ever returned or passed to Ollama.
    """
    collection = _get_collection()
    total = int(collection.count())
    if total == 0:
        return []

    if allowed_version_ids is not None and len(allowed_version_ids) == 0:
        return []

    try:
        query_vec = generate_embeddings([query_text], model_name=model_name)[0]
    except Exception as exc:
        raise RuntimeError(f"EMBEDDING_MODEL_LOAD_FAILED: {exc}") from exc

    filters: list[dict[str, Any]] = []
    if active_only:
        filters.append({"is_active": True})
    if policy_id is not None:
        filters.append({"policy_id": int(policy_id)})
    if allowed_version_ids is not None:
        clean_ids = [int(v) for v in allowed_version_ids]
        if len(clean_ids) == 1:
            filters.append({"version_id": clean_ids[0]})
        else:
            filters.append({"version_id": {"$in": clean_ids}})

    where_clause: dict[str, Any] | None = None
    if len(filters) == 1:
        where_clause = filters[0]
    elif len(filters) > 1:
        where_clause = {"$and": filters}

    query_kwargs: dict[str, Any] = {
        "query_embeddings": [query_vec],
        "n_results": min(max(1, top_k), total),
        "include": ["documents", "metadatas", "distances"],
    }
    if where_clause is not None:
        query_kwargs["where"] = where_clause

    try:
        results = collection.query(**query_kwargs)
    except Exception:
        # ChromaDB raises if n_results exceeds the filtered subset count; retry with safe count
        subset = collection.get(where=where_clause, include=[]) if where_clause else collection.get(include=[])
        subset_count = len(subset.get("ids") or [])
        if subset_count == 0:
            return []
        query_kwargs["n_results"] = min(max(1, top_k), subset_count)
        results = collection.query(**query_kwargs)

    hits: list[dict[str, Any]] = []
    docs = (results.get("documents") or [[]])[0]
    metas = (results.get("metadatas") or [[]])[0]
    dists = (results.get("distances") or [[]])[0]
    for doc, meta, dist in zip(docs, metas, dists):
        similarity = max(0.0, min(1.0, 1.0 - float(dist)))
        hits.append(
            {
                "content": doc,
                "metadata": meta or {},
                "distance": float(dist),
                "semantic_score": round(similarity, 4),
            }
        )
    return hits
