"""Central Stage 5 RAG Intelligence Service for PolicyMind AI.

Coordinates:
- Local Sentence Transformers embeddings (`all-MiniLM-L6-v2`)
- Persistent ChromaDB vector store (`storage/vector_db/`)
- SQLite policy/version/access metadata & conversation memory
- Local Ollama inference (`qwen2.5:1.5b` configurable)
- Strict grounding, prompt-injection defense, and verified source citations
"""

from __future__ import annotations

import logging
import re
from typing import Any

from backend.ai_engine.memory import (
    append_conversation_turn,
    contextualize_followup_question,
    create_or_get_conversation,
)
from backend.ai_engine.ollama_client import (
    OllamaEngineError,
    check_ollama_health,
    generate_ollama_chat,
)
from backend.ai_engine.prompts import (
    FALLBACK_KB_NOT_READY,
    FALLBACK_NO_INFO,
    build_rag_messages,
    build_verified_citations,
    extract_text_from_unknown,
    format_grounded_response,
    is_fallback_answer,
    sanitize_policy_excerpt,
)
from backend.ai_engine.retriever import (
    _POLICY_SYNONYMS,
    extract_query_terms,
    retrieve_authorized_policy_chunks,
    retrieve_hr_historical_chunks,
)

logger = logging.getLogger("policymind.rag")
_INLINE_HEADING_RE = re.compile(r"^(\d{1,2}\.\s+[A-Z][^\n]{2,90})$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_QUANTITY_Q_RE = re.compile(
    r"\b(how many|number of|limit|maximum|minimum|duration|long|hours|days|amount|allowance|entitlement)\b",
    re.IGNORECASE,
)
_PROCEDURE_Q_RE = re.compile(
    r"\b(procedure|process|how to|how do|apply|application|request|steps|submit|notify|report)\b",
    re.IGNORECASE,
)
_PROCEDURE_S_RE = re.compile(
    r"\b(request|requested|apply|approval|notify|submit|report|system|advance|manager|follow|steps?)\b",
    re.IGNORECASE,
)
from backend.auth.security import iso_utc, utc_now
from backend.config.settings import settings
from backend.database.connection import db_session
from backend.vector_store.chroma_store import (
    check_embedding_model_health,
    check_vector_store_health,
)


def _get_runtime_ai_settings() -> dict[str, str]:
    """Read configurable local AI model settings from SQLite with env fallbacks."""
    with db_session() as conn:
        rows = conn.execute(
            "SELECT setting_key, setting_value FROM organization_settings WHERE setting_key IN ('ollama_model', 'embedding_model', 'citation_mode')"
        ).fetchall()
    mapping = {r["setting_key"]: str(r["setting_value"]).strip() for r in rows if r["setting_value"]}
    return {
        "ollama_model": mapping.get("ollama_model") or settings.OLLAMA_MODEL,
        "embedding_model": mapping.get("embedding_model") or settings.EMBEDDING_MODEL,
        "citation_mode": mapping.get("citation_mode") or "strict",
    }


def _strip_internal_fields_for_employee(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return clean employee-facing policy excerpts without exposing internal vector DB details."""
    sanitized: list[dict[str, Any]] = []
    for c in chunks:
        sanitized.append(
            {
                "policy_title": c["policy_title"],
                "policy_code": c["policy_code"],
                "category": c["category"],
                "version": c["version"],
                "page_number": c["page_number"],
                "section_heading": c["section_heading"],
                "excerpt": c["content"],
                "relevance_score": c["relevance_score"],
            }
        )
    return sanitized


def _record_employee_question(
    user: dict[str, Any],
    question: str,
    answer: str,
    grounded: bool,
    citations: list[dict[str, Any]],
) -> None:
    """Log every AI policy query to SQLite `employee_questions` for HR analytics & review."""
    now_iso = iso_utc(utc_now())
    category = citations[0]["policy_title"] if citations else "General"
    source_ref = (
        "; ".join(c["reference"] for c in citations[:2])
        if citations
        else "No matching approved policy"
    )
    status = "answered" if grounded else "unanswered"
    actor_label = str(user.get("login_name") or user.get("full_name") or user.get("company_id") or "Employee")

    with db_session() as conn:
        conn.execute(
            """
            INSERT INTO employee_questions (
                user_id, employee_company_id, question_text, category,
                answer_text, answer_status, answered_by_source, asked_at, answered_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user.get("id"),
                actor_label,
                question[:1000],
                category[:120],
                answer[:4000],
                status,
                source_ref[:300],
                now_iso,
                now_iso if grounded else None,
            ),
        )


def get_ai_engine_health(include_diagnostics: bool = False) -> dict[str, Any]:
    """Return local AI engine health across Ollama, Embeddings, ChromaDB, and SQLite."""
    cfg = _get_runtime_ai_settings()
    ollama = check_ollama_health(model_name=cfg["ollama_model"])
    embeddings = check_embedding_model_health(model_name=cfg["embedding_model"], load_if_missing=False)
    vector_store = check_vector_store_health()

    with db_session() as conn:
        stats = conn.execute(
            """
            SELECT
                COUNT(1) AS total_policies,
                COALESCE(SUM(CASE WHEN status = 'active' AND is_indexed = 1 THEN 1 ELSE 0 END), 0) AS active_indexed_policies,
                COALESCE(SUM(CASE WHEN processing_status = 'failed' THEN 1 ELSE 0 END), 0) AS failed_policies
            FROM policies
            """
        ).fetchone()
        active_chunks = conn.execute(
            "SELECT COUNT(1) AS cnt FROM policy_chunks WHERE is_active_version = 1"
        ).fetchone()

    active_docs = int(stats["active_indexed_policies"] or 0)
    ollama_ready = ollama["status"] == "ready"
    vector_ready = vector_store["status"] == "ready"
    emb_ready = embeddings["status"] in {"ready", "standby"}

    if ollama_ready and vector_ready and emb_ready and active_docs > 0:
        overall = "operational"
        summary = "Local RAG AI engine is fully operational."
    elif not ollama_ready:
        overall = "degraded"
        summary = ollama["detail"]
    elif not vector_ready:
        overall = "error"
        summary = vector_store["detail"]
    elif active_docs == 0:
        overall = "standby"
        summary = "AI engine is ready, awaiting HR to upload and approve policy PDFs."
    else:
        overall = "degraded"
        summary = embeddings["detail"]

    if not include_diagnostics:
        # Sanitized view for employees — zero internal paths or vector DB internals
        return {
            "status": overall,
            "summary": summary,
            "llm_ready": ollama_ready,
            "knowledge_base_ready": vector_ready and active_docs > 0,
            "active_policies_available": active_docs,
        }

    return {
        "status": overall,
        "summary": summary,
        "local_only": True,
        "paid_apis_enabled": False,
        "ollama": ollama,
        "embeddings": embeddings,
        "vector_store": vector_store,
        "sqlite_knowledge_base": {
            "total_policies": int(stats["total_policies"] or 0),
            "active_indexed_policies": active_docs,
            "failed_policies": int(stats["failed_policies"] or 0),
            "active_indexed_chunks": int(active_chunks["cnt"] or 0),
        },
        "ram_optimization": {
            "target_profile": "Windows 11 (8 GB RAM)",
            "configured_model": cfg["ollama_model"],
            "embedding_model": cfg["embedding_model"],
            "num_ctx": settings.OLLAMA_NUM_CTX,
            "max_output_tokens": settings.OLLAMA_MAX_TOKENS,
            "keep_alive": settings.OLLAMA_KEEP_ALIVE,
        },
    }


def get_knowledge_base_status() -> dict[str, Any]:
    """Detailed knowledge base status for HR/Admin."""
    cfg = _get_runtime_ai_settings()
    vector_store = check_vector_store_health()
    with db_session() as conn:
        pol_row = conn.execute(
            """
            SELECT
                COUNT(1) AS total_policies,
                COALESCE(SUM(CASE WHEN status = 'active' THEN 1 ELSE 0 END), 0) AS active_policies,
                COALESCE(SUM(CASE WHEN is_indexed = 1 THEN 1 ELSE 0 END), 0) AS indexed_policies,
                COALESCE(SUM(CASE WHEN processing_status = 'failed' THEN 1 ELSE 0 END), 0) AS failed_policies,
                COALESCE(SUM(CASE WHEN processing_status IN ('uploaded', 'processing', 'extracting_text', 'generating_embeddings', 'indexing') THEN 1 ELSE 0 END), 0) AS processing_policies
            FROM policies
            """
        ).fetchone()
        ver_row = conn.execute(
            """
            SELECT
                COUNT(1) AS total_versions,
                COALESCE(SUM(CASE WHEN status = 'active' AND approval_status = 'approved' THEN 1 ELSE 0 END), 0) AS active_approved_versions,
                COALESCE(SUM(CASE WHEN status = 'archived' THEN 1 ELSE 0 END), 0) AS archived_versions,
                COALESCE(SUM(CASE WHEN approval_status = 'pending_approval' THEN 1 ELSE 0 END), 0) AS pending_approval_versions,
                COALESCE(SUM(CASE WHEN processing_status = 'failed' THEN 1 ELSE 0 END), 0) AS failed_versions
            FROM policy_versions
            """
        ).fetchone()
        chunk_row = conn.execute(
            """
            SELECT
                COUNT(1) AS total_chunks,
                COALESCE(SUM(CASE WHEN is_active_version = 1 THEN 1 ELSE 0 END), 0) AS active_chunks
            FROM policy_chunks
            """
        ).fetchone()
        last_run = conn.execute(
            "SELECT status, detail, completed_at, started_at FROM indexing_runs ORDER BY id DESC LIMIT 1"
        ).fetchone()

    return {
        "policies": dict(pol_row),
        "versions": dict(ver_row),
        "chunks": dict(chunk_row),
        "vector_store": vector_store,
        "models": cfg,
        "latest_indexing_run": dict(last_run) if last_run else None,
        "persistent_storage": {
            "sqlite_db": "storage/database/policymind.db",
            "vector_db": "storage/vector_db",
            "pdf_archive": "storage/uploads/policies",
        },
    }


def get_document_indexing_status(policy_id: int | None = None) -> dict[str, Any]:
    """Return indexing status across all policies or for one specific policy (HR/Admin)."""
    sql = """
        SELECT
            p.id AS policy_id,
            p.policy_code,
            p.title,
            p.current_version,
            p.status,
            p.is_indexed,
            p.page_count,
            p.chunk_count,
            p.processing_status,
            p.processing_progress,
            p.processing_error,
            p.indexed_at,
            p.file_hash,
            (SELECT COUNT(1) FROM policy_versions pv WHERE pv.policy_id = p.id) AS version_count,
            (SELECT COUNT(1) FROM policy_versions pv WHERE pv.policy_id = p.id AND pv.approval_status = 'pending_approval') AS pending_versions
        FROM policies p
    """
    params: list[Any] = []
    if policy_id is not None:
        sql += " WHERE p.id = ?"
        params.append(int(policy_id))
    sql += " ORDER BY p.updated_at DESC, p.id DESC"

    with db_session() as conn:
        rows = conn.execute(sql, params).fetchall()
    return {"documents": [dict(r) for r in rows]}


def search_employee_policies(
    user: dict[str, Any],
    query: str,
    top_k: int = 5,
    policy_id: int | None = None,
) -> dict[str, Any]:
    """Authorized active-only policy search for employees and HR."""
    result = retrieve_authorized_policy_chunks(
        user=user,
        query_text=query,
        top_k=top_k,
        policy_id=policy_id,
    )
    return {
        "query": query,
        "active_only": True,
        "results_count": len(result["chunks"]),
        "results": _strip_internal_fields_for_employee(result["chunks"]),
    }


def retrieve_policy_sources(
    user: dict[str, Any],
    query: str,
    top_k: int = 4,
    policy_id: int | None = None,
) -> dict[str, Any]:
    """Return verified source citations for a policy query without running LLM generation."""
    result = retrieve_authorized_policy_chunks(
        user=user,
        query_text=query,
        top_k=top_k,
        policy_id=policy_id,
    )
    citations = build_verified_citations(result["chunks"], max_citations=top_k)
    return {
        "query": query,
        "active_only": True,
        "sources_count": len(citations),
        "sources": citations,
    }


def synthesize_extractive_answer_from_chunks(
    question: str,
    chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Strictly-grounded extractive RAG synthesis over retrieved PDF chunks when Ollama is offline."""
    query_terms = list(dict.fromkeys(extract_query_terms(question)))
    asks_quantity = bool(_QUANTITY_Q_RE.search(question))
    asks_procedure = bool(_PROCEDURE_Q_RE.search(question))

    candidates: list[dict[str, Any]] = []
    seen_sentences: set[str] = set()
    order_counter = 0

    for chunk in chunks:
        safe_chunk = sanitize_policy_excerpt(str(chunk.get("content") or ""))
        current_heading = str(chunk.get("section_heading") or "General").strip() or "General"
        section_blocks: list[tuple[str, str]] = []
        buf: list[str] = []

        def flush() -> None:
            joined = " ".join(buf).strip()
            joined = re.sub(r"\s+", " ", joined)
            if joined:
                section_blocks.append((current_heading, joined))
            buf.clear()

        for raw_line in safe_chunk.splitlines():
            line = raw_line.strip()
            if not line:
                flush()
                continue
            if _INLINE_HEADING_RE.match(line):
                flush()
                current_heading = line
                continue
            if re.match(r"^(POLICYMIND AI\s*\||Sample RAG test question|Document control:)", line, re.IGNORECASE):
                flush()
                continue
            buf.append(line)
        flush()

        for heading, block_text in section_blocks:
            sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(block_text) if len(s.strip()) >= 25]
            for sentence in sentences:
                if (
                    sentence[0].islower()
                    or not sentence.endswith((".", "!"))
                    or sentence.endswith("?")
                    or "expected retrieval topic" in sentence.lower()
                ):
                    continue
                norm_key = re.sub(r"\s+", " ", sentence.lower())
                if norm_key in seen_sentences:
                    continue
                seen_sentences.add(norm_key)

                sent_tokens = set(re.findall(r"[a-z0-9]+", norm_key))
                heading_low = heading.lower()
                direct_hits = 0
                synonym_hits = 0
                heading_hits = 0

                for term in query_terms:
                    singular = term[:-1] if term.endswith("s") and len(term) > 4 else term
                    syns = _POLICY_SYNONYMS.get(term) or _POLICY_SYNONYMS.get(singular) or ()
                    if term in heading_low or singular in heading_low:
                        heading_hits += 1
                    if term in sent_tokens or singular in sent_tokens or term in norm_key or (len(singular) >= 4 and singular in norm_key):
                        direct_hits += 1
                    elif any(s in sent_tokens or s in norm_key for s in syns):
                        synonym_hits += 1

                if direct_hits == 0 and synonym_hits == 0 and heading_hits == 0:
                    continue

                denom = max(1, len(query_terms))
                score = (direct_hits / denom) * 0.6 + (synonym_hits / denom) * 0.25 + (heading_hits / denom) * 0.15
                score += float(chunk.get("relevance_score") or 0.0) * 0.2
                if asks_quantity and re.search(r"\b\d+\b", sentence):
                    score += 0.28
                if asks_procedure and _PROCEDURE_S_RE.search(sentence):
                    score += 0.24
                if re.match(r"^(Leave, attendance|Device, account|Harassment, discrimination|Travel and expenses|Safety hazard)", sentence, re.IGNORECASE):
                    score -= 0.18

                candidates.append(
                    {
                        "text": sentence,
                        "score": score,
                        "direct_hits": direct_hits,
                        "chunk": chunk,
                        "section_heading": heading,
                        "order": order_counter,
                    }
                )
                order_counter += 1

    if not candidates:
        return {"answer": FALLBACK_NO_INFO, "citations": [], "grounded": False}

    candidates.sort(key=lambda c: (-c["score"], c["order"]))
    top_score = candidates[0]["score"]
    if top_score < 0.28:
        return {"answer": FALLBACK_NO_INFO, "citations": [], "grounded": False}

    best = candidates[0]
    chosen = [best]
    covered_terms: set[str] = set()

    def _record_covered(text: str) -> None:
        low = text.lower()
        for term in query_terms:
            singular = term[:-1] if term.endswith("s") and len(term) > 4 else term
            if term in low or (len(singular) >= 4 and singular in low):
                covered_terms.add(term)

    _record_covered(best["text"])
    remaining = list(candidates[1:])

    while len(chosen) < 3 and remaining:
        best_idx = -1
        best_effective = -1.0
        for idx, cand in enumerate(remaining):
            same_section = (
                cand["chunk"]["policy_id"] == best["chunk"]["policy_id"]
                and cand["chunk"]["page_number"] == best["chunk"]["page_number"]
                and cand["section_heading"] == best["section_heading"]
            )
            low = cand["text"].lower()
            new_hits = 0
            for term in query_terms:
                if term in covered_terms:
                    continue
                singular = term[:-1] if term.endswith("s") and len(term) > 4 else term
                if term in low or (len(singular) >= 4 and singular in low):
                    new_hits += 1
            qualifies = (
                (same_section and cand["score"] >= top_score * 0.52)
                or (cand["score"] >= top_score * 0.78 and cand["direct_hits"] >= 1)
                or (new_hits > 0 and cand["score"] >= top_score * 0.45)
            )
            if not qualifies:
                continue
            effective = cand["score"] + new_hits * 0.25
            if effective > best_effective:
                best_effective = effective
                best_idx = idx
        if best_idx == -1:
            break
        picked = remaining.pop(best_idx)
        chosen.append(picked)
        _record_covered(picked["text"])

    chosen.sort(key=lambda c: c["order"])
    answer = " ".join(c["text"] for c in chosen)

    used_chunks: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    matched_snippets: dict[int, str] = {}
    for item in chosen:
        key = f"{item['chunk']['policy_id']}:{item['chunk']['page_number']}:{item['section_heading']}"
        if key not in seen_keys:
            seen_keys.add(key)
            copy_chunk = dict(item["chunk"])
            copy_chunk["section_heading"] = item["section_heading"]
            used_chunks.append(copy_chunk)
            matched_snippets[int(copy_chunk.get("chunk_index") or 0)] = item["text"]

    citations = build_verified_citations(used_chunks, max_citations=3, matched_snippets=matched_snippets)
    return {"answer": answer, "citations": citations, "grounded": True}


def ask_policy_question(
    user: dict[str, Any],
    question: str,
    conversation_id: str | None = None,
    policy_id: int | None = None,
    top_k: int | None = None,
) -> dict[str, Any]:
    """Execute the full local RAG pipeline for an authenticated user.

    Returns standardized JSON with `success`, `answer`, and `sources` (plus `citations`).
    """
    clean_q = question.strip()
    cfg = _get_runtime_ai_settings()
    conv_id, history = create_or_get_conversation(
        user_id=int(user["id"]),
        conversation_id=conversation_id,
        first_question=clean_q,
    )
    rewritten_query, used_followup_context = contextualize_followup_question(clean_q, history)

    with db_session() as conn:
        active_kb_row = conn.execute(
            """
            SELECT COUNT(1) AS cnt
            FROM policies
            WHERE status = 'active'
              AND is_indexed = 1
              AND processing_status = 'ready'
              AND chunk_count > 0
            """
        ).fetchone()
    if not active_kb_row or int(active_kb_row["cnt"] or 0) == 0:
        append_conversation_turn(
            conversation_id=conv_id,
            user_id=int(user["id"]),
            question=clean_q,
            rewritten_query=rewritten_query,
            answer=FALLBACK_KB_NOT_READY,
            citations=[],
            grounded=False,
            model_used=None,
        )
        _record_employee_question(
            user=user,
            question=clean_q,
            answer=FALLBACK_KB_NOT_READY,
            grounded=False,
            citations=[],
        )
        return {
            "success": True,
            "conversation_id": conv_id,
            "question": clean_q,
            "rewritten_query": rewritten_query if used_followup_context else None,
            "used_followup_context": used_followup_context,
            "answer": FALLBACK_KB_NOT_READY,
            "formatted_response": FALLBACK_KB_NOT_READY,
            "grounded": False,
            "sources": [],
            "citations": [],
            "model_used": None,
            "active_only": True,
        }

    retrieval = retrieve_authorized_policy_chunks(
        user=user,
        query_text=rewritten_query,
        top_k=top_k or settings.RAG_TOP_K,
        policy_id=policy_id,
    )
    chunks = retrieval["chunks"]

    if not chunks:
        append_conversation_turn(
            conversation_id=conv_id,
            user_id=int(user["id"]),
            question=clean_q,
            rewritten_query=rewritten_query,
            answer=FALLBACK_NO_INFO,
            citations=[],
            grounded=False,
            model_used=None,
        )
        _record_employee_question(
            user=user,
            question=clean_q,
            answer=FALLBACK_NO_INFO,
            grounded=False,
            citations=[],
        )
        return {
            "success": True,
            "conversation_id": conv_id,
            "question": clean_q,
            "rewritten_query": rewritten_query if used_followup_context else None,
            "used_followup_context": used_followup_context,
            "answer": FALLBACK_NO_INFO,
            "formatted_response": FALLBACK_NO_INFO,
            "grounded": False,
            "sources": [],
            "citations": [],
            "model_used": None,
            "active_only": True,
        }

    messages = build_rag_messages(
        question=clean_q,
        retrieved_chunks=chunks,
        conversation_history=history,
        rewritten_query=rewritten_query if used_followup_context else None,
    )

    try:
        llm_result = generate_ollama_chat(
            messages=messages,
            model_name=cfg["ollama_model"],
        )
        raw_answer = extract_text_from_unknown(llm_result.get("content"))
        if not raw_answer or is_fallback_answer(raw_answer):
            final_answer = FALLBACK_NO_INFO
            citations: list[dict[str, Any]] = []
            grounded = False
        else:
            final_answer = raw_answer
            citations = build_verified_citations(chunks, max_citations=4)
            grounded = True
        model_used: str | None = str(llm_result.get("model") or cfg["ollama_model"])
    except OllamaEngineError as exc:
        logger.warning(
            "Local Ollama unavailable (%s: %s); falling back to grounded extractive RAG synthesis.",
            exc.code,
            exc.message,
        )
        extractive = synthesize_extractive_answer_from_chunks(clean_q, chunks)
        final_answer = extractive["answer"]
        citations = extractive["citations"]
        grounded = bool(extractive["grounded"])
        model_used = "local-extractive-rag" if grounded else None

    safe_answer = extract_text_from_unknown(final_answer) or FALLBACK_NO_INFO
    formatted = format_grounded_response(safe_answer, citations) if grounded else safe_answer

    append_conversation_turn(
        conversation_id=conv_id,
        user_id=int(user["id"]),
        question=clean_q,
        rewritten_query=rewritten_query,
        answer=safe_answer,
        citations=citations,
        grounded=grounded,
        model_used=model_used,
    )
    _record_employee_question(
        user=user,
        question=clean_q,
        answer=safe_answer,
        grounded=grounded,
        citations=citations,
    )

    return {
        "success": True,
        "conversation_id": conv_id,
        "question": clean_q,
        "rewritten_query": rewritten_query if used_followup_context else None,
        "used_followup_context": used_followup_context,
        "answer": safe_answer,
        "formatted_response": formatted,
        "grounded": grounded,
        "sources": citations,
        "citations": citations,
        "model_used": model_used,
        "active_only": True,
    }


def run_hr_historical_search(
    query: str,
    policy_id: int | None = None,
    version_id: int | None = None,
    include_archived: bool = True,
    top_k: int = 8,
) -> dict[str, Any]:
    """Authorized HR search across active and archived policy versions."""
    hits = retrieve_hr_historical_chunks(
        query_text=query,
        policy_id=policy_id,
        version_id=version_id,
        include_archived=include_archived,
        top_k=top_k,
    )
    return {
        "query": query,
        "include_archived": include_archived,
        "results_count": len(hits),
        "results": hits,
    }


def get_hr_ai_diagnostics() -> dict[str, Any]:
    """Comprehensive HR/Admin AI Engine & Knowledge Base diagnostics."""
    health = get_ai_engine_health(include_diagnostics=True)
    kb = get_knowledge_base_status()
    with db_session() as conn:
        failed_docs = conn.execute(
            """
            SELECT pv.id AS version_id, pv.policy_id, p.policy_code, p.title, pv.version,
                   pv.file_name, pv.processing_status, pv.processing_error, pv.created_at
            FROM policy_versions pv
            INNER JOIN policies p ON p.id = pv.policy_id
            WHERE pv.processing_status = 'failed'
            ORDER BY pv.id DESC
            LIMIT 20
            """
        ).fetchall()
        recent_runs = conn.execute(
            """
            SELECT id, policy_id, version_id, status, documents_indexed, chunks_indexed,
                   detail, started_at, completed_at
            FROM indexing_runs
            ORDER BY id DESC
            LIMIT 15
            """
        ).fetchall()
        qa_stats = conn.execute(
            """
            SELECT
                COUNT(1) AS total_questions,
                COALESCE(SUM(CASE WHEN answer_status = 'answered' THEN 1 ELSE 0 END), 0) AS answered,
                COALESCE(SUM(CASE WHEN answer_status = 'unanswered' THEN 1 ELSE 0 END), 0) AS unanswered
            FROM employee_questions
            """
        ).fetchone()

    alerts: list[dict[str, str]] = []
    if health["ollama"]["status"] != "ready":
        alerts.append(
            {
                "severity": "error",
                "code": str(health["ollama"].get("error_code") or "OLLAMA_UNAVAILABLE"),
                "title": "Local Ollama LLM Unavailable",
                "message": str(health["ollama"]["detail"]),
                "remediation": str(health["ollama"].get("remediation") or ""),
            }
        )
    if health["vector_store"]["status"] != "ready":
        alerts.append(
            {
                "severity": "error",
                "code": str(health["vector_store"].get("error_code") or "CHROMADB_UNAVAILABLE"),
                "title": "ChromaDB Vector Store Error",
                "message": str(health["vector_store"]["detail"]),
                "remediation": "Verify write permissions on storage/vector_db/ and reinstall chromadb if corrupted.",
            }
        )
    if health["embeddings"]["status"] in {"error", "unavailable"}:
        alerts.append(
            {
                "severity": "error",
                "code": str(health["embeddings"].get("error_code") or "EMBEDDING_ERROR"),
                "title": "Local Embedding Model Issue",
                "message": str(health["embeddings"]["detail"]),
                "remediation": "Run `pip install -r requirements.txt` and ensure initial model download completed.",
            }
        )
    if len(failed_docs) > 0:
        alerts.append(
            {
                "severity": "warning",
                "code": "FAILED_POLICY_DOCUMENTS",
                "title": f"{len(failed_docs)} Policy Document(s) Failed Indexing",
                "message": "Review empty, scanned-only, or corrupted PDFs in Policy Management / Version History and re-upload or retry.",
                "remediation": "Use searchable text-based PDFs (not image-only scans) and retry indexing.",
            }
        )

    return {
        "health": health,
        "knowledge_base": kb,
        "question_metrics": dict(qa_stats),
        "failed_documents": [dict(r) for r in failed_docs],
        "recent_indexing_runs": [dict(r) for r in recent_runs],
        "alerts": alerts,
    }
