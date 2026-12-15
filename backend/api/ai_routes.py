"""FastAPI endpoints for the PolicyMind AI Stage 5 RAG Intelligence Engine.

All endpoints enforce existing session authentication & role-based permissions:
- Employee + HR endpoints:
    GET  /api/ai/health
    POST /api/ai/search
    POST /api/ai/sources
    POST /api/ai/ask
    GET  /api/ai/conversations
    GET  /api/ai/conversations/{conversation_id}
    DELETE /api/ai/conversations/{conversation_id}
- HR/Admin-only endpoints:
    GET  /api/ai/knowledge-base/status
    GET  /api/ai/indexing-status
    GET  /api/ai/hr/diagnostics
    POST /api/ai/hr/historical-search
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

logger = logging.getLogger("policymind.ai_routes")

from backend.ai_engine.memory import (
    delete_user_conversation,
    get_conversation_detail,
    list_user_conversations,
)
from backend.ai_engine.ollama_client import OllamaEngineError
from backend.ai_engine.rag_service import (
    ask_policy_question,
    get_ai_engine_health,
    get_document_indexing_status,
    get_hr_ai_diagnostics,
    get_knowledge_base_status,
    retrieve_policy_sources,
    run_hr_historical_search,
    search_employee_policies,
)
from backend.auth.dependencies import get_current_user, require_role

router = APIRouter(prefix="/api/ai", tags=["ai-rag-engine"])


class PolicySearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=600)
    top_k: int = Field(default=5, ge=1, le=12)
    policy_id: int | None = Field(default=None, ge=1)


class PolicyAskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)
    conversation_id: str | None = Field(default=None, max_length=64)
    policy_id: int | None = Field(default=None, ge=1)
    top_k: int | None = Field(default=None, ge=1, le=10)


class HrHistoricalSearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=600)
    policy_id: int | None = Field(default=None, ge=1)
    version_id: int | None = Field(default=None, ge=1)
    include_archived: bool = Field(default=True)
    top_k: int = Field(default=8, ge=1, le=20)


@router.get("/health")
def ai_health(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    """Return AI engine health. Full vector/Ollama diagnostics are restricted to HR/Admin."""
    is_hr = str(user.get("role") or "") == "hr_admin"
    return get_ai_engine_health(include_diagnostics=is_hr)


@router.get("/knowledge-base/status")
def knowledge_base_status(
    _admin: dict[str, Any] = Depends(require_role("hr_admin")),
) -> dict[str, Any]:
    """HR/Admin knowledge base summary across SQLite and persistent ChromaDB."""
    return get_knowledge_base_status()


@router.get("/indexing-status")
def indexing_status(
    policy_id: int | None = Query(default=None, ge=1),
    _admin: dict[str, Any] = Depends(require_role("hr_admin")),
) -> dict[str, Any]:
    """HR/Admin document indexing status across all policies or one specific policy."""
    return get_document_indexing_status(policy_id=policy_id)


@router.post("/search")
def employee_policy_search(
    payload: PolicySearchRequest,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """Search active, approved, role-and-department-authorized policy excerpts."""
    try:
        return search_employee_policies(
            user=user,
            query=payload.query,
            top_k=payload.top_k,
            policy_id=payload.policy_id,
        )
    except RuntimeError as exc:
        msg = str(exc)
        if "EMBEDDING_MODEL_LOAD_FAILED" in msg or "chromadb" in msg.lower():
            raise HTTPException(
                status_code=503,
                detail={
                    "error_code": "RETRIEVAL_ENGINE_UNAVAILABLE",
                    "message": "Local embedding or vector store is currently unavailable. Please notify HR.",
                },
            ) from exc
        raise HTTPException(status_code=500, detail="Policy search failed.") from exc


@router.post("/sources")
def retrieve_sources(
    payload: PolicySearchRequest,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """Retrieve verified policy citations (title, version, page, section) for a query."""
    try:
        return retrieve_policy_sources(
            user=user,
            query=payload.query,
            top_k=payload.top_k,
            policy_id=payload.policy_id,
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail={
                "error_code": "RETRIEVAL_ENGINE_UNAVAILABLE",
                "message": "Unable to retrieve policy sources right now.",
            },
        ) from exc


@router.post("/ask")
def ask_ai_policy_assistant(
    payload: PolicyAskRequest,
    user: dict[str, Any] = Depends(get_current_user),
) -> Any:
    """Generate a strictly grounded policy answer with verified citations via local Ollama."""
    try:
        return ask_policy_question(
            user=user,
            question=payload.question,
            conversation_id=payload.conversation_id,
            policy_id=payload.policy_id,
            top_k=payload.top_k,
        )
    except OllamaEngineError as exc:
        logger.error("OllamaEngineError in /api/ai/ask (%s): %s", exc.code, exc.message)
        readable = exc.message or "The local AI engine is currently unavailable. Please try again later."
        return JSONResponse(
            status_code=503,
            content={
                "success": False,
                "answer": readable,
                "sources": [],
                "citations": [],
                "detail": readable,
            },
        )
    except Exception as exc:
        logger.exception("Unexpected error in /api/ai/ask: %s", exc)
        readable = "Unable to process your policy question right now. Please try again or contact HR."
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "answer": readable,
                "sources": [],
                "citations": [],
                "detail": readable,
            },
        )


@router.get("/conversations")
def list_conversations(
    limit: int = Query(default=20, ge=1, le=50),
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """List the authenticated user's own policy Q&A conversation threads."""
    return {"conversations": list_user_conversations(user_id=int(user["id"]), limit=limit)}


@router.get("/conversations/{conversation_id}")
def get_conversation(
    conversation_id: str,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """Fetch messages for a single conversation owned strictly by the authenticated user."""
    detail = get_conversation_detail(user_id=int(user["id"]), conversation_id=conversation_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    for msg in detail.get("messages") or []:
        if "sources" not in msg:
            msg["sources"] = msg.get("citations") or []
    detail["success"] = True
    return detail


@router.delete("/conversations/{conversation_id}")
def remove_conversation(
    conversation_id: str,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, str]:
    """Delete a conversation owned strictly by the authenticated user."""
    deleted = delete_user_conversation(user_id=int(user["id"]), conversation_id=conversation_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"message": "Conversation deleted."}


@router.get("/hr/diagnostics")
def hr_diagnostics(
    _admin: dict[str, Any] = Depends(require_role("hr_admin")),
) -> dict[str, Any]:
    """Full HR/Admin AI Engine & Knowledge Base diagnostics (Ollama, ChromaDB, Embeddings, Failed PDFs)."""
    return get_hr_ai_diagnostics()


@router.post("/hr/historical-search")
def hr_historical_policy_search(
    payload: HrHistoricalSearchRequest,
    _admin: dict[str, Any] = Depends(require_role("hr_admin")),
) -> dict[str, Any]:
    """HR-only authorized historical search across archived and active policy versions."""
    return run_hr_historical_search(
        query=payload.query,
        policy_id=payload.policy_id,
        version_id=payload.version_id,
        include_archived=payload.include_archived,
        top_k=payload.top_k,
    )
