"""HR / Admin Dashboard API routes for PolicyMind AI.

Every endpoint in this router enforces HR/Admin role-based access control
via `require_role("hr_admin")`. Employees are strictly blocked (403 Forbidden).
All statistics and activity data are queried directly from SQLite.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

from backend.auth.dependencies import require_role
from backend.auth.security import iso_utc, utc_now
from backend.config.settings import settings
from backend.database.connection import db_session

router = APIRouter(
    prefix="/api/hr",
    tags=["hr-dashboard"],
    dependencies=[Depends(require_role("hr_admin"))],
)


class UpdateSettingsPayload(BaseModel):
    organization_name: str = Field(..., min_length=2, max_length=100)
    ollama_model: str = Field(..., min_length=2, max_length=80)
    embedding_model: str = Field(..., min_length=2, max_length=80)
    citation_mode: str = Field(..., pattern="^(strict|balanced)$")
    session_timeout_hours: int = Field(..., ge=1, le=72)


class AnswerQuestionPayload(BaseModel):
    answer_text: str = Field(..., min_length=3, max_length=4000)


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "127.0.0.1"


def _build_date_labels(days: int) -> list[str]:
    today = utc_now().date()
    return [(today - timedelta(days=offset)).isoformat() for offset in range(days - 1, -1, -1)]


def _compute_analytics(conn: Any, days: int) -> dict[str, Any]:
    date_labels = _build_date_labels(days)
    cutoff_iso = f"{date_labels[0]}T00:00:00Z"

    q_rows = conn.execute(
        """
        SELECT substr(asked_at, 1, 10) AS day_key, COUNT(1) AS cnt
        FROM employee_questions
        WHERE asked_at >= ?
        GROUP BY day_key
        """,
        (cutoff_iso,),
    ).fetchall()
    q_map = {r["day_key"]: int(r["cnt"]) for r in q_rows}
    questions_over_time = [{"date": d, "count": q_map.get(d, 0)} for d in date_labels]

    cat_rows = conn.execute(
        """
        SELECT category, COUNT(1) AS cnt
        FROM employee_questions
        GROUP BY category
        ORDER BY cnt DESC, category ASC
        LIMIT 6
        """
    ).fetchall()
    top_categories = [{"category": r["category"], "count": int(r["cnt"])} for r in cat_rows]

    activity_labels = _build_date_labels(min(days, 14))
    act_cutoff = f"{activity_labels[0]}T00:00:00Z"
    auth_rows = conn.execute(
        """
        SELECT substr(created_at, 1, 10) AS day_key, COUNT(1) AS cnt
        FROM auth_audit_logs
        WHERE created_at >= ?
        GROUP BY day_key
        """,
        (act_cutoff,),
    ).fetchall()
    auth_map = {r["day_key"]: int(r["cnt"]) for r in auth_rows}
    employee_activity = [
        {"date": d, "events": auth_map.get(d, 0), "questions": q_map.get(d, 0)}
        for d in activity_labels
    ]

    return {
        "window_days": days,
        "questions_over_time": questions_over_time,
        "top_categories": top_categories,
        "employee_activity": employee_activity,
    }


def _compute_kb_status(conn: Any) -> dict[str, Any]:
    doc_stats = conn.execute(
        """
        SELECT
            COALESCE(SUM(CASE WHEN is_indexed = 1 THEN 1 ELSE 0 END), 0) AS indexed_documents,
            COALESCE(SUM(CASE WHEN is_indexed = 1 THEN chunk_count ELSE 0 END), 0) AS indexed_chunks,
            COUNT(1) AS total_documents
        FROM policies
        """
    ).fetchone()

    latest_run = conn.execute(
        """
        SELECT id, status, documents_indexed, chunks_indexed, detail, started_at, completed_at
        FROM indexing_runs
        ORDER BY id DESC
        LIMIT 1
        """
    ).fetchone()

    last_success = conn.execute(
        """
        SELECT completed_at
        FROM indexing_runs
        WHERE status = 'completed' AND completed_at IS NOT NULL
        ORDER BY id DESC
        LIMIT 1
        """
    ).fetchone()

    indexed_docs = int(doc_stats["indexed_documents"] or 0)
    indexed_chunks = int(doc_stats["indexed_chunks"] or 0)
    latest_status = latest_run["status"] if latest_run else "idle"

    if latest_status == "failed":
        ai_system_status = "Attention Needed"
    elif latest_status == "indexing":
        ai_system_status = "Indexing"
    elif indexed_docs > 0:
        ai_system_status = "Operational"
    else:
        ai_system_status = "Standby"

    return {
        "ai_system_status": ai_system_status,
        "indexed_documents": indexed_docs,
        "indexed_chunks": indexed_chunks,
        "total_documents": int(doc_stats["total_documents"] or 0),
        "latest_indexing_status": latest_status,
        "last_successful_indexing_at": last_success["completed_at"] if last_success else None,
        "ollama_model": settings.OLLAMA_MODEL,
        "embedding_model": settings.EMBEDDING_MODEL,
        "vector_store_path": "storage/vector_db",
        "upload_dir_path": "storage/uploads/policies",
    }


@router.get("/dashboard/overview")
def get_dashboard_overview(
    admin: dict[str, Any] = Depends(require_role("hr_admin")),
) -> dict[str, Any]:
    """Return live SQLite KPI metrics, recent updates, questions, KB status, and charts."""
    with db_session() as conn:
        policy_counts = conn.execute(
            """
            SELECT
                COUNT(1) AS total_policies,
                COALESCE(SUM(CASE WHEN status = 'active' THEN 1 ELSE 0 END), 0) AS active_policies,
                COALESCE(SUM(CASE WHEN is_indexed = 1 THEN 1 ELSE 0 END), 0) AS indexed_documents
            FROM policies
            """
        ).fetchone()

        user_counts = conn.execute(
            """
            SELECT
                COUNT(1) AS total_accounts,
                COALESCE(SUM(CASE WHEN role = 'employee' THEN 1 ELSE 0 END), 0) AS total_employees,
                COALESCE(SUM(CASE WHEN role = 'hr_admin' THEN 1 ELSE 0 END), 0) AS total_admins
            FROM users
            """
        ).fetchone()

        question_counts = conn.execute(
            """
            SELECT
                COUNT(1) AS total_questions,
                COALESCE(SUM(CASE WHEN answer_status = 'unanswered' THEN 1 ELSE 0 END), 0) AS unanswered_questions
            FROM employee_questions
            """
        ).fetchone()

        recent_policies = conn.execute(
            """
            SELECT
                p.id,
                p.policy_code,
                p.title,
                p.category,
                p.current_version AS version,
                p.status,
                p.is_indexed,
                p.updated_at AS upload_date,
                COALESCE(u.full_name, 'HR Admin') AS uploaded_by
            FROM policies p
            LEFT JOIN users u ON u.id = p.uploaded_by_user_id
            ORDER BY p.updated_at DESC, p.id DESC
            LIMIT 6
            """
        ).fetchall()

        recent_questions = conn.execute(
            """
            SELECT
                id,
                employee_company_id,
                question_text,
                category,
                answer_status,
                asked_at
            FROM employee_questions
            ORDER BY asked_at DESC, id DESC
            LIMIT 6
            """
        ).fetchall()

        pending_approvals = conn.execute(
            "SELECT COUNT(1) AS cnt FROM policy_versions WHERE approval_status = 'pending_approval'"
        ).fetchone()

        kb_status = _compute_kb_status(conn)
        analytics = _compute_analytics(conn, days=14)

    return {
        "admin": {
            "id": admin["id"],
            "login_name": admin.get("login_name") or admin["full_name"],
            "company_id": admin["company_id"],
            "full_name": admin["full_name"],
            "email": admin["email"],
            "department": admin["department"],
        },
        "stats": {
            "total_policies": int(policy_counts["total_policies"] or 0),
            "active_policies": int(policy_counts["active_policies"] or 0),
            "total_employees": int(user_counts["total_employees"] or 0),
            "total_accounts": int(user_counts["total_accounts"] or 0),
            "indexed_documents": int(policy_counts["indexed_documents"] or 0),
            "questions_asked": int(question_counts["total_questions"] or 0),
            "unanswered_questions": int(question_counts["unanswered_questions"] or 0),
            "pending_approvals": int(pending_approvals["cnt"] or 0),
            "ai_system_status": kb_status["ai_system_status"],
        },
        "recent_policy_updates": [dict(row) for row in recent_policies],
        "recent_employee_questions": [dict(row) for row in recent_questions],
        "knowledge_base": kb_status,
        "analytics": analytics,
    }


@router.get("/policies")
def list_policies(
    status_filter: str = Query(default="all", alias="status"),
    search: str = Query(default=""),
) -> dict[str, Any]:
    """List all policies from SQLite with optional status and search filters."""
    conditions: list[str] = []
    params: list[Any] = []

    if status_filter in {"active", "draft", "archived"}:
        conditions.append("p.status = ?")
        params.append(status_filter)

    if search.strip():
        like = f"%{search.strip()}%"
        conditions.append("(p.title LIKE ? OR p.policy_code LIKE ? OR p.category LIKE ?)")
        params.extend([like, like, like])

    where_sql = f"WHERE {' AND '.join(conditions)}" if conditions else ""

    with db_session() as conn:
        rows = conn.execute(
            f"""
            SELECT
                p.id,
                p.policy_code,
                p.title,
                p.category,
                p.department,
                p.current_version,
                p.active_version_id,
                p.effective_date,
                p.description,
                p.status,
                p.file_name,
                p.file_size_bytes,
                p.file_hash,
                p.page_count,
                p.is_indexed,
                p.chunk_count,
                p.processing_status,
                p.processing_progress,
                p.processing_error,
                p.indexed_at,
                p.created_at,
                p.updated_at,
                COALESCE(u.full_name, 'HR Admin') AS uploaded_by,
                (SELECT COUNT(1) FROM policy_versions pv WHERE pv.policy_id = p.id) AS version_count,
                (SELECT COUNT(1) FROM policy_versions pv WHERE pv.policy_id = p.id AND pv.approval_status = 'pending_approval') AS pending_approval_count
            FROM policies p
            LEFT JOIN users u ON u.id = p.uploaded_by_user_id
            {where_sql}
            ORDER BY p.updated_at DESC, p.id DESC
            """,
            params,
        ).fetchall()

    return {"policies": [dict(r) for r in rows]}


@router.get("/knowledge-base")
def get_knowledge_base_details() -> dict[str, Any]:
    """Return AI knowledge base status and recent indexing runs from SQLite."""
    with db_session() as conn:
        summary = _compute_kb_status(conn)
        runs = conn.execute(
            """
            SELECT id, status, documents_indexed, chunks_indexed, detail, started_at, completed_at
            FROM indexing_runs
            ORDER BY id DESC
            LIMIT 25
            """
        ).fetchall()

    return {"summary": summary, "runs": [dict(r) for r in runs]}


@router.get("/questions")
def list_employee_questions(
    status_filter: str = Query(default="all", alias="status"),
    search: str = Query(default=""),
) -> dict[str, Any]:
    """List employee policy questions with answer status filtering."""
    conditions: list[str] = []
    params: list[Any] = []

    if status_filter in {"answered", "unanswered", "needs_review"}:
        conditions.append("answer_status = ?")
        params.append(status_filter)

    if search.strip():
        like = f"%{search.strip()}%"
        conditions.append("(employee_company_id LIKE ? OR question_text LIKE ? OR category LIKE ?)")
        params.extend([like, like, like])

    where_sql = f"WHERE {' AND '.join(conditions)}" if conditions else ""

    with db_session() as conn:
        rows = conn.execute(
            f"""
            SELECT
                id,
                employee_company_id,
                question_text,
                category,
                answer_text,
                answer_status,
                answered_by_source,
                asked_at,
                answered_at
            FROM employee_questions
            {where_sql}
            ORDER BY asked_at DESC, id DESC
            LIMIT 100
            """,
            params,
        ).fetchall()

    return {"questions": [dict(r) for r in rows]}


@router.patch("/questions/{question_id}/answer")
def answer_employee_question(
    question_id: int,
    payload: AnswerQuestionPayload,
    request: Request,
    admin: dict[str, Any] = Depends(require_role("hr_admin")),
) -> dict[str, Any]:
    """Record an official HR response for an unanswered employee question."""
    now_iso = iso_utc(utc_now())
    with db_session() as conn:
        existing = conn.execute(
            "SELECT id, employee_company_id FROM employee_questions WHERE id = ?",
            (question_id,),
        ).fetchone()
        if existing is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Question not found.")

        conn.execute(
            """
            UPDATE employee_questions
            SET answer_text = ?, answer_status = 'answered', answered_by_source = ?, answered_at = ?
            WHERE id = ?
            """,
            (payload.answer_text.strip(), f"HR ({admin['company_id']})", now_iso, question_id),
        )
        conn.execute(
            "INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)",
            (
                admin["company_id"],
                "question_answered",
                _client_ip(request),
                f"Answered employee question #{question_id}",
            ),
        )

    return {"message": "Official HR response saved."}


@router.get("/analytics")
def get_usage_analytics(days: int = Query(default=14, ge=7, le=30)) -> dict[str, Any]:
    """Return SQLite-backed chart series for usage analytics."""
    with db_session() as conn:
        analytics = _compute_analytics(conn, days=days)
    return analytics


@router.get("/activity-logs")
def list_activity_logs(
    search: str = Query(default=""),
    limit: int = Query(default=50, ge=10, le=200),
) -> dict[str, Any]:
    """List HR and authentication audit logs from SQLite."""
    params: list[Any] = []
    where_sql = ""
    if search.strip():
        like = f"%{search.strip()}%"
        where_sql = "WHERE COALESCE(company_id, '') LIKE ? OR event_type LIKE ? OR COALESCE(detail, '') LIKE ?"
        params.extend([like, like, like])

    params.append(limit)
    with db_session() as conn:
        rows = conn.execute(
            f"""
            SELECT id, company_id, event_type, ip_address, detail, created_at
            FROM auth_audit_logs
            {where_sql}
            ORDER BY id DESC
            LIMIT ?
            """,
            params,
        ).fetchall()

    return {"logs": [dict(r) for r in rows]}


@router.get("/notifications")
def list_notifications() -> dict[str, Any]:
    """Return live actionable HR notifications from SQLite (pending policy approvals and unanswered questions)."""
    notifications: list[dict[str, Any]] = []
    with db_session() as conn:
        pending_versions = conn.execute(
            """
            SELECT pv.id, p.title, pv.version, pv.processing_status, pv.created_at
            FROM policy_versions pv
            INNER JOIN policies p ON p.id = pv.policy_id
            WHERE pv.approval_status = 'pending_approval'
            ORDER BY pv.id DESC
            LIMIT 10
            """
        ).fetchall()
        for row in pending_versions:
            state = "ready for HR approval" if row["processing_status"] == "ready" else row["processing_status"]
            notifications.append(
                {
                    "id": f"version-{row['id']}",
                    "kind": "policy_approval",
                    "title": f'Policy revision v{row["version"]} of "{row["title"]}" is {state}',
                    "created_at": row["created_at"],
                    "target_section": "versions",
                }
            )

        unanswered = conn.execute(
            """
            SELECT id, employee_company_id, question_text, asked_at
            FROM employee_questions
            WHERE answer_status = 'unanswered'
            ORDER BY id DESC
            LIMIT 10
            """
        ).fetchall()
        for row in unanswered:
            snippet = row["question_text"][:72]
            notifications.append(
                {
                    "id": f"question-{row['id']}",
                    "kind": "unanswered_question",
                    "title": f"Unanswered question from {row['employee_company_id']}: {snippet}",
                    "created_at": row["asked_at"],
                    "target_section": "questions",
                }
            )

    return {"count": len(notifications), "items": notifications}


@router.get("/settings")
def get_organization_settings() -> dict[str, Any]:
    """Return persisted organization & local AI configuration from SQLite."""
    with db_session() as conn:
        rows = conn.execute("SELECT setting_key, setting_value, updated_at FROM organization_settings").fetchall()
    mapping = {r["setting_key"]: r["setting_value"] for r in rows}
    return {
        "settings": {
            "organization_name": mapping.get("organization_name", "PolicyMind Enterprise"),
            "ollama_model": mapping.get("ollama_model", settings.OLLAMA_MODEL),
            "embedding_model": mapping.get("embedding_model", settings.EMBEDDING_MODEL),
            "citation_mode": mapping.get("citation_mode", "strict"),
            "session_timeout_hours": int(mapping.get("session_timeout_hours", str(settings.SESSION_TTL_HOURS))),
        }
    }


@router.put("/settings")
def update_organization_settings(
    payload: UpdateSettingsPayload,
    request: Request,
    admin: dict[str, Any] = Depends(require_role("hr_admin")),
) -> dict[str, Any]:
    """Persist HR organization & local AI settings into SQLite."""
    now_iso = iso_utc(utc_now())
    entries = {
        "organization_name": payload.organization_name.strip(),
        "ollama_model": payload.ollama_model.strip(),
        "embedding_model": payload.embedding_model.strip(),
        "citation_mode": payload.citation_mode,
        "session_timeout_hours": str(payload.session_timeout_hours),
    }

    with db_session() as conn:
        for key, value in entries.items():
            conn.execute(
                """
                INSERT INTO organization_settings (setting_key, setting_value, updated_at, updated_by_user_id)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(setting_key) DO UPDATE SET
                    setting_value = excluded.setting_value,
                    updated_at = excluded.updated_at,
                    updated_by_user_id = excluded.updated_by_user_id
                """,
                (key, value, now_iso, admin["id"]),
            )
        conn.execute(
            "INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)",
            (
                admin["company_id"],
                "settings_updated",
                _client_ip(request),
                f"Updated organization settings ({entries['organization_name']})",
            ),
        )

    return {"message": "Organization settings saved successfully.", "settings": entries}
