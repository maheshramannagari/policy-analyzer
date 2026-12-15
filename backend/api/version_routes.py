"""Stage 4: Policy Revision, Version History, Authorized Approval & Active-Only Retrieval routes.

HR/Admin endpoints (strictly protected by `require_role("hr_admin")`):
- POST   /api/hr/policies/{policy_id}/versions     Upload revised policy PDF (never deletes previous versions)
- GET    /api/hr/policy-versions                   Full version history across all policies
- GET    /api/hr/policy-versions/compare           Side-by-side comparison of two versions
- GET    /api/hr/policy-versions/{version_id}      Detailed version metadata, chunks preview & indexing runs
- GET    /api/hr/policy-versions/{version_id}/status  Live indexing status for a revised version
- GET    /api/hr/policy-versions/{version_id}/file Stream version PDF (inline or download)
- POST   /api/hr/policy-versions/{version_id}/retry   Retry failed indexing for a version without affecting active version
- POST   /api/hr/policy-versions/{version_id}/approve Authorized HR approval: activates new version, archives previous version, updates ChromaDB active flags

Employee / Authenticated retrieval endpoints:
- GET    /api/employee/policies/active             List active approved policies
- POST   /api/employee/policies/retrieve           Retrieve top-K chunks strictly from ACTIVE APPROVED versions only
"""

from __future__ import annotations

import hashlib
import re
import secrets
from pathlib import Path
from typing import Any

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend.auth.dependencies import get_current_user, require_role
from backend.auth.security import iso_utc, utc_now
from backend.config.settings import settings
from backend.database.connection import db_session
from backend.pdf_processing.extractor import chunk_extracted_pages, extract_pdf_pages
from backend.vector_store.chroma_store import (
    generate_embeddings,
    query_policy_chunks,
    set_active_policy_version_vectors,
    upsert_policy_chunks,
)

hr_version_router = APIRouter(
    prefix="/api/hr",
    tags=["policy-versions"],
    dependencies=[Depends(require_role("hr_admin"))],
)

employee_policy_router = APIRouter(
    prefix="/api/employee/policies",
    tags=["employee-policies"],
)

MAX_PDF_SIZE_BYTES = 20 * 1024 * 1024
VERSION_RE = re.compile(r"^[0-9A-Za-z][0-9A-Za-z._-]{0,19}$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class EmployeeRetrievePayload(BaseModel):
    query: str = Field(..., min_length=2, max_length=500)
    top_k: int = Field(default=5, ge=1, le=15)


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "127.0.0.1"


def _sanitize_filename(filename: str) -> str:
    base = Path(filename or "policy.pdf").name
    cleaned = re.sub(r"[^A-Za-z0-9._ -]", "_", base).strip()
    if not cleaned:
        cleaned = "policy.pdf"
    return cleaned[:120]


def _resolve_confined_upload_path(stored_file_name: str) -> Path:
    base_dir = settings.UPLOAD_DIR.resolve()
    candidate = (base_dir / stored_file_name).resolve()
    try:
        candidate.relative_to(base_dir)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid policy file path.") from exc
    return candidate


def _update_version_progress(
    version_id: int,
    proc_status: str,
    progress: int,
    error_message: str | None = None,
) -> None:
    with db_session() as conn:
        conn.execute(
            """
            UPDATE policy_versions
            SET processing_status = ?, processing_progress = ?, processing_error = ?
            WHERE id = ?
            """,
            (proc_status, progress, error_message, version_id),
        )


def process_policy_version(version_id: int) -> None:
    """Extract text, chunk, embed, and store a revised policy version WITHOUT activating it yet.

    If processing fails, the previously active approved version remains 100% active and untouched.
    """
    started_at = iso_utc(utc_now())
    run_id: int | None = None

    with db_session() as conn:
        row = conn.execute(
            """
            SELECT
                pv.id AS version_id,
                pv.policy_id,
                pv.version,
                pv.stored_file_name,
                pv.status AS version_status,
                pv.approval_status,
                p.policy_code,
                p.title,
                p.category,
                p.department
            FROM policy_versions pv
            INNER JOIN policies p ON p.id = pv.policy_id
            WHERE pv.id = ?
            """,
            (version_id,),
        ).fetchone()
        if row is None:
            return

        setting_row = conn.execute(
            "SELECT setting_value FROM organization_settings WHERE setting_key = 'embedding_model'"
        ).fetchone()
        embedding_model = setting_row["setting_value"] if setting_row else settings.EMBEDDING_MODEL

        cur = conn.execute(
            """
            INSERT INTO indexing_runs (policy_id, version_id, status, documents_indexed, chunks_indexed, detail, started_at)
            VALUES (?, ?, 'indexing', 0, 0, ?, ?)
            """,
            (
                row["policy_id"],
                version_id,
                f"Indexing revised version {row['title']} (v{row['version']})",
                started_at,
            ),
        )
        run_id = int(cur.lastrowid)

    try:
        _update_version_progress(version_id, "processing", 15, None)
        pdf_path = _resolve_confined_upload_path(row["stored_file_name"])

        _update_version_progress(version_id, "extracting_text", 35, None)
        pages = extract_pdf_pages(pdf_path)

        chunks = chunk_extracted_pages(pages, chunk_size=900, chunk_overlap=160)
        if not chunks:
            raise ValueError("Revised PDF extraction produced zero indexable text chunks.")

        _update_version_progress(version_id, "generating_embeddings", 65, None)
        embeddings = generate_embeddings([c.content for c in chunks], model_name=embedding_model)

        _update_version_progress(version_id, "indexing", 85, None)
        # Revised version is indexed with is_active=False until HR explicitly approves it
        is_currently_active = (
            row["version_status"] == "active" and row["approval_status"] == "approved"
        )
        vector_ids = upsert_policy_chunks(
            policy_id=int(row["policy_id"]),
            policy_code=row["policy_code"],
            policy_title=row["title"],
            category=row["category"],
            department=row["department"],
            version=row["version"],
            chunks=chunks,
            embeddings=embeddings,
            version_id=version_id,
            is_active=is_currently_active,
        )

        completed_at = iso_utc(utc_now())
        with db_session() as conn:
            conn.execute("DELETE FROM policy_chunks WHERE version_id = ?", (version_id,))
            for chunk, vec_id in zip(chunks, vector_ids):
                conn.execute(
                    """
                    INSERT INTO policy_chunks (
                        policy_id, version_id, is_active_version, chunk_index,
                        page_number, section_heading, content, token_estimate, vector_id
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        row["policy_id"],
                        version_id,
                        1 if is_currently_active else 0,
                        chunk.chunk_index,
                        chunk.page_number,
                        chunk.section_heading,
                        chunk.content,
                        chunk.token_estimate,
                        vec_id,
                    ),
                )

            conn.execute(
                """
                UPDATE policy_versions
                SET
                    page_count = ?,
                    chunk_count = ?,
                    processing_status = 'ready',
                    processing_progress = 100,
                    processing_error = NULL,
                    indexed_at = ?
                WHERE id = ?
                """,
                (len(pages), len(chunks), completed_at, version_id),
            )
            if run_id is not None:
                conn.execute(
                    """
                    UPDATE indexing_runs
                    SET status = 'completed', documents_indexed = 1, chunks_indexed = ?, detail = ?, completed_at = ?
                    WHERE id = ?
                    """,
                    (
                        len(chunks),
                        f"Indexed {row['title']} v{row['version']} ({len(pages)} pages, {len(chunks)} chunks) — awaiting HR approval",
                        completed_at,
                        run_id,
                    ),
                )
    except Exception as exc:
        failed_at = iso_utc(utc_now())
        err_msg = str(exc)[:400] or "Unexpected PDF processing error."
        with db_session() as conn:
            conn.execute(
                """
                UPDATE policy_versions
                SET processing_status = 'failed', processing_progress = 0, processing_error = ?
                WHERE id = ?
                """,
                (err_msg, version_id),
            )
            if run_id is not None:
                conn.execute(
                    "UPDATE indexing_runs SET status = 'failed', detail = ?, completed_at = ? WHERE id = ?",
                    (err_msg, failed_at, run_id),
                )


@hr_version_router.post("/policies/{policy_id}/versions", status_code=status.HTTP_201_CREATED)
async def upload_revised_policy_version(
    policy_id: int,
    request: Request,
    background_tasks: BackgroundTasks,
    version: str = Form(...),
    effective_date: str = Form(default=""),
    change_summary: str = Form(default=""),
    auto_index: bool = Form(default=False),
    file: UploadFile = File(...),
    admin: dict[str, Any] = Depends(require_role("hr_admin")),
) -> dict[str, Any]:
    """Upload a revised PDF version of an existing policy without deleting previous versions."""
    clean_version = version.strip()
    clean_effective = effective_date.strip() or None
    clean_summary = change_summary.strip() or f"Revised policy version v{clean_version}"

    if not VERSION_RE.match(clean_version):
        raise HTTPException(status_code=400, detail="Version number must look like 2.0, 2.1, or 2026.2.")
    if clean_effective and not DATE_RE.match(clean_effective):
        raise HTTPException(status_code=400, detail="Effective date must be in YYYY-MM-DD format.")

    orig_filename = _sanitize_filename(file.filename or "policy-revision.pdf")
    if not orig_filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files (.pdf) are allowed.")

    raw_bytes = await file.read()
    file_size = len(raw_bytes)
    if file_size == 0:
        raise HTTPException(status_code=400, detail="The uploaded PDF file is empty.")
    if file_size > MAX_PDF_SIZE_BYTES:
        raise HTTPException(status_code=413, detail="PDF exceeds the 20 MB maximum file size limit.")
    if not raw_bytes.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="Invalid PDF file header. Please upload an authentic PDF document.")

    file_hash = hashlib.sha256(raw_bytes).hexdigest()

    with db_session() as conn:
        policy = conn.execute(
            "SELECT id, policy_code, title, current_version FROM policies WHERE id = ?",
            (policy_id,),
        ).fetchone()
        if policy is None:
            raise HTTPException(status_code=404, detail="Parent policy not found.")

        dup_ver = conn.execute(
            "SELECT id FROM policy_versions WHERE policy_id = ? AND LOWER(version) = LOWER(?) LIMIT 1",
            (policy_id, clean_version),
        ).fetchone()
        if dup_ver:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Version v{clean_version} already exists for '{policy['title']}'. Please choose a new version number.",
            )

        dup_hash = conn.execute(
            "SELECT version FROM policy_versions WHERE policy_id = ? AND file_hash = ? LIMIT 1",
            (policy_id, file_hash),
        ).fetchone()
        if dup_hash:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"This exact PDF file is identical to existing version v{dup_hash['version']} "
                    f"of '{policy['title']}'."
                ),
            )

        settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        stored_file_name = f"{policy['policy_code']}_v{re.sub(r'[^A-Za-z0-9._-]', '_', clean_version)}_{secrets.token_hex(4)}.pdf"
        dest_path = _resolve_confined_upload_path(stored_file_name)
        dest_path.write_bytes(raw_bytes)

        now_iso = iso_utc(utc_now())
        cur = conn.execute(
            """
            INSERT INTO policy_versions (
                policy_id, version, change_summary, status, approval_status,
                effective_date, file_name, stored_file_name, file_size_bytes,
                file_hash, page_count, chunk_count, processing_status,
                processing_progress, uploaded_by_user_id, created_at
            )
            VALUES (?, ?, ?, 'draft', 'pending_approval', ?, ?, ?, ?, ?, 0, 0, 'uploaded', 5, ?, ?)
            """,
            (
                policy_id,
                clean_version,
                clean_summary,
                clean_effective,
                orig_filename,
                stored_file_name,
                file_size,
                file_hash,
                admin["id"],
                now_iso,
            ),
        )
        version_id = int(cur.lastrowid)

        conn.execute(
            "INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)",
            (
                admin["login_name"],
                "policy_revision_uploaded",
                _client_ip(request),
                f"Uploaded revision v{clean_version} for {policy['policy_code']} ({policy['title']})",
            ),
        )

    if auto_index:
        background_tasks.add_task(process_policy_version, version_id)

    return {
        "message": (
            f"Revision v{clean_version} uploaded for '{policy['title']}'. "
            "Indexing started; the current approved version remains active until you approve this revision."
            if auto_index
            else f"Revision v{clean_version} uploaded for '{policy['title']}'. Click 'START AI TRAINING' to index this revision while keeping the current version active."
        ),
        "version": {
            "id": version_id,
            "policy_id": policy_id,
            "policy_code": policy["policy_code"],
            "policy_name": policy["title"],
            "version": clean_version,
            "effective_date": clean_effective,
            "change_summary": clean_summary,
            "status": "draft",
            "approval_status": "pending_approval",
            "processing_status": "uploaded",
            "processing_progress": 10 if not auto_index else 5,
            "file_name": orig_filename,
        },
    }


@hr_version_router.get("/policy-versions")
def list_policy_versions(
    policy_id: int | None = Query(default=None),
    status_filter: str = Query(default="all", alias="status"),
    search: str = Query(default=""),
) -> dict[str, Any]:
    """Return full chronological Policy Version History across all policies."""
    conditions: list[str] = []
    params: list[Any] = []

    if policy_id is not None:
        conditions.append("pv.policy_id = ?")
        params.append(policy_id)
    if status_filter in ("active", "archived", "draft", "pending_approval"):
        if status_filter == "pending_approval":
            conditions.append("pv.approval_status = 'pending_approval'")
        else:
            conditions.append("pv.status = ?")
            params.append(status_filter)
    if search.strip():
        like = f"%{search.strip()}%"
        conditions.append(
            "(p.title LIKE ? OR p.policy_code LIKE ? OR pv.version LIKE ? OR COALESCE(pv.change_summary, '') LIKE ?)"
        )
        params.extend([like, like, like, like])

    where_sql = f"WHERE {' AND '.join(conditions)}" if conditions else ""

    with db_session() as conn:
        rows = conn.execute(
            f"""
            SELECT
                pv.id,
                pv.policy_id,
                p.policy_code,
                p.title AS policy_name,
                p.category,
                p.department,
                pv.version,
                pv.change_summary,
                pv.status,
                pv.approval_status,
                pv.effective_date,
                pv.file_name,
                pv.file_size_bytes,
                pv.page_count,
                pv.chunk_count,
                pv.processing_status,
                pv.processing_progress,
                pv.processing_error,
                pv.indexed_at,
                pv.approved_at,
                pv.created_at,
                COALESCE(u.full_name, 'HR Admin') AS uploaded_by,
                COALESCE(au.full_name, '') AS approved_by
            FROM policy_versions pv
            INNER JOIN policies p ON p.id = pv.policy_id
            LEFT JOIN users u ON u.id = pv.uploaded_by_user_id
            LEFT JOIN users au ON au.id = pv.approved_by_user_id
            {where_sql}
            ORDER BY pv.created_at DESC, pv.id DESC
            LIMIT 200
            """,
            params,
        ).fetchall()

    return {"versions": [dict(r) for r in rows]}


@hr_version_router.get("/policy-versions/compare")
def compare_policy_versions(
    left_id: int = Query(..., ge=1),
    right_id: int = Query(..., ge=1),
) -> dict[str, Any]:
    """Compare two versions side-by-side (metadata, pages, chunks, section headings diff)."""
    with db_session() as conn:
        def _load_ver(vid: int) -> dict[str, Any]:
            row = conn.execute(
                """
                SELECT
                    pv.*, p.policy_code, p.title AS policy_name, p.category,
                    COALESCE(u.full_name, 'HR Admin') AS uploaded_by,
                    COALESCE(au.full_name, '') AS approved_by
                FROM policy_versions pv
                INNER JOIN policies p ON p.id = pv.policy_id
                LEFT JOIN users u ON u.id = pv.uploaded_by_user_id
                LEFT JOIN users au ON au.id = pv.approved_by_user_id
                WHERE pv.id = ?
                """,
                (vid,),
            ).fetchone()
            if row is None:
                raise HTTPException(status_code=404, detail=f"Policy version #{vid} not found.")
            chunks = conn.execute(
                "SELECT DISTINCT section_heading FROM policy_chunks WHERE version_id = ? ORDER BY chunk_index ASC",
                (vid,),
            ).fetchall()
            out = dict(row)
            out["headings"] = [c["section_heading"] for c in chunks if c["section_heading"]]
            return out

        left = _load_ver(left_id)
        right = _load_ver(right_id)

    left_set = set(left["headings"])
    right_set = set(right["headings"])
    return {
        "left": left,
        "right": right,
        "diff": {
            "page_delta": int(right["page_count"] or 0) - int(left["page_count"] or 0),
            "chunk_delta": int(right["chunk_count"] or 0) - int(left["chunk_count"] or 0),
            "headings_added": [h for h in right["headings"] if h not in left_set],
            "headings_removed": [h for h in left["headings"] if h not in right_set],
            "headings_retained": [h for h in right["headings"] if h in left_set],
        },
    }


@hr_version_router.get("/policy-versions/{version_id}/status")
def get_policy_version_status(version_id: int) -> dict[str, Any]:
    """Poll live indexing status for a revised policy version."""
    with db_session() as conn:
        row = conn.execute(
            """
            SELECT
                pv.id, pv.policy_id, p.policy_code, p.title AS policy_name,
                pv.version, pv.status, pv.approval_status, pv.page_count,
                pv.chunk_count, pv.processing_status, pv.processing_progress,
                pv.processing_error, pv.indexed_at
            FROM policy_versions pv
            INNER JOIN policies p ON p.id = pv.policy_id
            WHERE pv.id = ?
            """,
            (version_id,),
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Policy version not found.")
    return dict(row)


@hr_version_router.get("/policy-versions/{version_id}")
def get_policy_version_detail(version_id: int) -> dict[str, Any]:
    """Return full metadata, chunks preview, and indexing runs for a specific version."""
    with db_session() as conn:
        ver = conn.execute(
            """
            SELECT
                pv.*, p.policy_code, p.title AS policy_name, p.category, p.department,
                COALESCE(u.full_name, 'HR Admin') AS uploaded_by,
                COALESCE(au.full_name, '') AS approved_by
            FROM policy_versions pv
            INNER JOIN policies p ON p.id = pv.policy_id
            LEFT JOIN users u ON u.id = pv.uploaded_by_user_id
            LEFT JOIN users au ON au.id = pv.approved_by_user_id
            WHERE pv.id = ?
            """,
            (version_id,),
        ).fetchone()
        if ver is None:
            raise HTTPException(status_code=404, detail="Policy version not found.")

        chunks = conn.execute(
            """
            SELECT chunk_index, page_number, section_heading, content, token_estimate, is_active_version
            FROM policy_chunks
            WHERE version_id = ?
            ORDER BY chunk_index ASC
            LIMIT 40
            """,
            (version_id,),
        ).fetchall()

        runs = conn.execute(
            """
            SELECT id, status, documents_indexed, chunks_indexed, detail, started_at, completed_at
            FROM indexing_runs
            WHERE version_id = ?
            ORDER BY id DESC
            LIMIT 10
            """,
            (version_id,),
        ).fetchall()

    return {
        "version": dict(ver),
        "chunks": [dict(c) for c in chunks],
        "indexing_runs": [dict(r) for r in runs],
    }


@hr_version_router.get("/policy-versions/{version_id}/file")
def serve_policy_version_pdf(
    version_id: int,
    disposition: str = Query(default="inline", pattern="^(inline|attachment)$"),
):
    """Stream any historical, pending, or active policy version PDF (HR/Admin only)."""
    with db_session() as conn:
        row = conn.execute(
            "SELECT file_name, stored_file_name FROM policy_versions WHERE id = ?",
            (version_id,),
        ).fetchone()
        if row is None or not row["stored_file_name"]:
            raise HTTPException(status_code=404, detail="Version PDF file not found.")

    pdf_path = _resolve_confined_upload_path(row["stored_file_name"])
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="Stored version PDF is missing from disk.")

    safe_name = _sanitize_filename(row["file_name"] or "policy.pdf")
    headers = {
        "Content-Disposition": f'{disposition}; filename="{safe_name}"',
        "X-Content-Type-Options": "nosniff",
    }
    return FileResponse(path=str(pdf_path), media_type="application/pdf", headers=headers)


@hr_version_router.post("/policy-versions/{version_id}/train")
@hr_version_router.post("/policy-versions/{version_id}/retry")
def train_or_retry_policy_version(
    version_id: int,
    request: Request,
    background_tasks: BackgroundTasks,
    admin: dict[str, Any] = Depends(require_role("hr_admin")),
) -> dict[str, Any]:
    """Start (or retry) indexing a revised policy version without affecting the active version."""
    with db_session() as conn:
        row = conn.execute(
            """
            SELECT pv.id, pv.version, pv.stored_file_name, p.policy_code, p.title
            FROM policy_versions pv
            INNER JOIN policies p ON p.id = pv.policy_id
            WHERE pv.id = ?
            """,
            (version_id,),
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Policy version not found.")
        if not row["stored_file_name"]:
            raise HTTPException(status_code=400, detail="Original version PDF is unavailable.")
        pdf_path = _resolve_confined_upload_path(row["stored_file_name"])
        if not pdf_path.exists():
            raise HTTPException(status_code=404, detail="Stored PDF is missing from disk.")

        conn.execute(
            """
            UPDATE policy_versions
            SET processing_status = 'processing', processing_progress = 15, processing_error = NULL
            WHERE id = ?
            """,
            (version_id,),
        )
        conn.execute(
            "INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)",
            (
                admin["username"],
                "policy_version_training_started",
                _client_ip(request),
                f"Started AI training for {row['policy_code']} v{row['version']}",
            ),
        )

    background_tasks.add_task(process_policy_version, version_id)
    return {
        "message": f"AI training started for {row['title']} v{row['version']}.",
        "version_id": version_id,
        "processing_status": "processing",
        "processing_progress": 15,
    }


@hr_version_router.post("/policy-versions/{version_id}/approve")
def approve_and_activate_policy_version(
    version_id: int,
    request: Request,
    admin: dict[str, Any] = Depends(require_role("hr_admin")),
) -> dict[str, Any]:
    """Authorized HR approval: activates a successfully indexed version and archives prior active version."""
    now_iso = iso_utc(utc_now())

    with db_session() as conn:
        conn.execute("BEGIN IMMEDIATE")
        ver = conn.execute(
            """
            SELECT pv.*, p.policy_code, p.title AS policy_name
            FROM policy_versions pv
            INNER JOIN policies p ON p.id = pv.policy_id
            WHERE pv.id = ?
            """,
            (version_id,),
        ).fetchone()
        if ver is None:
            raise HTTPException(status_code=404, detail="Policy version not found.")

        if ver["processing_status"] != "ready" or int(ver["chunk_count"] or 0) <= 0:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Only a successfully indexed version (status: ready) can be approved and activated. "
                    "The previous approved version remains active."
                ),
            )

        policy_id = int(ver["policy_id"])

        # 1. Archive all previously active versions of this policy (never delete history!)
        conn.execute(
            """
            UPDATE policy_versions
            SET status = 'archived'
            WHERE policy_id = ? AND id != ? AND status = 'active'
            """,
            (policy_id, version_id),
        )

        # 2. Mark approved version as active & approved
        conn.execute(
            """
            UPDATE policy_versions
            SET status = 'active',
                approval_status = 'approved',
                approved_by_user_id = ?,
                approved_at = ?
            WHERE id = ?
            """,
            (admin["id"], now_iso, version_id),
        )

        # 3. Point parent policy to this active approved version
        conn.execute(
            """
            UPDATE policies
            SET active_version_id = ?,
                current_version = ?,
                effective_date = COALESCE(?, effective_date),
                file_name = ?,
                stored_file_name = ?,
                file_size_bytes = ?,
                file_hash = ?,
                page_count = ?,
                chunk_count = ?,
                is_indexed = 1,
                processing_status = 'ready',
                processing_progress = 100,
                processing_error = NULL,
                indexed_at = COALESCE(?, indexed_at),
                status = 'active',
                updated_at = ?
            WHERE id = ?
            """,
            (
                version_id,
                ver["version"],
                ver["effective_date"],
                ver["file_name"],
                ver["stored_file_name"],
                ver["file_size_bytes"] or 0,
                ver["file_hash"],
                ver["page_count"] or 0,
                ver["chunk_count"] or 0,
                ver["indexed_at"],
                now_iso,
                policy_id,
            ),
        )

        # 4. Switch active chunk visibility in SQLite so normal retrieval excludes archived versions
        conn.execute(
            "UPDATE policy_chunks SET is_active_version = CASE WHEN version_id = ? THEN 1 ELSE 0 END WHERE policy_id = ?",
            (version_id, policy_id),
        )

        conn.execute(
            "INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)",
            (
                admin["login_name"],
                "policy_version_approved",
                _client_ip(request),
                f"Approved & activated {ver['policy_code']} v{ver['version']} (archived previous active version)",
            ),
        )

    # 5. Update ChromaDB active metadata atomically so archived chunks are excluded from normal retrieval
    set_active_policy_version_vectors(policy_id, version_id)

    return {
        "message": (
            f"Approved and activated '{ver['policy_name']}' v{ver['version']}. "
            "Previous active version has been archived and excluded from normal employee AI retrieval."
        ),
        "policy_id": policy_id,
        "active_version_id": version_id,
        "version": ver["version"],
    }


@employee_policy_router.get("/active")
def list_active_policies_for_employee(
    _user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """Return active approved policies currently available for employee questions."""
    with db_session() as conn:
        rows = conn.execute(
            """
            SELECT
                p.id, p.policy_code, p.title, p.category, p.department,
                pv.id AS version_id, pv.version, pv.effective_date,
                pv.page_count, pv.chunk_count, pv.approved_at
            FROM policies p
            INNER JOIN policy_versions pv ON pv.id = p.active_version_id
            WHERE p.status = 'active'
              AND pv.status = 'active'
              AND pv.approval_status = 'approved'
              AND pv.processing_status = 'ready'
            ORDER BY p.updated_at DESC
            """
        ).fetchall()
    return {"policies": [dict(r) for r in rows]}


@employee_policy_router.post("/retrieve")
def retrieve_active_policy_chunks(
    payload: EmployeeRetrievePayload,
    _user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """Retrieve relevant policy passages strictly from active approved versions only."""
    with db_session() as conn:
        setting_row = conn.execute(
            "SELECT setting_value FROM organization_settings WHERE setting_key = 'embedding_model'"
        ).fetchone()
        embedding_model = setting_row["setting_value"] if setting_row else settings.EMBEDDING_MODEL

    hits = query_policy_chunks(
        payload.query.strip(),
        top_k=payload.top_k,
        model_name=embedding_model,
        active_only=True,
    )
    return {
        "query": payload.query.strip(),
        "active_only": True,
        "results": hits,
    }
