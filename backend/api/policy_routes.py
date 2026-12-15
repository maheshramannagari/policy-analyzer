"""HR-only Policy Management, Secure PDF Upload & Persistent Indexing Routes.

Executes the full 9-step local ingestion pipeline:
1. Validate PDF extension, magic bytes (%PDF-), and file size (<= 20 MB), store safely.
2. Compute SHA-256 hash and prevent duplicate indexing.
3. Extract text page-by-page using PyMuPDF preserving page numbers & section headings.
4. Chunk text into overlapping passages.
5. Generate local embeddings with Sentence Transformers.
6. Persist vectors into ChromaDB (storage/vector_db/).
7. Save metadata, versions, chunks, and status in SQLite.
8. Mark policy READY only after vector persistence succeeds.
9. Preserve uploaded PDF on failure and allow HR to Retry Processing.
"""

from __future__ import annotations

import hashlib
import re
import uuid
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

from backend.auth.dependencies import require_role
from backend.auth.security import iso_utc, utc_now
from backend.config.settings import settings
from backend.database.connection import db_session
from backend.pdf_processing.extractor import chunk_extracted_pages, extract_pdf_pages
from backend.vector_store.chroma_store import (
    delete_policy_chunks,
    generate_embeddings,
    upsert_policy_chunks,
)

router = APIRouter(
    prefix="/api/hr/policies",
    tags=["hr-policies"],
    dependencies=[Depends(require_role("hr_admin"))],
)

MAX_PDF_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB limit
SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,23}$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "127.0.0.1"


def _sanitize_filename(original: str) -> str:
    base = Path(original or "policy.pdf").name
    cleaned = SAFE_FILENAME_RE.sub("_", base).strip("._")
    if not cleaned.lower().endswith(".pdf"):
        cleaned = f"{cleaned or 'policy'}.pdf"
    return cleaned[:110]


def _resolve_confined_upload_path(stored_file_name: str) -> Path:
    """Resolve upload path and enforce strict directory confinement."""
    base_dir = settings.UPLOAD_DIR.resolve()
    resolved = (base_dir / stored_file_name).resolve()
    if not str(resolved).startswith(str(base_dir) + str(Path("/").anchor if False else "")) and base_dir not in resolved.parents:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid document path.")
    if resolved.parent != base_dir:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid document path.")
    return resolved


def _generate_policy_code(title: str) -> str:
    words = re.findall(r"[A-Za-z0-9]+", title.upper())
    prefix = "".join(w[:2] for w in words[:2])[:4] or "POL"
    suffix = uuid.uuid4().hex[:4].upper()
    return f"POL-{prefix}-{suffix}"


def _update_policy_progress(
    policy_id: int,
    processing_status: str,
    progress: int,
    error: str | None = None,
) -> None:
    now_iso = iso_utc(utc_now())
    with db_session() as conn:
        conn.execute(
            """
            UPDATE policies
            SET processing_status = ?, processing_progress = ?, processing_error = ?, updated_at = ?
            WHERE id = ?
            """,
            (processing_status, progress, error, now_iso, policy_id),
        )


def process_policy_document(policy_id: int) -> None:
    """Execute the real multi-stage PDF extraction, embedding, and ChromaDB indexing pipeline."""
    started_at = iso_utc(utc_now())
    run_id: int | None = None

    with db_session() as conn:
        policy = conn.execute(
            """
            SELECT id, policy_code, title, category, department, current_version, active_version_id, stored_file_name
            FROM policies
            WHERE id = ?
            """,
            (policy_id,),
        ).fetchone()
        if policy is None:
            return

        active_version_id = policy["active_version_id"]
        if active_version_id is None:
            pv_row = conn.execute(
                "SELECT id FROM policy_versions WHERE policy_id = ? ORDER BY id DESC LIMIT 1",
                (policy_id,),
            ).fetchone()
            active_version_id = int(pv_row["id"]) if pv_row else None

        setting_row = conn.execute(
            "SELECT setting_value FROM organization_settings WHERE setting_key = 'embedding_model'"
        ).fetchone()
        embedding_model = setting_row["setting_value"] if setting_row else settings.EMBEDDING_MODEL

        cursor = conn.execute(
            """
            INSERT INTO indexing_runs (policy_id, version_id, status, documents_indexed, chunks_indexed, detail, started_at)
            VALUES (?, ?, 'indexing', 0, 0, ?, ?)
            """,
            (policy_id, active_version_id, f"Indexing {policy['title']} (v{policy['current_version']})", started_at),
        )
        run_id = cursor.lastrowid

    try:
        _update_policy_progress(policy_id, "processing", 15, None)
        pdf_path = _resolve_confined_upload_path(policy["stored_file_name"])

        # Step 3 & 4: Extract text page-by-page using PyMuPDF
        _update_policy_progress(policy_id, "extracting_text", 35, None)
        pages = extract_pdf_pages(pdf_path)

        # Step 5: Chunk into overlapping passages with page numbers & headings
        chunks = chunk_extracted_pages(pages, chunk_size=900, chunk_overlap=160)
        if not chunks:
            raise ValueError("Document extraction produced zero indexable text chunks.")

        # Step 6: Generate local embeddings via Sentence Transformers
        _update_policy_progress(policy_id, "generating_embeddings", 65, None)
        embeddings = generate_embeddings([c.content for c in chunks], model_name=embedding_model)

        # Step 7: Store persistently in ChromaDB with version_id & is_active=True
        _update_policy_progress(policy_id, "indexing", 85, None)
        vector_ids = upsert_policy_chunks(
            policy_id=policy_id,
            policy_code=policy["policy_code"],
            policy_title=policy["title"],
            category=policy["category"],
            department=policy["department"],
            version=policy["current_version"],
            chunks=chunks,
            embeddings=embeddings,
            version_id=active_version_id,
            is_active=True,
        )

        # Step 8 & 9: Persist chunks & mark READY in SQLite only after ChromaDB succeeds
        completed_at = iso_utc(utc_now())
        with db_session() as conn:
            if active_version_id is not None:
                conn.execute("DELETE FROM policy_chunks WHERE version_id = ?", (active_version_id,))
            else:
                conn.execute("DELETE FROM policy_chunks WHERE policy_id = ?", (policy_id,))

            for chunk, vec_id in zip(chunks, vector_ids):
                conn.execute(
                    """
                    INSERT INTO policy_chunks
                        (policy_id, version_id, is_active_version, chunk_index, page_number, section_heading, content, token_estimate, vector_id)
                    VALUES (?, ?, 1, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        policy_id,
                        active_version_id,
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
                UPDATE policies
                SET
                    active_version_id = COALESCE(active_version_id, ?),
                    page_count = ?,
                    chunk_count = ?,
                    is_indexed = 1,
                    processing_status = 'ready',
                    processing_progress = 100,
                    processing_error = NULL,
                    indexed_at = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (active_version_id, len(pages), len(chunks), completed_at, completed_at, policy_id),
            )
            if active_version_id is not None:
                conn.execute(
                    """
                    UPDATE policy_versions
                    SET page_count = ?, chunk_count = ?, processing_status = 'ready',
                        processing_progress = 100, processing_error = NULL, indexed_at = ?,
                        approval_status = 'approved', status = 'active'
                    WHERE id = ?
                    """,
                    (len(pages), len(chunks), completed_at, active_version_id),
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
                        f"Indexed {policy['title']} ({len(pages)} pages, {len(chunks)} chunks)",
                        completed_at,
                        run_id,
                    ),
                )
            conn.execute(
                "INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)",
                (
                    "SYSTEM",
                    "policy_indexed",
                    "127.0.0.1",
                    f"Indexed {policy['policy_code']} ({len(pages)} pages, {len(chunks)} chunks)",
                ),
            )
    except Exception as exc:
        failed_at = iso_utc(utc_now())
        err_msg = str(exc)[:400] or "Unexpected PDF processing error."
        with db_session() as conn:
            conn.execute(
                """
                UPDATE policies
                SET
                    is_indexed = 0,
                    processing_status = 'failed',
                    processing_progress = 0,
                    processing_error = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (err_msg, failed_at, policy_id),
            )
            if run_id is not None:
                conn.execute(
                    """
                    UPDATE indexing_runs
                    SET status = 'failed', detail = ?, completed_at = ?
                    WHERE id = ?
                    """,
                    (err_msg, failed_at, run_id),
                )


@router.get("/summary")
def get_policy_summary() -> dict[str, int]:
    """Return live SQLite counts for the Policy Management KPI cards."""
    with db_session() as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(1) AS total_policies,
                COALESCE(SUM(CASE WHEN status = 'active' THEN 1 ELSE 0 END), 0) AS active_policies,
                COALESCE(SUM(CASE WHEN processing_status IN ('uploaded','processing','extracting_text','generating_embeddings','indexing') THEN 1 ELSE 0 END), 0) AS processing_policies,
                COALESCE(SUM(CASE WHEN processing_status = 'failed' THEN 1 ELSE 0 END), 0) AS failed_documents,
                COALESCE(SUM(CASE WHEN is_indexed = 1 AND processing_status = 'ready' THEN 1 ELSE 0 END), 0) AS indexed_documents
            FROM policies
            """
        ).fetchone()

    return {
        "total_policies": int(row["total_policies"] or 0),
        "active_policies": int(row["active_policies"] or 0),
        "processing_policies": int(row["processing_policies"] or 0),
        "failed_documents": int(row["failed_documents"] or 0),
        "indexed_documents": int(row["indexed_documents"] or 0),
    }


@router.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_policy_pdf(
    request: Request,
    background_tasks: BackgroundTasks,
    title: str = Form(...),
    category: str = Form(...),
    department: str = Form(default="All Departments"),
    version: str = Form(default="1.0"),
    effective_date: str = Form(default=""),
    description: str = Form(default=""),
    access_scope: str = Form(default="all_employees"),
    auto_index: bool = Form(default=False),
    file: UploadFile = File(...),
    admin: dict[str, Any] = Depends(require_role("hr_admin")),
) -> dict[str, Any]:
    """Validate, hash, and securely store a policy PDF. Starts indexing immediately only when auto_index=True; otherwise awaits HR clicking START AI TRAINING."""
    clean_title = title.strip()
    clean_category = category.strip()
    clean_department = department.strip() or "All Departments"
    clean_version = version.strip()
    clean_effective = effective_date.strip() or None
    clean_description = description.strip() or None
    clean_scope = access_scope.strip().lower() or "all_employees"
    if clean_scope not in {"all_employees", "department_only", "hr_only"}:
        raise HTTPException(
            status_code=400,
            detail="Access scope must be 'all_employees', 'department_only', or 'hr_only'.",
        )

    if len(clean_title) < 3 or len(clean_title) > 140:
        raise HTTPException(status_code=400, detail="Policy title must be between 3 and 140 characters.")
    if len(clean_category) < 2 or len(clean_category) > 60:
        raise HTTPException(status_code=400, detail="Policy category must be between 2 and 60 characters.")
    if not VERSION_RE.match(clean_version):
        raise HTTPException(status_code=400, detail="Version number must look like 1.0, 2.1, or 2026.1.")
    if clean_effective and not DATE_RE.match(clean_effective):
        raise HTTPException(status_code=400, detail="Effective date must be in YYYY-MM-DD format.")

    orig_filename = _sanitize_filename(file.filename or "policy.pdf")
    if not orig_filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files (.pdf) are allowed.")

    raw_bytes = await file.read()
    file_size = len(raw_bytes)
    if file_size == 0:
        raise HTTPException(status_code=400, detail="The uploaded PDF file is empty.")
    if file_size > MAX_PDF_SIZE_BYTES:
        raise HTTPException(status_code=413, detail="PDF exceeds the 20 MB maximum file size limit.")
    if not raw_bytes.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail="Invalid PDF file header. Please upload an authentic PDF document.",
        )

    # Step 2: SHA-256 duplicate detection
    file_hash = hashlib.sha256(raw_bytes).hexdigest()
    with db_session() as conn:
        dup = conn.execute(
            """
            SELECT id, policy_code, title, current_version, processing_status
            FROM policies
            WHERE file_hash = ?
            LIMIT 1
            """,
            (file_hash,),
        ).fetchone()
        if dup is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Duplicate PDF detected: this exact document is already uploaded as "
                    f"'{dup['title']}' ({dup['policy_code']}, v{dup['current_version']}, status: {dup['processing_status']})."
                ),
            )

    # Step 1: Securely save original PDF with confined server-generated name
    settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    stored_file_name = f"{uuid.uuid4().hex}_{orig_filename}"
    dest_path = _resolve_confined_upload_path(stored_file_name)
    dest_path.write_bytes(raw_bytes)

    policy_code = _generate_policy_code(clean_title)
    now_iso = iso_utc(utc_now())

    with db_session() as conn:
        cursor = conn.execute(
            """
            INSERT INTO policies (
                policy_code, title, category, department, access_scope, current_version, effective_date,
                description, status, file_name, stored_file_name, file_size_bytes, file_hash,
                processing_status, processing_progress, uploaded_by_user_id, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?, ?, 'uploaded', 5, ?, ?, ?)
            """,
            (
                policy_code,
                clean_title,
                clean_category,
                clean_department,
                clean_scope,
                clean_version,
                clean_effective,
                clean_description,
                orig_filename,
                stored_file_name,
                file_size,
                file_hash,
                admin["id"],
                now_iso,
                now_iso,
            ),
        )
        policy_id = cursor.lastrowid

        ver_cursor = conn.execute(
            """
            INSERT INTO policy_versions (
                policy_id, version, change_summary, status, approval_status,
                approved_by_user_id, approved_at, effective_date, file_name,
                stored_file_name, file_size_bytes, file_hash, processing_status,
                processing_progress, uploaded_by_user_id, created_at
            )
            VALUES (?, ?, ?, 'active', 'approved', ?, ?, ?, ?, ?, ?, ?, 'uploaded', 5, ?, ?)
            """,
            (
                policy_id,
                clean_version,
                clean_description or "Initial policy upload",
                admin["id"],
                now_iso,
                clean_effective,
                orig_filename,
                stored_file_name,
                file_size,
                file_hash,
                admin["id"],
                now_iso,
            ),
        )
        conn.execute(
            "UPDATE policies SET active_version_id = ? WHERE id = ?",
            (ver_cursor.lastrowid, policy_id),
        )
        conn.execute(
            "INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)",
            (
                admin["login_name"],
                "policy_uploaded",
                _client_ip(request),
                f"Uploaded {policy_code}: {clean_title} (v{clean_version})",
            ),
        )

    if auto_index:
        background_tasks.add_task(process_policy_document, policy_id)

    return {
        "message": (
            "Policy PDF uploaded. Text extraction and vector indexing started."
            if auto_index
            else "Policy PDF uploaded and validated. Click 'START AI TRAINING' to extract text, generate embeddings, and index into the AI knowledge base."
        ),
        "policy": {
            "id": policy_id,
            "policy_code": policy_code,
            "title": clean_title,
            "category": clean_category,
            "department": clean_department,
            "current_version": clean_version,
            "effective_date": clean_effective,
            "file_name": orig_filename,
            "file_size_bytes": file_size,
            "file_hash": file_hash,
            "processing_status": "uploaded",
            "processing_progress": 10 if not auto_index else 5,
            "embedding_model": settings.EMBEDDING_MODEL,
        },
    }


@router.get("/{policy_id}")
def get_policy_detail(policy_id: int) -> dict[str, Any]:
    """Retrieve complete policy metadata, version history, and extracted chunk previews."""
    with db_session() as conn:
        policy = conn.execute(
            """
            SELECT
                p.*,
                COALESCE(u.full_name, 'HR Admin') AS uploaded_by
            FROM policies p
            LEFT JOIN users u ON u.id = p.uploaded_by_user_id
            WHERE p.id = ?
            """,
            (policy_id,),
        ).fetchone()
        if policy is None:
            raise HTTPException(status_code=404, detail="Policy document not found.")

        active_version_id = policy["active_version_id"]
        if active_version_id is not None:
            chunks = conn.execute(
                """
                SELECT chunk_index, page_number, section_heading, content, token_estimate, vector_id, version_id
                FROM policy_chunks
                WHERE policy_id = ? AND version_id = ?
                ORDER BY chunk_index ASC
                LIMIT 40
                """,
                (policy_id, active_version_id),
            ).fetchall()
        else:
            chunks = conn.execute(
                """
                SELECT chunk_index, page_number, section_heading, content, token_estimate, vector_id, version_id
                FROM policy_chunks
                WHERE policy_id = ?
                ORDER BY chunk_index ASC
                LIMIT 40
                """,
                (policy_id,),
            ).fetchall()

        versions = conn.execute(
            """
            SELECT pv.id, pv.version, pv.effective_date, pv.change_summary, pv.status,
                   pv.approval_status, pv.processing_status, pv.processing_progress,
                   pv.processing_error, pv.page_count, pv.chunk_count, pv.file_name,
                   pv.file_size_bytes, pv.created_at, pv.indexed_at, pv.approved_at,
                   COALESCE(u.full_name, 'HR Admin') AS uploaded_by,
                   COALESCE(ap.full_name, NULL) AS approved_by
            FROM policy_versions pv
            LEFT JOIN users u ON u.id = pv.uploaded_by_user_id
            LEFT JOIN users ap ON ap.id = pv.approved_by_user_id
            WHERE pv.policy_id = ?
            ORDER BY pv.id DESC
            """,
            (policy_id,),
        ).fetchall()

        runs = conn.execute(
            """
            SELECT id, status, documents_indexed, chunks_indexed, detail, started_at, completed_at
            FROM indexing_runs
            WHERE policy_id = ?
            ORDER BY id DESC
            LIMIT 10
            """,
            (policy_id,),
        ).fetchall()

    return {
        "policy": dict(policy),
        "chunks": [dict(c) for c in chunks],
        "versions": [dict(v) for v in versions],
        "indexing_runs": [dict(r) for r in runs],
    }


@router.get("/{policy_id}/status")
def get_policy_processing_status(policy_id: int) -> dict[str, Any]:
    """Return real-time processing status and progress for a policy."""
    with db_session() as conn:
        row = conn.execute(
            """
            SELECT
                id, policy_code, title, current_version, page_count, chunk_count,
                is_indexed, processing_status, processing_progress, processing_error, indexed_at
            FROM policies
            WHERE id = ?
            """,
            (policy_id,),
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Policy document not found.")
    payload = dict(row)
    payload["embedding_model"] = settings.EMBEDDING_MODEL
    return payload


@router.get("/{policy_id}/file")
def serve_policy_pdf(
    policy_id: int,
    disposition: str = Query(default="inline", pattern="^(inline|attachment)$"),
):
    """Stream the original stored PDF for inline preview or file download (HR/Admin only)."""
    with db_session() as conn:
        row = conn.execute(
            "SELECT file_name, stored_file_name FROM policies WHERE id = ?",
            (policy_id,),
        ).fetchone()
        if row is None or not row["stored_file_name"]:
            raise HTTPException(status_code=404, detail="Policy PDF file not found.")

    pdf_path = _resolve_confined_upload_path(row["stored_file_name"])
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="Original PDF file is missing from local storage.")

    safe_download_name = _sanitize_filename(row["file_name"] or "policy.pdf")
    headers = {
        "Content-Disposition": f'{disposition}; filename="{safe_download_name}"',
        "X-Content-Type-Options": "nosniff",
    }
    return FileResponse(path=str(pdf_path), media_type="application/pdf", headers=headers)


@router.post("/{policy_id}/train")
@router.post("/{policy_id}/retry")
def train_or_retry_policy(
    policy_id: int,
    request: Request,
    background_tasks: BackgroundTasks,
    admin: dict[str, Any] = Depends(require_role("hr_admin")),
) -> dict[str, Any]:
    """Start (or retry) real RAG AI training/indexing: PyMuPDF extraction, overlapping chunks, local embeddings, and ChromaDB persistence."""
    with db_session() as conn:
        row = conn.execute(
            "SELECT id, policy_code, title, stored_file_name, active_version_id, processing_status FROM policies WHERE id = ?",
            (policy_id,),
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Policy document not found.")
        if not row["stored_file_name"]:
            raise HTTPException(status_code=400, detail="Original PDF file is unavailable for AI training.")
        pdf_path = _resolve_confined_upload_path(row["stored_file_name"])
        if not pdf_path.exists():
            raise HTTPException(status_code=404, detail="Original PDF file is missing from storage.")

        now_iso = iso_utc(utc_now())
        conn.execute(
            """
            UPDATE policies
            SET processing_status = 'processing', processing_progress = 15, processing_error = NULL, updated_at = ?
            WHERE id = ?
            """,
            (now_iso, policy_id),
        )
        if row["active_version_id"] is not None:
            conn.execute(
                """
                UPDATE policy_versions
                SET processing_status = 'processing', processing_progress = 15, processing_error = NULL
                WHERE id = ?
                """,
                (row["active_version_id"],),
            )
        conn.execute(
            "INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)",
            (admin["username"], "policy_training_started", _client_ip(request), f"Started AI training for {row['policy_code']} ({row['title']})"),
        )

    background_tasks.add_task(process_policy_document, policy_id)
    return {
        "message": f"AI training started for '{row['title']}'. Extracting pages, generating embeddings, and indexing into ChromaDB.",
        "policy_id": policy_id,
        "processing_status": "processing",
        "processing_progress": 15,
    }


@router.delete("/{policy_id}")
def delete_policy(
    policy_id: int,
    request: Request,
    admin: dict[str, Any] = Depends(require_role("hr_admin")),
) -> dict[str, str]:
    """Delete a policy, its stored PDF, SQLite metadata/chunks, and ChromaDB embeddings."""
    with db_session() as conn:
        row = conn.execute(
            "SELECT id, policy_code, title, stored_file_name FROM policies WHERE id = ?",
            (policy_id,),
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Policy document not found.")

        version_files = conn.execute(
            "SELECT stored_file_name FROM policy_versions WHERE policy_id = ? AND stored_file_name IS NOT NULL",
            (policy_id,),
        ).fetchall()
        files_to_remove = {r["stored_file_name"] for r in version_files if r["stored_file_name"]}
        if row["stored_file_name"]:
            files_to_remove.add(row["stored_file_name"])

        conn.execute("DELETE FROM policies WHERE id = ?", (policy_id,))
        conn.execute(
            "INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)",
            (admin["login_name"], "policy_deleted", _client_ip(request), f"Deleted policy {row['policy_code']}: {row['title']}"),
        )

    delete_policy_chunks(policy_id)

    for stored_name in files_to_remove:
        try:
            pdf_path = _resolve_confined_upload_path(stored_name)
            if pdf_path.exists():
                pdf_path.unlink()
        except Exception:
            pass

    return {"message": f"Policy '{row['title']}' and its indexed knowledge were permanently removed."}
