"""Database schema initialization and safe migrations for PolicyMind AI.

Supports:
- Stage 1–3: Auth, HR Dashboard, PDF Upload & Vector Indexing
- Stage 4: Individual Name/Username Login, Employee Account Management,
  Multi-Version Policy Revisions, Approval Workflow, and Active-Only Retrieval

Run directly to initialize or upgrade the SQLite database:
    python -m backend.database.init_db
"""

from __future__ import annotations

import sqlite3

from backend.config.settings import settings
from backend.database.connection import db_session

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    company_id TEXT NOT NULL UNIQUE COLLATE NOCASE,
    username TEXT UNIQUE COLLATE NOCASE,
    login_name TEXT UNIQUE COLLATE NOCASE,
    full_name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE COLLATE NOCASE,
    department TEXT NOT NULL DEFAULT 'General',
    role TEXT NOT NULL CHECK (role IN ('hr_admin', 'employee')),
    password_hash TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
    must_change_password INTEGER NOT NULL DEFAULT 0 CHECK (must_change_password IN (0, 1)),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    last_login_at TEXT
);

CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    token_hash TEXT NOT NULL UNIQUE,
    remember_me INTEGER NOT NULL DEFAULT 0 CHECK (remember_me IN (0, 1)),
    user_agent TEXT,
    ip_address TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    expires_at TEXT NOT NULL,
    revoked_at TEXT,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS auth_audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    company_id TEXT,
    event_type TEXT NOT NULL,
    ip_address TEXT,
    detail TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE TABLE IF NOT EXISTS policies (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    policy_code TEXT NOT NULL UNIQUE COLLATE NOCASE,
    title TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'General',
    department TEXT NOT NULL DEFAULT 'General',
    current_version TEXT NOT NULL DEFAULT '1.0',
    active_version_id INTEGER,
    effective_date TEXT,
    description TEXT,
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'draft', 'archived')),
    file_name TEXT,
    stored_file_name TEXT,
    file_size_bytes INTEGER NOT NULL DEFAULT 0,
    file_hash TEXT,
    page_count INTEGER NOT NULL DEFAULT 0,
    is_indexed INTEGER NOT NULL DEFAULT 0 CHECK (is_indexed IN (0, 1)),
    chunk_count INTEGER NOT NULL DEFAULT 0,
    processing_status TEXT NOT NULL DEFAULT 'uploaded' CHECK (
        processing_status IN (
            'uploaded',
            'processing',
            'extracting_text',
            'generating_embeddings',
            'indexing',
            'ready',
            'failed'
        )
    ),
    processing_progress INTEGER NOT NULL DEFAULT 0,
    processing_error TEXT,
    indexed_at TEXT,
    uploaded_by_user_id INTEGER,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    FOREIGN KEY (uploaded_by_user_id) REFERENCES users(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS policy_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    policy_id INTEGER NOT NULL,
    version TEXT NOT NULL,
    change_summary TEXT,
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'superseded', 'draft', 'archived')),
    approval_status TEXT NOT NULL DEFAULT 'approved' CHECK (approval_status IN ('pending_approval', 'approved', 'rejected')),
    approved_by_user_id INTEGER,
    approved_at TEXT,
    effective_date TEXT,
    file_name TEXT,
    stored_file_name TEXT,
    file_size_bytes INTEGER NOT NULL DEFAULT 0,
    file_hash TEXT,
    page_count INTEGER NOT NULL DEFAULT 0,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    processing_status TEXT NOT NULL DEFAULT 'ready',
    processing_progress INTEGER NOT NULL DEFAULT 100,
    processing_error TEXT,
    indexed_at TEXT,
    uploaded_by_user_id INTEGER,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    FOREIGN KEY (policy_id) REFERENCES policies(id) ON DELETE CASCADE,
    FOREIGN KEY (uploaded_by_user_id) REFERENCES users(id) ON DELETE SET NULL,
    FOREIGN KEY (approved_by_user_id) REFERENCES users(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS policy_chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    policy_id INTEGER NOT NULL,
    version_id INTEGER,
    is_active_version INTEGER NOT NULL DEFAULT 1 CHECK (is_active_version IN (0, 1)),
    chunk_index INTEGER NOT NULL,
    page_number INTEGER NOT NULL,
    section_heading TEXT,
    content TEXT NOT NULL,
    token_estimate INTEGER NOT NULL DEFAULT 0,
    vector_id TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    FOREIGN KEY (policy_id) REFERENCES policies(id) ON DELETE CASCADE,
    FOREIGN KEY (version_id) REFERENCES policy_versions(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS employee_questions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER,
    employee_company_id TEXT NOT NULL,
    question_text TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'General',
    answer_text TEXT,
    answer_status TEXT NOT NULL DEFAULT 'unanswered' CHECK (answer_status IN ('answered', 'unanswered', 'needs_review')),
    answered_by_source TEXT,
    asked_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    answered_at TEXT,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS indexing_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    policy_id INTEGER,
    version_id INTEGER,
    status TEXT NOT NULL DEFAULT 'idle' CHECK (status IN ('idle', 'indexing', 'completed', 'failed')),
    documents_indexed INTEGER NOT NULL DEFAULT 0,
    chunks_indexed INTEGER NOT NULL DEFAULT 0,
    detail TEXT,
    started_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    completed_at TEXT,
    FOREIGN KEY (policy_id) REFERENCES policies(id) ON DELETE SET NULL,
    FOREIGN KEY (version_id) REFERENCES policy_versions(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS organization_settings (
    setting_key TEXT PRIMARY KEY,
    setting_value TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    updated_by_user_id INTEGER,
    FOREIGN KEY (updated_by_user_id) REFERENCES users(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS ai_conversations (
    id TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL,
    title TEXT NOT NULL DEFAULT 'Policy Inquiry',
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS ai_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL,
    user_id INTEGER NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    rewritten_query TEXT,
    citations_json TEXT,
    grounded INTEGER NOT NULL DEFAULT 1 CHECK (grounded IN (0, 1)),
    model_used TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    FOREIGN KEY (conversation_id) REFERENCES ai_conversations(id) ON DELETE CASCADE,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_users_company_id ON users(company_id);
CREATE INDEX IF NOT EXISTS idx_sessions_token_hash ON sessions(token_hash);
CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON sessions(user_id);
CREATE INDEX IF NOT EXISTS idx_policies_status ON policies(status);
CREATE INDEX IF NOT EXISTS idx_policies_category ON policies(category);
CREATE INDEX IF NOT EXISTS idx_policies_file_hash ON policies(file_hash);
CREATE INDEX IF NOT EXISTS idx_policies_proc_status ON policies(processing_status);
CREATE INDEX IF NOT EXISTS idx_policy_versions_policy_id ON policy_versions(policy_id);
CREATE INDEX IF NOT EXISTS idx_policy_chunks_policy_id ON policy_chunks(policy_id);
CREATE INDEX IF NOT EXISTS idx_questions_status ON employee_questions(answer_status);
CREATE INDEX IF NOT EXISTS idx_questions_asked_at ON employee_questions(asked_at);
CREATE INDEX IF NOT EXISTS idx_audit_logs_created_at ON auth_audit_logs(created_at);
CREATE INDEX IF NOT EXISTS idx_ai_conversations_user_id ON ai_conversations(user_id, updated_at);
CREATE INDEX IF NOT EXISTS idx_ai_messages_conv_id ON ai_messages(conversation_id, id);
"""

USER_COLUMN_MIGRATIONS = [
    ("username", "TEXT"),
    ("login_name", "TEXT"),
    ("google_email", "TEXT"),
    ("google_sub", "TEXT"),
    ("must_change_password", "INTEGER NOT NULL DEFAULT 0"),
]

POLICY_COLUMN_MIGRATIONS = [
    ("department", "TEXT NOT NULL DEFAULT 'General'"),
    ("access_scope", "TEXT NOT NULL DEFAULT 'all_employees'"),
    ("active_version_id", "INTEGER"),
    ("effective_date", "TEXT"),
    ("description", "TEXT"),
    ("stored_file_name", "TEXT"),
    ("file_hash", "TEXT"),
    ("page_count", "INTEGER NOT NULL DEFAULT 0"),
    ("processing_status", "TEXT NOT NULL DEFAULT 'uploaded'"),
    ("processing_progress", "INTEGER NOT NULL DEFAULT 0"),
    ("processing_error", "TEXT"),
    ("indexed_at", "TEXT"),
]

POLICY_VERSION_COLUMN_MIGRATIONS = [
    ("file_hash", "TEXT"),
    ("approval_status", "TEXT NOT NULL DEFAULT 'approved'"),
    ("approved_by_user_id", "INTEGER"),
    ("approved_at", "TEXT"),
    ("effective_date", "TEXT"),
    ("stored_file_name", "TEXT"),
    ("file_size_bytes", "INTEGER NOT NULL DEFAULT 0"),
    ("page_count", "INTEGER NOT NULL DEFAULT 0"),
    ("chunk_count", "INTEGER NOT NULL DEFAULT 0"),
    ("processing_status", "TEXT NOT NULL DEFAULT 'ready'"),
    ("processing_progress", "INTEGER NOT NULL DEFAULT 100"),
    ("processing_error", "TEXT"),
    ("indexed_at", "TEXT"),
]

POLICY_CHUNK_COLUMN_MIGRATIONS = [
    ("version_id", "INTEGER"),
    ("is_active_version", "INTEGER NOT NULL DEFAULT 1"),
]

DEFAULT_SETTINGS = {
    "organization_name": "PolicyMind Enterprise",
    "ollama_model": settings.OLLAMA_MODEL,
    "embedding_model": settings.EMBEDDING_MODEL,
    "citation_mode": "strict",
    "session_timeout_hours": str(settings.SESSION_TTL_HOURS),
}


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    cols = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def _slugify_username(raw: str, user_id: int) -> str:
    import re

    slug = re.sub(r"[^a-z0-9._-]+", ".", (raw or "").strip().lower()).strip("._-")
    if len(slug) < 2:
        slug = f"user{user_id}"
    return slug[:36]


def _backfill_stage4_data(conn: sqlite3.Connection) -> None:
    """Safely populate unique username, login_name, and policy_versions links for pre-existing records."""
    # 1. Backfill login_name from full_name for existing accounts
    users_missing = conn.execute(
        "SELECT id, full_name, company_id FROM users WHERE login_name IS NULL OR TRIM(login_name) = ''"
    ).fetchall()
    for u in users_missing:
        candidate = (u["full_name"] or u["company_id"]).strip()
        conflict = conn.execute(
            "SELECT id FROM users WHERE LOWER(login_name) = LOWER(?) AND id != ?",
            (candidate, u["id"]),
        ).fetchone()
        if conflict:
            candidate = f"{candidate} ({u['id']})"
        conn.execute("UPDATE users SET login_name = ? WHERE id = ?", (candidate, u["id"]))

    # 2. Migrate usernames to role-based format (.hr / .employee) and backfill google_email
    all_users = conn.execute(
        "SELECT id, username, login_name, full_name, email, google_email, company_id, role FROM users ORDER BY id ASC"
    ).fetchall()
    for u in all_users:
        user_role = "hr_admin" if u["role"] == "hr_admin" else "employee"
        expected_suffix = ".hr" if user_role == "hr_admin" else ".employee"
        current_username = (u["username"] or "").strip().lower()

        if not current_username or not current_username.endswith(expected_suffix):
            first_token = _slugify_username(
                ((u["full_name"] or "").strip().split() or [""])[0], int(u["id"])
            )
            base_raw = current_username or u["login_name"] or u["full_name"] or u["company_id"]
            base = _slugify_username(base_raw, int(u["id"]))
            if base.endswith(".hr"):
                base = base[:-3].strip("._-")
            if base.endswith(".employee"):
                base = base[:-9].strip("._-")
            if len(base) < 2:
                base = f"user{u['id']}"

            candidate = (
                f"{first_token[:30]}{expected_suffix}"
                if len(first_token) >= 2 and not first_token.startswith("user")
                else f"{base[:30]}{expected_suffix}"
            )
            conflict = conn.execute(
                "SELECT id FROM users WHERE LOWER(username) = LOWER(?) AND id != ?",
                (candidate, u["id"]),
            ).fetchone()
            if conflict:
                candidate = f"{base[:26]}{expected_suffix}"
                conflict2 = conn.execute(
                    "SELECT id FROM users WHERE LOWER(username) = LOWER(?) AND id != ?",
                    (candidate, u["id"]),
                ).fetchone()
                if conflict2:
                    candidate = f"{base[:22]}.{u['id']}{expected_suffix}"
            conn.execute(
                "UPDATE users SET username = ?, login_name = ? WHERE id = ?",
                (candidate, candidate, u["id"]),
            )

        current_google_email = (u["google_email"] or "").strip().lower()
        current_email = (u["email"] or "").strip().lower()
        if not current_google_email and current_email and not current_email.endswith("@policymind.local"):
            email_conflict = conn.execute(
                "SELECT id FROM users WHERE LOWER(COALESCE(google_email, '')) = LOWER(?) AND id != ?",
                (current_email, u["id"]),
            ).fetchone()
            if not email_conflict:
                conn.execute(
                    "UPDATE users SET google_email = ? WHERE id = ?",
                    (current_email, u["id"]),
                )

    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_users_username ON users(username COLLATE NOCASE)"
    )
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_users_login_name ON users(login_name COLLATE NOCASE)"
    )
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_users_google_email ON users(google_email COLLATE NOCASE) WHERE google_email IS NOT NULL AND TRIM(google_email) != ''"
    )
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_users_google_sub ON users(google_sub) WHERE google_sub IS NOT NULL AND TRIM(google_sub) != ''"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_policy_chunks_version_active ON policy_chunks(version_id, is_active_version)"
    )

    # 2. Backfill policies <-> policy_versions <-> policy_chunks links for Stage 3 policies
    policies = conn.execute("SELECT * FROM policies").fetchall()
    for p in policies:
        if p["active_version_id"] is not None:
            continue
        pv = conn.execute(
            "SELECT * FROM policy_versions WHERE policy_id = ? ORDER BY id DESC LIMIT 1",
            (p["id"],),
        ).fetchone()
        if pv is None:
            cur = conn.execute(
                """
                INSERT INTO policy_versions (
                    policy_id, version, change_summary, status, approval_status,
                    approved_by_user_id, approved_at, effective_date, file_name,
                    stored_file_name, file_size_bytes, file_hash, page_count,
                    chunk_count, processing_status, processing_progress,
                    processing_error, indexed_at, uploaded_by_user_id, created_at
                )
                VALUES (?, ?, ?, 'active', 'approved', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    p["id"],
                    p["current_version"],
                    p["description"] or "Initial policy upload",
                    p["uploaded_by_user_id"],
                    p["indexed_at"] or p["created_at"],
                    p["effective_date"],
                    p["file_name"],
                    p["stored_file_name"],
                    p["file_size_bytes"] or 0,
                    p["file_hash"],
                    p["page_count"] or 0,
                    p["chunk_count"] or 0,
                    p["processing_status"],
                    p["processing_progress"] or 0,
                    p["processing_error"],
                    p["indexed_at"],
                    p["uploaded_by_user_id"],
                    p["created_at"],
                ),
            )
            version_id = int(cur.lastrowid)
        else:
            version_id = int(pv["id"])
            conn.execute(
                """
                UPDATE policy_versions
                SET stored_file_name = COALESCE(stored_file_name, ?),
                    file_size_bytes = CASE WHEN file_size_bytes = 0 THEN ? ELSE file_size_bytes END,
                    effective_date = COALESCE(effective_date, ?),
                    page_count = CASE WHEN page_count = 0 THEN ? ELSE page_count END,
                    chunk_count = CASE WHEN chunk_count = 0 THEN ? ELSE chunk_count END,
                    processing_status = ?,
                    processing_progress = ?,
                    processing_error = ?,
                    indexed_at = COALESCE(indexed_at, ?),
                    approval_status = COALESCE(approval_status, 'approved'),
                    approved_by_user_id = COALESCE(approved_by_user_id, ?),
                    approved_at = COALESCE(approved_at, ?)
                WHERE id = ?
                """,
                (
                    p["stored_file_name"],
                    p["file_size_bytes"] or 0,
                    p["effective_date"],
                    p["page_count"] or 0,
                    p["chunk_count"] or 0,
                    p["processing_status"],
                    p["processing_progress"] or 0,
                    p["processing_error"],
                    p["indexed_at"],
                    p["uploaded_by_user_id"],
                    p["indexed_at"] or p["created_at"],
                    version_id,
                ),
            )

        conn.execute(
            "UPDATE policies SET active_version_id = ? WHERE id = ?",
            (version_id, p["id"]),
        )
        conn.execute(
            """
            UPDATE policy_chunks
            SET version_id = ?, is_active_version = 1
            WHERE policy_id = ? AND version_id IS NULL
            """,
            (version_id, p["id"]),
        )


def init_database() -> None:
    """Create storage directories, initialize SQLite tables, and apply safe column upgrades."""
    settings.SQLITE_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    settings.CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)

    with db_session() as conn:
        conn.executescript(SCHEMA_SQL)
        for col, definition in USER_COLUMN_MIGRATIONS:
            _ensure_column(conn, "users", col, definition)
        for col, definition in POLICY_COLUMN_MIGRATIONS:
            _ensure_column(conn, "policies", col, definition)
        for col, definition in POLICY_VERSION_COLUMN_MIGRATIONS:
            _ensure_column(conn, "policy_versions", col, definition)
        for col, definition in POLICY_CHUNK_COLUMN_MIGRATIONS:
            _ensure_column(conn, "policy_chunks", col, definition)
        _ensure_column(conn, "indexing_runs", "policy_id", "INTEGER")
        _ensure_column(conn, "indexing_runs", "version_id", "INTEGER")

        _backfill_stage4_data(conn)

        for key, value in DEFAULT_SETTINGS.items():
            conn.execute(
                """
                INSERT OR IGNORE INTO organization_settings (setting_key, setting_value)
                VALUES (?, ?)
                """,
                (key, value),
            )


if __name__ == "__main__":
    init_database()
    print(f"PolicyMind AI database initialized at: {settings.SQLITE_DB_PATH}")
