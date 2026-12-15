"""FastAPI authentication, CSRF, and role-based access control dependencies."""

from __future__ import annotations

from typing import Any, Callable

from fastapi import Depends, HTTPException, Request, status

from backend.auth.security import hash_token, parse_iso_utc, utc_now
from backend.config.settings import settings
from backend.database.connection import db_session


def extract_session_token(request: Request) -> tuple[str | None, bool]:
    """Extract session token from Bearer header or HttpOnly cookie."""
    auth_header = request.headers.get("Authorization", "")
    if auth_header.startswith("Bearer "):
        token = auth_header[7:].strip()
        if token:
            return token, False

    cookie_token = request.cookies.get(settings.SESSION_COOKIE_NAME)
    if cookie_token:
        return cookie_token.strip(), True

    return None, False


def verify_csrf_if_cookie(request: Request, from_cookie: bool) -> None:
    """Protect cookie-authenticated state-changing endpoints against CSRF."""
    if not from_cookie:
        return
    if request.method.upper() in {"GET", "HEAD", "OPTIONS"}:
        return

    requested_with = request.headers.get("X-Requested-With", "")
    if requested_with != "PolicyMind-Client":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Missing required security header for session request.",
        )


def resolve_user_from_token(token: str) -> dict[str, Any] | None:
    """Look up active, non-expired session and user in SQLite."""
    token_hash = hash_token(token)
    with db_session() as conn:
        row = conn.execute(
            """
            SELECT
                s.id AS session_id,
                s.expires_at,
                s.revoked_at,
                u.id,
                u.company_id,
                COALESCE(u.username, u.login_name, u.full_name) AS username,
                COALESCE(u.login_name, u.username, u.full_name) AS login_name,
                u.full_name,
                u.email,
                u.google_email,
                u.department,
                u.role,
                u.is_active,
                COALESCE(u.must_change_password, 0) AS must_change_password,
                u.created_at,
                u.last_login_at
            FROM sessions s
            INNER JOIN users u ON u.id = s.user_id
            WHERE s.token_hash = ?
            LIMIT 1
            """,
            (token_hash,),
        ).fetchone()

        if row is None:
            return None
        if row["revoked_at"] is not None or row["is_active"] != 1:
            return None
        if parse_iso_utc(row["expires_at"]) <= utc_now():
            conn.execute(
                "UPDATE sessions SET revoked_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now') WHERE id = ?",
                (row["session_id"],),
            )
            return None

        return {
            "id": row["id"],
            "session_id": row["session_id"],
            "company_id": row["company_id"],
            "username": row["username"],
            "login_name": row["login_name"],
            "full_name": row["full_name"],
            "email": row["email"],
            "google_email": row["google_email"],
            "department": row["department"],
            "role": row["role"],
            "is_active": bool(row["is_active"]),
            "must_change_password": bool(row["must_change_password"]),
            "created_at": row["created_at"],
            "last_login_at": row["last_login_at"],
        }


def get_optional_user(request: Request) -> dict[str, Any] | None:
    """Return authenticated user dict if valid session exists, otherwise None."""
    token, _ = extract_session_token(request)
    if not token:
        return None
    return resolve_user_from_token(token)


def get_current_user(request: Request) -> dict[str, Any]:
    """Require an authenticated active user and validate CSRF for cookie mutations."""
    token, from_cookie = extract_session_token(request)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please sign in.",
        )

    verify_csrf_if_cookie(request, from_cookie)

    user = resolve_user_from_token(token)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session expired or invalid. Please sign in again.",
        )
    return user


def require_role(*allowed_roles: str) -> Callable[..., dict[str, Any]]:
    """Create a FastAPI dependency enforcing one or more allowed roles."""

    def _role_guard(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
        if user["role"] not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have permission to access this resource.",
            )
        return user

    return _role_guard
