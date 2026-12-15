"""Authentication API routes for PolicyMind AI (Individual Accounts & Role-Based Login).

Provides:
- Initial HR Admin bootstrap (atomically locked after first admin exists)
- Unique Username or Full Name + Password authentication (no Company ID required)
- Automatic role detection from backend SQLite account record
- Remember Me persistent sessions
- Self-service password change for authenticated users
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import html
import json
import secrets
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from backend.auth.dependencies import extract_session_token, get_current_user
from backend.auth.security import (
    build_default_email,
    format_and_validate_role_username,
    generate_internal_account_code,
    generate_session_token,
    generate_unique_employee_username,
    hash_password,
    hash_token,
    iso_utc,
    normalize_login_name,
    session_expiry_iso,
    utc_now,
    validate_department,
    validate_email,
    validate_login_name,
    validate_password_strength,
    verify_password,
)
from backend.config.settings import settings
from backend.database.connection import db_session

router = APIRouter(prefix="/api/auth", tags=["authentication"])

_failed_attempts: dict[str, list[float]] = defaultdict(list)
RATE_LIMIT_WINDOW_SECONDS = 600
RATE_LIMIT_MAX_ATTEMPTS = 7

OAUTH_STATE_COOKIE_NAME = "oauth_state_nonce"
OAUTH_STATE_TTL_SECONDS = 600
OAUTH_STATE_MAX_ENTRIES = 1000
_oauth_states: dict[str, dict[str, Any]] = {}

GOOGLE_AUTH_ENDPOINT = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
GOOGLE_TOKENINFO_ENDPOINT = "https://oauth2.googleapis.com/tokeninfo"
GOOGLE_USERINFO_ENDPOINT = "https://openidconnect.googleapis.com/v1/userinfo"
VALID_GOOGLE_ISSUERS = {"https://accounts.google.com", "accounts.google.com"}


class SetupAdminPayload(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=80)
    username: str | None = Field(default=None, max_length=45)
    login_name: str | None = Field(default=None, max_length=80)
    email: str | None = Field(default=None, max_length=120)
    google_email: str | None = Field(default=None, max_length=120)
    department: str = Field(default="Human Resources", min_length=2, max_length=60)
    password: str | None = Field(default=None, max_length=128)


class LoginPayload(BaseModel):
    username: str | None = Field(default=None, max_length=80)
    identifier: str | None = Field(default=None, max_length=80)
    login_name: str | None = Field(default=None, max_length=80)
    login_type: str = Field(default="hr_admin", max_length=20)
    remember_me: bool = False


class EmployeeLoginPayload(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=80)
    department: str = Field(..., min_length=2, max_length=60)
    remember_me: bool = False


class ChangePasswordPayload(BaseModel):
    current_password: str = Field(..., min_length=1, max_length=128)
    new_password: str = Field(..., min_length=8, max_length=128)


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "127.0.0.1"


def _is_https_request(request: Request) -> bool:
    proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    if proto == "https" or request.url.scheme.lower() == "https":
        return True
    origin = request.headers.get("origin", "").lower()
    referer = request.headers.get("referer", "").lower()
    return origin.startswith("https://") or referer.startswith("https://")


def _check_rate_limit(key: str) -> None:
    now = time.time()
    recent = [t for t in _failed_attempts[key] if now - t < RATE_LIMIT_WINDOW_SECONDS]
    _failed_attempts[key] = recent
    if len(recent) >= RATE_LIMIT_MAX_ATTEMPTS:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many unsuccessful sign-in attempts. Please wait a few minutes and try again.",
        )


def _record_failed_attempt(key: str) -> None:
    _failed_attempts[key].append(time.time())


def _clear_failed_attempts(key: str) -> None:
    _failed_attempts.pop(key, None)


def _set_session_cookie(
    response: Response,
    request: Request,
    token: str,
    remember_me: bool,
) -> None:
    max_age = (
        settings.REMEMBER_ME_TTL_HOURS * 3600
        if remember_me
        else settings.SESSION_TTL_HOURS * 3600
    )
    is_https = _is_https_request(request)
    cookie_parts = [
        f"{settings.SESSION_COOKIE_NAME}={token}",
        "Path=/",
        "HttpOnly",
        f"Max-Age={max_age}",
    ]
    if is_https:
        cookie_parts.extend(["Secure", "SameSite=None"])
    else:
        cookie_parts.append("SameSite=Lax")
    response.headers.append("Set-Cookie", "; ".join(cookie_parts))


def _clear_session_cookie(response: Response, request: Request) -> None:
    is_https = _is_https_request(request)
    cookie_parts = [
        f"{settings.SESSION_COOKIE_NAME}=",
        "Path=/",
        "HttpOnly",
        "Max-Age=0",
    ]
    if is_https:
        cookie_parts.extend(["Secure", "SameSite=None"])
    else:
        cookie_parts.append("SameSite=Lax")
    response.headers.append("Set-Cookie", "; ".join(cookie_parts))


def _set_oauth_state_cookie(response: Response, request: Request, nonce: str) -> None:
    cookie_parts = [
        f"{OAUTH_STATE_COOKIE_NAME}={nonce}",
        "Path=/auth/callback",
        "HttpOnly",
        f"Max-Age={OAUTH_STATE_TTL_SECONDS}",
    ]
    if _is_https_request(request):
        cookie_parts.extend(["Secure", "SameSite=None"])
    else:
        cookie_parts.append("SameSite=Lax")
    response.headers.append("Set-Cookie", "; ".join(cookie_parts))


def _clear_oauth_state_cookie(response: Response, request: Request) -> None:
    cookie_parts = [
        f"{OAUTH_STATE_COOKIE_NAME}=",
        "Path=/auth/callback",
        "HttpOnly",
        "Max-Age=0",
    ]
    if _is_https_request(request):
        cookie_parts.extend(["Secure", "SameSite=None"])
    else:
        cookie_parts.append("SameSite=Lax")
    response.headers.append("Set-Cookie", "; ".join(cookie_parts))


def _google_redirect_uri() -> str:
    return f"{settings.APP_URL.rstrip('/')}/auth/callback"


def _dashboard_url_for_role(role: str) -> str:
    return "/hr-dashboard" if role == "hr_admin" else "/employee-dashboard"


def _revoke_existing_session(conn: sqlite3.Connection, request: Request) -> None:
    """Revoke any existing session cookie so switching between HR and Employee login is clean."""
    existing_token, _ = extract_session_token(request)
    if existing_token:
        conn.execute(
            "UPDATE sessions SET revoked_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now') WHERE token_hash = ? AND revoked_at IS NULL",
            (hash_token(existing_token),),
        )


@router.get("/setup-status")
def get_setup_status() -> dict[str, bool]:
    """Check whether an initial HR Admin account has already been configured."""
    with db_session() as conn:
        row = conn.execute(
            "SELECT COUNT(1) AS cnt FROM users WHERE role = 'hr_admin'"
        ).fetchone()
        initialized = bool(row and row["cnt"] > 0)
    return {"initialized": initialized}


@router.post("/setup-admin", status_code=status.HTTP_201_CREATED)
def setup_initial_admin(
    payload: SetupAdminPayload,
    request: Request,
    response: Response,
) -> dict[str, Any]:
    """One-time atomic creation of the first HR / Admin account using role-based .hr username."""
    try:
        full_name = validate_login_name(payload.full_name)
        raw_username = (payload.username or payload.login_name or "").strip()
        username = format_and_validate_role_username(raw_username, full_name, "hr_admin")
        if payload.password and payload.password.strip():
            validate_password_strength(payload.password)
            password_to_hash = payload.password
        else:
            password_to_hash = generate_session_token()
        internal_code = generate_internal_account_code("hr_admin")
        raw_google_email = (
            payload.google_email if payload.google_email is not None else (payload.email or "")
        ).strip()
        google_email = validate_email(raw_google_email) if raw_google_email else None
        email = google_email or build_default_email(username, internal_code)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    department = payload.department.strip() or "Human Resources"
    password_hash = hash_password(password_to_hash)
    ip_addr = _client_ip(request)
    now_iso = iso_utc(utc_now())

    with db_session() as conn:
        conn.execute("BEGIN IMMEDIATE")
        existing = conn.execute(
            "SELECT COUNT(1) AS cnt FROM users WHERE role = 'hr_admin'"
        ).fetchone()
        if existing and existing["cnt"] > 0:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Initial HR Admin setup has already been completed. Please sign in.",
            )

        try:
            cursor = conn.execute(
                """
                INSERT INTO users (
                    company_id, username, login_name, full_name, email, google_email, department, role,
                    password_hash, is_active, must_change_password, last_login_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, 'hr_admin', ?, 1, 0, ?)
                """,
                (
                    internal_code,
                    username,
                    username,
                    full_name,
                    email,
                    google_email,
                    department,
                    password_hash,
                    now_iso,
                ),
            )
            user_id = cursor.lastrowid
        except sqlite3.IntegrityError:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An account with this username or Google email is already registered.",
            )

        _revoke_existing_session(conn, request)
        raw_token = generate_session_token()
        expires_at = session_expiry_iso(
            remember_me=False,
            default_hours=settings.SESSION_TTL_HOURS,
            remember_hours=settings.REMEMBER_ME_TTL_HOURS,
        )
        conn.execute(
            """
            INSERT INTO sessions (user_id, token_hash, remember_me, user_agent, ip_address, expires_at)
            VALUES (?, ?, 0, ?, ?, ?)
            """,
            (
                user_id,
                hash_token(raw_token),
                request.headers.get("user-agent", "")[:240],
                ip_addr,
                expires_at,
            ),
        )
        conn.execute(
            "INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)",
            (username, "initial_admin_setup", ip_addr, f"Primary HR Admin created ({full_name})"),
        )

    _set_session_cookie(response, request, raw_token, remember_me=False)
    return {
        "message": f"Initial HR Admin account created ({username}).",
        "redirect_url": _dashboard_url_for_role("hr_admin"),
        "user": {
            "id": user_id,
            "username": username,
            "login_name": username,
            "full_name": full_name,
            "email": email,
            "google_email": google_email,
            "department": department,
            "role": "hr_admin",
            "must_change_password": False,
        },
    }


@router.post("/login")
def login(
    payload: LoginPayload,
    request: Request,
    response: Response,
) -> dict[str, Any]:
    """Authenticate an HR/Admin (`.hr`) or Employee (`.employee`) using role-based username only."""
    raw_username = payload.username or payload.identifier or payload.login_name or ""
    identifier = normalize_login_name(raw_username).lstrip("@").strip().lower()

    login_type = (payload.login_type or "hr_admin").strip().lower()
    if login_type in {"hr", "admin", "hr_admin"}:
        login_type = "hr_admin"
    elif login_type in {"employee", "staff"}:
        login_type = "employee"
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Login type must be 'hr_admin' (HR Login) or 'employee' (Employee Login).",
        )

    if len(identifier) < 2:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Please enter your registered HR username (e.g. mahesh.hr)."
                if login_type == "hr_admin"
                else "Please enter your registered employee username (e.g. ravi.employee)."
            ),
        )

    if login_type == "hr_admin":
        if identifier.endswith(".employee"):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied. Employee usernames ('.employee') cannot use HR Login. Please switch to Employee Login.",
            )
        if not identifier.endswith(".hr"):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="HR Login accepts only '.hr' usernames (for example, mahesh.hr). Please enter your registered HR username.",
            )
    else:
        if identifier.endswith(".hr"):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied. HR usernames ('.hr') cannot use Employee Login. Please switch to HR Login.",
            )
        if not identifier.endswith(".employee"):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Employee Login accepts only '.employee' usernames (for example, ravi.employee). Please enter your registered employee username.",
            )

    ip_addr = _client_ip(request)
    rate_key = f"{ip_addr}:{login_type}:{identifier}"
    _check_rate_limit(rate_key)

    with db_session() as conn:
        user = conn.execute(
            """
            SELECT
                id, company_id,
                COALESCE(username, login_name, full_name) AS username,
                COALESCE(login_name, username, full_name) AS login_name,
                full_name, email, google_email, department, role, is_active,
                COALESCE(must_change_password, 0) AS must_change_password
            FROM users
            WHERE LOWER(COALESCE(username, '')) = LOWER(?)
               OR LOWER(COALESCE(login_name, '')) = LOWER(?)
            LIMIT 1
            """,
            (identifier, identifier),
        ).fetchone()

        if user is None:
            _record_failed_attempt(rate_key)
            conn.execute(
                "INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)",
                (identifier, "login_failed", ip_addr, f"Unknown username ({login_type})"),
            )
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Username not found. Please check your registered username or contact HR.",
            )

        if user["is_active"] != 1:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="This account has been deactivated. Contact HR for assistance.",
            )

        expected_suffix = ".hr" if user["role"] == "hr_admin" else ".employee"
        if user["role"] != login_type or not identifier.endswith(expected_suffix):
            _record_failed_attempt(rate_key)
            conn.execute(
                "INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)",
                (user["username"], "login_role_denied", ip_addr, f"Role mismatch ({login_type} vs {user['role']})"),
            )
            if login_type == "hr_admin":
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Access denied. This username belongs to an Employee account and cannot use HR Login. Please switch to Employee Login.",
                )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied. This username belongs to an HR Admin account and cannot use Employee Login. Please switch to HR Login.",
            )

        _clear_failed_attempts(rate_key)
        raw_token = generate_session_token()
        expires_at = session_expiry_iso(
            remember_me=payload.remember_me,
            default_hours=settings.SESSION_TTL_HOURS,
            remember_hours=settings.REMEMBER_ME_TTL_HOURS,
        )
        now_iso = iso_utc(utc_now())
        _revoke_existing_session(conn, request)

        conn.execute(
            """
            INSERT INTO sessions (user_id, token_hash, remember_me, user_agent, ip_address, expires_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                user["id"],
                hash_token(raw_token),
                1 if payload.remember_me else 0,
                request.headers.get("user-agent", "")[:240],
                ip_addr,
                expires_at,
            ),
        )
        conn.execute(
            "UPDATE users SET last_login_at = ?, updated_at = ? WHERE id = ?",
            (now_iso, now_iso, user["id"]),
        )
        conn.execute(
            "INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)",
            (user["username"], "login_success", ip_addr, f"Role-based username login ({user['role']})"),
        )

    _set_session_cookie(response, request, raw_token, remember_me=payload.remember_me)
    return {
        "message": "Signed in successfully.",
        "redirect_url": _dashboard_url_for_role(user["role"]),
        "user": {
            "id": user["id"],
            "username": user["username"],
            "login_name": user["login_name"],
            "full_name": user["full_name"],
            "email": user["email"],
            "google_email": user["google_email"],
            "department": user["department"],
            "role": user["role"],
            "must_change_password": False,
        },
    }


@router.post("/employee-login")
def employee_login(
    payload: EmployeeLoginPayload,
    request: Request,
    response: Response,
) -> dict[str, Any]:
    """Employee self-entry login using Full Name + Department (strictly employee role only)."""
    raw_name = (payload.full_name or "").strip()
    lowered_name = raw_name.lstrip("@").lower()
    if lowered_name.endswith(".hr"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied. HR Admin accounts cannot sign in through Employee Login. Please switch to HR Login.",
        )

    try:
        full_name = validate_login_name(raw_name)
        department = validate_department(payload.department)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    ip_addr = _client_ip(request)
    now_iso = iso_utc(utc_now())
    raw_token = generate_session_token()
    expires_at = session_expiry_iso(
        remember_me=payload.remember_me,
        default_hours=settings.SESSION_TTL_HOURS,
        remember_hours=settings.REMEMBER_ME_TTL_HOURS,
    )
    is_new_account = False

    with db_session() as conn:
        conn.execute("BEGIN IMMEDIATE")
        existing = conn.execute(
            """
            SELECT id, username, full_name, email, google_email, department, role, is_active, created_at
            FROM users
            WHERE role = 'employee'
              AND (LOWER(COALESCE(username, '')) = LOWER(?) OR LOWER(COALESCE(login_name, '')) = LOWER(?))
            LIMIT 1
            """,
            (lowered_name, lowered_name),
        ).fetchone()

        if existing is None:
            existing = conn.execute(
                """
                SELECT id, username, full_name, email, google_email, department, role, is_active, created_at
                FROM users
                WHERE role = 'employee'
                  AND LOWER(TRIM(full_name)) = LOWER(?)
                  AND LOWER(TRIM(department)) = LOWER(?)
                ORDER BY id ASC
                LIMIT 1
                """,
                (full_name, department),
            ).fetchone()

        if existing is None:
            existing = conn.execute(
                """
                SELECT id, username, full_name, email, google_email, department, role, is_active, created_at
                FROM users
                WHERE role = 'employee'
                  AND LOWER(TRIM(full_name)) = LOWER(?)
                  AND last_login_at IS NULL
                  AND LOWER(TRIM(department)) IN ('general', 'operations', '')
                ORDER BY id ASC
                LIMIT 1
                """,
                (full_name,),
            ).fetchone()

        if existing is not None:
            if existing["is_active"] != 1:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="This account has been deactivated. Contact HR for assistance.",
                )
            updated_dept = (
                department
                if str(existing["department"] or "").lower() != department.lower()
                else existing["department"]
            )
            conn.execute(
                "UPDATE users SET department = ?, last_login_at = ?, updated_at = ? WHERE id = ?",
                (updated_dept, now_iso, now_iso, existing["id"]),
            )
            user_data = {
                "id": existing["id"],
                "username": existing["username"],
                "login_name": existing["username"],
                "full_name": existing["full_name"],
                "email": existing["email"],
                "google_email": existing["google_email"],
                "department": updated_dept,
                "role": "employee",
                "created_at": existing["created_at"],
                "last_login_at": now_iso,
                "must_change_password": False,
            }
        else:
            unique_username = generate_unique_employee_username(conn, full_name)
            internal_code = generate_internal_account_code("employee")
            internal_email = build_default_email(unique_username, internal_code)
            password_hash = hash_password(generate_session_token())

            cur = conn.execute(
                """
                INSERT INTO users (
                    company_id, username, login_name, full_name, email, google_email,
                    department, role, password_hash, is_active, must_change_password,
                    created_at, updated_at, last_login_at
                )
                VALUES (?, ?, ?, ?, ?, NULL, ?, 'employee', ?, 1, 0, ?, ?, ?)
                """,
                (
                    internal_code,
                    unique_username,
                    unique_username,
                    full_name,
                    internal_email,
                    department,
                    password_hash,
                    now_iso,
                    now_iso,
                    now_iso,
                ),
            )
            is_new_account = True
            user_data = {
                "id": int(cur.lastrowid),
                "username": unique_username,
                "login_name": unique_username,
                "full_name": full_name,
                "email": internal_email,
                "google_email": None,
                "department": department,
                "role": "employee",
                "created_at": now_iso,
                "last_login_at": now_iso,
                "must_change_password": False,
            }
            conn.execute(
                "INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)",
                (
                    unique_username,
                    "employee_auto_registered",
                    ip_addr,
                    f"New employee portal sign-in: {full_name} ({department}) -> {unique_username}",
                ),
            )

        _revoke_existing_session(conn, request)
        conn.execute(
            """
            INSERT INTO sessions (user_id, token_hash, remember_me, user_agent, ip_address, expires_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                user_data["id"],
                hash_token(raw_token),
                1 if payload.remember_me else 0,
                request.headers.get("user-agent", "")[:240],
                ip_addr,
                expires_at,
            ),
        )
        conn.execute(
            "INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)",
            (
                user_data["username"],
                "login_success",
                ip_addr,
                f"Employee name & department login ({user_data['department']})",
            ),
        )

    _set_session_cookie(response, request, raw_token, remember_me=payload.remember_me)
    return {
        "message": (
            f"Welcome, {user_data['full_name']}! Your employee username is {user_data['username']}."
            if is_new_account
            else f"Welcome back, {user_data['full_name']} ({user_data['username']})."
        ),
        "redirect_url": "/employee-dashboard",
        "is_new_account": is_new_account,
        "auth_mode": "employee_name_department",
        "user": user_data,
    }


def _render_oauth_callback_html(payload: dict[str, Any]) -> str:
    safe_json = json.dumps(payload).replace("<", "\\u003c")
    is_success = payload.get("type") == "OAUTH_AUTH_SUCCESS"
    title_text = "Sign-In Verified" if is_success else "Sign-In Denied"
    msg = (
        "Authentication complete. Returning to PolicyMind AI..."
        if is_success
        else str(payload.get("error") or "Google sign-in could not be completed.")
    )
    escaped_msg = html.escape(msg)
    redirect_url = html.escape(str(payload.get("redirect_url") or "/login"))
    btn_label = "Continue to PolicyMind AI" if is_success else "Return to Sign In"
    title_color = "#0f5c45" if is_success else "#b42318"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="UTF-8"><title>PolicyMind AI — {title_text}</title>
<style>body{{margin:0;min-height:100vh;display:grid;place-items:center;font-family:system-ui,sans-serif;background:#0f5c45;padding:24px}}
.card{{max-width:420px;width:100%;background:#fff;color:#102a21;border-radius:16px;padding:28px;text-align:center;box-shadow:0 24px 48px rgba(4,24,18,.35)}}
h1{{margin:0 0 10px;font-size:1.15rem;color:{title_color}}}p{{margin:0;font-size:.92rem;line-height:1.5;color:#425750}}
a{{margin-top:18px;display:inline-block;padding:10px 18px;border-radius:8px;background:#f28c28;color:#fff;text-decoration:none;font-weight:600;font-size:.88rem}}</style>
</head><body><div class="card"><h1>{title_text}</h1><p>{escaped_msg}</p><a href="{redirect_url}">{btn_label}</a></div>
<script>(function(){{var p={safe_json};try{{if(window.opener&&!window.opener.closed){{window.opener.postMessage(p,window.location.origin);window.close();return;}}}}catch(e){{}}if(p.type==='OAUTH_AUTH_SUCCESS'&&p.redirect_url){{window.location.replace(p.redirect_url);}}}})();</script>
</body></html>"""


@router.get("/google/status")
def google_oauth_status() -> dict[str, Any]:
    """Report whether Google OAuth 2.0 credentials are configured on the backend."""
    return {
        "configured": bool(settings.GOOGLE_CLIENT_ID and settings.GOOGLE_CLIENT_SECRET),
        "redirect_uri": _google_redirect_uri(),
    }


@router.get("/google/url")
@router.get("/url")
def get_google_auth_url(
    request: Request,
    response: Response,
    login_type: str = "hr_admin",
    remember_me: bool = False,
) -> dict[str, str]:
    """Generate a Google OAuth 2.0 / OIDC authorization URL with PKCE and browser-bound CSRF nonce."""
    if not settings.GOOGLE_CLIENT_ID or not settings.GOOGLE_CLIENT_SECRET:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Google Sign-In is not configured yet. Set GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET in .env.",
        )

    norm_type = (login_type or "hr_admin").strip().lower()
    if norm_type in {"hr", "admin", "hr_admin"}:
        norm_type = "hr_admin"
    elif norm_type in {"employee", "staff"}:
        norm_type = "employee"
    else:
        raise HTTPException(status_code=400, detail="Invalid login_type. Use 'hr_admin' or 'employee'.")

    now = time.time()
    for k in [k for k, v in _oauth_states.items() if v["expires_at"] <= now]:
        _oauth_states.pop(k, None)
    while len(_oauth_states) >= OAUTH_STATE_MAX_ENTRIES:
        _oauth_states.pop(next(iter(_oauth_states)))

    state = secrets.token_urlsafe(24)
    nonce = secrets.token_urlsafe(24)
    code_verifier = secrets.token_urlsafe(32)
    code_challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(code_verifier.encode("utf-8")).digest())
        .rstrip(b"=")
        .decode("ascii")
    )

    _oauth_states[state] = {
        "nonce_hash": hashlib.sha256(nonce.encode("utf-8")).hexdigest(),
        "login_type": norm_type,
        "remember_me": bool(remember_me),
        "code_verifier": code_verifier,
        "expires_at": now + OAUTH_STATE_TTL_SECONDS,
    }
    _set_oauth_state_cookie(response, request, nonce)

    params = urllib.parse.urlencode(
        {
            "client_id": settings.GOOGLE_CLIENT_ID,
            "redirect_uri": _google_redirect_uri(),
            "response_type": "code",
            "scope": "openid email profile",
            "access_type": "online",
            "prompt": "select_account",
            "state": state,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
        }
    )
    return {"url": f"{GOOGLE_AUTH_ENDPOINT}?{params}", "login_type": norm_type}


def handle_google_oauth_callback(request: Request) -> HTMLResponse:
    """Verify Google OAuth callback, match pre-registered SQLite user, enforce role, and issue session."""
    ip_addr = _client_ip(request)
    cookie_nonce = request.cookies.get(OAUTH_STATE_COOKIE_NAME, "")

    def error_response(status_code: int, message: str) -> HTMLResponse:
        resp = HTMLResponse(
            content=_render_oauth_callback_html({"type": "OAUTH_AUTH_ERROR", "error": message}),
            status_code=status_code,
        )
        _clear_oauth_state_cookie(resp, request)
        return resp

    oauth_err = request.query_params.get("error", "").strip()
    if oauth_err:
        msg = (
            "Google sign-in was cancelled. You can try again or continue with your username."
            if oauth_err == "access_denied"
            else "Google sign-in could not be completed. Please try again."
        )
        return error_response(400, msg)

    code = request.query_params.get("code", "").strip()
    state = request.query_params.get("state", "").strip()
    entry = _oauth_states.pop(state, None) if state else None
    incoming_hash = hashlib.sha256(cookie_nonce.encode("utf-8")).hexdigest() if cookie_nonce else ""
    if (
        not code
        or entry is None
        or entry["expires_at"] <= time.time()
        or not hmac.compare_digest(incoming_hash, entry["nonce_hash"])
    ):
        return error_response(
            400,
            "Google sign-in session expired or failed security verification. Please click Continue with Google again.",
        )

    if not settings.GOOGLE_CLIENT_ID or not settings.GOOGLE_CLIENT_SECRET:
        return error_response(500, "Google OAuth credentials are not configured on the server.")

    try:
        token_data = urllib.parse.urlencode(
            {
                "code": code,
                "client_id": settings.GOOGLE_CLIENT_ID,
                "client_secret": settings.GOOGLE_CLIENT_SECRET,
                "redirect_uri": _google_redirect_uri(),
                "grant_type": "authorization_code",
                "code_verifier": entry["code_verifier"],
            }
        ).encode("utf-8")
        token_req = urllib.request.Request(
            GOOGLE_TOKEN_ENDPOINT,
            data=token_data,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        with urllib.request.urlopen(token_req, timeout=15) as token_resp:
            token_json = json.loads(token_resp.read().decode("utf-8"))

        id_token = token_json.get("id_token") or ""
        access_token = token_json.get("access_token") or ""
        if id_token:
            info_url = f"{GOOGLE_TOKENINFO_ENDPOINT}?id_token={urllib.parse.quote(id_token)}"
            with urllib.request.urlopen(info_url, timeout=15) as info_resp:
                claims = json.loads(info_resp.read().decode("utf-8"))
            if claims.get("aud") != settings.GOOGLE_CLIENT_ID:
                raise ValueError("Google token audience mismatch. Sign-in rejected.")
            if claims.get("iss") not in VALID_GOOGLE_ISSUERS:
                raise ValueError("Invalid Google token issuer. Sign-in rejected.")
        elif access_token:
            u_req = urllib.request.Request(
                GOOGLE_USERINFO_ENDPOINT,
                headers={"Authorization": f"Bearer {access_token}"},
            )
            with urllib.request.urlopen(u_req, timeout=15) as u_resp:
                claims = json.loads(u_resp.read().decode("utf-8"))
        else:
            raise ValueError("Google did not return a verifiable identity token.")

        email_verified = str(claims.get("email_verified", "")).lower() == "true"
        verified_email = str(claims.get("email") or "").strip().lower()
        verified_sub = str(claims.get("sub") or "").strip()
        if not verified_email or not verified_sub or not email_verified:
            raise ValueError("Your Google account must have a verified email address to sign in.")
    except (urllib.error.URLError, ValueError, KeyError, json.JSONDecodeError) as exc:
        return error_response(400, str(exc) or "Unable to verify your Google sign-in token.")

    login_type = entry["login_type"]
    remember_me = bool(entry["remember_me"])

    with db_session() as conn:
        user = conn.execute(
            """
            SELECT id, company_id,
                   COALESCE(username, login_name, full_name) AS username,
                   COALESCE(login_name, username, full_name) AS login_name,
                   full_name, email, google_email, google_sub, department, role, is_active
            FROM users
            WHERE LOWER(COALESCE(google_email, '')) = LOWER(?)
               OR (LOWER(email) = LOWER(?) AND LOWER(email) NOT LIKE '%@policymind.local')
            LIMIT 1
            """,
            (verified_email, verified_email),
        ).fetchone()

        if user is None:
            conn.execute(
                "INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)",
                (verified_email, "google_login_denied", ip_addr, "Unregistered Google account"),
            )
            return error_response(403, "Your Google account is not registered. Please contact HR.")

        if user["is_active"] != 1:
            return error_response(403, "This account has been deactivated. Contact HR for assistance.")

        if user["role"] != login_type:
            detail = (
                "Access denied. This Google account belongs to an Employee and cannot use HR Login. Please switch to Employee Login."
                if login_type == "hr_admin"
                else "Access denied. This Google account belongs to an HR Admin and cannot use Employee Login. Please switch to HR Login."
            )
            return error_response(403, detail)

        existing_sub = (user["google_sub"] or "").strip()
        if existing_sub and existing_sub != verified_sub:
            return error_response(
                403,
                "This Google account identity does not match the linked account record. Please contact HR.",
            )

        sub_conflict = conn.execute(
            "SELECT id FROM users WHERE google_sub = ? AND id != ? LIMIT 1",
            (verified_sub, user["id"]),
        ).fetchone()
        if sub_conflict:
            return error_response(
                409,
                "This Google account is already linked to another user. Please contact HR.",
            )

        raw_token = generate_session_token()
        expires_at = session_expiry_iso(
            remember_me=remember_me,
            default_hours=settings.SESSION_TTL_HOURS,
            remember_hours=settings.REMEMBER_ME_TTL_HOURS,
        )
        now_iso = iso_utc(utc_now())

        conn.execute(
            "UPDATE users SET google_email = ?, google_sub = ?, last_login_at = ?, updated_at = ? WHERE id = ?",
            (verified_email, verified_sub, now_iso, now_iso, user["id"]),
        )
        conn.execute(
            """
            INSERT INTO sessions (user_id, token_hash, remember_me, user_agent, ip_address, expires_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                user["id"],
                hash_token(raw_token),
                1 if remember_me else 0,
                request.headers.get("user-agent", "")[:240],
                ip_addr,
                expires_at,
            ),
        )
        conn.execute(
            "INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)",
            (user["username"], "google_login_success", ip_addr, f"Google OAuth login ({verified_email})"),
        )

    redirect_url = _dashboard_url_for_role(user["role"])
    resp = HTMLResponse(
        content=_render_oauth_callback_html(
            {
                "type": "OAUTH_AUTH_SUCCESS",
                "redirect_url": redirect_url,
                "user": {
                    "id": user["id"],
                    "username": user["username"],
                    "full_name": user["full_name"],
                    "google_email": verified_email,
                    "department": user["department"],
                    "role": user["role"],
                },
            }
        ),
        status_code=200,
    )
    _clear_oauth_state_cookie(resp, request)
    _set_session_cookie(resp, request, raw_token, remember_me=remember_me)
    return resp


@router.get("/me")
def get_me(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    """Return the currently authenticated user profile."""
    return {
        "user": {
            "id": user["id"],
            "username": user["username"],
            "login_name": user["login_name"],
            "full_name": user["full_name"],
            "email": user["email"],
            "google_email": user.get("google_email"),
            "department": user["department"],
            "role": user["role"],
            "must_change_password": user["must_change_password"],
            "created_at": user["created_at"],
            "last_login_at": user["last_login_at"],
        },
        "redirect_url": _dashboard_url_for_role(user["role"]),
    }


@router.post("/logout")
def logout(
    request: Request,
    response: Response,
) -> dict[str, str]:
    """Revoke any active session in SQLite and clear the session cookie cleanly."""
    token, from_cookie = extract_session_token(request)
    if from_cookie and request.headers.get("x-requested-with") != "PolicyMind-Client":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Missing required security header for session request.",
        )

    if token:
        with db_session() as conn:
            row = conn.execute(
                """
                SELECT u.username, u.login_name
                FROM sessions s
                INNER JOIN users u ON u.id = s.user_id
                WHERE s.token_hash = ?
                LIMIT 1
                """,
                (hash_token(token),),
            ).fetchone()
            conn.execute(
                "UPDATE sessions SET revoked_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now') WHERE token_hash = ? AND revoked_at IS NULL",
                (hash_token(token),),
            )
            if row:
                actor = row["username"] or row["login_name"] or "user"
                conn.execute(
                    "INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)",
                    (actor, "logout", _client_ip(request), "User signed out"),
                )

    _clear_session_cookie(response, request)
    return {"message": "You have been signed out.", "redirect_url": "/"}


@router.post("/change-password")
def change_own_password(
    payload: ChangePasswordPayload,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, str]:
    """Allow a signed-in user to change their own password and clear first-login flag."""
    try:
        validate_password_strength(payload.new_password)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    with db_session() as conn:
        row = conn.execute(
            "SELECT password_hash FROM users WHERE id = ?",
            (user["id"],),
        ).fetchone()
        if row is None or not verify_password(payload.current_password, row["password_hash"]):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Current password is incorrect.",
            )

        now_iso = iso_utc(utc_now())
        conn.execute(
            "UPDATE users SET password_hash = ?, must_change_password = 0, updated_at = ? WHERE id = ?",
            (hash_password(payload.new_password), now_iso, user["id"]),
        )
        conn.execute(
            "INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)",
            (user["login_name"], "password_changed", _client_ip(request), "Self-service password update"),
        )

    return {"message": "Password updated successfully."}
