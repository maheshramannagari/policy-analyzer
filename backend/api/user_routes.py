"""HR/Admin Employee & Account Management routes for PolicyMind AI.

Strictly restricted to `hr_admin` role:
- Create individual Employee or HR Admin accounts (Full Name, unique Username, Department, Role, Password)
- Edit account details (Full Name, unique Username, Email, Department, Role)
- Activate or deactivate accounts (with immediate session revocation)
"""

from __future__ import annotations

import sqlite3
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field

from backend.auth.dependencies import require_role
from backend.auth.security import (
    build_default_email,
    format_and_validate_role_username,
    generate_internal_account_code,
    generate_unique_employee_username,
    hash_password,
    iso_utc,
    utc_now,
    validate_department,
    validate_email,
    validate_login_name,
    validate_password_strength,
)
from backend.database.connection import db_session

router = APIRouter(prefix="/api/users", tags=["users"])


class CreateUserPayload(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=80)
    username: str | None = Field(default=None, max_length=45)
    login_name: str | None = Field(default=None, max_length=80)
    email: str | None = Field(default=None, max_length=120)
    google_email: str | None = Field(default=None, max_length=120)
    department: str = Field(default="Operations", min_length=2, max_length=60)
    role: str = Field(default="employee")
    password: str | None = Field(default=None, max_length=128)


class UpdateUserPayload(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=80)
    username: str | None = Field(default=None, max_length=45)
    login_name: str | None = Field(default=None, max_length=80)
    email: str | None = Field(default=None, max_length=120)
    google_email: str | None = Field(default=None, max_length=120)
    department: str = Field(..., min_length=2, max_length=60)
    role: str = Field(default="employee")


class ToggleStatusPayload(BaseModel):
    is_active: bool


@router.get("")
def list_users(
    admin: dict[str, Any] = Depends(require_role("hr_admin")),
) -> dict[str, Any]:
    """List all registered HR and Employee accounts (never exposes password hashes)."""
    with db_session() as conn:
        users = conn.execute(
            """
            SELECT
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
                u.created_at,
                u.last_login_at
            FROM users u
            ORDER BY u.role DESC, u.created_at DESC
            """
        ).fetchall()

        recent_logs = conn.execute(
            """
            SELECT company_id, event_type, detail, created_at
            FROM auth_audit_logs
            ORDER BY id DESC
            LIMIT 12
            """
        ).fetchall()

    mapped_users = [
        {
            "id": u["id"],
            "username": u["username"],
            "login_name": u["login_name"],
            "full_name": u["full_name"],
            "email": u["email"],
            "google_email": u["google_email"],
            "department": u["department"],
            "role": u["role"],
            "is_active": bool(u["is_active"]),
            "created_at": u["created_at"],
            "last_login_at": u["last_login_at"],
        }
        for u in users
    ]
    employee_rows = [u for u in mapped_users if u["role"] == "employee"]
    departments = sorted({u["department"].strip() for u in mapped_users if u["department"] and u["department"].strip()})

    return {
        "users": mapped_users,
        "summary": {
            "total_accounts": len(mapped_users),
            "total_employees": len(employee_rows),
            "active_employees": sum(1 for u in employee_rows if u["is_active"]),
            "total_hr_admins": sum(1 for u in mapped_users if u["role"] == "hr_admin"),
            "departments": departments,
        },
        "recent_activity": [
            {
                "actor": log["company_id"],
                "event_type": log["event_type"],
                "detail": log["detail"],
                "created_at": log["created_at"],
            }
            for log in recent_logs
        ],
        "current_admin_id": admin["id"],
        "current_admin_username": admin["username"],
        "current_admin_login_name": admin["login_name"],
    }


@router.post("", status_code=status.HTTP_201_CREATED)
def create_user(
    payload: CreateUserPayload,
    request: Request,
    admin: dict[str, Any] = Depends(require_role("hr_admin")),
) -> dict[str, Any]:
    """Create an individual Employee or HR Admin account (HR/Admin only)."""
    if payload.role not in ("hr_admin", "employee"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Role must be either 'hr_admin' or 'employee'.",
        )

    try:
        full_name = validate_login_name(payload.full_name)
        raw_username = (payload.username or payload.login_name or "").strip()
        department = validate_department(payload.department or "Operations")
        if payload.password and payload.password.strip():
            validate_password_strength(payload.password)
            password_to_hash = payload.password
        else:
            import secrets

            password_to_hash = secrets.token_urlsafe(24)
        internal_code = generate_internal_account_code(payload.role)
        raw_google_email = (
            payload.google_email if payload.google_email is not None else (payload.email or "")
        ).strip()
        google_email = validate_email(raw_google_email) if raw_google_email else None
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    password_hash = hash_password(password_to_hash)
    ip_addr = request.client.host if request.client else "127.0.0.1"

    with db_session() as conn:
        try:
            username = (
                generate_unique_employee_username(conn, full_name)
                if not raw_username and payload.role == "employee"
                else format_and_validate_role_username(raw_username, full_name, payload.role)
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
        email = google_email or build_default_email(username, internal_code)
        dup_user = conn.execute(
            """
            SELECT id FROM users
            WHERE LOWER(COALESCE(username, login_name)) = LOWER(?)
               OR LOWER(COALESCE(login_name, '')) = LOWER(?)
            LIMIT 1
            """,
            (username, username),
        ).fetchone()
        if dup_user:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"The username '{username}' is already taken. Please choose a different unique username.",
            )

        if google_email:
            dup_google = conn.execute(
                """
                SELECT id FROM users
                WHERE LOWER(COALESCE(google_email, '')) = LOWER(?)
                   OR (LOWER(email) = LOWER(?) AND LOWER(email) NOT LIKE '%@policymind.local')
                LIMIT 1
                """,
                (google_email, google_email),
            ).fetchone()
            if dup_google:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"The Google email '{google_email}' is already linked to another account. Each user must have a unique Google email.",
                )

        try:
            cur = conn.execute(
                """
                INSERT INTO users (
                    company_id, username, login_name, full_name, email, google_email, department, role,
                    password_hash, is_active, must_change_password
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 0)
                """,
                (
                    internal_code,
                    username,
                    username,
                    full_name,
                    email,
                    google_email,
                    department,
                    payload.role,
                    password_hash,
                ),
            )
            new_id = int(cur.lastrowid)
        except sqlite3.IntegrityError:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An account with this username or Google email already exists.",
            )

        conn.execute(
            "INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)",
            (
                admin["username"],
                "user_created",
                ip_addr,
                f"Created {payload.role} account for {full_name} (@{username})",
            ),
        )

    return {
        "message": (
            f"Account created for {full_name}. They can sign in with '{username}' or Continue with Google ({google_email})."
            if google_email
            else f"Account created for {full_name}. They can sign in immediately using username '{username}'."
        ),
        "user": {
            "id": new_id,
            "username": username,
            "login_name": username,
            "full_name": full_name,
            "email": email,
            "google_email": google_email,
            "department": department,
            "role": payload.role,
            "is_active": True,
        },
    }


@router.put("/{user_id}")
def update_user(
    user_id: int,
    payload: UpdateUserPayload,
    request: Request,
    admin: dict[str, Any] = Depends(require_role("hr_admin")),
) -> dict[str, Any]:
    """Edit employee/HR details (Full Name, role-based Username, Google Email, Department, Role)."""
    if payload.role not in ("hr_admin", "employee"):
        raise HTTPException(status_code=400, detail="Role must be 'hr_admin' or 'employee'.")
    if user_id == admin["id"] and payload.role != "hr_admin":
        raise HTTPException(status_code=400, detail="You cannot remove your own HR Admin role.")

    try:
        full_name = validate_login_name(payload.full_name)
        raw_username = (payload.username or payload.login_name or "").strip()
        username = format_and_validate_role_username(raw_username, full_name, payload.role)
        raw_google_email = (
            payload.google_email if payload.google_email is not None else (payload.email or "")
        ).strip()
        validated_google_email = validate_email(raw_google_email) if raw_google_email else None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    department = payload.department.strip() or "Operations"
    now_iso = iso_utc(utc_now())
    ip_addr = request.client.host if request.client else "127.0.0.1"

    with db_session() as conn:
        target = conn.execute(
            "SELECT id, company_id, email, google_email, google_sub FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
        if target is None:
            raise HTTPException(status_code=404, detail="Account not found.")

        dup = conn.execute(
            """
            SELECT id FROM users
            WHERE (LOWER(COALESCE(username, login_name)) = LOWER(?) OR LOWER(COALESCE(login_name, '')) = LOWER(?))
              AND id != ?
            """,
            (username, username, user_id),
        ).fetchone()
        if dup:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Username '{username}' is already in use by another account. Please choose a unique username.",
            )

        has_email_field = payload.google_email is not None or payload.email is not None
        final_google_email = target["google_email"]
        final_google_sub = target["google_sub"]
        final_email = target["email"]

        if has_email_field:
            if not validated_google_email:
                final_google_email = None
                final_google_sub = None
                if not str(target["email"]).lower().endswith("@policymind.local"):
                    final_email = build_default_email(username, target["company_id"])
            elif validated_google_email.endswith("@policymind.local"):
                final_google_email = None
                final_google_sub = None
                final_email = validated_google_email
            else:
                if (target["google_email"] or "").lower() != validated_google_email:
                    final_google_sub = None
                final_google_email = validated_google_email
                final_email = validated_google_email

        if final_google_email:
            dup_google = conn.execute(
                """
                SELECT id FROM users
                WHERE (
                    LOWER(COALESCE(google_email, '')) = LOWER(?)
                    OR (LOWER(email) = LOWER(?) AND LOWER(email) NOT LIKE '%@policymind.local')
                )
                  AND id != ?
                LIMIT 1
                """,
                (final_google_email, final_google_email, user_id),
            ).fetchone()
            if dup_google:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Google email '{final_google_email}' is already assigned to another account.",
                )

        try:
            conn.execute(
                """
                UPDATE users
                SET full_name = ?, username = ?, login_name = ?, email = ?, google_email = ?, google_sub = ?,
                    department = ?, role = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    full_name,
                    username,
                    username,
                    final_email,
                    final_google_email,
                    final_google_sub,
                    department,
                    payload.role,
                    now_iso,
                    user_id,
                ),
            )
        except sqlite3.IntegrityError:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="That Google email or username is already assigned to another account.",
            )

        conn.execute(
            "INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)",
            (admin["username"], "user_updated", ip_addr, f"Updated profile for {full_name} (@{username}, ID #{user_id})"),
        )

    return {
        "message": f"Updated account details for {full_name} ({username}).",
        "user": {
            "id": user_id,
            "username": username,
            "login_name": username,
            "full_name": full_name,
            "email": final_email,
            "google_email": final_google_email,
            "department": department,
            "role": payload.role,
        },
    }


@router.patch("/{user_id}/status")
def toggle_user_status(
    user_id: int,
    payload: ToggleStatusPayload,
    request: Request,
    admin: dict[str, Any] = Depends(require_role("hr_admin")),
) -> dict[str, Any]:
    """Activate or deactivate an employee account (HR cannot deactivate themselves)."""
    if user_id == admin["id"]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="You cannot deactivate your own active HR Admin account.",
        )

    now_iso = iso_utc(utc_now())
    ip_addr = request.client.host if request.client else "127.0.0.1"

    with db_session() as conn:
        user = conn.execute(
            "SELECT id, full_name, COALESCE(username, login_name, full_name) AS username FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
        if user is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Account not found.")

        conn.execute(
            "UPDATE users SET is_active = ?, updated_at = ? WHERE id = ?",
            (1 if payload.is_active else 0, now_iso, user["id"]),
        )
        if not payload.is_active:
            conn.execute(
                "UPDATE sessions SET revoked_at = ? WHERE user_id = ? AND revoked_at IS NULL",
                (now_iso, user["id"]),
            )
        conn.execute(
            "INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)",
            (
                admin["username"],
                "user_status_updated",
                ip_addr,
                f"Set {user['full_name']} (@{user['username']}) active={payload.is_active}",
            ),
        )

    return {
        "message": f"Account for {user['full_name']} {'activated' if payload.is_active else 'deactivated'}.",
        "id": user_id,
        "is_active": payload.is_active,
    }
