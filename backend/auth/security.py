"""Password hashing, session token cryptography, and validation utilities.

Uses Python's built-in RFC 7914 `hashlib.scrypt` so installation on Windows 11
requires zero C++ build tools while providing strong memory-hard hashing.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from datetime import datetime, timedelta, timezone

SCRYPT_N = 16384
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_DKLEN = 32

COMPANY_ID_PATTERN = re.compile(r"^[A-Z0-9][A-Z0-9_-]{2,23}$")
EMAIL_PATTERN = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
LOGIN_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._'@-]{1,79}$")
USERNAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]{1,39}$")


def utc_now() -> datetime:
    """Return timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def iso_utc(dt: datetime) -> str:
    """Format a UTC datetime as ISO-8601 string with Z suffix."""
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso_utc(value: str) -> datetime:
    """Parse an ISO-8601 UTC timestamp string (with or without fractional seconds)."""
    raw = (value or "").strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def normalize_company_id(company_id: str) -> str:
    """Normalize internal account code to uppercase without surrounding whitespace."""
    return company_id.strip().upper()


def validate_company_id(company_id: str) -> str:
    """Validate and return normalized internal account code."""
    normalized = normalize_company_id(company_id)
    if not COMPANY_ID_PATTERN.match(normalized):
        raise ValueError(
            "Internal Account ID must be 3–24 characters using letters, numbers, hyphens, or underscores."
        )
    return normalized


def normalize_login_name(name: str) -> str:
    """Collapse extra whitespace in a login name while preserving display casing."""
    return re.sub(r"\s+", " ", (name or "").strip())


def validate_login_name(name: str) -> str:
    """Validate an individual Full Name."""
    cleaned = normalize_login_name(name)
    if len(cleaned) < 2 or len(cleaned) > 80 or not LOGIN_NAME_PATTERN.match(cleaned):
        raise ValueError(
            "Full name must be 2–80 characters using letters, numbers, spaces, dots, hyphens, or underscores."
        )
    return cleaned


def normalize_username(username: str) -> str:
    """Normalize a unique username to trimmed lowercase."""
    return (username or "").strip().lower()


def derive_username_from_name(full_name: str) -> str:
    """Build a clean default username slug from a full name when not explicitly provided."""
    slug = re.sub(r"[^a-z0-9._-]+", ".", (full_name or "").strip().lower()).strip("._-")
    slug = re.sub(r"\.{2,}", ".", slug)
    return slug[:30]


def derive_role_username(full_name: str, role: str) -> str:
    """Automatically generate a role-based username (`name.hr` or `name.employee`)."""
    suffix = ".hr" if role == "hr_admin" else ".employee"
    base = derive_username_from_name(full_name)
    if base.endswith(".hr"):
        base = base[:-3].strip("._-")
    if base.endswith(".employee"):
        base = base[:-9].strip("._-")
    if len(base) < 2:
        base = "hr.admin" if role == "hr_admin" else "employee"
    return f"{base[:30]}{suffix}"


def validate_department(department: str) -> str:
    """Validate and normalize a non-unique department name (e.g., CSE, ECE, IT)."""
    cleaned = re.sub(r"\s+", " ", (department or "").strip())
    if len(cleaned) < 2 or len(cleaned) > 60:
        raise ValueError(
            "Department must be between 2 and 60 characters (for example, CSE, ECE, IT, Engineering)."
        )
    if not re.match(r"^[A-Za-z0-9][A-Za-z0-9 &/.,_-]{1,59}$", cleaned):
        raise ValueError(
            "Department may contain letters, numbers, spaces, &, /, hyphens, underscores, or periods."
        )
    return cleaned


def generate_unique_employee_username(conn, full_name: str) -> str:
    """Generate a guaranteed-unique employee username (`mahesh.employee`, `mahesh2.employee`, ...)."""
    base = derive_username_from_name(full_name)
    if base.endswith(".hr"):
        base = base[:-3].strip("._-")
    if base.endswith(".employee"):
        base = base[:-9].strip("._-")
    if len(base) < 2:
        base = "employee"
    base = base[:26]

    def _exists(candidate: str) -> bool:
        row = conn.execute(
            """
            SELECT id FROM users
            WHERE LOWER(COALESCE(username, '')) = LOWER(?)
               OR LOWER(COALESCE(login_name, '')) = LOWER(?)
            LIMIT 1
            """,
            (candidate, candidate),
        ).fetchone()
        return row is not None

    first = f"{base}.employee"
    if not _exists(first):
        return first

    for n in range(2, 10000):
        candidate = f"{base}{n}.employee"
        if not _exists(candidate):
            return candidate

    return f"{base[:20]}{secrets.token_hex(3)}.employee"


def format_and_validate_role_username(raw_username: str | None, full_name: str, role: str) -> str:
    """Enforce automatic `.hr` / `.employee` suffix and reject mismatched role suffixes."""
    expected_suffix = ".hr" if role == "hr_admin" else ".employee"
    forbidden_suffix = ".employee" if role == "hr_admin" else ".hr"
    raw = (raw_username or "").strip().lstrip("@").lower()

    if not raw:
        return derive_role_username(full_name, role)
    if any(ch.isspace() for ch in raw):
        raise ValueError(f"Username cannot contain spaces. Use a format like 'name{expected_suffix}'.")
    if raw.endswith(forbidden_suffix):
        if role == "hr_admin":
            raise ValueError(
                "Invalid HR username suffix. HR Admin usernames must end with '.hr' (not '.employee')."
            )
        raise ValueError(
            "Invalid Employee username suffix. Employee usernames must end with '.employee' (not '.hr')."
        )

    base = raw[: -len(expected_suffix)] if raw.endswith(expected_suffix) else raw
    if not re.match(r"^[a-z0-9][a-z0-9._-]{1,29}$", base):
        raise ValueError(
            f"Username base must be 2–30 characters using lowercase letters, numbers, dots, hyphens, or underscores (e.g. mahesh{expected_suffix})."
        )
    if base.endswith(".hr") or base.endswith(".employee"):
        raise ValueError(
            f"Username cannot contain nested role suffixes. Use a clean format like 'name{expected_suffix}'."
        )
    return f"{base}{expected_suffix}"


def validate_username(username: str) -> str:
    """Validate a unique individual account username."""
    cleaned = normalize_username(username)
    if not USERNAME_PATTERN.match(cleaned):
        raise ValueError(
            "Username must be 2–40 characters using lowercase letters, numbers, dots, hyphens, or underscores (no spaces)."
        )
    return cleaned


def generate_internal_account_code(role: str) -> str:
    """Generate a unique internal account code (never shown as a login requirement)."""
    prefix = "HR" if role == "hr_admin" else "EMP"
    suffix = secrets.token_hex(3).upper()
    return f"{prefix}-{suffix}"


def validate_email(email: str) -> str:
    """Validate and normalize email address."""
    normalized = email.strip().lower()
    if len(normalized) > 120 or not EMAIL_PATTERN.match(normalized):
        raise ValueError("Please enter a valid company email address.")
    return normalized


def build_default_email(login_name: str, account_code: str) -> str:
    """Generate a deterministic internal email placeholder if HR leaves email optional."""
    slug = re.sub(r"[^a-z0-9]+", ".", login_name.lower()).strip(".") or "user"
    return f"{slug}.{account_code.lower()}@policymind.local"


def validate_password_strength(password: str) -> None:
    """Enforce baseline enterprise password complexity."""
    if len(password) < 8 or len(password) > 128:
        raise ValueError("Password must be between 8 and 128 characters.")
    if not any(ch.isupper() for ch in password):
        raise ValueError("Password must include at least one uppercase letter.")
    if not any(ch.islower() for ch in password):
        raise ValueError("Password must include at least one lowercase letter.")
    if not any(ch.isdigit() for ch in password):
        raise ValueError("Password must include at least one number.")


def hash_password(password: str) -> str:
    """Hash a plaintext password using scrypt with a unique 16-byte random salt."""
    salt = secrets.token_bytes(16)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        dklen=SCRYPT_DKLEN,
    )
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${salt.hex()}${derived.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a password against a stored scrypt hash using constant-time comparison."""
    try:
        scheme, n_str, r_str, p_str, salt_hex, expected_hex = stored_hash.split("$")
        if scheme != "scrypt":
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(expected_hex)
        derived = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=int(n_str),
            r=int(r_str),
            p=int(p_str),
            dklen=len(expected),
        )
        return hmac.compare_digest(derived, expected)
    except Exception:
        return False


def dummy_password_verify() -> None:
    """Run a scrypt computation to reduce timing differences for nonexistent accounts."""
    hashlib.scrypt(
        b"policymind-timing-pad",
        salt=b"0123456789abcdef",
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        dklen=SCRYPT_DKLEN,
    )


def generate_session_token() -> str:
    """Generate a high-entropy URL-safe session token."""
    return secrets.token_urlsafe(36)


def hash_token(token: str) -> str:
    """Hash session tokens with SHA-256 before storing in SQLite."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def session_expiry_iso(remember_me: bool, default_hours: int, remember_hours: int) -> str:
    """Compute UTC ISO expiry timestamp based on Remember Me preference."""
    hours = remember_hours if remember_me else default_hours
    return iso_utc(utc_now() + timedelta(hours=hours))
