"""Access-controlled, version-aware policy retriever for PolicyMind AI.

Guarantees:
1. Pre-LLM authorization: filters by authenticated role and department (`access_scope`)
   in SQLite BEFORE querying ChromaDB or passing any excerpt to Ollama.
2. Active-only version isolation: normal employee queries retrieve ONLY the currently
   active, approved, indexed version (`policies.active_version_id`) and NEVER mix
   archived or draft/pending-approval chunks.
3. Authorized HR historical search: HR/Admin can explicitly search archived versions
   for audit and compliance comparisons.
"""

from __future__ import annotations

import re
from typing import Any

from backend.config.settings import settings
from backend.database.connection import db_session
from backend.vector_store.chroma_store import query_policy_chunks

_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "company", "do", "does",
    "employee", "employees", "for", "from", "get", "has", "have", "how", "i", "if",
    "in", "information", "is", "it", "many", "may", "me", "my", "of", "on", "or",
    "our", "policy", "policies", "provide", "rule", "rules", "should", "tell", "that",
    "the", "their", "them", "there", "these", "they", "this", "to", "us", "we", "what",
    "when", "where", "which", "who", "will", "with", "would", "you", "your", "about",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Lightweight HR policy synonyms so queries like "casual leave" or "remote work"
# retrieve all relevant sections on the same topic without relaxing out-of-scope fallback.
_POLICY_SYNONYMS: dict[str, tuple[str, ...]] = {
    "leave": ("leaves", "pto", "vacation", "sick", "casual", "earned", "annual", "parental", "bereavement", "holiday", "holidays"),
    "leaves": ("leave", "pto", "vacation", "sick", "casual", "earned", "annual"),
    "casual": ("leave", "leaves", "annual"),
    "sick": ("illness", "medical", "leave", "leaves"),
    "earned": ("annual", "leave", "leaves", "pto"),
    "annual": ("earned", "leave", "leaves", "vacation", "pto"),
    "application": ("request", "requested", "apply", "approval", "notify", "system", "advance"),
    "procedure": ("request", "requested", "apply", "approval", "process", "steps", "notify", "advance"),
    "pto": ("leave", "leaves", "vacation", "rollover", "annual"),
    "vacation": ("pto", "leave", "annual"),
    "remote": ("hybrid", "work", "anywhere", "stipend"),
    "wfh": ("remote", "hybrid", "home", "office"),
    "harassment": ("respectful", "discrimination", "retaliation", "conduct"),
    "password": ("mfa", "authentication", "encryption", "security"),
}


def extract_query_terms(text: str) -> list[str]:
    """Extract normalized meaningful domain keywords from a query."""
    tokens = _TOKEN_RE.findall(text.lower())
    return [t for t in tokens if len(t) >= 3 and t not in _STOP_WORDS]


def _lexical_overlap_score(query_terms: list[str], chunk_text: str, heading: str) -> tuple[float, int, float]:
    """Compute lexical keyword overlap ratio, matched term count, and heading match bonus."""
    if not query_terms:
        return 0.0, 0, 0.0
    first_line = chunk_text.strip().splitlines()[0] if chunk_text.strip() else ""
    heading_scope = f"{heading} {first_line}".lower()
    heading_tokens = set(_TOKEN_RE.findall(heading_scope))
    haystack = f"{heading.lower()} {chunk_text.lower()}"
    haystack_tokens = set(_TOKEN_RE.findall(haystack))
    matched = 0
    heading_hits = 0
    unique_terms = set(query_terms)
    for term in unique_terms:
        syns = _POLICY_SYNONYMS.get(term, ())
        if (
            term in heading_tokens
            or (len(term) >= 4 and term in heading_scope)
            or any(s in heading_tokens for s in syns)
        ):
            heading_hits += 1
        if term in haystack_tokens or term in haystack:
            matched += 1
        elif len(term) >= 5 and any(tok.startswith(term[:5]) for tok in haystack_tokens):
            matched += 1
        elif any(s in haystack_tokens for s in syns):
            matched += 1
    unique_count = max(1, len(unique_terms))
    heading_bonus = min(0.18, (heading_hits / unique_count) * 0.18)
    return matched / unique_count, matched, heading_bonus


def get_configured_embedding_model() -> str:
    """Read active embedding model from organization_settings with env fallback."""
    with db_session() as conn:
        row = conn.execute(
            "SELECT setting_value FROM organization_settings WHERE setting_key = 'embedding_model'"
        ).fetchone()
    return str(row["setting_value"]).strip() if row and row["setting_value"] else settings.EMBEDDING_MODEL


def resolve_authorized_active_versions(
    user: dict[str, Any],
    policy_id: int | None = None,
) -> dict[int, dict[str, Any]]:
    """Return mapping of authorized active approved `version_id -> policy metadata`.

    Enforces department & role access control strictly BEFORE vector search or LLM calls:
    - `hr_admin`: authorized for all active approved policies.
    - `employee`: authorized only for `access_scope = 'all_employees'`, OR
      `access_scope = 'department_only'` when `LOWER(policy.department) = LOWER(user.department)`.
      `access_scope = 'hr_only'` is strictly excluded for employees.
    """
    role = str(user.get("role") or "employee").lower()
    user_dept = str(user.get("department") or "").strip().lower()

    query = """
        SELECT
            p.id AS policy_id,
            p.policy_code,
            p.title AS policy_title,
            p.category,
            p.department,
            COALESCE(p.access_scope, 'all_employees') AS access_scope,
            pv.id AS version_id,
            pv.version,
            pv.effective_date
        FROM policies p
        INNER JOIN policy_versions pv ON pv.id = p.active_version_id
        WHERE p.status = 'active'
          AND p.is_indexed = 1
          AND pv.status = 'active'
          AND pv.approval_status = 'approved'
          AND pv.processing_status = 'ready'
    """
    params: list[Any] = []
    if policy_id is not None:
        query += " AND p.id = ?"
        params.append(int(policy_id))

    with db_session() as conn:
        rows = conn.execute(query, params).fetchall()

    authorized: dict[int, dict[str, Any]] = {}
    for row in rows:
        scope = str(row["access_scope"] or "all_employees").strip().lower()
        policy_dept = str(row["department"] or "").strip().lower()

        if role == "hr_admin":
            allowed = True
        elif scope == "hr_only":
            allowed = False
        elif scope == "department_only":
            allowed = bool(user_dept) and (policy_dept == user_dept)
        else:
            allowed = True

        if allowed:
            authorized[int(row["version_id"])] = dict(row)

    return authorized


def retrieve_authorized_policy_chunks(
    user: dict[str, Any],
    query_text: str,
    top_k: int | None = None,
    policy_id: int | None = None,
    min_relevance: float | None = None,
) -> dict[str, Any]:
    """Retrieve and rank chunks strictly from active, approved, user-authorized policies."""
    k = max(1, min(12, int(top_k or settings.RAG_TOP_K)))
    threshold = float(settings.RAG_MIN_RELEVANCE if min_relevance is None else min_relevance)

    authorized_versions = resolve_authorized_active_versions(user=user, policy_id=policy_id)
    if not authorized_versions:
        return {
            "chunks": [],
            "authorized_policy_count": 0,
            "query_terms": extract_query_terms(query_text),
            "reason": "NO_AUTHORIZED_ACTIVE_POLICIES",
        }

    allowed_ids = list(authorized_versions.keys())
    embedding_model = get_configured_embedding_model()

    raw_hits = query_policy_chunks(
        query_text=query_text,
        top_k=max(k * 3, 12),
        model_name=embedding_model,
        active_only=True,
        allowed_version_ids=allowed_ids,
        policy_id=policy_id,
    )

    query_terms = extract_query_terms(query_text)
    ranked: list[dict[str, Any]] = []

    for hit in raw_hits:
        meta = hit.get("metadata") or {}
        vid = int(meta.get("version_id") or 0)
        if vid not in authorized_versions:
            # Defense-in-depth: double-check SQLite authorization & active version ID
            continue

        auth_meta = authorized_versions[vid]
        content = str(hit.get("content") or "").strip()
        if not content:
            continue

        heading = str(meta.get("section_heading") or "General")
        sem_score = float(hit.get("semantic_score") or 0.0)
        lex_ratio, lex_matches, heading_bonus = _lexical_overlap_score(query_terms, content, heading)

        # Combine semantic similarity, lexical evidence, and direct section heading matches
        combined_score = round(min(1.0, sem_score * 0.72 + lex_ratio * 0.28 + heading_bonus), 4)

        # Prevent unrelated questions from matching purely on boilerplate company name
        if query_terms and lex_matches == 0 and sem_score < 0.42:
            continue
        if combined_score < threshold:
            continue

        ranked.append(
            {
                "policy_id": int(auth_meta["policy_id"]),
                "version_id": vid,
                "policy_code": str(auth_meta["policy_code"]),
                "policy_title": str(auth_meta["policy_title"]),
                "category": str(auth_meta["category"]),
                "department": str(auth_meta["department"]),
                "version": str(auth_meta["version"]),
                "page_number": int(meta.get("page_number") or 1),
                "section_heading": heading,
                "chunk_index": int(meta.get("chunk_index") or 0),
                "content": content,
                "semantic_score": round(sem_score, 4),
                "lexical_score": round(lex_ratio, 4),
                "relevance_score": combined_score,
            }
        )

    ranked.sort(key=lambda item: item["relevance_score"], reverse=True)

    # Version isolation guarantee: ensure at most ONE version per policy_id
    selected: list[dict[str, Any]] = []
    seen_policy_version: dict[int, int] = {}
    for item in ranked:
        pid = item["policy_id"]
        vid = item["version_id"]
        if pid in seen_policy_version and seen_policy_version[pid] != vid:
            continue
        seen_policy_version[pid] = vid
        selected.append(item)
        if len(selected) >= k:
            break

    return {
        "chunks": selected,
        "authorized_policy_count": len(authorized_versions),
        "query_terms": query_terms,
        "reason": "OK" if selected else "NO_RELEVANT_RESULTS",
    }


def retrieve_hr_historical_chunks(
    query_text: str,
    policy_id: int | None = None,
    version_id: int | None = None,
    include_archived: bool = True,
    top_k: int = 8,
) -> list[dict[str, Any]]:
    """HR-only authorized search across active and archived policy versions."""
    k = max(1, min(20, int(top_k)))

    sql = """
        SELECT
            pv.id AS version_id,
            pv.policy_id,
            p.policy_code,
            p.title AS policy_title,
            p.category,
            p.department,
            pv.version,
            pv.status AS version_status,
            pv.approval_status,
            pv.effective_date
        FROM policy_versions pv
        INNER JOIN policies p ON p.id = pv.policy_id
        WHERE pv.processing_status = 'ready'
    """
    params: list[Any] = []
    if not include_archived:
        sql += " AND pv.status = 'active' AND pv.approval_status = 'approved'"
    else:
        sql += " AND pv.status IN ('active', 'archived', 'superseded')"
    if policy_id is not None:
        sql += " AND pv.policy_id = ?"
        params.append(int(policy_id))
    if version_id is not None:
        sql += " AND pv.id = ?"
        params.append(int(version_id))

    with db_session() as conn:
        rows = conn.execute(sql, params).fetchall()

    version_map = {int(r["version_id"]): dict(r) for r in rows}
    if not version_map:
        return []

    embedding_model = get_configured_embedding_model()
    raw_hits = query_policy_chunks(
        query_text=query_text,
        top_k=max(k * 2, 12),
        model_name=embedding_model,
        active_only=not include_archived,
        allowed_version_ids=list(version_map.keys()),
        policy_id=policy_id,
    )

    query_terms = extract_query_terms(query_text)
    results: list[dict[str, Any]] = []
    for hit in raw_hits:
        meta = hit.get("metadata") or {}
        vid = int(meta.get("version_id") or 0)
        if vid not in version_map:
            continue
        vinfo = version_map[vid]
        content = str(hit.get("content") or "").strip()
        heading = str(meta.get("section_heading") or "General")
        sem_score = float(hit.get("semantic_score") or 0.0)
        lex_ratio, _, heading_bonus = _lexical_overlap_score(query_terms, content, heading)
        results.append(
            {
                "policy_id": int(vinfo["policy_id"]),
                "version_id": vid,
                "policy_code": str(vinfo["policy_code"]),
                "policy_title": str(vinfo["policy_title"]),
                "category": str(vinfo["category"]),
                "department": str(vinfo["department"]),
                "version": str(vinfo["version"]),
                "version_status": str(vinfo["version_status"]),
                "approval_status": str(vinfo["approval_status"]),
                "effective_date": vinfo["effective_date"],
                "page_number": int(meta.get("page_number") or 1),
                "section_heading": heading,
                "chunk_index": int(meta.get("chunk_index") or 0),
                "content": content,
                "relevance_score": round(min(1.0, sem_score * 0.72 + lex_ratio * 0.28 + heading_bonus), 4),
            }
        )

    results.sort(key=lambda item: item["relevance_score"], reverse=True)
    return results[:k]
