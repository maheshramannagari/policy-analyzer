"""SQLite-persisted conversation memory and follow-up query contextualization.

Ensures:
- Every conversation is strictly owned by one authenticated `user_id`.
- Follow-up questions containing pronouns or ellipsis (e.g., "Can I carry them forward?")
  are expanded using the previous turn's topic so retrieval fetches fresh policy evidence.
- Conversation history NEVER overrides actual approved policy documents.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

from backend.auth.security import iso_utc, utc_now
from backend.config.settings import settings
from backend.database.connection import db_session

_FOLLOWUP_PRONOUN_RE = re.compile(
    r"(?i)\b(it|its|them|they|their|those|these|that|this|such|the same|carry\s+over|carry\s+forward|roll\s+over)\b"
)
_FOLLOWUP_OPENER_RE = re.compile(
    r"(?i)^(and\s+|what\s+about|how\s+about|can\s+i|do\s+i|is\s+it|are\s+they|does\s+it|how\s+long|how\s+many|who\s+should|where\s+do|what\s+if)"
)


def create_or_get_conversation(
    user_id: int,
    conversation_id: str | None,
    first_question: str,
) -> tuple[str, list[dict[str, Any]]]:
    """Return an owned conversation ID and its recent messages, creating one if needed."""
    now_iso = iso_utc(utc_now())
    clean_id = (conversation_id or "").strip()

    with db_session() as conn:
        if clean_id:
            existing = conn.execute(
                "SELECT id, user_id FROM ai_conversations WHERE id = ?",
                (clean_id,),
            ).fetchone()
            if existing is not None:
                if int(existing["user_id"]) != int(user_id):
                    # Strict isolation: never leak or hijack another user's conversation
                    clean_id = ""
                else:
                    rows = conn.execute(
                        """
                        SELECT role, content, rewritten_query, citations_json, grounded, created_at
                        FROM ai_messages
                        WHERE conversation_id = ? AND user_id = ?
                        ORDER BY id DESC
                        LIMIT ?
                        """,
                        (clean_id, user_id, settings.RAG_MAX_HISTORY_TURNS * 2),
                    ).fetchall()
                    history = [dict(r) for r in reversed(rows)]
                    return clean_id, history

        new_id = clean_id if clean_id and len(clean_id) <= 64 else f"conv_{uuid.uuid4().hex[:16]}"
        title = first_question.strip()[:80] or "Policy Inquiry"
        conn.execute(
            """
            INSERT INTO ai_conversations (id, user_id, title, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (new_id, user_id, title, now_iso, now_iso),
        )
        return new_id, []


def append_conversation_turn(
    conversation_id: str,
    user_id: int,
    question: str,
    rewritten_query: str,
    answer: str,
    citations: list[dict[str, Any]],
    grounded: bool,
    model_used: str | None,
) -> None:
    """Persist user question and grounded assistant answer into SQLite conversation history."""
    now_iso = iso_utc(utc_now())
    with db_session() as conn:
        conn.execute(
            """
            INSERT INTO ai_messages
                (conversation_id, user_id, role, content, rewritten_query, citations_json, grounded, model_used, created_at)
            VALUES (?, ?, 'user', ?, ?, NULL, 1, NULL, ?)
            """,
            (conversation_id, user_id, question, rewritten_query, now_iso),
        )
        conn.execute(
            """
            INSERT INTO ai_messages
                (conversation_id, user_id, role, content, rewritten_query, citations_json, grounded, model_used, created_at)
            VALUES (?, ?, 'assistant', ?, NULL, ?, ?, ?, ?)
            """,
            (
                conversation_id,
                user_id,
                answer,
                json.dumps(citations),
                1 if grounded else 0,
                model_used,
                now_iso,
            ),
        )
        conn.execute(
            "UPDATE ai_conversations SET updated_at = ? WHERE id = ? AND user_id = ?",
            (now_iso, conversation_id, user_id),
        )


def list_user_conversations(user_id: int, limit: int = 20) -> list[dict[str, Any]]:
    """List recent AI policy conversations owned exclusively by `user_id`."""
    with db_session() as conn:
        rows = conn.execute(
            """
            SELECT
                c.id,
                c.title,
                c.created_at,
                c.updated_at,
                (SELECT COUNT(1) FROM ai_messages m WHERE m.conversation_id = c.id) AS message_count
            FROM ai_conversations c
            WHERE c.user_id = ?
            ORDER BY c.updated_at DESC
            LIMIT ?
            """,
            (user_id, limit),
        ).fetchall()
    return [dict(r) for r in rows]


def get_conversation_detail(user_id: int, conversation_id: str) -> dict[str, Any] | None:
    """Return a single conversation and its messages strictly if owned by `user_id`."""
    with db_session() as conn:
        conv = conn.execute(
            "SELECT id, title, created_at, updated_at FROM ai_conversations WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        ).fetchone()
        if conv is None:
            return None
        rows = conn.execute(
            """
            SELECT id, role, content, rewritten_query, citations_json, grounded, model_used, created_at
            FROM ai_messages
            WHERE conversation_id = ? AND user_id = ?
            ORDER BY id ASC
            """,
            (conversation_id, user_id),
        ).fetchall()

    messages: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        raw_cit = item.pop("citations_json", None)
        item["citations"] = json.loads(raw_cit) if raw_cit else []
        item["grounded"] = bool(item["grounded"])
        messages.append(item)

    return {"conversation": dict(conv), "messages": messages}


def delete_user_conversation(user_id: int, conversation_id: str) -> bool:
    """Delete a conversation strictly if owned by `user_id`."""
    with db_session() as conn:
        cur = conn.execute(
            "DELETE FROM ai_conversations WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        )
        return cur.rowcount > 0


def contextualize_followup_question(
    question: str,
    history: list[dict[str, Any]],
) -> tuple[str, bool]:
    """Expand a follow-up question with prior turn context for fresh vector retrieval.

    Example:
      Prev User: "How many annual paid vacation leave days do I get?"
      Current:   "Can I carry them forward?"
      Rewritten: "Can I carry them forward? (Context: How many annual paid vacation leave days do I get? — 2.1 Annual Paid Vacation (PTO))"
    """
    q = question.strip()
    if not history:
        return q, False

    needs_context = (
        bool(_FOLLOWUP_PRONOUN_RE.search(q))
        or (len(q.split()) <= 7 and bool(_FOLLOWUP_OPENER_RE.search(q)))
    )
    if not needs_context:
        return q, False

    last_user_q = ""
    last_sections: list[str] = []
    for msg in reversed(history):
        if msg.get("role") == "assistant" and not last_sections and msg.get("citations_json"):
            try:
                cits = json.loads(msg["citations_json"])
                for c in cits[:2]:
                    sec = str(c.get("section_heading") or "").strip()
                    if sec and sec not in last_sections:
                        last_sections.append(sec)
            except Exception:
                pass
        elif msg.get("role") == "user" and not last_user_q:
            last_user_q = str(msg.get("rewritten_query") or msg.get("content") or "").strip()
        if last_user_q and last_sections:
            break

    if not last_user_q and not last_sections:
        return q, False

    context_parts = [p for p in [last_user_q, ", ".join(last_sections)] if p]
    rewritten = f"{q} (Related to previous policy topic: {' | '.join(context_parts)})"
    return rewritten, True
