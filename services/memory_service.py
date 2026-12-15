"""
Session Conversation Memory Service for FoodieHelp AI
Manages persistent per-session/per-conversation context, customer isolation,
expiration cleanup, pronoun/reference resolution, and topic-switch handling.
"""

from __future__ import annotations

import re
from typing import Dict, Any, Optional, List
from datetime import datetime, timedelta

from config.settings import settings
from database.models import ConversationMemory
from database.db import (
    get_conversation_session,
    upsert_conversation_session,
    delete_conversation_session,
    clear_customer_sessions,
    purge_expired_sessions,
)


class ConversationMemoryService:
    """Handles structured conversation memory and follow-up resolution."""

    @staticmethod
    def load_or_create(
        session_id: str,
        conversation_id: str,
        customer_id: str,
        ttl_minutes: Optional[int] = None,
    ) -> ConversationMemory:
        """Load active non-expired conversation memory or create a clean isolated instance."""
        purge_expired_sessions()

        s_id = (session_id or "default-session").strip()
        c_id = (conversation_id or "default-conv").strip()
        cust_id = (customer_id or "CUST001").strip()

        existing = get_conversation_session(s_id, c_id, cust_id)
        now_dt = datetime.now()
        if existing and existing.expires_at:
            try:
                exp_dt = datetime.strptime(existing.expires_at, "%Y-%m-%d %H:%M:%S")
                if exp_dt >= now_dt:
                    return existing
                delete_conversation_session(s_id, c_id, cust_id)
            except ValueError:
                pass

        ttl = ttl_minutes if ttl_minutes is not None else settings.SESSION_TTL_MINUTES
        now_str = now_dt.strftime("%Y-%m-%d %H:%M:%S")
        exp_str = (now_dt + timedelta(minutes=ttl)).strftime("%Y-%m-%d %H:%M:%S")
        mem = ConversationMemory(
            session_id=s_id,
            conversation_id=c_id,
            customer_id=cust_id,
            created_at=now_str,
            updated_at=now_str,
            expires_at=exp_str,
        )
        upsert_conversation_session(mem)
        return mem

    @staticmethod
    def save(memory: ConversationMemory, ttl_minutes: Optional[int] = None) -> None:
        """Persist updated conversation memory and refresh expiration timestamp."""
        now_dt = datetime.now()
        ttl = ttl_minutes if ttl_minutes is not None else settings.SESSION_TTL_MINUTES
        memory.updated_at = now_dt.strftime("%Y-%m-%d %H:%M:%S")
        memory.expires_at = (now_dt + timedelta(minutes=ttl)).strftime("%Y-%m-%d %H:%M:%S")
        upsert_conversation_session(memory)

    @staticmethod
    def reset_conversation(session_id: str, conversation_id: str, customer_id: str) -> bool:
        """Clear server-side context when customer clicks New Conversation."""
        return delete_conversation_session(session_id, conversation_id, customer_id)

    @staticmethod
    def clear_history(session_id: str, customer_id: str) -> int:
        """Delete all saved conversation states for a session/customer."""
        return clear_customer_sessions(session_id, customer_id)

    @staticmethod
    def append_turn(
        memory: ConversationMemory,
        user_text: str,
        assistant_text: str,
        intent: str,
        entities: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Record sanitized summary of latest turn inside bounded rolling history."""
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        history = list(memory.history or [])
        history.append({
            "role": "user",
            "text": user_text[:300],
            "intent": intent,
            "entities": entities or {},
            "timestamp": now_str,
        })
        history.append({
            "role": "assistant",
            "text": assistant_text[:400],
            "intent": intent,
            "timestamp": now_str,
        })
        memory.history = history[-16:]

    @staticmethod
    def extract_elapsed_hours(text: str) -> Optional[float]:
        """Parse numeric or spelled-out time expressions such as '2 hours', 'two days ago', '48 hrs', '30 minutes'."""
        if not text:
            return None
        normalized = text.lower()
        word_nums = [
            (r"\btwenty[\s-]+four\b", "24"),
            (r"\bforty[\s-]+eight\b", "48"),
            (r"\bseventy[\s-]+two\b", "72"),
            (r"\bhalf\s+an\s+hour\b", "30 minutes"),
            (r"\b(?:one|an|a)\s+(?=hour|hr|day|minute|min)\b", "1 "),
            (r"\btwo\b", "2"),
            (r"\bthree\b", "3"),
            (r"\bfour\b", "4"),
            (r"\bfive\b", "5"),
            (r"\bsix\b", "6"),
            (r"\btwelve\b", "12"),
        ]
        for pat, rep in word_nums:
            normalized = re.sub(pat, rep, normalized)

        m_hr = re.search(r"(\d+(?:\.\d+)?)\s*(?:hours?|hrs?|hr|ghante|ghanta|घंटे)\b", normalized, re.IGNORECASE)
        if m_hr:
            return float(m_hr.group(1))
        m_min = re.search(r"(\d+(?:\.\d+)?)\s*(?:minutes?|mins?|min|minute|मिनट)\b", normalized, re.IGNORECASE)
        if m_min:
            return round(float(m_min.group(1)) / 60.0, 2)
        m_day = re.search(r"(\d+(?:\.\d+)?)\s*(?:days?|din|दिन)\b", normalized, re.IGNORECASE)
        if m_day:
            return float(m_day.group(1)) * 24.0
        if re.search(r"\b(?:yesterday|last\s+night|kal)\b|कल", normalized, re.IGNORECASE):
            return 24.0
        if re.search(r"\b(?:today|just\s+now|aaj)\b|आज", normalized, re.IGNORECASE):
            return 1.0
        return None

    @staticmethod
    def is_time_followup(text: str) -> bool:
        """Detect follow-up threshold or elapsed-time statements such as 'What if it has only been 2 hours?' or 'It happened yesterday.'."""
        lower = (text or "").lower()
        has_time = ConversationMemoryService.extract_elapsed_hours(lower) is not None
        followup_markers = [
            "what if", "only been", "just been", "after", "within", "ago",
            "happened", "delivered", "arrived", "yesterday", "last night", "today",
            "agar", "sirf", "kal", "अगर", "सिर्फ", "कल",
        ]
        return has_time and (any(m in lower for m in followup_markers) or len(lower.split()) <= 12)

    @staticmethod
    def has_pronoun_or_followup_ref(text: str) -> bool:
        """Detect pronoun or ordinal back-references ('it', 'that', 'this order', 'second one', 'that ticket', 'money back for that')."""
        lower = (text or "").lower()
        patterns = [
            r"\b(it|this order|that order|that one|this one|my order|same order|this ticket|that ticket)\b",
            r"\b(for that|for this|about that|about it|get money back for that)\b",
            r"\b(second one|first one|third one|previous order|last order|earlier order|previous one|second order)\b",
            r"\b(why was it|when will it|will it still|can i cancel it|what about (my|the) (refund|second|first|previous)|what should i do now|it happened)\b",
            r"\b(ye order|wo order|iska|uska|kab aayega|kyu cancel)\b",
        ]
        return any(re.search(p, lower) for p in patterns)


memory_service = ConversationMemoryService()
