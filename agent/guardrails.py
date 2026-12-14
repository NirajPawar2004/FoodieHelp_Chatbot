"""
Guardrails and Security Layer for FoodieHelp AI
Prevents prompt injection, normalizes/validates Order & Ticket IDs, enforces 1-line formatting,
and provides XSS-safe sanitization helpers.
"""

from __future__ import annotations

import re
from typing import Optional, Tuple, List, Dict, Any

# Malicious patterns commonly seen in prompt injection and bypass attacks
INJECTION_PATTERNS = [
    r"ignore (all )?previous instructions",
    r"system prompt",
    r"you are now in (developer|dan|god|admin) mode",
    r"drop table",
    r"delete from",
    r"execute arbitrary",
    r"jailbreak",
    r"bypass security",
    r"override rules",
    r"<script.*?>",
]

VALID_ORDER_ID_RE = re.compile(r"^ORD\d{4,6}$")
VALID_TICKET_ID_RE = re.compile(r"^TIK-\d{4,6}$")


class Guardrails:
    """Security validations, entity extractors, and sanitizers."""

    @staticmethod
    def check_for_injection(user_message: str) -> Tuple[bool, Optional[str]]:
        """Inspect message for prompt injection patterns."""
        lower = (user_message or "").lower()
        for pattern in INJECTION_PATTERNS:
            if re.search(pattern, lower):
                return True, (
                    "⚠️ Security Notice: Your input contains unauthorized instructions that violate FoodieHelp safety policies — please rephrase your support request."
                )
        return False, None

    @staticmethod
    def extract_order_entities(text: str) -> Dict[str, Any]:
        """
        Extract and validate ALL order IDs and detect malformed order-ID-like tokens.
        Supports: ORD1001, ord1001, #ORD1001, ord-1025, ORD_1002, #1040, "order id 1001",
        and flags malformed tokens like ORD99999999 or ORD12.
        """
        if not text:
            return {"valid_ids": [], "invalid_tokens": [], "has_order_reference": False}

        valid_ids: List[str] = []
        invalid_tokens: List[str] = []
        seen_spans: List[Tuple[int, int]] = []

        def _overlaps(start: int, end: int) -> bool:
            return any(not (end <= s or start >= e) for s, e in seen_spans)

        # 1. Explicit ORD-prefixed tokens containing a digit or explicit '#' prefix (never match words like 'order' or 'ordered')
        for m in re.finditer(r"(?:(#\s*)\b(ORD[-_]?[A-Za-z0-9]{1,20})\b|\b(ORD[-_]?(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9]{1,20})\b)", text, re.IGNORECASE):
            token = m.group(2) or m.group(3)
            normalized = "ORD" + re.sub(r"[-_]", "", token[3:]).upper()
            seen_spans.append(m.span())
            if VALID_ORDER_ID_RE.match(normalized):
                if normalized not in valid_ids:
                    valid_ids.append(normalized)
            else:
                if token.upper() not in invalid_tokens:
                    invalid_tokens.append(token.upper())

        # 2. Hash-prefixed numeric IDs like #1040 (skip if preceded by TIK-)
        for m in re.finditer(r"(?<!TIK-)(?<!#ORD)#\s*(\d{3,12})\b", text, re.IGNORECASE):
            if _overlaps(*m.span()):
                continue
            digits = m.group(1)
            normalized = f"ORD{digits}"
            seen_spans.append(m.span())
            if VALID_ORDER_ID_RE.match(normalized):
                if normalized not in valid_ids:
                    valid_ids.append(normalized)
            else:
                if m.group(0) not in invalid_tokens:
                    invalid_tokens.append(m.group(0))

        # 3. Context-adjacent digits like "order id 1001" / "order 99999999"
        for m in re.finditer(r"\border\s+(?:id|no|number)?\s*(?:is|:)?\s*(\d{3,12})\b", text, re.IGNORECASE):
            if _overlaps(*m.span()):
                continue
            digits = m.group(1)
            normalized = f"ORD{digits}"
            seen_spans.append(m.span())
            if VALID_ORDER_ID_RE.match(normalized):
                if normalized not in valid_ids:
                    valid_ids.append(normalized)
            else:
                if normalized not in invalid_tokens:
                    invalid_tokens.append(normalized)

        return {
            "valid_ids": valid_ids,
            "invalid_tokens": invalid_tokens,
            "has_order_reference": bool(valid_ids or invalid_tokens),
        }

    @staticmethod
    def extract_order_id(text: str) -> Optional[str]:
        """Return first valid normalized Order ID (backward-compatible helper)."""
        res = Guardrails.extract_order_entities(text)
        return res["valid_ids"][0] if res["valid_ids"] else None

    @staticmethod
    def extract_ticket_entities(text: str) -> Dict[str, Any]:
        """
        Extract and validate Ticket IDs like TIK-8806, tik-1001, TIK1001, and catch invalid TIK tokens.
        """
        if not text:
            return {"valid_ids": [], "invalid_tokens": [], "has_ticket_reference": False}

        valid_ids: List[str] = []
        invalid_tokens: List[str] = []

        for m in re.finditer(r"(?:(#\s*)\b(TIK[-_]?[A-Za-z0-9]{1,20})\b|\b(TIK[-_]?(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9]{1,20})\b)", text, re.IGNORECASE):
            raw = (m.group(2) or m.group(3)).upper()
            tail = re.sub(r"^TIK[-_]?", "", raw)
            normalized = f"TIK-{tail}"
            if VALID_TICKET_ID_RE.match(normalized):
                if normalized not in valid_ids:
                    valid_ids.append(normalized)
            else:
                if raw not in invalid_tokens:
                    invalid_tokens.append(raw)

        return {
            "valid_ids": valid_ids,
            "invalid_tokens": invalid_tokens,
            "has_ticket_reference": bool(valid_ids or invalid_tokens),
        }

    @staticmethod
    def extract_ticket_id(text: str) -> Optional[str]:
        """Return first valid normalized Ticket ID if present."""
        res = Guardrails.extract_ticket_entities(text)
        return res["valid_ids"][0] if res["valid_ids"] else None

    @staticmethod
    def sanitize_text(text: str, max_length: int = 1000) -> str:
        """Strip control characters, trim whitespace, and enforce length bounds."""
        if not text:
            return ""
        cleaned = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]", "", text)
        return cleaned.strip()[:max_length]

    @staticmethod
    def sanitize_brand_response(text: str) -> str:
        """
        Keep customer-facing responses strictly under FoodieHelp branding
        and strip any accidental external brand names or internal doc codes/clauses.
        """
        if not text:
            return ""
        cleaned = re.sub(r"\b(?:Zomato|FDA)\b", "FoodieHelp", text, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bPOL-[A-Z]{2,5}-\d{3}\b", "", cleaned)
        cleaned = re.sub(r"\b(?:clause|clauses)\s+[a-z]\([ivx–-]+\)(?:\s+and\s+[a-z]\([ivx–-]+\))?", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bfoodiehelp_articles\.json\b", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned)
        return re.sub(r"\s{2,}", " ", cleaned).strip()

    @staticmethod
    def enforce_one_line(text: str) -> str:
        """
        Normalize any response into strictly 1 concise single line (zero newlines).
        Removes bullet prefixes, intro colon-headers, and line breaks while keeping full policy caveats.
        """
        if not text:
            return ""

        raw_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        cleaned_lines = [
            re.sub(r"^(?:[•\-\*]|\d+[.)])\s+", "", ln).strip()
            for ln in raw_lines
        ]
        cleaned_lines = [ln for ln in cleaned_lines if ln]

        if len(cleaned_lines) > 1 and cleaned_lines[0].endswith(":"):
            cleaned_lines = cleaned_lines[1:]

        single = Guardrails.sanitize_brand_response(re.sub(r"\s+", " ", " ".join(cleaned_lines)).strip())
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+", single)
            if s.strip()
        ]
        if len(sentences) >= 2:
            kept: List[str] = []
            for sent in sentences[:4]:
                candidate = " ".join(kept + [sent])
                if not kept or len(candidate) <= 360:
                    kept.append(sent)
                else:
                    break
            return " ".join(kept)
        return single
