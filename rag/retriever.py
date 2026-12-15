"""
Retriever Module for FoodieHelp AI
Fetches relevant policy passages from persistent ChromaDB or precomputed semantic index,
applies category-aware boosting and TTL caching, and formats context for LLM generation.
"""

from __future__ import annotations

import time
import threading
from typing import List, Dict, Any, Optional, Tuple

from config.settings import settings
from ingestion.vector_store import VectorStore


CATEGORY_ARTICLE_HINTS: Dict[str, List[str]] = {
    "delivery_policy": ["DEL01", "DEL02"],
    "late_delivery": ["DEL02", "DEL01"],
    "cancellation": ["CAN01", "CAN02"],
    "restaurant_cancellation": ["CAN02", "REF02"],
    "refund": ["REF01", "REF02", "MIS01"],
    "general_refund": ["REF01", "REF02"],
    "platform_fee": ["REF02", "REF01"],
    "missing_item": ["MIS01"],
    "wrong_item": ["QLT01", "DIET01"],
    "damaged_food": ["QLT01", "SAFE01"],
    "food_quality": ["QLT01"],
    "food_safety": ["SAFE01"],
    "dietary_violation": ["DIET01", "QLT01"],
    "preparation_instructions": ["INS01"],
    "ticket_tracking": ["HELP01"],
    "human_escalation": ["HELP01"],
    "payment_issue": ["REF01", "REF02"],
    "duplicate_payment": ["REF01", "REF02"],
}

CATEGORY_SOURCE_HINTS = {
    "missing_item": {"foodiehelp_articles.json", "missing_item_policy.txt", "refund_policy.txt"},
    "wrong_item": {"foodiehelp_articles.json", "wrong_item_policy.txt", "refund_policy.txt"},
    "dietary_violation": {"foodiehelp_articles.json", "wrong_item_policy.txt", "refund_policy.txt"},
    "cancellation": {"foodiehelp_articles.json", "cancellation_policy.txt", "refund_policy.txt"},
    "restaurant_cancellation": {"foodiehelp_articles.json", "cancellation_policy.txt", "refund_policy.txt"},
    "refund": {"foodiehelp_articles.json", "refund_policy.txt", "cancellation_policy.txt", "customer_support_faq.txt"},
    "general_refund": {"foodiehelp_articles.json", "refund_policy.txt"},
    "platform_fee": {"foodiehelp_articles.json", "refund_policy.txt"},
    "food_quality": {"foodiehelp_articles.json", "refund_policy.txt", "packaging_and_hygiene_standards.docx"},
    "damaged_food": {"foodiehelp_articles.json", "packaging_and_hygiene_standards.docx", "refund_policy.txt"},
    "food_safety": {"foodiehelp_articles.json", "packaging_and_hygiene_standards.docx", "rider_safety_and_delivery_terms.pdf"},
    "late_delivery": {"foodiehelp_articles.json", "delivery_policy.txt", "rider_safety_and_delivery_terms.pdf"},
    "delivery_policy": {"foodiehelp_articles.json", "delivery_policy.txt", "rider_safety_and_delivery_terms.pdf"},
    "preparation_instructions": {"foodiehelp_articles.json"},
    "ticket_tracking": {"foodiehelp_articles.json"},
    "human_escalation": {"foodiehelp_articles.json"},
    "payment_issue": {"foodiehelp_articles.json", "refund_policy.txt", "customer_support_faq.txt"},
}


class PolicyRetriever:
    """Retrieves and caches policy knowledge for grounded RAG generation."""

    def __init__(self, vector_store: Optional[VectorStore] = None):
        self.vector_store = vector_store or VectorStore()
        self._cache: Dict[Tuple[str, int, float, Optional[str]], Tuple[float, List[Dict[str, Any]]]] = {}
        self._lock = threading.Lock()

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
        category_hint: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Query vector store for passages semantically close to customer's inquiry,
        applying optional category metadata boosting and TTL caching.
        """
        k = top_k if top_k is not None else settings.TOP_K_CHUNKS
        threshold = similarity_threshold if similarity_threshold is not None else settings.SIMILARITY_THRESHOLD
        norm_q = (query or "").strip().lower()
        cache_key = (norm_q, k, threshold, category_hint)
        now = time.monotonic()

        with self._lock:
            cached = self._cache.get(cache_key)
            if cached and (now - cached[0]) < settings.RAG_CACHE_TTL_SECONDS:
                return [dict(c) for c in cached[1]]

        # Retrieve wider candidate pool; allow slightly lower raw threshold when category_hint targets a known topic
        fetch_k = max(k * 3, 10) if category_hint else max(k * 2, 8)
        search_threshold = min(threshold, 0.25) if category_hint else threshold
        results = self.vector_store.search(
            query=query,
            top_k=fetch_k,
            similarity_threshold=search_threshold,
        )

        # Exclude legacy conflict-flagged chunks whenever canonical/non-conflicting chunks matched
        non_conflicting = [c for c in results if not (c.get("metadata") or {}).get("conflict_flagged", False)]
        if non_conflicting:
            results = non_conflicting

        if results:
            preferred_articles = CATEGORY_ARTICLE_HINTS.get((category_hint or "").lower(), [])
            preferred_sources = CATEGORY_SOURCE_HINTS.get((category_hint or "").lower(), set())
            filtered_results: List[Dict[str, Any]] = []
            for item in results:
                meta = item.get("metadata") or {}
                src = meta.get("source", "")
                art_id = meta.get("article_id", "")
                raw_sim = float(item.get("similarity", 0.0))
                boost = 0.0
                if art_id and preferred_articles:
                    if art_id == preferred_articles[0]:
                        boost += 0.14
                    elif art_id in preferred_articles:
                        boost += 0.08
                if src in preferred_sources:
                    boost += 0.04
                if meta.get("is_article"):
                    boost += 0.03
                boosted = round(raw_sim + boost, 4)
                item["boosted_score"] = boosted
                if raw_sim >= threshold or (preferred_articles and art_id in preferred_articles and boosted >= threshold):
                    filtered_results.append(item)
            results = filtered_results
            results.sort(key=lambda x: x.get("boosted_score", x.get("similarity", 0.0)), reverse=True)

        # Deduplicate across article_id / chunk_id to prevent duplicate policy blocks in prompt
        final_results: List[Dict[str, Any]] = []
        seen_keys = set()
        for r in results:
            art_id = (r.get("metadata") or {}).get("article_id")
            dedup_key = f"art:{art_id}" if art_id else f"chunk:{r.get('chunk_id', '')}"
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            final_results.append(r)
            if len(final_results) >= k:
                break

        with self._lock:
            if len(self._cache) >= 128:
                oldest_key = min(self._cache, key=lambda ck: self._cache[ck][0])
                self._cache.pop(oldest_key, None)
            self._cache[cache_key] = (now, [dict(c) for c in final_results])

        return final_results

    def format_context(self, retrieved_chunks: List[Dict[str, Any]]) -> str:
        """Format retrieved chunks into a clean internal prompt context with article/source IDs."""
        if not retrieved_chunks:
            return ""

        context_blocks = []
        for idx, chunk in enumerate(retrieved_chunks, start=1):
            meta = chunk.get("metadata") or {}
            source = meta.get("source", "Unknown Document")
            art_id = meta.get("article_id", "")
            src_id = meta.get("source_id", "")
            section = meta.get("section", "")
            ref = meta.get("reference", "")
            page = meta.get("page", 1)
            similarity = chunk.get("similarity", 0.0)

            if art_id:
                sec_part = f" | Section: {section}" if section else ""
                header = f"[Internal Guidance {idx}: ID={art_id} | Source={src_id}{sec_part} | Match Score: {similarity:.2f}]"
                ref_line = f"\nInternal Reference Rule (do not quote external names/clauses to customer): {ref}" if ref else ""
                content = f"{meta.get('title', '')}: {meta.get('canonical_answer') or chunk['text']}{ref_line}"
            else:
                header = f"[Internal Source {idx}: {source} (Page {page}) - Match Score: {similarity:.2f}]"
                content = chunk["text"]
            context_blocks.append(f"{header}\n{content}")

        return "\n\n---\n\n".join(context_blocks)
