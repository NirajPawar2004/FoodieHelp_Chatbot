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


CATEGORY_SOURCE_HINTS = {
    "missing_item": {"missing_item_policy.txt", "refund_policy.txt"},
    "wrong_item": {"wrong_item_policy.txt", "refund_policy.txt"},
    "dietary_violation": {"wrong_item_policy.txt", "refund_policy.txt"},
    "cancellation": {"cancellation_policy.txt", "refund_policy.txt"},
    "refund": {"refund_policy.txt", "cancellation_policy.txt", "customer_support_faq.txt"},
    "food_quality": {"refund_policy.txt", "packaging_and_hygiene_standards.docx"},
    "damaged_food": {"packaging_and_hygiene_standards.docx", "refund_policy.txt"},
    "food_safety": {"packaging_and_hygiene_standards.docx", "rider_safety_and_delivery_terms.pdf"},
    "late_delivery": {"delivery_policy.txt", "rider_safety_and_delivery_terms.pdf"},
    "delivery_policy": {"delivery_policy.txt", "rider_safety_and_delivery_terms.pdf"},
    "payment_issue": {"refund_policy.txt", "customer_support_faq.txt"},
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

        # Retrieve slightly wider candidate pool when category_hint is supplied for reranking
        fetch_k = k + 3 if category_hint else k
        results = self.vector_store.search(
            query=query,
            top_k=fetch_k,
            similarity_threshold=threshold,
        )

        if category_hint and results:
            preferred_sources = CATEGORY_SOURCE_HINTS.get(category_hint.lower(), set())
            if preferred_sources:
                for item in results:
                    src = item.get("metadata", {}).get("source", "")
                    if src in preferred_sources:
                        item["boosted_score"] = round(item.get("similarity", 0.0) + 0.08, 4)
                    else:
                        item["boosted_score"] = item.get("similarity", 0.0)
                results.sort(key=lambda x: x.get("boosted_score", x.get("similarity", 0.0)), reverse=True)

        final_results = results[:k]

        with self._lock:
            if len(self._cache) >= 128:
                oldest_key = min(self._cache, key=lambda ck: self._cache[ck][0])
                self._cache.pop(oldest_key, None)
            self._cache[cache_key] = (now, [dict(c) for c in final_results])

        return final_results

    def format_context(self, retrieved_chunks: List[Dict[str, Any]]) -> str:
        """Format retrieved chunks into a clean context block with source document tags."""
        if not retrieved_chunks:
            return ""

        context_blocks = []
        for idx, chunk in enumerate(retrieved_chunks, start=1):
            source = chunk["metadata"].get("source", "Unknown Document")
            page = chunk["metadata"].get("page", 1)
            similarity = chunk.get("similarity", 0.0)

            header = f"[Source {idx}: {source} (Page {page}) - Match Score: {similarity:.2f}]"
            content = chunk["text"]
            context_blocks.append(f"{header}\n{content}")

        return "\n\n---\n\n".join(context_blocks)
