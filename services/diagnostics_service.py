"""
Operational Diagnostics & Observability Tracker for FoodieHelp AI
Maintains thread-safe, in-memory latency, AI inference, retrieval, and fallback telemetry
with zero customer PII or credential storage.
"""

from __future__ import annotations

import threading
from collections import deque, Counter
from datetime import datetime
from typing import Dict, Any, List, Optional


class DiagnosticsService:
    """Thread-safe internal telemetry tracker for observability without external dependencies."""

    def __init__(self):
        self._lock = threading.Lock()
        self._latencies_ms: deque = deque(maxlen=500)
        self._intent_counts: Counter = Counter()
        self._fallback_counts: Counter = Counter()
        self._recent_traces: deque = deque(maxlen=50)
        self.total_requests: int = 0
        self.failed_requests: int = 0
        self.last_ai_inference_at: Optional[str] = None
        self.last_ai_inference_status: str = "never_run"
        self.last_ai_model: Optional[str] = None
        self.last_ai_fallback_reason: str = "none"

    def record_ai_inference(self, status: str, model: Optional[str] = None, error_category: str = "none") -> None:
        with self._lock:
            self.last_ai_inference_at = datetime.now().isoformat(timespec="seconds")
            self.last_ai_inference_status = status
            if model:
                self.last_ai_model = model
            self.last_ai_fallback_reason = error_category

    def record_chat_turn(
        self,
        intent: str,
        action_taken: str,
        latency_ms: float,
        matched_article_ids: Optional[List[str]] = None,
        retrieval_scores: Optional[List[Dict[str, Any]]] = None,
        fallback_reason: str = "none",
        failed: bool = False,
    ) -> None:
        with self._lock:
            self.total_requests += 1
            if failed:
                self.failed_requests += 1
            self._latencies_ms.append(float(latency_ms))
            self._intent_counts[intent or "Unknown Intent"] += 1
            self._fallback_counts[fallback_reason or "none"] += 1
            self._recent_traces.append({
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "intent": intent,
                "action": action_taken,
                "latency_ms": round(float(latency_ms), 1),
                "matched_article_ids": list(matched_article_ids or []),
                "retrieval_scores": list(retrieval_scores or []),
                "fallback_reason": fallback_reason or "none",
            })

    def get_latency_percentiles(self) -> Dict[str, Any]:
        with self._lock:
            samples = sorted(self._latencies_ms)
            if not samples:
                return {"count": 0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
            n = len(samples)
            p50 = samples[min(n - 1, int(0.50 * (n - 1)))]
            p95 = samples[min(n - 1, int(0.95 * (n - 1)))]
            return {
                "count": n,
                "p50_ms": round(p50, 1),
                "p95_ms": round(p95, 1),
                "max_ms": round(samples[-1], 1),
            }

    def get_snapshot(self) -> Dict[str, Any]:
        lat = self.get_latency_percentiles()
        with self._lock:
            return {
                "total_requests": self.total_requests,
                "failed_requests": self.failed_requests,
                "error_rate_pct": round((self.failed_requests / self.total_requests * 100.0), 2) if self.total_requests else 0.0,
                "latency": lat,
                "last_ai_inference_at": self.last_ai_inference_at,
                "last_ai_inference_status": self.last_ai_inference_status,
                "last_ai_model": self.last_ai_model,
                "active_fallback_mode": self.last_ai_inference_status not in ("ok", "never_run"),
                "intent_distribution": dict(self._intent_counts),
                "fallback_distribution": dict(self._fallback_counts),
                "recent_traces": list(self._recent_traces)[-10:],
            }


diagnostics_service = DiagnosticsService()
