"""
FoodieHelp AI — Customer Support Web Platform
FastAPI backend providing context-aware AI chat, session memory resets,
feedback persistence, authorized order/ticket lookups, rate limiting, and health monitoring.
"""

from __future__ import annotations

import os
import re
import sys
import time

# Guarantee UTF-8 logging/stdout safety for Hindi Devanagari and emoji inputs on any host OS
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
import logging
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List
from contextlib import asynccontextmanager
from collections import deque

import uvicorn
from fastapi import FastAPI, Request, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field, field_validator

from config.settings import settings
from database.db import (
    init_db,
    get_connection,
    get_order_for_customer,
    get_refunds_by_order,
    save_chat_feedback,
)
from database.seed import seed_database
from ingestion.vector_store import VectorStore, index_directory
from agent.orchestrator import agent_orchestrator
from services.gemini_service import gemini_service
from services.diagnostics_service import diagnostics_service
from services.order_service import ORDER_NOT_IN_ACCOUNT_MSG
from services.order_state_service import build_order_view
from services.ticket_service import ticket_service


# --- Structured Logging with Secret Redaction ---

logger = logging.getLogger("foodiehelp")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


_SECRET_RE = re.compile(r"(AIza[0-9A-Za-z_-]{20,}|AQ\.[0-9A-Za-z_-]{20,}|emb_[0-9A-Za-z_-]{16,}|Bearer\s+[0-9A-Za-z._-]+)")


def redact_sensitive_text(text: str) -> str:
    """Mask API keys, bearer tokens, or deploy tokens from logs."""
    return _SECRET_RE.sub("[REDACTED]", text or "")


# --- Thread-Safe Sliding Window Rate Limiter ---

class RateLimiter:
    """In-memory per-key sliding-window rate limiter (60s window)."""

    def __init__(self, max_requests: int = 60, window_seconds: int = 60):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: Dict[str, deque] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, limit_override: Optional[int] = None) -> bool:
        limit = limit_override if limit_override is not None else self.max_requests
        now = time.monotonic()
        with self._lock:
            q = self._buckets.setdefault(key, deque())
            while q and (now - q[0]) > self.window_seconds:
                q.popleft()
            if len(q) >= limit:
                return False
            q.append(now)
            return True

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


rate_limiter = RateLimiter(max_requests=settings.RATE_LIMIT_PER_MINUTE, window_seconds=60)


# --- Pydantic Schemas ---

class ChatRequest(BaseModel):
    message: str = Field(..., max_length=2000)
    customer_id: str = Field(default="CUST001", min_length=3, max_length=20)
    session_id: Optional[str] = Field(default=None, max_length=80)
    conversation_id: Optional[str] = Field(default=None, max_length=80)
    request_id: Optional[str] = Field(default=None, max_length=80)
    pending_confirmation: Optional[Dict[str, Any]] = None

    @field_validator("customer_id")
    @classmethod
    def check_customer_id(cls, v: str) -> str:
        clean = (v or "").strip()
        if not re.match(r"^[A-Za-z0-9_-]{3,20}$", clean):
            raise ValueError("Invalid customer_id format.")
        return clean


class ConversationResetRequest(BaseModel):
    customer_id: str = Field(default="CUST001", min_length=3, max_length=20)
    session_id: str = Field(..., min_length=3, max_length=80)
    conversation_id: Optional[str] = Field(default=None, max_length=80)


class FeedbackRequest(BaseModel):
    session_id: str = Field(..., min_length=3, max_length=80)
    conversation_id: str = Field(..., min_length=3, max_length=80)
    message_id: str = Field(..., min_length=1, max_length=80)
    rating: str

    @field_validator("rating")
    @classmethod
    def check_rating(cls, v: str) -> str:
        val = (v or "").strip().lower()
        if val not in {"helpful", "not_helpful"}:
            raise ValueError("Rating must be 'helpful' or 'not_helpful'.")
        return val


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize system database and verified internal knowledge base on startup."""
    init_db()
    seed_database(force_reseed=False)
    try:
        vstore = VectorStore()
        stats = vstore.get_stats()
        if stats["total_chunks"] == 0:
            index_directory(force_reindex=False)
    except Exception as e:
        logger.warning(f"Knowledge base initialization notice: {redact_sensitive_text(str(e))}")
    yield


app = FastAPI(
    title="FoodieHelp Support",
    description="Customer Support Platform for Food Delivery Orders, Refunds, Tickets, and Policies.",
    version="3.0.0",
    lifespan=lifespan,
)

templates_dir = Path(__file__).resolve().parent / "templates"
templates = Jinja2Templates(directory=str(templates_dir))


@app.exception_handler(Exception)
async def safe_global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled error on {request.url.path}: {redact_sensitive_text(str(exc))}")
    return JSONResponse(
        status_code=500,
        content={"error": "INTERNAL_ERROR", "message": "We encountered an internal issue processing your request. Please try again."},
    )


def _client_rate_key(request: Request, customer_id: str = "") -> str:
    host = request.client.host if request.client else "local"
    return f"{host}:{customer_id}"


@app.get("/", response_class=HTMLResponse)
def customer_support_home(request: Request):
    """Serve the FoodieHelp Customer Support Chat interface."""
    return templates.TemplateResponse(request=request, name="index.html")


@app.get("/health")
def health_check():
    """Health check endpoint verifying SQLite DB connectivity, KB index status, and safe configuration flags."""
    try:
        with get_connection() as conn:
            conn.execute("SELECT 1").fetchone()
        vs_stats = VectorStore().get_stats()
        kb_count = vs_stats.get("total_chunks", 0)
        snap = diagnostics_service.get_snapshot()
        return {
            "status": "ok",
            "database": "ok",
            "knowledge_base_chunks": kb_count,
            "knowledge_base_index_status": "ready" if kb_count > 0 else "empty",
            "retrieval_mode": "hybrid_semantic+lexical" if (gemini_service.is_available() or VectorStore().collection is not None) else "hybrid_bm25+ngram",
            "demo_mode": True,
            "ai_provider_configured": gemini_service.is_available(),
            "ai_model": settings.GEMINI_MODEL,
            "last_ai_inference_status": snap.get("last_ai_inference_status", "never_run"),
            "storage_mode": "volume" if settings.is_persistent_volume() else "local",
            "database_persistence": "persistent_volume" if settings.is_persistent_volume() else "ephemeral_local",
        }
    except Exception as e:
        logger.error(f"Health check failed: {redact_sensitive_text(str(e))}")
        return JSONResponse(
            status_code=503,
            content={"status": "degraded", "database": "unavailable"},
        )


@app.get("/api/internal/diagnostics")
def internal_diagnostics(request: Request):
    """Protected operational diagnostics (requires X-Admin-Token when ADMIN_DIAGNOSTICS_TOKEN is configured or loopback)."""
    configured_token = settings.ADMIN_DIAGNOSTICS_TOKEN
    supplied = request.headers.get("X-Admin-Token", "").strip()
    client_host = request.client.host if request.client else ""
    if configured_token:
        if supplied != configured_token:
            raise HTTPException(status_code=403, detail="Forbidden")
    elif client_host not in ("127.0.0.1", "::1", "testclient"):
        raise HTTPException(status_code=403, detail="Protected diagnostics endpoint")

    snap = diagnostics_service.get_snapshot()
    vs_stats = VectorStore().get_stats()
    return {
        "ai_provider_configured": gemini_service.is_available(),
        "ai_model": settings.GEMINI_MODEL,
        "knowledge_base_chunks": vs_stats.get("total_chunks", 0),
        "knowledge_base_documents": vs_stats.get("total_documents", 0),
        "storage_mode": "volume" if settings.is_persistent_volume() else "local",
        "metrics": snap,
    }


@app.post("/api/chat")
def chat_endpoint(req: ChatRequest, request: Request):
    """Process customer inquiry with session memory, entity validation, tools, and consistency validation."""
    if not rate_limiter.allow(_client_rate_key(request, req.customer_id)):
        return JSONResponse(
            status_code=429,
            content={"error": "RATE_LIMIT_EXCEEDED", "message": "Too many messages sent quickly — please wait a moment and try again."},
        )

    started = time.perf_counter()
    resp = agent_orchestrator.process_message(
        user_message=req.message,
        customer_id=req.customer_id,
        session_state={"pending_confirmation": req.pending_confirmation},
        session_id=req.session_id,
        conversation_id=req.conversation_id,
    )
    elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
    safe_tool_meta = resp.tool_data or {}
    matched_ids = safe_tool_meta.get("matched_article_ids", []) if isinstance(safe_tool_meta, dict) else []
    scores = safe_tool_meta.get("retrieval_scores", []) if isinstance(safe_tool_meta, dict) else []
    fallback_reason = safe_tool_meta.get("fallback_reason", "none") if isinstance(safe_tool_meta, dict) else "none"
    diagnostics_service.record_chat_turn(
        intent=resp.intent,
        action_taken=resp.action_taken,
        latency_ms=elapsed_ms,
        matched_article_ids=matched_ids,
        retrieval_scores=scores,
        fallback_reason=fallback_reason,
        failed=(fallback_reason == "database_failure"),
    )
    logger.info(
        f"chat intent={resp.intent} action={resp.action_taken} lang={resp.language} "
        f"articles={matched_ids} fallback={fallback_reason} ms={elapsed_ms}"
    )

    return {
        "content": resp.content,
        "action_taken": resp.action_taken,
        "tool_used": resp.tool_used,
        "tool_data": resp.tool_data,
        "sources": resp.sources,
        "pending_confirmation": resp.pending_confirmation,
        "suggested_replies": resp.suggested_replies,
        "cards": resp.cards,
        "intent": resp.intent,
        "language": resp.language,
        "workflow_step": resp.workflow_step,
        "selected_order_id": resp.selected_order_id,
        "selected_ticket_id": resp.selected_ticket_id,
        "conversation_id": req.conversation_id,
        "request_id": req.request_id,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "latency_ms": elapsed_ms,
    }


@app.post("/api/conversations/reset")
def reset_conversation_endpoint(req: ConversationResetRequest):
    """Clear server-side context for a specific conversation."""
    if req.conversation_id:
        cleared = agent_orchestrator.reset_conversation(req.session_id, req.conversation_id, req.customer_id)
        return {"success": True, "cleared": cleared, "conversation_id": req.conversation_id}
    count = agent_orchestrator.reset_conversation(req.session_id, f"conv-{req.customer_id}", req.customer_id)
    return {"success": True, "cleared": count}


@app.post("/api/conversations/clear")
def clear_all_conversations_endpoint(req: ConversationResetRequest):
    """Clear all saved conversation states for a session/customer."""
    from services.memory_service import memory_service
    removed = memory_service.clear_history(req.session_id, req.customer_id)
    return {"success": True, "removed_sessions": removed}


@app.post("/api/feedback")
def feedback_endpoint(req: FeedbackRequest):
    """Persist user helpful / not_helpful message feedback."""
    save_chat_feedback(req.session_id, req.conversation_id, req.message_id, req.rating)
    return {"success": True, "rating": req.rating}


@app.get("/api/orders/{order_id}")
def lookup_order(order_id: str, customer_id: str = Query(default="CUST001")):
    """Authorized order lookup returning status-consistent details without leaking other accounts."""
    clean_id = order_id.strip().upper()
    clean_cust = customer_id.strip()
    order = get_order_for_customer(clean_id, clean_cust)
    if not order:
        return {"found": False, "message": ORDER_NOT_IN_ACCOUNT_MSG}

    refunds = get_refunds_by_order(order.order_id, clean_cust)
    view = build_order_view(order, refunds=refunds)
    return {
        "found": True,
        "order_id": view["order_id"],
        "restaurant_name": view["restaurant_name"],
        "status": view["order_status"],
        "amount": view["order_amount"],
        "estimated_delivery": view["estimated_delivery_time"],
        "delivered_at": view["delivered_at"],
        "cancellation_reason": view["cancellation_reason"],
        "refund_status": view["refund_status"],
        "refund_amount": view["refund_amount"],
        "refund_reference": view["refund_reference"],
        "card": view["card"],
    }


@app.get("/api/tickets/{ticket_id}")
def lookup_ticket(ticket_id: str, customer_id: str = Query(default="CUST001")):
    """Authorized ticket lookup returning verified TicketCard."""
    return ticket_service.get_ticket_status(ticket_id=ticket_id, customer_id=customer_id)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    host = "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1"
    print(f"\n[*] Starting FoodieHelp Customer Support on http://{host}:{port} ...")
    uvicorn.run("app:app", host=host, port=port, reload=False)
