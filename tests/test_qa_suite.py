"""
Comprehensive Automated QA Regression Suite for FoodieHelp AI (Phase 13: Test Groups A - E)
Tests Order Management (01-12), Conversation Memory (13-23), Business Logic (24-34),
Ticket Management (35-40), Input & Multilingual NLU (41-50), plus Security & Performance.
Runs entirely against isolated temporary SQLite databases.
"""

from __future__ import annotations

import time
import sqlite3
from datetime import datetime, timedelta
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app import app, rate_limiter
from config.settings import settings
from database.db import (
    init_db,
    get_connection,
    get_order_by_id,
    get_refunds_by_order,
    update_order_status,
)
from database.seed import seed_database
from agent.orchestrator import AgentOrchestrator
from agent.guardrails import Guardrails
from services.gemini_service import GeminiService
from services.memory_service import memory_service
from services.order_service import order_service
from services.order_state_service import validate_response_consistency
from services.refund_service import refund_service
from services.ticket_service import ticket_service
from rag.rag_pipeline import RAGPipeline


@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    """Isolate each test to its own temporary SQLite database and clean rate limiter."""
    test_db = tmp_path / "foodiehelp_qa.db"
    monkeypatch.setattr(settings, "DATABASE_PATH", test_db)
    init_db(test_db)
    seed_database(db_path=test_db, force_reseed=True)
    rate_limiter.reset()
    yield test_db


def _insert_fresh_delivered_order(order_id: str = "ORD1901", customer_id: str = "CUST001", hours_ago: float = 1.0):
    now_str = (datetime.now() - timedelta(hours=hours_ago)).strftime("%Y-%m-%d %H:%M:%S")
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO orders (
                order_id, customer_id, customer_name, restaurant_name,
                ordered_items, order_amount, order_date_time, payment_method,
                order_status, estimated_delivery_time, delivery_address,
                delivered_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                order_id, customer_id, "Aarav Sharma", "Fresh Kitchen",
                '[{"item_name": "Paneer Wrap", "quantity": 1, "price": 240.0, "subtotal": 240.0}, {"item_name": "Masala Chai", "quantity": 1, "price": 60.0, "subtotal": 60.0}]',
                300.0, now_str, "UPI", "Delivered", "Delivered",
                "Flat 402, Indiranagar, Bengaluru", now_str,
            ),
        )
        conn.commit()


# ==============================================================================
# TEST GROUP A — ORDER MANAGEMENT (01 - 12)
# ==============================================================================

def test_01_02_03_valid_lower_upper_order_id():
    """QA-01/02/03: Valid, lowercase, uppercase, and #ORD variations resolve accurately."""
    orch = AgentOrchestrator()
    for q in ["Where is my order ORD1001?", "ord1001", "STATUS OF #ORD1001"]:
        r = orch.process_message(q, "CUST001", session_id="s1", conversation_id=f"c-{q}")
        assert "ORD1001" in r.content
        assert "Spice Route Kitchen" in r.content
        assert r.cards and r.cards[0]["order_id"] == "ORD1001"


def test_04_05_unknown_and_invalid_order_id_never_leak_unrelated_orders():
    """QA-04/05 (BUG 03): Unknown or invalid order IDs never return unrelated orders."""
    orch = AgentOrchestrator()
    for bad in ["Status of ORD99999", "Status of ORD99999999", "Track ORD12", "Check #ORDABC"]:
        r = orch.process_message(bad, "CUST001", session_id="s-bad", conversation_id=f"c-{bad}")
        assert "couldn't find that order in your account" in r.content.lower()
        assert "ORD1001" not in r.content
        assert r.cards == []


def test_06_multiple_order_ids_and_mixed_validity():
    """QA-06: Multiple order IDs return individual verified results and gracefully report invalid ones."""
    orch = AgentOrchestrator()
    r = orch.process_message(
        "What is the status of ORD1001 and ORD1021?",
        "CUST001",
        session_id="s-multi",
        conversation_id="c-multi1",
    )
    assert "ORD1001" in r.content and "ORD1021" in r.content
    assert len(r.cards) == 2

    # Mixed valid (ORD1001) + invalid (ORD99999999) + unauthorized (ORD1002 belongs to CUST002)
    r_mixed = orch.process_message(
        "Status of ORD1001, ORD99999999, and ORD1002",
        "CUST001",
        session_id="s-multi",
        conversation_id="c-multi2",
    )
    assert "ORD1001" in r_mixed.content
    assert "not found in your account" in r_mixed.content.lower()
    assert len(r_mixed.cards) == 1
    assert r_mixed.cards[0]["order_id"] == "ORD1001"


def test_07_cancelled_order_never_displays_eta_or_arrival_promise():
    """QA-07 (BUG 01): Cancelled order displays reason/refund status and NEVER displays ETA or arrival."""
    orch = AgentOrchestrator()
    r1 = orch.process_message("Status of ORD1005", "CUST005", session_id="s-can", conversation_id="c-can")
    assert "cancelled" in r1.content.lower()
    assert "will not be delivered" in r1.content.lower()
    assert "eta" not in r1.content.lower()
    assert r1.cards[0]["estimated_delivery_time"] is None
    assert r1.cards[0]["timeline"]["mode"] == "cancelled"

    r2 = orch.process_message("Will this order still arrive?", "CUST005", session_id="s-can", conversation_id="c-can")
    assert "cancelled" in r2.content.lower()
    assert "will not be delivered" in r2.content.lower()
    assert "25-45" not in r2.content and "25–45" not in r2.content


def test_08_delivered_order_shows_actual_time_no_eta():
    """QA-08: Delivered order displays actual delivery timestamp and never an ETA."""
    orch = AgentOrchestrator()
    r = orch.process_message("Status of ORD1021", "CUST001", session_id="s-del", conversation_id="c-del")
    assert "delivered" in r.content.lower()
    assert "eta" not in r.content.lower()
    assert r.cards[0]["estimated_delivery_time"] is None
    assert r.cards[0]["delivered_at"] is not None


def test_09_10_preparing_and_out_for_delivery_orders():
    """QA-09/10: Active Preparing (ORD1003) and Out for Delivery (ORD1004) expose valid ETAs."""
    orch = AgentOrchestrator()
    r_prep = orch.process_message("Status of ORD1003", "CUST003", session_id="s-p", conversation_id="c-p")
    assert "preparing" in r_prep.content.lower()
    assert r_prep.cards[0]["estimated_delivery_time"] is not None

    r_out = orch.process_message("Status of ORD1004", "CUST004", session_id="s-o", conversation_id="c-o")
    assert "out for delivery" in r_out.content.lower()
    assert r_out.cards[0]["estimated_delivery_time"] is not None


def test_11_refunded_order_shows_verified_refund_fields_and_no_eta():
    """QA-11: Refunded order ORD1056 displays amount, status, txn ref, timeline, and zero ETA."""
    orch = AgentOrchestrator()
    r = orch.process_message("Status of ORD1056", "CUST001", session_id="s-ref", conversation_id="c-ref")
    assert "refunded" in r.content.lower()
    assert "349.00" in r.content
    assert "SIM-TXN-1001" in r.content
    assert "eta" not in r.content.lower()
    assert r.cards[0]["estimated_delivery_time"] is None
    assert r.cards[0]["timeline"]["mode"] == "refunded"


def test_12_customer_ownership_isolation():
    """QA-12: Unauthorized cross-customer order access neither reveals existence nor leaks details."""
    orch = AgentOrchestrator()
    r = orch.process_message("Status of ORD1001", "CUST002", session_id="s-iso", conversation_id="c-iso")
    assert "couldn't find that order in your account" in r.content.lower()
    assert "Spice Route Kitchen" not in r.content
    assert r.cards == []


# ==============================================================================
# TEST GROUP B — CONVERSATION MEMORY (13 - 23)
# ==============================================================================

def test_13_14_followup_and_pronoun_resolution():
    """QA-13/14: Follow-ups ('Can I cancel it?', 'Why was it cancelled?') resolve selected order cleanly."""
    orch = AgentOrchestrator()
    orch.process_message("Status of ORD1001", "CUST001", session_id="s-mem", conversation_id="c-pronoun")
    r2 = orch.process_message("Can I cancel it?", "CUST001", session_id="s-mem", conversation_id="c-pronoun")
    assert r2.action_taken == "Cancellation Confirmation Required"
    assert "ORD1001" in r2.content

    # Cancelled order follow-up
    orch.process_message("Status of ORD1005", "CUST005", session_id="s-mem2", conversation_id="c-why")
    r_why = orch.process_message("Why was it cancelled?", "CUST005", session_id="s-mem2", conversation_id="c-why")
    assert "ORD1005" in r_why.content and "cancelled" in r_why.content.lower()


def test_15_previous_and_ordinal_order_reference():
    """QA-15: Ordinal reference resolves 'second one' after listing recent orders."""
    orch = AgentOrchestrator()
    r1 = orch.process_message("View my recent orders", "CUST001", session_id="s-ord", conversation_id="c-ord")
    recent_ids = r1.tool_data["recent_order_ids"]
    assert len(recent_ids) >= 2
    r2 = orch.process_message("What about the second one?", "CUST001", session_id="s-ord", conversation_id="c-ord")
    assert recent_ids[1] in r2.content


def test_16_topic_switching():
    """QA-16: Switching topics updates active intent cleanly without cross-contamination."""
    orch = AgentOrchestrator()
    orch.process_message("Can I get a refund for a missing item after 48 hours?", "CUST001", session_id="s-sw", conversation_id="c-sw")
    r2 = orch.process_message("Status of ticket TIK-1001", "CUST001", session_id="s-sw", conversation_id="c-sw")
    assert r2.intent == "Ticket Tracking"
    assert "TIK-1001" in r2.content


def test_17_missing_item_time_followup_bug_02():
    """QA-17 (BUG 02): Time-threshold follow-up retains MIS01 missing_item rule consistently without switching to food quality or inventing 24h cutoff."""
    orch = AgentOrchestrator()
    r1 = orch.process_message("Can I get a refund for a missing item after 48 hours?", "CUST001", session_id="s-b2", conversation_id="c-b2")
    assert "review" in r1.content.lower()
    assert "24-hour" not in r1.content.lower() and "24 hour" not in r1.content.lower()

    r2 = orch.process_message("What if it has only been 2 hours?", "CUST001", session_id="s-b2", conversation_id="c-b2")
    assert "missing item" in r2.content.lower()
    assert "elapsed time alone" in r2.content.lower() or "review" in r2.content.lower()
    assert "spoiled" not in r2.content.lower()
    assert "4-hour" not in r2.content.lower()
    assert "24-hour" not in r2.content.lower()


def test_18_19_cancellation_and_refund_followup():
    """QA-18/19: Multi-turn cancellation and refund follow-ups preserve workflow state."""
    orch = AgentOrchestrator()
    # Multi-turn refund follow-up on ORD1056
    orch.process_message("Details of ORD1056", "CUST001", session_id="s-rf", conversation_id="c-rf")
    r2 = orch.process_message("What about my refund?", "CUST001", session_id="s-rf", conversation_id="c-rf")
    assert "REF-1001" in r2.content or "SIM-TXN-1001" in r2.content

    # Cancellation follow-up when multiple or single
    update_order_status("ORD1021", "Placed")
    r_c1 = orch.process_message("I want to cancel my order", "CUST001", session_id="s-cf", conversation_id="c-cf")
    assert r_c1.action_taken == "Order Identification Needed"
    r_c2 = orch.process_message("ORD1001", "CUST001", session_id="s-cf", conversation_id="c-cf")
    assert r_c2.action_taken == "Cancellation Confirmation Required"


def test_20_21_23_session_isolation_reset_and_expiration():
    """QA-20/21/23: Memory is isolated per session/customer, resets cleanly, and expires after TTL."""
    orch = AgentOrchestrator()
    orch.process_message("Status of ORD1001", "CUST001", session_id="sessA", conversation_id="convA")
    # Different conversation cannot resolve sessA's ORD1001
    r_other = orch.process_message("Can I cancel it?", "CUST001", session_id="sessB", conversation_id="convB")
    assert r_other.selected_order_id is None

    # Reset conversation clears ORD1001 from sessA/convA
    orch.reset_conversation("sessA", "convA", "CUST001")
    r_after_reset = orch.process_message("Why was it cancelled?", "CUST001", session_id="sessA", conversation_id="convA")
    assert "ORD1001" not in r_after_reset.content

    # Session expiration: expired session is purged cleanly on next load
    past = (datetime.now() - timedelta(minutes=120)).strftime("%Y-%m-%d %H:%M:%S")
    mem = memory_service.load_or_create("sessExp", "convExp", "CUST001")
    mem.selected_order_id = "ORD1001"
    memory_service.save(mem)
    with get_connection() as conn:
        conn.execute("UPDATE conversation_sessions SET expires_at = ? WHERE session_id = 'sessExp'", (past,))
        conn.commit()
    fresh = memory_service.load_or_create("sessExp", "convExp", "CUST001")
    assert fresh.selected_order_id is None


# ==============================================================================
# TEST GROUP C — BUSINESS LOGIC (24 - 34)
# ==============================================================================

def test_24_26_34_eligible_refund_confirmation_and_duplicate_prevention():
    """QA-24/26/34 (BUG 04): Refund requires confirmation, writes verified demo record, and blocks duplicates."""
    _insert_fresh_delivered_order("ORD1901", "CUST001", hours_ago=1.5)
    orch = AgentOrchestrator()

    r1 = orch.process_message("Missing Paneer Wrap from ORD1901", "CUST001", session_id="s-r24", conversation_id="c-r24")
    assert r1.action_taken == "Refund Confirmation Required"
    assert r1.pending_confirmation is not None
    assert get_refunds_by_order("ORD1901", "CUST001") == []  # Not created until confirmed!

    # Confirm refund
    r2 = orch.process_message("Confirm Refund", "CUST001", session_id="s-r24", conversation_id="c-r24")
    assert r2.action_taken == "Refund Request Recorded (Demo)"
    assert "SIM-TXN-" in r2.content
    assert "demo" in r2.content.lower()
    saved = get_refunds_by_order("ORD1901", "CUST001")
    assert len(saved) == 1 and saved[0].approved_amount == 240.0

    # Duplicate refund attempt on same order + category blocked
    r3 = orch.process_message("Missing Paneer Wrap from ORD1901", "CUST001", session_id="s-r24", conversation_id="c-r24-dup")
    assert "already exists" in r3.content.lower()
    assert len(get_refunds_by_order("ORD1901", "CUST001")) == 1


def test_25_27_28_29_refund_rules_and_clarification():
    """QA-25/27/28/29: Ineligible expired window, missing info clarification, wrong item, dietary violation."""
    _insert_fresh_delivered_order("ORD1902", "CUST001", hours_ago=0.5)
    orch = AgentOrchestrator()

    # 25: Ineligible (ORD1021 > 24h old)
    r_old = orch.process_message("Missing item in ORD1021", "CUST001", session_id="s-25", conversation_id="c-25")
    assert "expired" in r_old.content.lower()

    # 27: Ambiguous / missing complaint category asks clarification
    r_ambig = orch.process_message("Refund for ORD1902", "CUST001", session_id="s-27", conversation_id="c-27")
    assert r_ambig.action_taken == "Refund Details Needed"

    # 28: Wrong item eligible
    r_wrong = orch.process_message("Wrong item in ORD1902", "CUST001", session_id="s-28", conversation_id="c-28")
    assert r_wrong.action_taken == "Refund Confirmation Required"

    # 29: Dietary violation -> 100% full order refund eligible
    r_diet = orch.process_message("Dietary violation non-veg delivered instead of veg in ORD1902", "CUST001", session_id="s-29", conversation_id="c-29")
    assert r_diet.action_taken == "Refund Confirmation Required"
    assert "300.00" in r_diet.content


def test_30_31_32_33_cancellation_gates_and_failure_safety():
    """QA-30/31/32/33: Placed=100%, Preparing=50%, Cancelled/Delivered blocked, DB failure safety."""
    # 30: Preparing
    res_prep = order_service.process_cancellation("ORD1003", "CUST003", confirmed=False)
    assert res_prep.refund_percentage == 50.0
    assert "Confirmation Required" in res_prep.message

    # 31: Already cancelled
    res_can = order_service.process_cancellation("ORD1005", "CUST005", confirmed=True)
    assert res_can.success is False and "already cancelled" in res_can.message.lower()

    # 32: Already delivered
    res_del = order_service.process_cancellation("ORD1006", "CUST006", confirmed=True)
    assert res_del.success is False and "already been **delivered**" in res_del.message.lower()

    # 33: Consistency validator blocks hallucinated refund claims when no backend action ran
    val = validate_response_consistency(
        "I am immediately issuing a 100% refund and lodging a formal complaint against the restaurant.",
        verified_order=None,
        verified_actions=set(),
    )
    assert val["valid"] is False
    assert "haven't submitted any refund" in val["sanitized_text"].lower()


# ==============================================================================
# TEST GROUP D — TICKET MANAGEMENT (35 - 40)
# ==============================================================================

def test_35_to_40_ticket_lifecycle_dedup_and_isolation():
    """QA-35/36/37/38/39/40 (BUG 05): Create, track, reject unknown/foreign, dedup, reopen, escalate."""
    orch = AgentOrchestrator()

    # 36: Track existing ticket TIK-1001 owned by CUST001
    r_track = orch.process_message("What is the status of ticket TIK-1001?", "CUST001", session_id="s-t", conversation_id="c-t1")
    assert r_track.intent == "Ticket Tracking"
    assert "TIK-1001" in r_track.content and "RESOLVED" in r_track.content
    assert r_track.cards and r_track.cards[0]["ticket_id"] == "TIK-1001"

    # 37: Unknown ticket ID
    r_unk = orch.process_message("Status of TIK-99999", "CUST001", session_id="s-t", conversation_id="c-t2")
    assert "couldn't find that support ticket" in r_unk.content.lower()

    # 39: Cross-customer ticket ownership check (TIK-1001 belongs to CUST001, not CUST002)
    r_for = orch.process_message("Status of TIK-1001", "CUST002", session_id="s-t2", conversation_id="c-t3")
    assert "couldn't find that support ticket" in r_for.content.lower()

    # 35 & 38: Ticket creation & duplicate prevention
    t1 = ticket_service.create_or_reuse_ticket("CUST001", "Food Quality", "Food arrived cold", order_id="ORD1021")
    t2 = ticket_service.create_or_reuse_ticket("CUST001", "Food Quality", "Food arrived cold again", order_id="ORD1021")
    assert t1["created"] is True
    assert t2["duplicate"] is True
    assert t1["ticket"].ticket_id == t2["ticket"].ticket_id

    # 40: Human escalation creates ESCALATED queue ticket without false live-callback claim
    r_esc = orch.process_message("I want to speak to a human", "CUST001", session_id="s-t", conversation_id="c-t4")
    assert r_esc.intent == "Human Escalation"
    assert "TIK-" in r_esc.content
    assert "demo support queue" in r_esc.content.lower()


# ==============================================================================
# TEST GROUP E — INPUT & MULTILINGUAL LANGUAGE (41 - 50)
# ==============================================================================

def test_41_to_50_inputs_hindi_hinglish_typos_and_ambiguous():
    """QA-41..50: Empty, spaces, long msg, emoji, Hindi, Hinglish, spelling errors, unrelated, ambiguous."""
    orch = AgentOrchestrator()

    # 41 & 42: Empty and spaces-only
    assert orch.process_message("", "CUST001").action_taken == "None"
    assert orch.process_message("     ", "CUST001").action_taken == "None"

    # 43: Long message handled cleanly
    r_long = orch.process_message("Where is my order ORD1001? " + ("please help " * 60), "CUST001", session_id="s-e", conversation_id="c-long")
    assert "ORD1001" in r_long.content

    # 44: Emoji input
    r_emoji = orch.process_message("Where is my 🍔 order ORD1001? 🙏", "CUST001", session_id="s-e", conversation_id="c-emoji")
    assert "ORD1001" in r_emoji.content

    # 45: Hindi Devanagari input
    r_hi = orch.process_message("मेरा ऑर्डर अभी तक नहीं आया है।", "CUST001", session_id="s-hi", conversation_id="c-hi")
    assert r_hi.language == "hi"
    assert "ORD1001" in r_hi.content

    # 46 & 48: Hinglish + spelling mistakes
    for h_msg in ["Mera order kaha hai?", "mera ordr abhi tk nhi aya", "Mera refund kab milega?"]:
        rh = orch.process_message(h_msg, "CUST001", session_id="s-hg", conversation_id=f"c-{h_msg}")
        assert rh.language == "hinglish"
        assert len(rh.content) > 10

    r_diet_hg = orch.process_message("Maine veg order kiya tha lekin non-veg aaya.", "CUST001", session_id="s-hg2", conversation_id="c-hg2")
    assert r_diet_hg.language == "hinglish"
    assert r_diet_hg.intent == "Dietary Violation"

    # 47: Standard English
    r_en = orch.process_message("Where is my order ORD1001?", "CUST001", session_id="s-en", conversation_id="c-en")
    assert r_en.language == "en" and "ORD1001" in r_en.content

    # 49: Unrelated out-of-scope
    r_oos = orch.process_message("What is metals", "CUST001", session_id="s-oos", conversation_id="c-oos")
    assert any(k in r_oos.content.lower() for k in ["foodiehelp", "food", "delivery", "policy"])

    # 50: Ambiguous pronoun with zero selected order clarifies instead of guessing
    r_amb = orch.process_message("Can I cancel it?", "CUST001", session_id="s-amb", conversation_id="c-amb")
    assert r_amb.action_taken == "Order Identification Needed"


# ==============================================================================
# DEFENSIVE SECURITY & PERFORMANCE BENCHMARK CHECKS (Phases 11 & 12)
# ==============================================================================

def test_api_security_rate_limit_health_and_speed():
    """Verify /health, rate limiting (429), cross-customer order/ticket API protection, and <1s DB latency."""
    with TestClient(app) as client:
        t0 = time.perf_counter()
        rh = client.get("/health")
        db_ms = (time.perf_counter() - t0) * 1000.0
        assert rh.status_code == 200 and rh.json()["database"] == "ok"
        assert db_ms < 1000.0

        # Cross-customer order API check
        ro = client.get("/api/orders/ORD1002?customer_id=CUST001")
        assert ro.status_code == 200 and ro.json()["found"] is False

        # Cross-customer ticket API check
        rt = client.get("/api/tickets/TIK-1002?customer_id=CUST001")
        assert rt.status_code == 200 and rt.json()["found"] is False

        # Rate limit enforcement check (simulate > limit requests)
        rate_limiter.max_requests = 5
        statuses = []
        for _ in range(7):
            resp = client.post("/api/chat", json={"message": "Hi", "customer_id": "CUST001"})
            statuses.append(resp.status_code)
        rate_limiter.max_requests = settings.RATE_LIMIT_PER_MINUTE
        assert 429 in statuses


def test_56_ai_service_offline_graceful_fallback():
    """QA-56: When Gemini is offline/unavailable, deterministic fallback answers cleanly without crashing."""
    mock_llm = MagicMock(spec=GeminiService)
    mock_llm.is_available.return_value = False
    pipe = RAGPipeline(llm_service=mock_llm)
    res = pipe.answer_question("Can I cancel my order while it is Preparing?")
    assert res["grounded"] is True
    assert res["offline_fallback"] is True
    assert "\n" not in res["answer"]


def test_55_57_timeout_and_database_unavailability(monkeypatch):
    """QA-55 & QA-57: Graceful handling for AI timeouts and unavailable SQLite database (503 / safe 500)."""
    # QA-55: LLM timeout raises TimeoutError -> RAGPipeline handles gracefully without crashing
    timeout_llm = MagicMock(spec=GeminiService)
    timeout_llm.is_available.return_value = True
    timeout_llm.generate_response.side_effect = TimeoutError("Simulated API timeout")
    pipe = RAGPipeline(llm_service=timeout_llm)
    res = pipe.answer_question("What is your refund policy for a missing item?")
    assert isinstance(res["answer"], str) and len(res["answer"]) > 10
    assert "\n" not in res["answer"]

    # QA-57: Database unavailability -> /health returns 503 degraded; /api/chat returns safe error JSON without traceback
    def broken_conn(*args, **kwargs):
        raise sqlite3.OperationalError("Simulated DB unavailability")

    with TestClient(app, raise_server_exceptions=False) as client:
        monkeypatch.setattr("app.get_connection", broken_conn)
        monkeypatch.setattr("database.db.get_connection", broken_conn)

        rh = client.get("/health")
        assert rh.status_code == 503
        assert rh.json()["database"] == "unavailable"

        rc = client.post("/api/chat", json={"message": "Status of ORD1001", "customer_id": "CUST001"})
        assert rc.status_code in (200, 500, 503)
        body = rc.json()
        if rc.status_code == 200:
            assert body["action_taken"] == "Database Unavailable Fallback"
            assert (body.get("tool_data") or {}).get("fallback_reason") == "database_failure"
            assert "database" in body["content"].lower()
            assert "Traceback" not in body["content"]
        else:
            assert body["error"] == "INTERNAL_ERROR"
            assert "Traceback" not in body["message"]


def test_test1_cancelled_ord1001_never_promises_arrival():
    """TEST-1 Exact Repro: Cancelled ORD1001 followed by 'Will this order still arrive?' never promises ETA/arrival."""
    update_order_status("ORD1001", "Cancelled", cancellation_reason="Customer cancelled in restaurant queue")
    orch = AgentOrchestrator()
    r1 = orch.process_message("Status of ORD1001", "CUST001", session_id="s-t1", conversation_id="c-t1")
    assert "cancelled" in r1.content.lower()
    assert "will not be delivered" in r1.content.lower()
    assert "eta" not in r1.content.lower()
    assert r1.cards[0]["estimated_delivery_time"] is None

    r2 = orch.process_message("Will this order still arrive?", "CUST001", session_id="s-t1", conversation_id="c-t1")
    assert "cancelled" in r2.content.lower()
    assert "will not be delivered" in r2.content.lower()
    assert "25-45" not in r2.content and "25–45" not in r2.content


def test_test9_hindi_502_prevention_slim_mode_and_llm_failure(monkeypatch):
    """TEST-9: Hindi queries never crash/hang into 500/502 in slim VectorStore mode or when Gemini returns 504/empty."""
    from ingestion.vector_store import VectorStore

    orch = AgentOrchestrator()
    # Verify _handle_time_followup general_refund kwarg ('query=' fix) does not raise TypeError
    orch.process_message("What is your general refund policy?", "CUST001", session_id="s-tf", conversation_id="c-tf")
    r_gen = orch.process_message("What if it has only been 2 hours?", "CUST001", session_id="s-tf", conversation_id="c-tf")
    assert len(r_gen.content) > 10

    # Simulate slim Embarko/Docker container (no ChromaDB/SentenceTransformer) + failing/slow Gemini provider
    from agent.tools import rag_pipeline
    rag_pipeline.retriever.clear_cache()

    vs = VectorStore()
    vs._query_embed_cache.clear()
    monkeypatch.setattr(vs, "collection", None)
    monkeypatch.setattr(vs, "embedder", None)
    monkeypatch.setattr(vs, "_genai_client", MagicMock(**{"models.embed_content.side_effect": RuntimeError("504 DEADLINE_EXCEEDED simulated")}))

    monkeypatch.setattr(GeminiService, "generate_response", lambda *a, **k: (_ for _ in ()).throw(TimeoutError("Simulated Gemini 504 DEADLINE_EXCEEDED")))

    hindi_queries = [
        "मेरा ऑर्डर अभी तक नहीं आया है।",
        "मेरा रिफंड कब मिलेगा?",
        "खाना ठंडा और खराब आया है, रिफंड नीति क्या है?",
        "पैकेजिंग की सील टूटी हुई थी, क्या करें?",
        "भारत की राजधानी क्या है?",
    ]
    with TestClient(app) as client:
        for idx, hq in enumerate(hindi_queries):
            resp = client.post(
                "/api/chat",
                json={"message": hq, "customer_id": "CUST001", "session_id": "s-hi502", "conversation_id": f"c-hi-{idx}"},
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["language"] == "hi"
            assert isinstance(data["content"], str) and len(data["content"].strip()) > 10
            assert "\n" not in data["content"]


def test_railway_offline_slim_policy_queries_and_variations(monkeypatch):
    """Verify valid policy questions & variations answer from verified policies (never Out-of-Scope) even when Gemini/ChromaDB are unavailable."""
    from agent.tools import rag_pipeline
    from ingestion.vector_store import VectorStore

    rag_pipeline.retriever.clear_cache()
    vs = VectorStore()
    vs._query_embed_cache.clear()
    monkeypatch.setattr(vs, "collection", None)
    monkeypatch.setattr(vs, "embedder", None)
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "")
    monkeypatch.setattr(rag_pipeline.llm_service, "is_available", lambda: False)
    monkeypatch.setattr("agent.orchestrator.gemini_service.is_available", lambda: False)

    orch = AgentOrchestrator()
    cases = [
        ("Can I get a refund for a missing item after 48 hours?", ["elapsed time", "review"]),
        ("If an item was left out 48 hrs ago, can I get my money back?", ["elapsed time", "review"]),
        ("My delivery arrived two days ago and one item was missing. Am I still eligible for a refund?", ["elapsed time", "review"]),
        ("I received my order two days back without dessert — refund possible?", ["elapsed time", "review"]),
        ("What is your food safety and tamper seal policy?", ["tamper", "do not eat"]),
        ("What should I do if packaging seal is broken or food seems unsafe?", ["do not eat", "seal"]),
        ("What is your delivery policy?", ["estimate", "varies"]),
        ("How long does standard delivery take and what if it is delayed?", ["estimate", "varies"]),
    ]
    for idx, (query, expected_terms) in enumerate(cases):
        chunks = vs.search(query, top_k=settings.TOP_K_CHUNKS, similarity_threshold=settings.SIMILARITY_THRESHOLD)
        assert len(chunks) >= 1, f"Expected precomputed lexical chunks for: {query}"
        resp = orch.process_message(query, "CUST001", session_id="s-rw-off", conversation_id=f"c-rw-{idx}")
        assert resp.intent != "Out-of-Scope Query", f"Misclassified valid policy query as Out-of-Scope: {query} -> {resp.content}"
        low = resp.content.lower()
        assert all(t in low for t in expected_terms), f"Expected all of {expected_terms} in {resp.content!r}"
        assert "25-45" not in low and "25–45" not in low
        assert "24-hour" not in low and "24 hour" not in low
        assert "zomato" not in low and "fda" not in low

    # Verify unrelated queries still return Out-of-Scope cleanly in offline slim mode
    r_oos = orch.process_message("What is metals?", "CUST001", session_id="s-rw-off", conversation_id="c-rw-oos")
    assert r_oos.intent == "Out-of-Scope Query"


def test_order_listing_explains_recent_3_of_4_and_volume_redeploy_preserves_records(tmp_path, monkeypatch):
    """Verify 4-orders listing explains showing 3 most recent, and RAILWAY_VOLUME_MOUNT_PATH preserves DB rows across redeploy boots."""
    vol_dir = tmp_path / "railway_vol"
    monkeypatch.setenv("RAILWAY_VOLUME_MOUNT_PATH", str(vol_dir))
    vol_db = vol_dir / "foodiehelp.db"
    monkeypatch.setattr(settings, "DATA_DIR_ENV", str(vol_dir))
    monkeypatch.setattr(settings, "DATABASE_PATH", vol_db)

    init_db(vol_db)
    seed_database(db_path=vol_db, force_reseed=False)
    # Modify an existing order and insert a custom ticket simulating live usage on volume
    update_order_status("ORD1001", "Cancelled", cancellation_reason="User cancelled on Railway")
    with get_connection(vol_db) as conn:
        conn.execute(
            """
            INSERT INTO support_tickets (
                ticket_id, customer_id, order_id, issue_category, description,
                priority, status, created_at
            ) VALUES ('TIK-9099', 'CUST001', 'ORD1021', 'Missing Item', 'Missing dessert persisted across restart', 'Medium', 'OPEN', '2026-12-14 18:00:00')
            """
        )
        conn.commit()

    # Simulate container redeploy startup (init_db + seed_database(force_reseed=False))
    init_db(vol_db)
    seed_database(db_path=vol_db, force_reseed=False)

    assert get_order_by_id("ORD1001", vol_db).order_status == "Cancelled"
    with get_connection(vol_db) as conn:
        t_row = conn.execute("SELECT description FROM support_tickets WHERE ticket_id='TIK-9099'").fetchone()
    assert t_row is not None and "persisted across restart" in t_row["description"]

    orch = AgentOrchestrator()
    r_list = orch.process_message("Show my recent orders", "CUST001", session_id="s-vol", conversation_id="c-vol")
    assert "4" in r_list.content
    assert "3 most recent" in r_list.content.lower()
    assert len(r_list.cards) == 3
