# Changelog — FoodieHelp Support

## [3.0.0] — 2026-12-14

### Critical Business Logic & Bug Fixes
- **BUG 01 Fixed (Contradictory Order Info):** Introduced centralized `services/order_state_service.py` enforcing status-specific output rules across `Placed`, `Preparing`, `Out for Delivery`, `Delivered`, `Cancelled`, and `Refunded` orders, nullifying ETAs on terminal states, and adding `validate_response_consistency` before delivering replies.
- **BUG 02 Fixed (Memory Loss & Wrong Category Switching):** Added persistent SQLite-backed `conversation_sessions` (`services/memory_service.py`), tracking `complaint_category`, `selected_order_id`, `selected_ticket_id`, `affected_food_item`, `workflow_step`, `pending_confirmation`, and `last_db_result` with follow-up time-window retention, ordinal resolution (`second one`), and TTL cleanup.
- **BUG 03 Fixed (Invalid Order ID Data Leak):** Replaced narrow regex ID matching with `Guardrails.extract_order_entities` (`agent/guardrails.py`), supporting multi-order extraction, `#ord1001` normalization, malformed ID rejection (`ORD99999999`), and strict cross-customer ownership isolation without leaking unrelated records.
- **BUG 04 Fixed (Fake Refund & Action Hallucinations):** Implemented an 11-step confirmation-gated refund workflow backed by `create_refund_transaction` (`BEGIN IMMEDIATE` + unique `idempotency_key`), `RefundCard` responses, simulated `APPROVED_DEMO` (`SIM-TXN-*`) labeling, and runtime validation rejecting unverified action claims. Ambiguous pronoun cancellations (`Can I cancel it?`) prompt `Order Identification Needed` instead of silently picking an order.
- **BUG 05 Fixed (Ticket Tracking Failure):** Added `Guardrails.extract_ticket_entities`, upgraded `services/ticket_service.py` with full ticket lifecycle (`OPEN`, `IN_PROGRESS`, `AWAITING_CUSTOMER`, `ESCALATED`, `RESOLVED`, `CLOSED`), duplicate ticket prevention, ticket reopening, ownership verification, `TicketCard` rendering, and queue-honest escalation wording.
- **BUG 06 Fixed (Async Reply Leakage Across Reset):** Added `AbortController`, request timeouts, `activeRequestId`/`activeConversationId` guards, server `/api/conversations/reset`, and duplicate submission blocking in `templates/index.html` and `public/index.html`.
- **BUG 07 Fixed (History Lost on Reload):** Added client `localStorage` session persistence + server `conversation_sessions` persistence, responsive History modal, message timestamps, and **Clear All History** (`/api/conversations/clear`).

### Added
- **New Services:** `services/order_state_service.py`, `services/memory_service.py`, `services/language_service.py`.
- **New Database Schema & Seed Data:** Additive column migrations (`orders.delivered_at`, `refund_status`, `refund_amount`, `refund_reference`; `support_tickets.assigned_agent`, `reopen_count`), new tables (`refunds`, `conversation_sessions`, `chat_feedback`), and synthetic `Refunded` demo order `ORD1056` + `REF-1001` (`SIM-TXN-1001`).
- **Multilingual NLU:** English, Hindi (Devanagari), and Hinglish detection/response localization with typo normalization (`ordr`, `nhi`, `aya`).
- **Interactive UI Components & Security:** Interactive `OrderCard`, `RefundCard`, `TicketCard`, `Delivery Timeline` (standard/cancelled/refunded), responsive wrapping 9-action quick bar, thumbs-up/down `/api/feedback`, Retry UI on failure/504, `Demo Mode • CUST001` header badge, live `/health` status indicator, per-minute `RateLimiter` (`429`), and secret-redacting structured logs.
- **Automated QA & Docs:** Added `tests/test_qa_suite.py`, `tests/test_playwright_ui.py` (Tests 01–65 + 9 responsive viewports), `requirements-dev.txt`, `BUG_FIX_REPORT.md`, `TEST_REPORT.md`, `ARCHITECTURE.md`, `DEPLOYMENT.md`, and `CHANGELOG.md`.

### Modified Files
- `.env.example`
- `app.py`
- `config/settings.py`
- `database/models.py`, `database/db.py`, `database/seed.py`
- `agent/guardrails.py`, `agent/tools.py`, `agent/orchestrator.py`
- `services/order_service.py`, `services/refund_service.py`, `services/ticket_service.py`
- `rag/retriever.py`, `rag/prompt_templates.py`, `rag/rag_pipeline.py`
- `templates/index.html`, `public/index.html`
- `tests/test_api.py`
- `README.md`

### Newly Created Files
- `services/order_state_service.py`
- `services/memory_service.py`
- `services/language_service.py`
- `tests/test_qa_suite.py`
- `tests/test_playwright_ui.py`
- `requirements-dev.txt`
- `BUG_FIX_REPORT.md`, `TEST_REPORT.md`, `ARCHITECTURE.md`, `DEPLOYMENT.md`, `CHANGELOG.md`
