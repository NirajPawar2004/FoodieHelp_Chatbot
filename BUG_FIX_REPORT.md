# FoodieHelp — Bug Fix & Root Cause Analysis Report

This document details all critical bugs identified during external functional testing of **FoodieHelp Support**, along with root cause analyses, implemented fixes across backend/frontend/database layers, and automated verification coverage.

---

## Executive Summary

All seven critical defects (**BUG 01 – BUG 07**) plus two subtle follow-up edge cases discovered during QA hardening have been resolved without breaking existing working behavior or deleting production/demo database records:

- **P0 Business Logic & Anti-Hallucination:** Centralized order state machine (`services/order_state_service.py`) guarantees terminal orders (`Cancelled`, `Delivered`, `Refunded`) never display ETAs or arrival promises; final consistency validation blocks unverified fake refund/cancellation/ticket/escalation claims; refunds execute atomically inside `BEGIN IMMEDIATE` SQLite transactions (`create_refund_transaction`) with explicit confirmation gates and duplicate prevention.
- **P1 Memory, Entity Validation & Async Races:** Structured per-session/per-conversation/per-customer SQLite memory (`services/memory_service.py`), strict ownership-isolated multi-Order & Ticket entity extraction (`agent/guardrails.py`), full ticket lifecycle (`services/ticket_service.py`), and `AbortController` + `conversationId`/`requestId` race-condition protection plus `localStorage` restoration (`templates/index.html` & `public/index.html`).

---

## Detailed Root Cause & Fix Breakdown

### BUG 01 — Contradictory Order Information
- **Symptom:** Querying `Status of ORD1001` when `Cancelled` showed `Order ORD1001 is Cancelled. ETA: 21 minutes.`, and follow-up `Will this order still arrive?` replied `Your order will still arrive within 25–45 minutes.`
- **Root Cause:**
  1. Order formatting read `order.estimated_delivery_time` raw from SQLite even on `Cancelled` / `Delivered` orders without clearing stale ETAs.
  2. Follow-up delivery questions bypassed DB lookup and hit generic delivery-time FAQ RAG (`25–45 minutes`).
- **Implemented Fix:**
  - Created centralized state engine [`services/order_state_service.py`](file:///d:/Foodie/services/order_state_service.py) with `normalize_order_status`, `build_order_view`, `build_delivery_timeline`, and `validate_response_consistency`.
  - Terminal statuses (`Cancelled`, `Delivered`, `Refunded`) explicitly null out `estimated_delivery_time` at both API/card serialization and NL response generation.
  - Added `delivered_at`, `refund_status`, `refund_amount`, and `refund_reference` columns cleanly via additive migrations in [`database/db.py`](file:///d:/Foodie/database/db.py).
  - Updated [`agent/orchestrator.py`](file:///d:/Foodie/agent/orchestrator.py) so arrival/status follow-ups on a selected order always query live SQLite state and pass through `validate_response_consistency`, rejecting any ETA or arrival promise on terminal orders.
- **Verified By:** `tests/test_qa_suite.py` (`test_07_cancelled_order_never_displays_eta_or_arrival_promise`, `test_08_delivered_order_shows_actual_time_no_eta`, `test_09_10_preparing_and_out_for_delivery_orders`, `test_11_refunded_order_shows_verified_refund_fields_and_no_eta`).

---

### BUG 02 — AI Forgets Previous Questions & Switches Complaint Category
- **Symptom:** Asking `Can I get a refund for a missing item after 48 hours?` -> `What if it has only been 2 hours?` caused the bot to forget `missing_item` and answer with spoiled-food (`4 hours`) policy.
- **Root Cause:** No structured session memory tracked `complaint_category`, `selected_order_id`, `selected_ticket_id`, `affected_food_item`, or `workflow_step` across turns. Short follow-up queries were classified statelessly in isolation.
- **Implemented Fix:**
  - Added persistent `conversation_sessions` table in [`database/db.py`](file:///d:/Foodie/database/db.py) and structured memory manager `ConversationMemoryService` in [`services/memory_service.py`](file:///d:/Foodie/services/memory_service.py).
  - Implemented `is_time_followup`, `extract_elapsed_hours`, `has_pronoun_or_followup_ref`, ordinal resolution (`second one`, `previous order`), TTL expiration (`SESSION_TTL_MINUTES`), and customer/session isolation.
  - Time follow-ups without a newly named category reuse `memory.complaint_category` deterministically against `REFUND_RULES` (`24-hour` window for missing/wrong item vs `4-hour` window for food quality/damaged food).
  - Topic switching cleanly resets stale sub-workflow state when the customer asks an unrelated policy question or names a different order/ticket.
- **Verified By:** `tests/test_qa_suite.py` (`test_13_14_followup_and_pronoun_resolution`, `test_15_previous_and_ordinal_order_reference`, `test_16_topic_switching`, `test_17_missing_item_time_followup_bug_02`, `test_18_19_cancellation_and_refund_followup`, `test_20_21_23_session_isolation_reset_and_expiration`).

---

### BUG 03 — Invalid Order ID Returns Unrelated Orders
- **Symptom:** Querying `Status of ORD99999999` fell back to listing 3 existing customer orders instead of reporting an invalid/missing order.
- **Root Cause:** `Guardrails.extract_order_id` only captured strict `\bORD\d{4}\b` patterns; longer or malformed IDs like `ORD99999999` produced `None`, routing the message to generic "list my recent orders" fallback. Similarly, ownership checks in some paths revealed mismatched messages.
- **Implemented Fix:**
  - Upgraded `Guardrails.extract_order_entities` in [`agent/guardrails.py`](file:///d:/Foodie/agent/guardrails.py) to return `(valid_ids, invalid_tokens)`, normalizing case and `#`/`-` formatting (`#ord1001` / `ord-1001` -> `ORD1001`) while catching malformed digit-bearing tokens (`ORD99999999`, `ORD12`, `ORDABC123`) without false-positiving English words like `"order"` or `"ordered"`.
  - Enforced unified ownership isolation (`get_order_for_customer`) across tools and REST endpoints: non-existent IDs and IDs owned by other customers return the identical message `"I couldn't find that order in your account. Please check your Order ID and try again."`
  - Implemented `tool_get_multiple_orders` for multi-ID and mixed valid/invalid queries (e.g., `What is the status of ORD1001 and ORD1021?`).
- **Verified By:** `tests/test_qa_suite.py` (`test_01_02_03_valid_lower_upper_order_id`, `test_04_05_unknown_and_invalid_order_id_never_leak_unrelated_orders`, `test_06_multiple_order_ids_and_mixed_validity`, `test_12_customer_ownership_isolation`).

---

### BUG 04 — AI Hallucinates Refunds & Fake Backend Actions
- **Symptom:** Free-form LLM responses claimed `"I am immediately issuing a 100% refund and lodging a formal complaint against the restaurant"` without checking order ownership, delivery status, policy window, customer confirmation, or writing DB records.
- **Root Cause:** Policy/LLM outputs were not constrained by backend transaction receipts, and cancellation/refund workflows did not strictly gate state transitions through deterministic business logic + confirmation + DB idempotency.
- **Implemented Fix:**
  - Separated deterministic business logic (`RefundService.evaluate_refund`, `RefundService.submit_refund_request`, `OrderService.process_cancellation`) from response consistency validation (`validate_response_consistency` in [`services/order_state_service.py`](file:///d:/Foodie/services/order_state_service.py)).
  - Added normalized `refunds` table with `idempotency_key` UNIQUE index and `create_refund_transaction` (`BEGIN IMMEDIATE` SQLite locking) preventing duplicate refunds on the same order/category or concurrent submits.
  - Enforced the 11-step refund workflow: complaint category -> order selection -> customer ownership verification -> complaint/item/time detail check -> policy window eligibility -> duplicate check -> deterministic calculation -> explicit confirmation (`Confirm Refund` / `No, keep order`) -> atomic transaction -> simulated demo labeling (`APPROVED_DEMO`, `SIM-TXN-*` reference) -> verified `RefundCard` rendering.
  - Updated [`agent/orchestrator.py`](file:///d:/Foodie/agent/orchestrator.py) so ambiguous pronoun requests (`Can I cancel it?`) with zero selected order ask `Order Identification Needed` rather than silently auto-selecting a cancellable order.
- **Verified By:** `tests/test_qa_suite.py` (`test_24_26_34_eligible_refund_confirmation_and_duplicate_prevention`, `test_25_27_28_29_refund_rules_and_clarification`, `test_30_31_32_33_cancellation_gates_and_failure_safety`), `tests/test_refunds.py`.

---

### BUG 05 — Ticket Tracking Does Not Work
- **Symptom:** Asking `What is the status of ticket TIK-8806?` replied with generic order-tracking advice (`You can check your order status in My Orders`).
- **Root Cause:** `agent/guardrails.py` had no ticket ID recognizer, and `agent/orchestrator.py` had no ticket-status, ticket-listing, duplicate-ticket prevention, or ticket-reopen routing.
- **Implemented Fix:**
  - Added `Guardrails.extract_ticket_entities` in [`agent/guardrails.py`](file:///d:/Foodie/agent/guardrails.py) supporting `TIK-8806`, `#tik-8806`, `TIK8806` -> normalized `TIK-8806` plus invalid ticket token handling.
  - Upgraded [`services/ticket_service.py`](file:///d:/Foodie/services/ticket_service.py) and [`database/db.py`](file:///d:/Foodie/database/db.py) to support canonical statuses (`OPEN`, `IN_PROGRESS`, `AWAITING_CUSTOMER`, `ESCALATED`, `RESOLVED`, `CLOSED`), `assigned_agent`, `reopen_count`, `get_active_duplicate_ticket`, `reopen_customer_ticket`, `get_ticket_for_customer` ownership isolation, and interactive `TicketCard` building.
  - Exposed verified `/api/tickets/{ticket_id}` endpoint in [`app.py`](file:///d:/Foodie/app.py) and honesty in escalation text (never falsely promising an external agent callback when operating as a support queue simulation).
- **Verified By:** `tests/test_qa_suite.py` (`test_35_to_40_ticket_lifecycle_dedup_and_isolation`, `test_api_security_rate_limit_health_and_speed`).

---

### BUG 06 — Previous Reply Appears in a New Conversation
- **Symptom:** Clicking **Track My Order** and immediately clicking **New Conversation** caused the delayed API response from the prior conversation to append inside the newly reset chat thread.
- **Root Cause:** In-flight `fetch('/api/chat')` calls had no cancellation (`AbortController`) and no client-side `conversationId` / `requestId` freshness verification before mutating DOM state.
- **Implemented Fix:**
  - Implemented per-request `AbortController` with 25s timeout, unique `activeRequestId`, `activeConversationId`, and stale-response guards in [`templates/index.html`](file:///d:/Foodie/templates/index.html) and [`public/index.html`](file:///d:/Foodie/public/index.html).
  - Clicking **New Conversation** aborts any active fetch, clears `inFlight`, calls `POST /api/conversations/reset` to purge server session memory, starts a fresh `conversationId`, and discards any late callbacks whose `reqId` or `convId` does not match the active conversation.
- **Verified By:** `tests/test_playwright_ui.py::test_51_to_65_frontend_reliability_and_cards` (QA-51, QA-52, QA-53, QA-65).

---

### BUG 07 — Chat History Disappears After Refresh
- **Symptom:** Reloading the browser erased the ongoing support conversation, order cards, and selected workflow context.
- **Root Cause:** Messages were held solely in ephemeral in-memory JavaScript arrays, and no session conversation history drawer/clear controls existed.
- **Implemented Fix:**
  - Implemented `localStorage`-backed active conversation and bounded multi-conversation history (`foodiehelp_sessions_v3`) in [`templates/index.html`](file:///d:/Foodie/templates/index.html) and [`public/index.html`](file:///d:/Foodie/public/index.html), paired with backend SQLite session restoration in `conversation_sessions`.
  - Added top-bar **History** drawer (switch/resume/inspect past conversations), **Clear All History** button (`POST /api/conversations/clear`), per-message timestamps, and explicit confirmation of retention without storing sensitive card/credential fields in `localStorage`.
- **Verified By:** `tests/test_playwright_ui.py::test_51_to_65_frontend_reliability_and_cards` (QA-63 page reload verification with intact `OrderCard` and messages).

---

### Additional Reliability & Hardening Fixes Discovered During QA Testing
1. **RAG Timeout Exception Fallback (`rag/rag_pipeline.py`):** Wrapped `self.llm_service.generate_response(...)` in `try/except Exception` so network/API timeouts fall back cleanly to deterministic policy synthesis `_synthesize_natural_offline_answer` without throwing unhandled `TimeoutError` exceptions.
2. **One-Line Cancellation Confirmation Clamping (`services/order_service.py`):** Consolidated cancellation pre-confirmation text into 2 crisp sentences so `Guardrails.enforce_one_line` never truncates the Order ID or `Confirmation Required` prompt.
3. **Past-Tense Cancellation Question Guard (`agent/orchestrator.py`):** Added token-boundary filtering so `"Why was it cancelled?"` routes to order status/cancellation reason lookup instead of matching `"cancel"` as a substring and initiating a new cancellation prompt.
4. **Hindi Intermittent HTTP 502 & Gateway Timeout Root Cause (`services/gemini_service.py`, `ingestion/vector_store.py`, `agent/orchestrator.py`, `services/language_service.py`, `app.py`, `Dockerfile`):**
   - **Root Cause Identified:** In live testing, `gemini-3.5-flash` fallback returned `ServerError 504 DEADLINE_EXCEEDED` (after 7.2s). On Hindi queries that missed ASCII regexes in the baseline build (`2d34628`) or slim containers without ChromaDB (`requirements.txt`), sequential external calls (`embed_content` 15s timeout + primary `generate_content` 20s timeout + `gemini-3.5-flash` fallback 20s timeout = up to 55s) plus missing `try/except` in `_handle_general_query` and a keyword bug in `_handle_time_followup` (`question=` instead of `query=` to `tool_search_policies`) risked upstream reverse-proxy **HTTP 502 Bad Gateway** errors. Additionally, missing UTF-8 stream reconfiguration could risk console encoding issues on non-ASCII Devanagari text, and `Dockerfile` installed unused CPU `torch` alongside slim `requirements.txt`.
   - **Implemented Fix:** Bounded `GeminiService` HTTP timeouts (`8000 ms`) within an `11 s` total request deadline removing dead/slow fallback cascades and empty-response leaks; reduced `VectorStore` Gemini embedding timeout to `4000 ms` with in-memory query cache (`_query_embed_cache`) and Hindi-to-English NLU token enrichment for offline/lexical fallback; fixed `tool_search_policies(query=...)`; guarded `_handle_general_query` with `try/except`; enforced UTF-8 stdio handling in `app.py`; and removed redundant CPU `torch` build step from `Dockerfile`.
   - **Verified By:** `tests/test_qa_suite.py` (`test_test1_cancelled_ord1001_never_promises_arrival`, `test_test9_hindi_502_prevention_slim_mode_and_llm_failure`) plus live local `main.py` server + Chrome Playwright E2E checks returning `200 OK` across all Hindi queries (`21.3 ms – 1067.9 ms`, zero 4xx/5xx).
