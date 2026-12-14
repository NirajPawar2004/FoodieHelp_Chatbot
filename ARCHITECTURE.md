# FoodieHelp Support — System Architecture

FoodieHelp v3.0.0 is an AI-assisted food-delivery customer support system built on **FastAPI**, **SQLite** (relational business truth + session state), **ChromaDB / Precomputed Policy Embeddings** (grounding RAG), **Google Gemini (`google-genai`)** for conversational phrasing, and a dependency-free responsive **HTML5/CSS3/Vanilla JS** UI featuring interactive support cards and timelines.

---

## High-Level Processing Pipeline

```
User Message (UI / REST / CLI)
   │
   ▼
[1] Input Validation & Rate Limit (`app.py`, `RateLimiter`, Pydantic)
   │
   ▼
[2] Guardrails & Entity Extraction (`agent/guardrails.py`)
   │   ├─ Prompt-injection block (`check_for_injection`)
   │   ├─ Multi-Order normalization (`extract_order_entities` -> valid + malformed tokens)
   │   └─ Ticket normalization (`extract_ticket_entities` -> TIK-XXXX)
   ▼
[3] Multilingual NLU & Language Detection (`services/language_service.py`)
   │   └─ Detects `en` | `hi` (Devanagari) | `hinglish` + typo normalization
   ▼
[4] Conversation Session Memory Retrieval (`services/memory_service.py`, SQLite `conversation_sessions`)
   │   ├─ TTL expiration enforcement (`SESSION_TTL_MINUTES`)
   │   ├─ Strict customer/session isolation `(session_id, conversation_id, customer_id)`
   │   └─ Pronoun (`it`), ordinal (`second one`), & time-followup (`2 hours`) resolution
   ▼
[5] Intent Classification & Pending Confirmation Handling (`agent/orchestrator.py`)
   │   ├─ Confirmation gates (`Confirm Cancel`, `Confirm Refund`)
   │   ├─ Verified lookups (Orders, Refunds, Tickets)
   │   ├─ Complaint categorization (`missing_item`, `wrong_item`, `dietary_violation`, ...)
   │   └─ Policy RAG vs. FoodieHelp Out-of-Scope domain boundary
   ▼
[6] Authorized Business Logic & Atomic DB Execution
   │   ├─ `OrderService` + `order_state_service` (strict terminal-state ETA rules)
   │   ├─ `RefundService` + `create_refund_transaction` (`BEGIN IMMEDIATE` + idempotency key)
   │   └─ `TicketService` (deduplication, escalation queue, reopen workflow)
   ▼
[7] Grounded Synthesis (`RAGPipeline` + `GeminiService` with offline fallback)
   │
   ▼
[8] Consistency Validation & Formatting
   │   ├─ `validate_response_consistency` (blocks fake action claims or ETA on terminal orders)
   │   └─ `Guardrails.enforce_one_line` (clean concise reply)
   ▼
[9] Final Response + Structured Interactive Cards + Timelines (`OrderCard`, `RefundCard`, `TicketCard`)
```

---

## Directory & Module Inventory

- **`app.py`**: FastAPI server, secret-redacting structured logger (`redact_sensitive_text`), sliding-window `RateLimiter`, global safe exception handler, and all HTTP API endpoints.
- **`config/settings.py`**: Environment config dataclass reading `.env`, dynamic PaaS `/tmp` writable data directory detection, Gemini model/temperature settings, RAG similarity/cache TTL (`RAG_CACHE_TTL_SECONDS`), session expiration (`SESSION_TTL_MINUTES`), and rate limit (`RATE_LIMIT_PER_MINUTE`).
- **`agent/`**:
  - `guardrails.py` (`Guardrails`): Prompt injection detection, multi-order & ticket token extraction (`extract_order_entities`, `extract_ticket_entities`), text sanitization, one-line clamping.
  - `orchestrator.py` (`AgentOrchestrator`, `AgentResponse`): Stateful multi-turn router orchestrating confirmations, pronoun/ordinal resolution, refund/cancellation workflows, tickets, multilingual replies, and out-of-scope handling.
  - `tools.py`: Structured tool wrappers validating formats and delegating to domain services cleanly.
- **`services/`**:
  - `order_state_service.py`: Centralized order state truth (`normalize_order_status`, `build_order_view`, `build_delivery_timeline`, `validate_response_consistency`).
  - `order_service.py` (`OrderService`): Customer-isolated order status/details lookups (`ORDER_NOT_IN_ACCOUNT_MSG`) and confirmation-gated cancellation (`Placed`=100%, `Preparing`=50%).
  - `refund_service.py` (`RefundService`): Policy evaluation (`missing_item` 24h, `wrong_item` 24h, `dietary_violation` 100%, `food_quality`/`damaged_food` 4h, `duplicate_payment` auto-reversal) and idempotent `submit_refund_request` generating `REF-*` and simulated `SIM-TXN-*` records.
  - `ticket_service.py` (`TicketService`): Ticket creation/deduplication (`create_or_reuse_ticket`), status retrieval (`OPEN`, `IN_PROGRESS`, `AWAITING_CUSTOMER`, `ESCALATED`, `RESOLVED`, `CLOSED`), customer reopening (`reopen_customer_ticket`), queue-honest escalation (`escalate_to_human`), and `TicketCard` rendering.
  - `memory_service.py` (`ConversationMemoryService`): Load/save/reset/clear conversation sessions, TTL pruning, time-window follow-up parsing, pronoun/ordinal reference detection.
  - `language_service.py` (`LanguageService`): English, Hindi (Devanagari), and Hinglish NLU detection, typo normalization, LLM language directives, and localized fallback helpers.
  - `gemini_service.py` (`GeminiService`): Google GenAI SDK wrapper (`gemini-3.5-flash-lite` default).
- **`rag/`**:
  - `retriever.py` (`PolicyRetriever`): Vector store lookup with 120s in-memory query cache (`RAG_CACHE_TTL_SECONDS`) and metadata category boosting.
  - `prompt_templates.py`: Grounded RAG system/query templates enforcing zero leakage and language consistency.
  - `rag_pipeline.py` (`RAGPipeline`): Grounded answer synthesis with `try/except` timeout safety and deterministic offline fallback (`_synthesize_natural_offline_answer`).
- **`database/`**:
  - `models.py`: Dataclasses `Customer`, `Order`, `OrderItem`, `SupportTicket`, `RefundRecord`, `ConversationMemory`, `RefundEligibilityResult`, `CancellationResult`.
  - `db.py`: SQLite WAL setup, additive schema migrations (`_ensure_column`), indexes, atomic `create_refund_transaction`, ticket & session CRUD, and `save_chat_feedback`.
  - `seed.py`: Non-destructive demo data initializer (20 customers, 56 orders including `Refunded` demo order `ORD1056` + `REF-1001`, 7 tickets).
- **`templates/index.html`**: Responsive web chat frontend featuring:
  - Discreet `"Sample data for demonstration"` footer disclosure + accurate live `/health` online/offline indicator
  - Responsive wrapping Quick Actions (9 buttons, zero horizontal scrollbars)
  - Interactive **OrderCard** (with **Delivery Timeline** — standard 6-stage, cancelled, and refunded variants), **RefundCard**, and **TicketCard**
  - Async race guard (`AbortController`, `activeRequestId`, `activeConversationId`)
  - `localStorage` persistence + **History** drawer + **Clear All History** + retry + 👍/👎 feedback + ARIA live announcer

---

## Database Schema Overview (SQLite)

| Table | Purpose | Key Columns & Migrations |
|---|---|---|
| `customers` | Customer directory | `customer_id` (PK), `customer_name`, `email`, `phone`, `preferred_language`, `total_orders`, `created_at` |
| `orders` | Authoritative order state | `order_id` (PK), `customer_id`, `restaurant_name`, `ordered_items` (JSON), `order_amount`, `order_status`, `estimated_delivery_time`, `delivered_at` *(migrated)*, `cancellation_reason`, `refund_status` *(migrated)*, `refund_amount` *(migrated)*, `refund_reference` *(migrated)* |
| `support_tickets` | Customer escalation & complaint tickets | `ticket_id` (PK), `customer_id`, `order_id`, `issue_category`, `priority`, `status`, `assigned_agent` *(migrated)*, `reopen_count` *(migrated)*, `resolution_notes`, `created_at`, `updated_at` |
| `refunds` | Verified transactional demo refund records | `refund_id` (PK), `order_id`, `customer_id`, `category`, `eligible_amount`, `approved_amount`, `refund_status`, `transaction_reference`, `idempotency_key` (`UNIQUE` index) |
| `conversation_sessions` | Multi-turn structured memory | `(session_id, conversation_id, customer_id)` PK, `current_intent`, `previous_intent`, `selected_order_id`, `selected_ticket_id`, `complaint_category`, `affected_food_item`, `workflow_step`, `pending_confirmation`, `last_db_result`, `history`, `expires_at` |
| `chat_feedback` | User rating telemetry | `id`, `session_id`, `conversation_id`, `message_id`, `rating`, `created_at` |

---

## HTTP API Endpoints

| Method & Path | Description |
|---|---|
| `GET /` | Serves responsive FoodieHelp Support chat web interface (`templates/index.html`) |
| `GET /health` | Verifies SQLite connectivity (`SELECT 1`) & KB count; returns HTTP `200` (`status: ok`) or `503` (`database: unavailable`) |
| `POST /api/chat` | Processes customer chat turn; rate-limited (`429`); echoes `conversation_id` & `request_id`; returns reply text, structured `cards`, `suggested_replies`, and metadata |
| `POST /api/conversations/reset` | Clears server-side session context when switching/starting a New Conversation |
| `POST /api/conversations/clear` | Deletes all saved server-side conversation states for a customer session |
| `POST /api/feedback` | Stores `helpful` / `not_helpful` response feedback into SQLite `chat_feedback` |
| `GET /api/orders/{order_id}?customer_id=...` | Customer-ownership-verified order lookup returning consistent state & `OrderCard` |
| `GET /api/tickets/{ticket_id}?customer_id=...` | Customer-ownership-verified ticket lookup returning `TicketCard` |

---

## Security & Data Privacy Architecture

- **Server-Side Ownership Checks:** Both service lookups and API endpoints scope queries with `AND customer_id = ?`, returning generic not-found responses for nonexistent or unauthorized IDs so account existence is never disclosed.
- **No Unverified Action Hallucinations:** AI outputs cannot falsely state that refunds, cancellations, tickets, or escalations completed unless the corresponding `verified_actions` flag is recorded after a verified DB commit.
- **Log Secret Redaction:** `redact_sensitive_text` masks Gemini (`AIza...`, `AQ....`), Embarko (`emb_...`), and Bearer tokens from error and health logs.
- **Safe Frontend Rendering:** User messages, API text, and card payloads render via DOM text nodes or `escapeHtml` before innerHTML insertion.
- **Rate Limiting & Safe Errors:** Sliding-window `RateLimiter` returns HTTP `429`; global exception handler masks internal tracebacks (`HTTP 500 INTERNAL_ERROR`).
