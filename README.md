# FoodieHelp — AI Customer Support System (v3.0.0)

FoodieHelp is an AI-powered food-delivery customer support assistant built with **FastAPI**, **SQLite**, **ChromaDB / Policy RAG**, **Google Gemini (`google-genai`)**, and an accessible, responsive orange-and-white web chat UI featuring interactive **Order Cards**, **Refund Cards**, **Ticket Cards**, and **Delivery Timelines**.

> **Demo Notice:** The web UI operates internally using synthetic sample data (`CUST001`), order, ticket, and simulated refund (`APPROVED_DEMO` / `SIM-TXN-*`) records, disclosed in the footer (`"Sample data for demonstration"`). Never expose real customer accounts through public demo credentials.

---

## Key Capabilities

- **Authoritative Order State Engine (`services/order_state_service.py`):** Strict status-specific logic for `Placed`, `Preparing`, `Out for Delivery`, `Delivered`, `Cancelled`, and `Refunded` orders — terminal states never fabricate ETAs or promise arrival, and consistency validation blocks contradictory claims before any message reaches the user.
- **Persistent Session Conversation Memory (`services/memory_service.py`):** Tracks per-session, per-conversation, per-customer state in SQLite (`conversation_sessions`) with TTL expiration, pronoun/ordinal resolution (`Why was it cancelled?`, `And the second one?`), topic switching, and category retention across follow-up timing questions (`What if it has only been 2 hours?`).
- **Verified Multi-Order & Ticket Workflows:** Normalizes `#ord1001`, lowercase, and multi-ID queries (`ORD1001 and ORD1021`), rejects unknown/malformed IDs (`ORD99999999`) cleanly without exposing unrelated orders, and tracks/creates/reopens support tickets (`TIK-8806`) with duplicate prevention.
- **Anti-Hallucination & Confirmation-Gated Transactions:** Cancellations and demo refund submissions execute strictly inside atomic SQLite transactions (`BEGIN IMMEDIATE` + idempotency key) only after explicit customer confirmation (`Confirm Cancel` / `Confirm Refund`).
- **Multilingual Support (English / Hindi / Hinglish):** Automatically detects customer language preference (including informal Hinglish and typos such as `mera ordr abhi tk nhi aya`) while keeping order IDs, amounts, dates, and facts deterministic.
- **Responsive Modern UI (`templates/index.html`):**
  - 9 wrapping Quick Actions (`Track My Order`, `Cancel Order`, `Refund Status`, `Missing Item`, `Wrong Food`, `Late Delivery`, `Payment Issue`, `Food Safety`, `Speak to Human`) with zero horizontal overflow
  - Interactive Support Cards & Delivery Timelines (standard 6-stage, cancelled, and refunded variants)
  - `AbortController` + `conversation_id`/`request_id` race guard preventing stale replies after clicking **New Conversation**
  - `localStorage` persistence across refresh + **History** drawer + **Clear All History** + retry on error + 👍/👎 feedback + accurate `/health` online badge

---

## Project Structure

- `app.py` — FastAPI backend, rate limiter (`429`), secret-redacting logging, `/health` DB probe, REST & chat endpoints
- `agent/` — `orchestrator.py` (multi-turn router), `guardrails.py` (injection + order/ticket extraction + 1-line clamping), `tools.py`
- `services/` — `order_state_service.py`, `order_service.py`, `refund_service.py`, `ticket_service.py`, `memory_service.py`, `language_service.py`, `gemini_service.py`
- `rag/` — `retriever.py` (cached policy retrieval), `prompt_templates.py`, `rag_pipeline.py` (grounded LLM + offline fallback)
- `database/` — `models.py`, `db.py` (additive migrations, transactional refunds, sessions, tickets, feedback), `seed.py`
- `templates/index.html` — Responsive web chat UI
- `tests/` — `test_qa_suite.py` (Tests 01–50, 55–57, security/speed), `test_playwright_ui.py` (Tests 51–65 + Group G 9 viewports), plus `test_api.py`, `test_concurrency.py`, `test_domain_boundary.py`, `test_rag.py`, `test_refunds.py`, `test_tools.py`

---

## Quick Start

1. **Configure Environment:**
   Copy `.env.example` to `.env` and set `GEMINI_API_KEY`.
2. **Install Dependencies:**
   ```powershell
   pip install -r requirements-full.txt
   ```
   *(For QA & Playwright UI tests: `pip install -r requirements-dev.txt` and `python -m playwright install chromium`.)*
3. **Run Locally:**
   ```powershell
   python app.py
   ```
   Visit `http://127.0.0.1:8000` (or run `python cli.py` for terminal chat).
4. **Run Automated QA Suite:**
   ```powershell
   pytest -v tests/
   ```
   Automated regression and headless Chromium UI tests run against isolated temporary SQLite fixtures; see [TEST_REPORT.md](file:///d:/Foodie/TEST_REPORT.md) for detailed results.

---

## Engineering & QA Deliverables

- [Bug Fix & Root Cause Analysis Report](file:///d:/Foodie/BUG_FIX_REPORT.md) (`BUG_FIX_REPORT.md`)
- [Automated QA & Performance Test Report](file:///d:/Foodie/TEST_REPORT.md) (`TEST_REPORT.md`)
- [System Architecture & Schema](file:///d:/Foodie/ARCHITECTURE.md) (`ARCHITECTURE.md`)
- [Release Changelog](file:///d:/Foodie/CHANGELOG.md) (`CHANGELOG.md`)
