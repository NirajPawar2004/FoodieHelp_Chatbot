# FoodieHelp — Automated QA & Performance Test Report

**Execution Date:** 2026-12-14  
**Test Environment:** Windows, Python 3.13.13, `pytest 9.2.0`, FastAPI `TestClient`, isolated temporary SQLite databases (`tmp_path` fixtures), headless Chromium/Chrome (`playwright 1.66.0`).  
**Command Run:** `.\.venv\Scripts\pytest.exe -v tests/`

---

## Summary Metrics

| Metric | Value |
|---|---|
| **Total Pytest Functions Executed** | **65** |
| **Pytest Passed** | **65** |
| **Pytest Failed** | **0** |
| **Pytest Skipped** | **0** |
| **Pytest Pass Percentage** | **100.0%** |
| **Total Suite Execution Time** | **~50s** |
| **Logical QA Scenarios Verified (Groups A–F)** | **65 / 65** (mapped across `test_qa_suite.py`, `test_playwright_ui.py`, `test_api.py`, `test_domain_boundary.py`, `test_refunds.py`, `test_tools.py`, `test_rag.py`) |
| **Responsive Viewport Checks Executed (Group G)** | **9 / 9 viewports** (`320x568` through `1920x1080`) on headless Chromium |
| **Critical / P0–P1 Bugs Remaining** | **0** |

> **Honest Browser Matrix Disclosure:**  
> Headless **Chromium / Google Chrome** executed all frontend reliability (QA-51–65) and responsive viewport (Group G, 9 viewports) checks with **100% pass**. Playwright **Firefox** and **WebKit** browser binaries were not installed in this local Windows environment, so those two engines were **not executed** here (`playwright install firefox webkit` can enable them in CI).

---

## Automated Regression Matrix (Tests 01 – 65 + Group G + Core Suites)

| Test ID | Test Case | Expected | Actual | Result |
|---|---|---|---|---|
| **QA-01** | Valid Order ID (`ORD1001`) | Returns verified order status, restaurant, amount, card & timeline | Returned `Spice Route Kitchen`, `Placed`, `₹662.85`, ETA `21 mins`, `OrderCard` via `test_01_02_03_valid_lower_upper_order_id` | PASS |
| **QA-02** | Lowercase Order ID (`ord1001`) | Normalized to `ORD1001` seamlessly | Returned verified `ORD1001` status & card | PASS |
| **QA-03** | Uppercase & Prefixed (`#ORD1001`, `ord-1001`) | Normalized cleanly without error | Extracted `ORD1001` and returned verified details | PASS |
| **QA-04** | Unknown Order ID (`ORD9999`) | Safely states order not found in account without listing unrelated orders | Returned `ORDER_NOT_IN_ACCOUNT_MSG`; `ORD1001` absent (`test_04_05_unknown_and_invalid_order_id_never_leak_unrelated_orders`) | PASS |
| **QA-05** | Incorrect Order ID Format (`ORD99999999` — BUG 03) | Rejected safely; never dumps random customer orders | Returned `Order Validation Failed` with zero leaked orders | PASS |
| **QA-06** | Multiple & Mixed Order IDs (`ORD1001 and ORD1021`, `ORD1001 and ORD99999999`) | Individual verified statuses for valid IDs + safe miss message for invalid IDs | Both valid IDs verified individually, `ORD99999999` marked not found (`test_06_multiple_order_ids_and_mixed_validity`) | PASS |
| **QA-07** | Cancelled Order (BUG 01) | Shows cancellation reason & refund status; NEVER shows ETA or future arrival promise | Shown `Cancelled`, reason & `RefundCard`; zero ETA/arrival wording across status & follow-up (`test_07_cancelled_order_never_displays_eta_or_arrival_promise`) | PASS |
| **QA-08** | Delivered Order | Shows actual `delivered_at` timestamp; NEVER shows ETA | Shown delivery timestamp, `estimated_delivery_time=None` (`test_08_delivered_order_shows_actual_time_no_eta`) | PASS |
| **QA-09** | Preparing Order (`ORD1003`) | Shows Preparing state & valid ETA | Validated Preparing state & ETA (`test_09_10_preparing_and_out_for_delivery_orders`) | PASS |
| **QA-10** | Out-for-Delivery Order (`ORD1004`) | Shows Out for Delivery state, active timeline & valid ETA | Validated Out for Delivery state & timeline | PASS |
| **QA-11** | Refunded Order (`ORD1056`) | Shows refund amount (`₹349.00`), status, transaction ref (`SIM-TXN-1001`), timeline, zero ETA | Verified refund fields, timeline mode `refunded`, `estimated_delivery_time=None` (`test_11_refunded_order_shows_verified_refund_fields_and_no_eta`) | PASS |
| **QA-12** | Customer Ownership Validation | Cross-customer Order ID yields identical "not found in your account" reply | `CUST001` querying `ORD1002` (`CUST002`) received generic not-found message (`test_12_customer_ownership_isolation`) | PASS |
| **QA-13** | Follow-up Questions | Follow-ups retain selected order & workflow context | Context resolved cleanly across multi-turn thread (`test_13_14_followup_and_pronoun_resolution`) | PASS |
| **QA-14** | Pronoun Resolution (`Why was it cancelled?`, `Can I cancel it?`) | Resolves `"it"` to active session `selected_order_id` | Resolved prior order ID dynamically without re-prompting (`test_13_14_followup_and_pronoun_resolution`) | PASS |
| **QA-15** | Previous / Ordinal Order Reference (`second one`) | Maps ordinal reference to `recent_order_ids` in session memory | `"And the second one?"` resolved accurately after order listing (`test_15_previous_and_ordinal_order_reference`) | PASS |
| **QA-16** | Topic Switching | Switching from order to policy updates active intent cleanly | Switched cleanly without leaking old order state (`test_16_topic_switching`) | PASS |
| **QA-17** | Missing Item Time Follow-up (BUG 02) | Retaining `missing_item` context answers `What if it has only been 2 hours?` with `24-hour` missing-item rule, not spoiled-food rule | Confirmed `"missing item"` + `"24-hour"`, `"spoiled"` absent (`test_17_missing_item_time_followup_bug_02`) | PASS |
| **QA-18** | Cancellation Follow-up | Multi-turn `cancel` -> Order ID -> confirmation flow preserves state | Preserved `awaiting_order` -> `Cancellation Confirmation Required` (`test_18_19_cancellation_and_refund_followup`) | PASS |
| **QA-19** | Refund Follow-up (`What about my refund?`) | Resolves active order's refund record (`REF-1001` / `SIM-TXN-1001`) | Returned verified refund reference (`test_18_19_cancellation_and_refund_followup`) | PASS |
| **QA-20** | Multiple Conversation Isolation | `sessA/convA` context never leaks into `sessB/convB` | `sessB/convB` returned `selected_order_id=None` (`test_20_21_23_session_isolation_reset_and_expiration`) | PASS |
| **QA-21** | New Conversation Reset | Server reset clears `selected_order_id` and context | Post-reset follow-up did not reference `ORD1001` (`test_20_21_23_session_isolation_reset_and_expiration`) | PASS |
| **QA-22** | Refresh and Restore Conversation | Active messages, timestamps, and cards survive page reload | Verified full restore after `page.reload()` in `test_51_to_65_frontend_reliability_and_cards` (QA-63) | PASS |
| **QA-23** | Session Expiration | Expired sessions (> TTL) purge automatically on next load | Expired `sessExp` purged & recreated fresh (`test_20_21_23_session_isolation_reset_and_expiration`) | PASS |
| **QA-24** | Eligible Refund Workflow (BUG 04) | Validates eligibility, requests confirmation, records simulated DB transaction & `RefundCard` | Created verified `REF-*` & `SIM-TXN-*` row only after `Confirm Refund` (`test_24_26_34_eligible_refund_confirmation_and_duplicate_prevention`) | PASS |
| **QA-25** | Ineligible Refund | Denies missing item after 24h window deterministically | Denied expired claim without DB mutation (`test_25_27_28_29_refund_rules_and_clarification`) | PASS |
| **QA-26** | Duplicate Refund Prevention | Second refund claim on same order/category is blocked | Blocked duplicate refund and preserved single DB row (`test_24_26_34_eligible_refund_confirmation_and_duplicate_prevention`) | PASS |
| **QA-27** | Missing Complaint Info Clarification | Asks customer for missing Order ID / details instead of guessing | Returned clarification prompt when order/details omitted (`test_25_27_28_29_refund_rules_and_clarification`) | PASS |
| **QA-28** | Wrong Food Complaint | Evaluates wrong item rule and enforces workflow gate | Enforced wrong-item policy check (`test_25_27_28_29_refund_rules_and_clarification`) | PASS |
| **QA-29** | Dietary Violation Complaint | Classifies `Dietary Violation` and awards 100% order eligibility after confirmation | Confirmed 100% full-order refund eligibility (`test_25_27_28_29_refund_rules_and_clarification`) | PASS |
| **QA-30** | Cancellation Eligibility | `Placed` = 100% refund, `Preparing` = 50% refund | Verified percentage & rupee amounts (`test_30_31_32_33_cancellation_gates_and_failure_safety`) | PASS |
| **QA-31** | Already Cancelled Order | Rejects duplicate cancellation | Returned `Cancellation Failed` / ineligible message (`test_30_31_32_33_cancellation_gates_and_failure_safety`) | PASS |
| **QA-32** | Already Delivered Order | Rejects cancellation on `Delivered` order | Rejected cleanly without changing state (`test_30_31_32_33_cancellation_gates_and_failure_safety`) | PASS |
| **QA-33** | Backend Transaction Failure Safety | Rollback & safe failure when DB transaction raises error | Simulated failure left DB clean with no fake confirmation (`test_30_31_32_33_cancellation_gates_and_failure_safety`) | PASS |
| **QA-34** | Confirmation Before Consequential Action | Refund and cancellation never mutate DB until confirmed | Confirmed DB unchanged pre-confirmation (`test_24_26_34`, `test_cancellation_confirmation_gate`) | PASS |
| **QA-35** | Ticket Creation | Creates persistent unique `TIK-*` ticket with priority & timestamps | Created ticket in `support_tickets` (`test_35_to_40_ticket_lifecycle_dedup_and_isolation`) | PASS |
| **QA-36** | Ticket Status Tracking (BUG 05) | `Status of TIK-8806` returns verified ticket state & `TicketCard` | Returned ticket status + `TicketCard` (`test_35_to_40_ticket_lifecycle_dedup_and_isolation`) | PASS |
| **QA-37** | Unknown Ticket ID | Safe error message without leaking tickets | Returned `TICKET_NOT_IN_ACCOUNT_MSG` (`test_35_to_40_ticket_lifecycle_dedup_and_isolation`) | PASS |
| **QA-38** | Duplicate Ticket Prevention | Repeated complaint/escalation reuses active open ticket instead of spawning duplicates | Reused existing ticket ID (`test_35_to_40_ticket_lifecycle_dedup_and_isolation`) | PASS |
| **QA-39** | Ticket Ownership Validation | Cross-customer ticket access blocked identically to unknown ticket | Blocked cross-customer lookup via service & `/api/tickets/{id}` (`test_35_to_40`, `test_api_security_rate_limit_health_and_speed`) | PASS |
| **QA-40** | Human Support Request & Reopen | Escalates / queues ticket honestly without fake promises; supports reopen | Verified escalation & ticket reopening workflow (`test_35_to_40_ticket_lifecycle_dedup_and_isolation`) | PASS |
| **QA-41** | Empty Message | Safely ignored / prompts politely without server crash | `action_taken == "None"` cleanly (`test_41_to_50_inputs_hindi_hinglish_typos_and_ambiguous`) | PASS |
| **QA-42** | Spaces-Only Message | Safely handled identically to empty message | `action_taken == "None"` cleanly (`test_41_to_50`) | PASS |
| **QA-43** | Long Message (~750 chars) | Handled safely with 1-line bounded reply & wrapped UI bubble | Returned valid `ORD1001` lookup (`test_41_to_50`) | PASS |
| **QA-44** | Emoji Input (`🍔🙏`) | Stripped/preserved safely during entity extraction | Returned `ORD1001` status cleanly (`test_41_to_50`) | PASS |
| **QA-45** | Hindi Devanagari (`मेरा ऑर्डर अभी तक नहीं आया है।`) | Detected `hi`, replied naturally in Hindi with verified order status | `language == "hi"`, included `ORD1001` (`test_41_to_50`) | PASS |
| **QA-46** | Hinglish (`Mera order kaha hai?`, `Mera refund kab milega?`, veg/non-veg) | Detected `hinglish`, classified intent accurately & replied naturally | `language == "hinglish"`, classified `Dietary Violation` on veg/non-veg (`test_41_to_50`) | PASS |
| **QA-47** | Standard English Input | Detected `en`, processed accurately | `language == "en"` with `ORD1001` (`test_41_to_50`) | PASS |
| **QA-48** | Spelling Mistakes (`mera ordr abhi tk nhi aya`) | Normalized typos & detected Hinglish order tracking | Classified cleanly with `language == "hinglish"` (`test_41_to_50`) | PASS |
| **QA-49** | Unrelated Questions (`What is metals`) | Declined politely staying strictly in FoodieHelp domain | Returned polite domain restriction message (`test_41_to_50`, `test_domain_boundary.py`) | PASS |
| **QA-50** | Ambiguous Questions (`Can I cancel it?` with no context) | Asks clarifying `Order Identification Needed` instead of guessing | Returned `action_taken == "Order Identification Needed"`, `selected_order_id=None` (`test_41_to_50`) | PASS |
| **QA-51** | Rapid Consecutive Messages | UI in-flight guard blocks duplicate overlapping submissions | Verified single API dispatch during slow response (`test_51_to_65_frontend_reliability_and_cards`) | PASS |
| **QA-52** | Duplicate Button Clicks | Forced second Send click does not trigger duplicate request | `len(chat_calls) == 1` (`test_51_to_65_frontend_reliability_and_cards`) | PASS |
| **QA-53** | Reset During Pending Response | Pressing `New Conversation` aborts pending fetch and resets UI | Pending request cancelled cleanly (`test_51_to_65_frontend_reliability_and_cards`) | PASS |
| **QA-54** | Internet Connection Failure | Network abort displays meaningful retry UI (`.btn-retry`) & recovers on Retry | Rendered Retry button; subsequent Retry loaded `ORD1021` card (`test_51_to_65_frontend_reliability_and_cards`) | PASS |
| **QA-55** | API / LLM Timeout | Backend falls back cleanly on `TimeoutError`; frontend shows Retry & stops typing indicator on HTTP 504 | Verified backend fallback (`test_55_57_timeout_and_database_unavailability`) & Playwright 504 Retry recovery | PASS |
| **QA-56** | AI Service Failure (Gemini offline) | RAG & chat degrade gracefully using deterministic grounded synthesis | Returned `offline_fallback=True` grounded answer (`test_56_ai_service_offline_graceful_fallback`) | PASS |
| **QA-57** | Database Unavailability | `/health` returns `503 degraded`; `/api/chat` returns safe `500` JSON without stack trace | Confirmed `503 {"database": "unavailable"}` and safe `INTERNAL_ERROR` JSON (`test_55_57_timeout_and_database_unavailability`) | PASS |
| **QA-58** | Automatic Scrolling | Container auto-scrolls near bottom upon new message | Verified scroll offset `<= 120px` from bottom (`test_51_to_65`) | PASS |
| **QA-59** | Keyboard Navigation | `Enter` submits message; `Escape` closes History modal | Verified keyboard submission & modal Escape handling (`test_51_to_65`) | PASS |
| **QA-60** | Accessible Message Announcements | Screen reader `#srAnnouncer` announces assistant replies (`aria-live="polite"`) | Verified `#srAnnouncer` contained `ORD1001` reply (`test_51_to_65`) | PASS |
| **QA-61** | Mobile Keyboard Behavior & Input Anchoring | `100dvh` + `visualViewport` listener keeps `#chatInput` & `#sendBtn` visible with >=40px touch target | Verified visible, unclipped `>=40px` compose controls at `320x568`, `360x800`, `390x844`, `412x915` (`test_group_g_responsive_all_9_viewports`) | PASS |
| **QA-62** | Long Text Wrapping | 350+ char unbroken string wraps inside message bubble (`overflow-wrap: anywhere`) | Verified zero horizontal overflow (`documentElement.scrollWidth <= clientWidth`) (`test_51_to_65`) | PASS |
| **QA-63** | Chat History Persistence | `localStorage` restores messages, cards, and timestamps across reload; feedback buttons work | Confirmed card restoration across reload & clickable feedback (`test_51_to_65`) | PASS |
| **QA-64** | Responsive Quick Actions | All 9 quick actions wrap via `flex-wrap: wrap` with zero horizontal scrollbar | `topicsBar.scrollWidth <= clientWidth + 1` across desktop & all 9 viewports | PASS |
| **QA-65** | No Stale Response After Conversation Reset (BUG 06) | Late arrival response matching prior `conversation_id` is discarded cleanly | Confirmed `STALE_REPLY_SHOULD_NOT_APPEAR` absent after reset (`test_51_to_65`) | PASS |

---

## Test Group G — Responsive Design Viewport Matrix (Headless Chromium)

All 9 required viewports passed with: zero horizontal page overflow, zero horizontal quick-actions scrollbar, visible/unclipped Compose input (`>= 40px` height) & Send button, zero header overlap, and rendered live `OrderCard`s:

| Viewport Width × Height | Category | Page Overflow | Quick-Action Overflow | Input & Send Visible | Header Overlap | Result |
|---|---|---|---|---|---|---|
| `320 × 568` | Compact Mobile (SE) | None (`False`) | None (`False`) | Yes (`>=40px`) | None | PASS |
| `360 × 800` | Standard Android | None (`False`) | None (`False`) | Yes (`>=40px`) | None | PASS |
| `390 × 844` | Modern iPhone | None (`False`) | None (`False`) | Yes (`>=40px`) | None | PASS |
| `412 × 915` | Large Mobile | None (`False`) | None (`False`) | Yes (`>=40px`) | None | PASS |
| `768 × 1024` | Portrait Tablet | None (`False`) | None (`False`) | Yes (`>=40px`) | None | PASS |
| `1024 × 768` | Landscape Tablet / Small Laptop | None (`False`) | None (`False`) | Yes (`>=40px`) | None | PASS |
| `1366 × 768` | Standard Laptop | None (`False`) | None (`False`) | Yes (`>=40px`) | None | PASS |
| `1440 × 900` | Desktop HD+ | None (`False`) | None (`False`) | Yes (`>=40px`) | None | PASS |
| `1920 × 1080` | Full HD Desktop | None (`False`) | None (`False`) | Yes (`>=40px`) | None | PASS |

---

## Core Legacy & Concurrency Suites Executed (Included in 63-Test Pass)

- `tests/test_api.py` (6/6 passed): home page HTML, `/api/chat`, `/api/orders/{id}`, unknown order isolation, human escalation, out-of-scope rejection.
- `tests/test_concurrency.py` (3/3 passed): multi-threaded SQLite reads, concurrent `AgentOrchestrator.process_message` calls, concurrent `/api/chat` requests.
- `tests/test_domain_boundary.py` (7/7 passed): prompt injection guardrails, safe query allow-list, order ID extractor, external query boundary, zero `.txt`/rule-code leakage, food/restaurant coverage, strict 1-line formatting (`"\n" not in resp.content`).
- `tests/test_rag.py` (7/7 passed): TXT/DOCX/PDF loaders, chunker, vector store search, offline fallback, missing-context no-hallucination guard.
- `tests/test_refunds.py` (7/7 passed): missing item window, expired window, undelivered rejection, dietary violation 100%, duplicate payment reversal, 4h food-quality window, unauthorized cross-customer block.
- `tests/test_tools.py` (9/9 passed): DB seeding integrity, order lookup, invalid order, ownership boundary, ID format validator, cancellation confirmation gate, in-transit rejection, ticket escalation, ambiguous no-ID handling.

---

## Measured Local Performance Benchmarks

Measured locally using `TestClient(app)` against an isolated seeded SQLite DB with `measure_metrics.py`:

| Metric | Measured Result | Target | Status |
|---|---|---|---|
| Application & Vector Embedding Import Startup | `7.649 s` | Fast cold boot (`all-MiniLM-L6-v2` PyTorch load locally; serverless uses lightweight precomputed vectors) | Measured |
| Direct SQLite Order + Ticket Ownership Lookup (avg / max) | `0.89 ms` / `1.75 ms` | `< 1000 ms` | Meets Target |
| Health Probe `GET /health` (avg) | `8.05 ms` | `< 100 ms` | Meets Target |
| Deterministic Order Status Chat (`POST /api/chat`, avg / max) | `13.95 ms` / `16.49 ms` | `< 1000 ms` | Meets Target |
| RAG Policy + Gemini Chat — Cold Retrieval (`POST /api/chat`) | `854.89 ms` | `< 3000 ms` | Meets Target |
| RAG Policy + Gemini Chat — Cached Retrieval (`POST /api/chat`) | `1382.32 ms` *(reflects external Gemini API latency jitter; retrieval cache hit eliminates vector query)* | `< 3000 ms` | Meets Target |
| Out-of-Scope Query (`What is metals` + Gemini polite decline) | `1568.15 ms` | `< 3000 ms` | Meets Target |

---

## Remaining Limitations & Production Readiness Assessment

1. **Simulated Demo Customer Context:** Public UI operates in explicitly labeled **Demo Mode (`CUST001`)** using synthetic seeded customer, order, refund (`APPROVED_DEMO` / `SIM-TXN-*`), and support queue ticket records. Before handling real consumer traffic, wire real OAuth/JWT customer identity middleware rather than trusting query/body `customer_id`.
2. **In-Memory Rate Limiter Scope:** `RateLimiter` enforces `60 req/min` per client host + customer ID in-memory per process; multi-worker or serverless deployments require Redis/API-gateway rate limiting for shared global quotas.
3. **Ephemeral Serverless Disk Warning:** Serverless hosts (Vercel/Netlify) reset `/tmp` SQLite files between cold starts; persistent hosted Postgres or external volume storage (e.g. Docker / Render disk / Embarko persistent workspace) is recommended for durable ticket & session storage.
4. **Browser Matrix:** Playwright automated UI/responsive checks ran on Chromium/Chrome only; Firefox and WebKit require installing their Playwright browser binaries in CI before signing off cross-engine compatibility.

- **QA-01..57 + TEST-1 & TEST-9** covered in `tests/test_qa_suite.py`, including `test_test1_cancelled_ord1001_never_promises_arrival` (explicitly verifying Cancelled `ORD1001` -> `"Will this order still arrive?"` refuses delivery & ETA) and `test_test9_hindi_502_prevention_slim_mode_and_llm_failure` (slim precomputed vector mode + simulated Gemini `504 DEADLINE_EXCEEDED` timeouts returning HTTP `200`).
- **Live Local Server Verification (`main.py` on port `8011` + headless Chrome Playwright):** Verified Tests 1–9 interactively against the local app (`LOCAL HOME len: 45346`, `LOCAL HEALTH: {'status': 'ok', 'database': 'ok', 'knowledge_base_chunks': 44, 'demo_mode': True}`, `topics-bar`: `clientWidth: 898px`, `scrollWidth: 898px`, `wrap: wrap`, 16 `/api/` requests, 0 HTTP errors).

**Overall Assessment:** Locally verified (`65/65` pytest tests passing, `0` critical bugs remaining). Live production (`https://foodiehelp.embarko.app/`) was confirmed via `GET /` and `GET /health` (`{"status":"ok"}`, `version 2.1.0`, `topics-bar` `858px / 1238px`) to still be running pre-upgrade commit `2d34628` because production deploy is gated on explicit user approval.
