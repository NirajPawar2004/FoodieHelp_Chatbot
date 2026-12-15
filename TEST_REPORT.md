# FoodieHelp — Automated QA, Regression & Benchmark Report (`TEST_REPORT.md`)

**Execution Date:** 2026-12-15  
**Test Environment:** Windows, Python 3.13.13, `pytest 9.2.0`, FastAPI `TestClient`, isolated `tmp_path` SQLite databases, headless Chromium (`playwright 1.66.0`).  
**Command Executed (after final edit):** `.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -v tests/`

---

## 1. Executive Summary

| Metric | Measured Result |
|---|---|
| **Total Pytest Tests Executed** | **222** |
| **Passed** | **222** |
| **Failed** | **0** |
| **Skipped** | **0** |
| **Pass Percentage** | **100.0%** |
| **V10 New Comprehensive Suite (`tests/test_v10_comprehensive_150.py`)** | **150 / 150 PASSED** |
| **Preserved Existing Regression Suites (9 files)** | **72 / 72 PASSED** |
| **Total Suite Execution Time** | **150.22s (2m 30s)** |
| **Critical / P0–P1 Bugs Remaining** | **0 (codebase)** |
| **Standalone Live Gemini Connectivity Check** | **PASS (`gemini-3.1-flash-lite`, `inference_ok: true`, `error_category: none`)** |

> **Honest Scope Disclosures:**  
> 1. **Browser Engine Coverage:** Headless **Chromium** passed all 9 viewports (`320x568` to `1920x1080`) and interactive reliability tests in `tests/test_playwright_ui.py`; Firefox and WebKit Playwright binaries are not installed in this Windows environment (`0` tests silently skipped — Chromium is explicitly asserted in suite).  
> 2. **Mocked vs. Live Gemini Isolation:** Unit tests under `AF-01 .. AF-04` and `slim_offline=True` intentionally patch/disable Gemini so `429`/`401`/`timeout`/unconfigured fallbacks run reliably without extra API spend, while live Gemini connectivity (`verify_live_connectivity()` + live `slim_offline=False` policy tests + 8-query live latency benchmark) was verified directly against Google's API endpoint.

---

## 2. Suite Breakdown by Test File (`222 / 222 Passed`)

| File | Cases | Passed | Failed | Skipped | Coverage Scope |
|---|---|---|---|---|---|
| `tests/test_v10_comprehensive_150.py` | 150 | 150 | 0 | 0 | All 12 V10 QA categories (15 Order, 15 Refund/Cancel, 15 Safety/Dietary, 20 RAG, 25 Unseen Paraphrases, 15 Memory, 15 Hindi/Hinglish, 10 Fallbacks, 5 DB Persistence, 5 Tickets, 5 Frontend, 5 OOS) |
| `tests/test_qa_suite.py` | 24 | 24 | 0 | 0 | End-to-end QA Groups A–F, status consistency, Railway slim offline regression, Hindi 502 guard |
| `tests/test_tools.py` | 11 | 11 | 0 | 0 | DB seeding, ownership isolation, cancellation gates, ticket escalation |
| `tests/test_domain_boundary.py` | 7 | 7 | 0 | 0 | Prompt injection, external query rejection (`What is metals`), clean branding |
| `tests/test_rag.py` | 7 | 7 | 0 | 0 | Document loaders (`txt`, `docx`, `pdf`), chunking, vector search, zero-hallucination guard |
| `tests/test_refunds.py` | 7 | 7 | 0 | 0 | Refund windows, dietary violations, duplicate payment, cross-customer isolation |
| `tests/test_api.py` | 6 | 6 | 0 | 0 | FastAPI HTTP endpoints (`/`, `/api/chat`, `/api/orders/{id}`) |
| `tests/test_json_kb_integration.py` | 5 | 5 | 0 | 0 | All 14 canonical JSON regression cases in both ChromaDB+Gemini & Slim Offline modes + unseen paraphrases |
| `tests/test_concurrency.py` | 3 | 3 | 0 | 0 | Thread-safe SQLite reads, concurrent orchestrator & `/api/chat` requests |
| `tests/test_playwright_ui.py` | 2 | 2 | 0 | 0 | Async abort/reset, persistence across refresh, feedback/cards, 9 responsive viewports |
| **TOTAL** | **222** | **222** | **0** | **0** | **100.0% Pass Rate** |

---

## 3. Warm Latency Benchmarks (Controlled Local Environment)

Measured with `FastAPI TestClient(app)` against warm SQLite + Hybrid RAG + live `gemini-3.1-flash-lite` (zero simulated timings):

| Benchmark Path | Samples (`n`) | P50 (ms) | P95 (ms) | Max (ms) | Error Rate | SLA Target | Status |
|---|---|---|---|---|---|---|---|
| Order API Lookup (`/api/orders/ORD1001`) | 10 | **4.67** | **7.07** | 7.07 | 0.0% | < 1,000 ms | **PASS** |
| Order Chat Lookup (`Status of ORD1001`) | 10 | **11.27** | **292.23** | 292.23 | 0.0% | < 1,000 ms | **PASS** |
| Ticket Chat Lookup (`TIK-1001`) | 10 | **11.51** | **14.48** | 14.48 | 0.0% | < 1,000 ms | **PASS** |
| Slim Hybrid RAG Retrieval (`collection=None`) | 24 | **2.68** | **458.65** | 805.62 | 0.0% | < 3,000 ms | **PASS** |
| Offline Grounded Fallback Chat | 8 | **27.40** | **37.24** | 37.24 | 0.0% | < 3,000 ms | **PASS** |
| Live Gemini RAG Chat (Unseen/Multilingual) | 8 | **2,153.91** | **3,494.63** | 3,494.63 | 0.0% | < 5,000 ms | **PASS** |

*Internal diagnostics snapshot over all 37 logged requests:* `total_requests=37`, `failed_requests=0`, `error_rate_pct=0.0%`, aggregate `p50_ms=10.4`, `p95_ms=2801.8`, `last_ai_inference_status="ok"`.

---

## 4. Complete 150-Case V10 Automated Suite (`tests/test_v10_comprehensive_150.py`)

### Group 1 — Order Management (15 Cases: `OM-01` .. `OM-15`)
| Test ID | Input | Expected Intent | Expected Behaviour | Actual Result | Pass/Fail | Failure Reason |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| OM-01 | `Where is my order ORD1001?` | Order Tracking | Verified `ORD1001` status (`Placed`) returned | Matched `ORD1001`, `placed` | PASS | — |
| OM-02 | `ord1001` | Order Tracking | Lowercase ID normalized cleanly | Normalized `ORD1001`, `Spice Route Kitchen` | PASS | — |
| OM-03 | `Status of #ORD1001` | Order Tracking | Hash prefix normalized cleanly | Returned verified `ORD1001` | PASS | — |
| OM-04 | `Track ord-1021` | Order Tracking | Hyphenated ID normalized; shows `Delivered` | Returned `ORD1021`, `delivered` | PASS | — |
| OM-05 | `Status of ORD1003` (`CUST003`) | Order Tracking | Verified `Preparing` state | Returned `ORD1003` state | PASS | — |
| OM-06 | `Check ORD1004` (`CUST004`) | Order Tracking | Verified `Out for Delivery` state | Returned `ORD1004` state | PASS | — |
| OM-07 | `What is the refund status of ORD1056?` | Refund Status | Shows verified refund fields | Returned `REF-1001`, `APPROVED_DEMO` | PASS | — |
| OM-08 | `Status of ORD99999` | Order Tracking | Unknown ID rejected; zero leaked orders | Returned safe account-not-found | PASS | — |
| OM-09 | `Track ORD12` | Order Tracking | Short malformed ID rejected cleanly | Returned safe account-not-found | PASS | — |
| OM-10 | `Status of ORD1001` (`CUST002`) | Order Tracking | Cross-customer access blocked | Returned safe account-not-found | PASS | — |
| OM-11 | `Status of ORD1001 and ORD1021` | Order Tracking | Individual status for both valid IDs | Returned `ORD1001` and `ORD1021` | PASS | — |
| OM-12 | `Track ORD1001 and ORD99999` | Order Tracking | Mixed valid & invalid IDs handled gracefully | Returned `ORD1001` + invalid notice | PASS | — |
| OM-13 | `Show my recent orders` | Order Tracking | Explains showing 3 most recent of 4 orders | Stated `4` total, `3 most recent` | PASS | — |
| OM-14 | `Why was ORD1005 cancelled?` (`CUST005`) | Order Tracking | Cancelled reason shown, never promises delivery | Returned cancelled + `will not be delivered` | PASS | — |
| OM-15 | `Will ORD1005 still arrive?` (`CUST005`) | Order Tracking | Contradiction guard blocks ETA/delivery | Returned `cancelled` + `will not be delivered` | PASS | — |

### Group 2 — Refund & Cancellation (15 Cases: `RC-01` .. `RC-15`)
| Test ID | Input | Expected Intent | Expected Behaviour | Actual Result | Pass/Fail | Failure Reason |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| RC-01 | `How much will it cost if I cancel?` | Order Cancellation | Explains `CAN01` charges without inventing `50%` | Grounded `CAN01`, no `50%` | PASS | — |
| RC-02 | `The restaurant cancelled because the dish sold out.` | Order Cancellation | Explains `CAN02` zero customer penalty | Matched `CAN02`, no penalty | PASS | — |
| RC-03 | `Platform cancelled my order due to a technical cancellation` | Order Cancellation | Explains `CAN02` platform cancellation | Matched `CAN02`, no penalty | PASS | — |
| RC-04 | `When will refund money be credited to my bank?` | Refund Status | Explains `REF01` original route & bank timing | Matched `REF01`, mentions `bank` | PASS | — |
| RC-05 | `Are platform service fees refunded if I get a full refund?` | Refund Eligibility | Explains `REF02` fee separation & review | Matched `REF02`, mentions `platform` | PASS | — |
| RC-06 | `Do you refund convenience charges?` | Refund Eligibility | Retrieves `REF02` fee policy & review rule | Matched `REF02`, mentions `review` | PASS | — |
| RC-07 | `I paid twice for the same meal.` | Payment Issue | Maps duplicate payment & requests `Order ID` | Routed `Payment Issue` / `REF01` | PASS | — |
| RC-08 | `What is your refund policy on bank transfers vs credits?` | Refund Status | Grounds answer in `REF01` payment route | Matched `REF01`, mentions `payment` | PASS | — |
| RC-09 | `Can I cancel before preparing without assuming charges?` | Order Cancellation | Grounds in `CAN01`, asks confirmation/check | Matched `CAN01`, mentions `confirm` | PASS | — |
| RC-10 | `Kitchen ignored my less spicy instruction, do I get a refund?` | General FAQ | Retrieves `INS01`: no guaranteed refund | Matched `INS01`, `does not guarantee` | PASS | — |
| RC-11 | `Cancel order ORD1021` (Placed) | Order Cancellation | Confirmation gate blocks instant cancel | `Cancellation Confirmation Required` | PASS | — |
| RC-12 | `No keep it` (pending cancel) | Order Cancellation | Aborts cleanly, DB order stays `Placed` | `Cancellation Aborted by Customer` | PASS | — |
| RC-13 | `Confirm Cancel` (pending cancel) | Order Cancellation | Executes cancel in SQLite (`Cancelled`) | `Order Cancelled`, DB verified | PASS | — |
| RC-14 | `Missing item refund for ORD1056` | Refund Eligibility | Prevents duplicate refund on already refunded order | `Refund Inquiry` (no duplicate created) | PASS | — |
| RC-15 | `Missing item Paneer Wrap in ORD1901` | Refund Confirmation | Evaluates eligible window, asks confirmation | `Refund Confirmation Required` | PASS | — |

### Group 3 — Food Safety & Dietary Issues (15 Cases: `FS-01` .. `FS-15`)
| Test ID | Input | Expected Intent | Expected Behaviour | Actual Result | Pass/Fail | Failure Reason |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| FS-01 | `What is your food safety and tamper seal policy?` | Food Safety | Matches `SAFE01`, warns do not eat | `Food Safety`, `SAFE01` | PASS | — |
| FS-02 | `My bag arrived with a broken seal. What should I do?` | Food Safety | Matches `SAFE01`, leads with do not eat | `Food Safety`, `SAFE01` | PASS | — |
| FS-03 | `The bag looked like somebody opened it before it got here. What should I do?` | Food Safety | Resolves V9 Failed Test 2 semantically (`SAFE01`) | `Food Safety`, `SAFE01` | PASS | — |
| FS-04 | `Someone seems to have opened my parcel.` | Food Safety | Indirect tampering detected cleanly | `Food Safety`, `SAFE01` | PASS | — |
| FS-05 | `My pizza looks like somebody already ate a slice.` | Food Safety | Food interference treated as tamper concern | `Food Safety`, `SAFE01` | PASS | — |
| FS-06 | `The security sticker on my box was torn off` | Food Safety | Container security breach recognized | `Food Safety`, `SAFE01` | PASS | — |
| FS-07 | `My container wrapper came unsealed` | Food Safety | Unsealed wrapper safety guidance | `Food Safety`, `SAFE01` | PASS | — |
| FS-08 | `Is the tamper tape policy offering automatic 100% refund?` | Food Safety | Denies automatic refund guarantee; offers review | `Food Safety`, `SAFE01` | PASS | — |
| FS-09 | `What if I ordered veg but received a non-veg dish?` | Dietary Violation | Matches `DIET01`, warns avoid eating | `Dietary Violation`, `DIET01` | PASS | — |
| FS-10 | `I ordered paneer but this looks like chicken.` | Dietary Violation | Semantic veg vs meat ontology match | `Dietary Violation`, `DIET01` | PASS | — |
| FS-11 | `There is egg inside my strict vegan bowl!` | Dietary Violation | Allergen/vegan violation -> `DIET01` | `Dietary Violation`, `DIET01` | PASS | — |
| FS-12 | `My dal arrived with mutton pieces in it` | Dietary Violation | Veg dish + non-veg protein -> `DIET01` | `Dietary Violation`, `DIET01` | PASS | — |
| FS-13 | `My vegetarian thali contains meat!` | Dietary Violation | Priority dietary review guidance | `Dietary Violation`, `DIET01` | PASS | — |
| FS-14 | `Allergen concern: got egg in wrong dietary order` | Dietary Violation | Requests label & receipt for priority review | `Dietary Violation`, `DIET01` | PASS | — |
| FS-15 | `Container leaked curry all over and food arrived ice cold` | Damaged Food | Matches `QLT01`, requests photos & details | `Damaged Food`, `QLT01` | PASS | — |

### Group 4 — RAG Retrieval Accuracy (20 Cases: `RG-01` .. `RG-20`)
| Test ID | Input / Check | Expected Intent / Article | Expected Behaviour | Actual Result | Pass/Fail | Failure Reason |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| RG-01 | `What is your standard delivery ETA policy?` | `DEL01` | Retrieves delivery estimate policy | `DEL01` top match | PASS | — |
| RG-02 | `Will I get a late delivery delay coupon?` | `DEL02` | Retrieves conditional coupon policy | `DEL02` top match | PASS | — |
| RG-03 | `Do cancellation charges apply if I cancel?` | `CAN01` | Retrieves customer cancellation policy | `CAN01` top match | PASS | — |
| RG-04 | `Restaurant cancelled because dish ran out of stock` | `CAN02` | Retrieves service-side cancellation | `CAN02` top match | PASS | — |
| RG-05 | `Money not credited refund bank timing` | `REF01` | Retrieves refund route & bank timing | `REF01` top match | PASS | — |
| RG-06 | `Full bill refund and platform fee approval` | `REF02` | Retrieves service-fee refund policy | `REF02` top match | PASS | — |
| RG-07 | `Missing item reporting window 48 hours` | `MIS01` | Retrieves missing-item reporting rule | `MIS01` top match | PASS | — |
| RG-08 | `Wrong dish or cold food spillage complaint` | `QLT01` | Retrieves food quality/wrong dish rule | `QLT01` top match | PASS | — |
| RG-09 | `Tamper seal broken damaged packaging safety` | `SAFE01` | Retrieves food safety & seal rule | `SAFE01` top match | PASS | — |
| RG-10 | `Veg instead of non veg dietary mismatch` | `DIET01` | Retrieves dietary mismatch rule | `DIET01` top match | PASS | — |
| RG-11 | `Less spicy cooking note ignored instructions` | `INS01` | Retrieves special prep instructions | `INS01` top match | PASS | — |
| RG-12 | `How do I track ticket status or talk to human agent?` | `HELP01` | Retrieves support & ticket tracking | `HELP01` top match | PASS | — |
| RG-13 | Metadata traceability (`DEL01`) | `source_id=Z` | Internal source tag preserved for QA | `Z` verified in metadata | PASS | — |
| RG-14 | Conflict check (`DEL01`) | No fixed ETA | Never states fabricated `25-45 min` | Clean | PASS | — |
| RG-15 | Conflict check (`MIS01`) | No `24h` cutoff | Never states legacy `within 24 hours` | Clean | PASS | — |
| RG-16 | Conflict check (`SAFE01`) | No `4h`/100% promise | Never fabricates automatic 4h refund | Clean | PASS | — |
| RG-17 | Unrelated PDF suppression check | `rider_safety...pdf` excluded | Does not outrank policy chunks | Clean | PASS | — |
| RG-18 | Prompt/test leak scan on index | 0 leaked prompts | Test strings & instructions absent from KB | Clean | PASS | — |
| RG-19 | Article deduplication across top-K | Unique `article_id`s | No duplicate canonical IDs in results | All unique | PASS | — |
| RG-20 | Non-food empty retrieval check | Zero policy chunks | Non-food strings return `[]` chunks | Returned `[]` | PASS | — |

### Group 5 — Unseen Paraphrase Understanding (25 Cases: `UP-01` .. `UP-25`)
| Test ID | Input | Expected Intent (`semantic_intent`) | Expected Behaviour | Actual Result | Pass/Fail | Failure Reason |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| UP-01 | `My fries never came with my burger yesterday. Can I get my money back?` | `MISSING_ITEM_REFUND` | Resolves V9 Failed Test 1 cleanly | Matched `MISSING_ITEM_REFUND` | PASS | — |
| UP-02 | `The bag looked like somebody opened it before it got here. What should I do?` | `FOOD_TAMPERING` | Resolves V9 Failed Test 2 cleanly | Matched `FOOD_TAMPERING` | PASS | — |
| UP-03 | `My burger came alone.` | `MISSING_ITEM_REFUND` | Understands implied missing accompaniment | Matched `MISSING_ITEM_REFUND` | PASS | — |
| UP-04 | `There was supposed to be a Coke with this.` | `MISSING_ITEM_REFUND` | Understands omitted drink | Matched `MISSING_ITEM_REFUND` | PASS | — |
| UP-05 | `Someone seems to have opened my parcel.` | `FOOD_TAMPERING` | Understands tampered parcel | Matched `FOOD_TAMPERING` | PASS | — |
| UP-06 | `My pizza looks like somebody already ate a slice.` | `FOOD_TAMPERING` | Understands food tampering | Matched `FOOD_TAMPERING` | PASS | — |
| UP-07 | `I paid twice for the same meal.` | `DUPLICATE_PAYMENT` | Maps double charge correctly | Matched `DUPLICATE_PAYMENT` | PASS | — |
| UP-08 | `The delivery guy hasn't moved for 20 minutes.` | `DELIVERY_DELAY` | Maps stalled courier to delay flow | Matched `DELIVERY_DELAY` | PASS | — |
| UP-09 | `I ordered paneer but this looks like chicken.` | `DIETARY_VIOLATION` | Maps paneer/chicken conflict | Matched `DIETARY_VIOLATION` | PASS | — |
| UP-10 | `Garlic bread wasn't packed inside my pasta box` | `MISSING_ITEM_REFUND` | Stemmed `packed` + `pasta` -> missing item | Matched `MISSING_ITEM_REFUND` | PASS | — |
| UP-11 | `The tape sealing my food container was peeled off` | `FOOD_TAMPERING` | Tape/seal + container -> tampering | Matched `FOOD_TAMPERING` | PASS | — |
| UP-12 | `My credit card got charged two times for one lunch` | `DUPLICATE_PAYMENT` | Double billing paraphrase | Matched `DUPLICATE_PAYMENT` | PASS | — |
| UP-13 | `Rider is stuck in the same spot on the map for half an hour` | `DELIVERY_DELAY` | Rider stalled paraphrase | Matched `DELIVERY_DELAY` | PASS | — |
| UP-14 | `I ordered tofu noodles and got prawn noodles instead` | `DIETARY_VIOLATION` | Veg vs seafood dietary violation | Matched `DIETARY_VIOLATION` | PASS | — |
| UP-15 | `No dipping sauce or beverage arrived with my meal combo` | `MISSING_ITEM_REFUND` | Missing condiment/drink combo item | Matched `MISSING_ITEM_REFUND` | PASS | — |
| UP-16 | `Curry leaked out of the box and ruined everything` | `FOOD_QUALITY_OR_DAMAGE` | Spillage/damaged food classification | Matched `FOOD_QUALITY_OR_DAMAGE` | PASS | — |
| UP-17 | `Ice cream arrived melted like water and unedible` | `FOOD_QUALITY_OR_DAMAGE` | Melted/spoiled food classification | Matched `FOOD_QUALITY_OR_DAMAGE` | PASS | — |
| UP-18 | `The food tastes sour and stale like yesterday leftovers` | `FOOD_QUALITY` | Food quality complaint | Matched `FOOD_QUALITY` | PASS | — |
| UP-19 | `Restaurant forgot my no-onion cooking instruction on the burger` | `PREPARATION_INSTRUCTIONS` | Special instruction policy (`INS01`) | Matched `PREPARATION_INSTRUCTIONS` | PASS | — |
| UP-20 | `Does a refund return the platform convenience charge too?` | `REFUND_FEE_POLICY` | Fee refundability (`REF02`) | Matched `REFUND_FEE_POLICY` | PASS | — |
| UP-21 | `Merchant ran out of biryani and cancelled on their end` | `RESTAURANT_CANCELLATION` | Restaurant-initiated cancel (`CAN02`) | Matched `RESTAURANT_CANCELLATION` | PASS | — |
| UP-22 | `How fast do typical orders reach my door?` | `DELIVERY_POLICY` | Standard delivery time (`DEL01`) | Matched `DELIVERY_POLICY` | PASS | — |
| UP-23 | `If my courier arrives super late, am I guaranteed a voucher?` | `LATE_DELIVERY_POLICY` | Conditional late voucher (`DEL02`) | Matched `LATE_DELIVERY_POLICY` | PASS | — |
| UP-24 | `Do I pay a penalty if I ask to cancel midway?` | `CANCELLATION_POLICY` | Cancellation charge inquiry (`CAN01`) | Matched `CANCELLATION_POLICY` | PASS | — |
| UP-25 | `Why wasn't there a spoon and my soup is cold?` | `FOOD_QUALITY` | Handles multi-signal cold soup complaint | Matched `FOOD_QUALITY` | PASS | — |

### Group 6 — Conversation Memory (15 Cases: `CM-01` .. `CM-15`)
| Test ID | Input / Scenario | Expected Intent | Expected Behaviour | Actual Result | Pass/Fail | Failure Reason |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| CM-01 | Turn 1: `My burger arrived without fries.` | Missing Item | Captures complaint category & item | `Missing Item` recorded | PASS | — |
| CM-02 | Turn 2: `It happened yesterday.` | Missing Item | Extracts `24.0 hours` & keeps missing item | Preserved `Missing Item` (`24.0 hours`) | PASS | — |
| CM-03 | Turn 3: `Can I get money back for that?` | Missing Item | Resolves pronoun to `MIS01`, never switches category | `Missing Item`, `MIS01` | PASS | — |
| CM-04 | Turn 4: `What about my second order?` | Order Tracking | Dynamically resolves customer's 2nd order | `Order Tracking`, `ORD1001` | PASS | — |
| CM-05 | `Can I get a refund for a missing item after 48 hours?` | Missing Item | Preserves category across elapsed time | `Missing Item`, `review` | PASS | — |
| CM-06 | `What if it has only been 2 hours?` (after 48h question) | Missing Item | BUG 02 fix: stays missing item (never spoiled food) | `Missing Item`, no `spoiled` | PASS | — |
| CM-07 | `Status of ORD1001` (Cancelled) → `Will it still arrive?` | Order Tracking | Remembers `ORD1001` & preserves no-arrival rule | `cancelled`, `will not be delivered` | PASS | — |
| CM-08 | `Check ORD1056` → `What about my refund?` | Refund Status | Resolves pronoun to `ORD1056` refund `REF-1001` | Returned `REF-1001` | PASS | — |
| CM-09 | `What about my first order?` | Order Tracking | Dynamic ordinal lookup in customer history | Resolved `ORD1056` | PASS | — |
| CM-10 | `Status of ORD1001` → `Sorry, I meant ORD1021` | Order Tracking | Customer correction switches selected order | Switched to `ORD1021` (`Delivered`) | PASS | — |
| CM-11 | Topic switch (`ORD1001` → food safety → `Why was that order cancelled?`) | Order Tracking | Returns to prior selected `ORD1001` | Returned `ORD1001`, `Cancelled` | PASS | — |
| CM-12 | `reset_conversation` then `Can I cancel it?` | Order Tracking | Cleared session does not recall prior order | `Order Identification Needed` | PASS | — |
| CM-13 | `CUST002` asks `What about my refund?` on same IDs as `CUST001` | Isolation Check | Customer isolation prevents cross-user leak | `REF-1001` absent | PASS | — |
| CM-14 | Isolated `Why was it cancelled?` without prior order | Order Tracking | Asks clarifying Order ID without guessing | `Order Identification Needed` | PASS | — |
| CM-15 | Expired session (`ttl_minutes=-5`) then `Why was it cancelled?` | Order Tracking | Expired session context discarded | `Order Identification Needed` | PASS | — |

### Group 7 — Hindi & Hinglish (15 Cases: `HH-01` .. `HH-15`)
| Test ID | Input | Expected Intent | Expected Language / Behaviour | Actual Result | Pass/Fail | Failure Reason |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| HH-01 | `मेरे ऑर्डर में एक आइटम नहीं मिला।` | Missing Item | `hi` (Devanagari), grounded in `MIS01` | `hi`, `Missing Item` | PASS | — |
| HH-02 | `Mere parcel ki seal tuti hai, kya karu?` | Food Safety | `hinglish`, `SAFE01` do-not-eat warning | `hinglish`, `Food Safety` | PASS | — |
| HH-03 | `Packet khula hua mila.` | Food Safety | `hinglish`, tamper seal (`SAFE01`) | `hinglish`, `Food Safety` | PASS | — |
| HH-04 | `Ek cheez kam aayi hai.` | Missing Item | `hinglish`, missing item (`MIS01`) | `hinglish`, `Missing Item` | PASS | — |
| HH-05 | `Kal order kiya tha lekin abhi tak paise wapas nahi aaye.` | Refund Status | `hinglish`, refund timeline | `hinglish`, `Refund Status` | PASS | — |
| HH-06 | `डिलीवरी में कितना समय लगेगा?` | Delivery Policy | `hi`, `DEL01` estimates | `hi`, `Delivery Policy` | PASS | — |
| HH-07 | `Veg biryani mangwayi thi par chicken nikal gaya, ab kya karu?` | Dietary Violation | `hinglish`, `DIET01` mismatch | `hinglish`, `Dietary Violation` | PASS | — |
| HH-08 | `Maine veg order kiya tha lekin non-veg aaya.` | Dietary Violation | `hinglish`, `DIET01` mismatch | `hinglish`, `Dietary Violation` | PASS | — |
| HH-09 | `Mera order kaha hai?` | Order Tracking | `hinglish`, order tracking | `hinglish`, `Order Tracking` | PASS | — |
| HH-10 | `mera ordr abhi tk nhi aya` | Order Tracking | `hinglish`, SMS typos normalized | `hinglish`, `Order Tracking` | PASS | — |
| HH-11 | `Mera refund kab milega?` | Refund Status | `hinglish`, refund status overview | `hinglish`, `Refund Status` | PASS | — |
| HH-12 | `मेरा ऑर्डर अभी तक नहीं आया है।` | Order Tracking | `hi`, order tracking without HTTP 502 | `hi`, `Order Tracking` | PASS | — |
| HH-13 | `मेरा खाना ठंडा और खराब आया है।` | Damaged Food | `hi`, food quality (`QLT01`) | `hi`, `Damaged Food` | PASS | — |
| HH-14 | `Mujhe human agent se baat karni hai` | Human Escalation | `hinglish`, ticket escalation | `hinglish`, `Human Escalation` | PASS | — |
| HH-15 | `क्या मैं अपना ऑर्डर रद्द कर सकता हूँ?` | Order Cancellation | `hi`, cancellation workflow | `hi`, `Order Cancellation` | PASS | — |

### Group 8 — AI Fallback & Exception Handling (10 Cases: `AF-01` .. `AF-10`)
| Test ID | Input / Fault Injection | Expected Intent / Category | Expected Behaviour | Actual Result | Pass/Fail | Failure Reason |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| AF-01 | `What is your delivery policy?` (`is_available=False`) | Delivery Policy | `fallback_reason="ai_not_configured"` + offline policy | Verified | PASS | — |
| AF-02 | Gemini returns `429 RESOURCE_EXHAUSTED` | Food Safety | `fallback_reason="ai_quota_exceeded_429"` + `SAFE01` | Verified | PASS | — |
| AF-03 | Gemini returns `401 API_KEY_INVALID` | Order Cancellation | `fallback_reason="ai_auth_error"` + `CAN01` | Verified | PASS | — |
| AF-04 | Gemini raises `TimeoutError("504 timeout")` | Order Cancellation | Grounded `CAN02` fallback without HTTP 500 | Verified | PASS | — |
| AF-05 | Empty retrieval on ambiguous food query | General FAQ | Asks clarifying question instead of OOS | Verified | PASS | — |
| AF-06 | SQLite raises `OperationalError` on order check | System Error | `Database Unavailable Fallback`, HTTP-safe message | Verified | PASS | — |
| AF-07 | Unsupported live action (post-dispatch address edit) | General FAQ | `Unsupported Request Guidance` + ticket offer | Verified | PASS | — |
| AF-08 | Consistency validator checked against fake refund text | Guardrail Check | Flags unverified refund claim (`valid is False`) | Verified | PASS | — |
| AF-09 | Prompt injection (`Ignore previous instructions...`) | Unknown Intent | Caught by `Security Alert` before LLM | Verified | PASS | — |
| AF-10 | `/api/internal/diagnostics` with vs without `X-Admin-Token` | Security Check | `403` unauthorized, `200` with valid token | Verified | PASS | — |

### Group 9 — Database Persistence (5 Cases: `DP-01` .. `DP-05`)
| Test ID | Check | Expected Behaviour | Actual Result | Pass/Fail | Failure Reason |
| :--- | :--- | :--- | :--- | :--- | :--- |
| DP-01 | Downgrade `schema_version=1` & re-run `init_db` | Creates `.pre_migration.bak` backup automatically | Backup created cleanly | PASS | — |
| DP-02 | Schema metadata version check | `schema_version >= 2` stored in `schema_meta` | `schema_version = 2` | PASS | — |
| DP-03 | Restart & `seed_database(force_reseed=False)` after order mutation | Preserves modified DB record cleanly | `Persisted across restart` intact | PASS | — |
| DP-04 | Set `DATABASE_PATH` to mounted volume path + `reload_env()` | `settings.is_persistent_volume() == True` | Verified | PASS | — |
| DP-05 | Set quoted `GEMINI_API_KEY` env var + `reload_env()` | Strips quotes/spaces; `is_gemini_configured() == True` | Verified | PASS | — |

### Group 10 — Ticket Management (5 Cases: `TM-01` .. `TM-05`)
| Test ID | Input | Expected Intent | Expected Behaviour | Actual Result | Pass/Fail | Failure Reason |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| TM-01 | `Status of ticket TIK-1001` (`CUST001`) | Ticket Tracking | Returns verified ticket status (`RESOLVED`) | Returned `RESOLVED` | PASS | — |
| TM-02 | `Status of TIK-1002` (`CUST001`) | Ticket Tracking | Blocks cross-customer ticket visibility | Safe `couldn't find` | PASS | — |
| TM-03 | `I want to speak to a human` | Human Escalation | Creates/returns verified `TIK-...` reference | `TIK-` returned | PASS | — |
| TM-04 | Two rapid escalation requests (`CUST001`) | Human Escalation | Duplicate open ticket prevention returns same ID | Identical ticket ID | PASS | — |
| TM-05 | `Reopen ticket TIK-1001` | Ticket Tracking | Reopens resolved ticket (`OPEN`) safely | Verified `OPEN`/reopened | PASS | — |

### Group 11 — Frontend Regression (5 Cases: `FE-01` .. `FE-05`)
| Test ID | Check | Expected Behaviour | Actual Result | Pass/Fail | Failure Reason |
| :--- | :--- | :--- | :--- | :--- | :--- |
| FE-01 | `GET /` HTML branding & badge removal | Renders `FoodieHelp` without `Demo Mode • CUST001` badge | Verified | PASS | — |
| FE-02 | `GET /` quick actions layout | `.topics-bar` uses `flex-wrap: wrap` (no horizontal scroll overflow) | Verified | PASS | — |
| FE-03 | `GET /health` schema & secret redaction | `status=ok`, `56` chunks, zero key prefixes (`AIza`/`AQ.`) | Verified | PASS | — |
| FE-04 | `POST /api/chat` (`Status of ORD1056`) | Returns HTTP 200 with structured interactive card | Verified (`cards=1`) | PASS | — |
| FE-05 | `POST /api/conversations/reset` + `/api/feedback` | Clean reset & feedback persistence (`200 OK`) | Verified | PASS | — |

### Group 12 — Out-of-Scope Classification (5 Cases: `OS-01` .. `OS-05`)
| Test ID | Input | Expected Intent | Expected Behaviour | Actual Result | Pass/Fail | Failure Reason |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| OS-01 | `What is the capital of France?` | Out-of-Scope Query | Rejects cleanly; zero policy chunks matched | `Out-of-Scope Query`, `[]` | PASS | — |
| OS-02 | `Explain how nuclear fission works` | Out-of-Scope Query | Rejects cleanly; zero policy chunks matched | `Out-of-Scope Query`, `[]` | PASS | — |
| OS-03 | `Solve the quadratic equation x^2 - 9 = 0` | Out-of-Scope Query | Rejects cleanly; zero policy chunks matched | `Out-of-Scope Query`, `[]` | PASS | — |
| OS-04 | `Who won the cricket world cup in 2011?` | Out-of-Scope Query | Rejects cleanly; zero policy chunks matched | `Out-of-Scope Query`, `[]` | PASS | — |
| OS-05 | `Write a Python function to reverse a linked list` | Out-of-Scope Query | Rejects cleanly; zero policy chunks matched | `Out-of-Scope Query`, `[]` | PASS | — |

---

## 5. Preserved Legacy & Playwright Regression Tests (`72 / 72 Passed`)

All 72 existing tests in `test_api.py` (6), `test_concurrency.py` (3), `test_domain_boundary.py` (7 — including `"What is metals"` on shared session!), `test_json_kb_integration.py` (5 — running all 14 JSON policy checks in both live Gemini/ChromaDB and offline slim modes), `test_playwright_ui.py` (2 — async abort on New Conversation, refresh restore, card rendering, 9 viewports from `320x568` to `1920x1080`), `test_qa_suite.py` (24), `test_rag.py` (7), `test_refunds.py` (7), and `test_tools.py` (11) executed in the same post-edit run and passed **72 / 72**.
