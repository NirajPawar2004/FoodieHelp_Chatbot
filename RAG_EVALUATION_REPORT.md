# FoodieHelp RAG & Semantic NLU Evaluation Report (`RAG_EVALUATION_REPORT.md`)

---

## 1. Knowledge Base Composition

The precomputed retrieval index (`data/knowledge_base_index.json`) contains **56 verified chunks** across **9 source documents**:
- **Structured JSON Policy Articles (`data/knowledge_base/foodiehelp_articles.json`):** 12 canonical articles (`DEL01`, `DEL02`, `CAN01`, `CAN02`, `REF01`, `REF02`, `MIS01`, `QLT01`, `SAFE01`, `DIET01`, `INS01`, `HELP01`).
- **Auxiliary Domain Documents:** `delivery_policy.txt`, `cancellation_policy.txt`, `refund_policy.txt`, `missing_item_policy.txt`, `wrong_item_policy.txt`, `customer_support_faq.txt`, `packaging_and_hygiene_standards.docx`, `rider_safety_and_delivery_terms.pdf`.
- Zero implementation prompts, test cases, external brand references, or raw internal clause numbers are exposed to customers.

---

## 2. Before vs. After Resolution Accuracy

### V9 Live Regression Failures Resolved
| Eval Case | User Query | Before (V9 Live Railway) | After (V10 Hybrid + Semantic NLU) | Matched Article |
| :--- | :--- | :--- | :--- | :--- |
| **Failed Test 1** | *"My fries never came with my burger yesterday. Can I get my money back?"* | `Out-of-Scope Query` | `Missing Item` (`MISSING_ITEM_REFUND`), elapsed time preserved (`24h` yesterday), requests Order ID & receipt/photo for review | `MIS01` |
| **Failed Test 2** | *"The bag looked like somebody opened it before it got here. What should I do?"* | `Out-of-Scope Query` | `Food Safety` (`FOOD_TAMPERING`), leads immediately with not eating & photographing sealed package/label | `SAFE01` |

### Additional Paraphrase & Multilingual Probes Verified
| ID | Query | Before (Live Railway) | After (V10) | Semantic Intent | Matched Article(s) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **P03** | *"My burger came alone."* | `Out-of-Scope Query` | `Missing Item` | `MISSING_ITEM_REFUND` | `MIS01` |
| **P04** | *"There was supposed to be a Coke with this."* | `Out-of-Scope Query` | `Missing Item` | `MISSING_ITEM_REFUND` | `MIS01` |
| **P06** | *"Someone seems to have opened my parcel."* | `Out-of-Scope Query` | `Food Safety` | `FOOD_TAMPERING` | `SAFE01`, `QLT01` |
| **P07** | *"My pizza looks like somebody already ate a slice."* | Generic review fallback | `Food Safety` | `FOOD_TAMPERING` | `SAFE01` |
| **P08** | *"I paid twice for the same meal."* | `Payment Issue` (generic coupon msg) | `Payment Issue` | `DUPLICATE_PAYMENT` | `REF01` |
| **P09** | *"The delivery guy hasn't moved for 20 minutes."* | `Order Tracking` (no ETA/guidance) | `Order Tracking` / Live Delivery | `DELIVERY_DELAY` | Order lookup / guidance |
| **P10** | *"I ordered paneer but this looks like chicken."* | Generic defect ask | `Dietary Violation` | `DIETARY_VIOLATION` | `DIET01`, `QLT01` |
| **P11** | *"Packet khula hua mila."* | Misclassified as `Missing Item` | `Food Safety` (Hinglish) | `FOOD_TAMPERING` | `SAFE01`, `QLT01` |
| **P12** | *"Ek cheez kam aayi hai."* | `Out-of-Scope Query` | `Missing Item` (Hinglish) | `MISSING_ITEM_REFUND` | `MIS01` |

---

## 3. Automated RAG & Unseen Paraphrase Test Coverage

Verified in `tests/test_json_kb_integration.py` and `tests/test_v10_comprehensive_150.py` (`222 passed, 0 failed`):
- **14 Canonical Policy Regression Tests (`test_14_json_regression_cases`):** Executed parameterized in **both** full local ChromaDB+Gemini mode (`slim_offline=False`) and offline slim PyTorch-free mode (`slim_offline=True`) — **14/14 passing in both modes**.
- **20 RAG Integrity & Ranking Tests (`RG-01 .. RG-20`):**
  - Verifies top-K precision across all 12 articles (`RG-01 .. RG-12`), metadata traceability (`RG-13`), zero conflicting policy hallucination (`RG-14 .. RG-16`: never invents fixed minutes, 24h cutoffs, or 4h tamper refund guarantees), unrelated document filtering (`RG-17`), zero prompt/file leakage (`RG-18`), strict deduplication (`RG-19`), and clean zero-hit handling (`RG-20`).
- **25 Unseen Paraphrase Tests (`UP-01 .. UP-25`):** Idiomatic complaints (*"garlic bread wasn't packed inside my pasta box"*, *"curry leaked out of the box"*, *"ice cream arrived melted like water"*, *"my credit card got charged two times"*, *"merchant ran out of biryani"*) matched at **25/25 (100%)** semantic intent accuracy without hardcoding responses.
- **15 Hindi & Hinglish Tests (`HH-01 .. HH-15`):** Devanagari Hindi, Hinglish paraphrases, and shorthand typos (*"mera ordr abhi tk nhi aya"*) matched **15/15 (100%)** with language-consistent replies enforced.

---

## 4. Known Retrieval & Grounding Boundaries

1. **Out-of-Scope Isolation Across Sessions:** Non-food topic switches (e.g., asking *"What is metals"* or *"Capital of France"* in the same conversation after discussing cancellation) no longer inherit previous `complaint_category` context into RAG query rewriting.
2. **Conservative Uncertainty Policy:** In-scope food queries whose specific edge case yields zero policy matches trigger a clarifying response (`fallback_reason = "no_relevant_policy_found"`) asking for Order ID and category rather than fabricating policy terms or falsely rejecting as out of scope.
3. **Production Hosting Dependency:** Live Railway serves the Slim Hybrid (`BM25 + char 3-gram + Gemini embedding cache`) engine directly out of git (`data/knowledge_base_index.json`), needing only `GEMINI_API_KEY` and `GEMINI_MODEL=gemini-3.1-flash-lite` in Railway Variables to enable live LLM generation alongside RAG.
