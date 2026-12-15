# FoodieHelp AI Architecture (`AI_ARCHITECTURE.md`)

**System Name:** FoodieHelp — AI Customer Support System  
**Stack:** Python 3.13, FastAPI, SQLite, Pydantic, Vanilla JS/HTML/CSS, Google GenAI (`google-genai`), Pure-Python Hybrid RAG + optional ChromaDB  

---

## 1. End-to-End Request Processing Pipeline

```text
User Message
  └─▶ Input Validation & Prompt-Injection Guard (agent/guardrails.py)
        └─▶ Language Detection & Multilingual Normalization (services/language_service.py)
              └─▶ Session Memory Retrieval & Expiry Check (services/memory_service.py, SQLite)
                    └─▶ Compositional Semantic NLU & Context Rewriting (services/semantic_nlu.py)
                          └─▶ Entity Extraction (Order IDs, Ticket IDs, Elapsed Hours, Item Phrases)
                                ├─▶ Deterministic DB Workflows (services/order_service.py, order_state_service.py, refund_service.py, ticket_service.py)
                                ├─▶ Confirmation & Ownership Gates (pending_confirmation + customer_id checks)
                                └─▶ Hybrid RAG Policy Engine (rag/retriever.py, ingestion/vector_store.py, rag/rag_pipeline.py)
                                      ├─▶ Live Gemini Inference (services/gemini_service.py)
                                      └─▶ Two-Layer Deterministic Grounded Fallback + Consistency Guardrail
```

---

## 2. Core Architectural Components

### 2.1 Semantic Natural Language Understanding (`services/semantic_nlu.py`)
Replaces brittle exact-phrase matching with compositional frame analysis (`SemanticNLU.analyze`):
- **Morphological Stemming & Shorthand Normalization:** Normalizes inflections (`fries/fry`, `boxes/box`, `peeled/peel`, `ordered/order`) plus SMS typos (`ordr`, `refnd`, `cancl`, `nhi`, `tk`) and Devanagari Hindi anchors in `services/language_service.py`.
- **In-Scope Concept Ontologies:** Recognizes food items (`_FOOD_AND_DRINK_WORDS`), packaging containers (`_CONTAINER_WORDS`), delivery/payment verbs (`_COMMERCE_AND_DELIVERY_WORDS`), and veg/non-veg dietary tokens (`_VEG_WORDS`, `_NONVEG_WORDS`).
- **Compositional Frame Rules:**
  - `MISSING_ITEM_REFUND`: Combines food/container tokens with shortfall cues (`alone`, `without`, `never came`, `supposed to be`, `wasn't packed`, `ek cheez kam`).
  - `FOOD_TAMPERING`: Detects opened bag/box, missing food bites, torn tamper stickers, or unsealed wrappers (`packet khula hua`, `somebody opened it`).
  - `DIETARY_VIOLATION`: Detects veg/vegan vs meat/egg/prawn mismatches.
  - `DUPLICATE_PAYMENT`, `DELIVERY_DELAY`, `DELIVERY_POLICY`, `LATE_DELIVERY_POLICY`, `CANCELLATION_POLICY`, `PREPARATION_INSTRUCTIONS`, `REFUND_FEE_POLICY`.
- **Context Isolation on Topic Switches:** Appends active `memory.complaint_category` and `affected_food_item` to `rewritten_query` **only** when the message is genuinely in-scope or a contextual follow-up (`has_pronoun_or_followup_ref` / `is_time_followup`), preventing unrelated questions (e.g., `"What is metals"`) from inheriting previous food topics.

### 2.2 Hybrid RAG Retrieval Engine (`ingestion/vector_store.py` & `rag/retriever.py`)
Designed to run identically under both slim Railway production (`requirements.txt` without PyTorch/ChromaDB) and full local development (`requirements-full.txt`):
1. **Precomputed Index (`data/knowledge_base_index.json`):** Loads **56** chunks across **9** sources (including **12** canonical policy articles) once at startup in memory — zero per-request index rebuilding.
2. **Pure-Python BM25 + Character 3-Gram TF-IDF Hybrid (`VectorStore._search_precomputed`):**
   - Weighted BM25 lexical matching (`k1=1.5`, `b=0.75`, normalized to `[0, 1]`) fused with subword character 3-gram cosine similarity (`0.58 * bm25 + 0.42 * char_cos` with noise suppression when neither concept nor token stem overlaps).
3. **Optional `gemini-embedding-001` Semantic Boost:** Invoked only when configured, with a 512-entry LRU cache and 2.5s HTTP timeout, and skipped when strong lexical matches (`best_lex >= 0.72`) already identify the exact article.
4. **Metadata Boosting & Deduplication (`PolicyRetriever.retrieve`):**
   - Applies category-specific `CATEGORY_ARTICLE_HINTS` (e.g., `missing_item -> MIS01`, `food_safety -> SAFE01`, `dietary_violation -> DIET01`).
   - Deduplicates by `article_id` / `chunk_id` before top-K selection.

### 2.3 Two-Layer Response & Hallucination Prevention (`rag/rag_pipeline.py`, `services/gemini_service.py`, `services/order_state_service.py`)
- **Primary Model Layer:** Uses the official `google-genai` SDK with `gemini-3.1-flash-lite` (fallback chain: `gemini-3.1-flash-lite` → `gemini-3.1-flash-lite-preview` → `gemini-flash-latest`), strict 5,000 ms HTTP timeout / 6.5 s wall deadline, and `RAG_SYSTEM_PROMPT` prohibiting fabricated actions, unverified ETAs/refund amounts, or internal clause/source leaks.
- **Deterministic Business State (`services/order_state_service.py`):** Authoritative SQLite status guards (`Placed`, `Preparing`, `Out for Delivery`, `Delivered`, `Cancelled`, `Refunded`) enforced by `validate_response_consistency` — e.g., `Cancelled` and `Delivered` orders are blocked from ever returning future arrival ETAs.
- **Post-LLM Language Enforcement:** Ensures `hi` (Devanagari) and `hinglish` queries always receive replies in the matching script/language, falling back cleanly to verified `ARTICLE_LOCALIZATIONS` if the LLM drifts into plain English.
- **Explicit Failure Differentiation (`tool_data["fallback_reason"]`):** Distinguishes `ai_not_configured`, `ai_quota_exceeded_429`, `ai_auth_error`, `ai_timeout`, `ai_provider_unavailable`, `empty_retrieval` / `no_relevant_policy_found` (clarifying question for ambiguous food queries), `unsupported_customer_request` (e.g., mid-route address edits / rider swaps), `database_failure`, and true `Out-of-Scope Query`.

### 2.4 Conversation Memory & Asynchronous Safety (`services/memory_service.py`, `templates/index.html`)
- **Structured Persistence:** SQLite table `conversation_sessions` stores `session_id`, `conversation_id`, `customer_id`, `current_intent`, `previous_intent`, `selected_order_id`, `selected_ticket_id`, `complaint_category`, `affected_food_item`, `workflow_step`, `pending_confirmation`, `last_db_result`, `conversation_history` (last 12 turns), and `expires_at` (`SESSION_TTL_MINUTES`).
- **Frontend Request Lifecycle (`templates/index.html`):** Uses `AbortController` + monotonic `activeRequestToken` + `conversation_id` scoping so clicking **New Conversation** cancels in-flight fetches and discards stale responses, while `localStorage` restores active history on refresh.

### 2.5 Persistence & Production Observability (`database/db.py`, `services/diagnostics_service.py`, `app.py`)
- **SQLite Volume Awareness (`config/settings.py`):** Resolves `DATABASE_PATH` → `DATA_DIR` / `RAILWAY_VOLUME_MOUNT_PATH` → `/data` when mounted; reports `storage_mode` (`persistent_volume` vs `local`) on `/health`.
- **Safe Schema Migrations:** Tracks `schema_version = 2` in `schema_meta`, automatically creating `data/foodiehelp.pre_migration.bak` via `sqlite3.Connection.backup()` prior to schema upgrades, and seeds idempotently (`seed_database(force_reseed=False)`).
- **Observability:** Thread-safe `DiagnosticsService` tracks rolling `P50`/`P95`/`max` latency, error rate, last Gemini status/model, and sanitized recent routing traces exposed safely via `/health` (public, zero credentials/PII/LLM calls) and `/api/internal/diagnostics` (protected by `ADMIN_DIAGNOSTICS_TOKEN` or loopback check).
