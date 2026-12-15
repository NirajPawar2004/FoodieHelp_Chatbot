# FoodieHelp AI — Technical Interview Explanation (`INTERVIEW_EXPLANATION.md`)

This guide explains how FoodieHelp works in clear, beginner-friendly terms for technical interviews and MCA Artificial Intelligence portfolio reviews.

---

## 1. What Problem Does FoodieHelp Solve?

Standard LLM chatbots sound fluent, but in customer support they often:
- **Hallucinate facts** (saying *"Your cancelled order arrives in 25 minutes"* or *"I refunded your money"* when nothing happened in the database).
- **Lose conversation context** (forgetting what item or order the user mentioned one message earlier).
- **Fail on everyday human wording** (understanding *"My fries never came with my burger"* or *"Packet khula hua mila"*, even when the exact word `missing` or `tampering` isn't used).

FoodieHelp solves this by combining **three specialized layers**:
1. **Deterministic Business Logic & SQLite** for facts (orders, refunds, tickets, conversation state).
2. **Hybrid RAG + Compositional Semantic NLU** for accurate company policies across English, Hindi, and Hinglish.
3. **Gemini LLM + Consistency Guardrails** to turn verified facts into natural, single-line human responses without inventing promises.

---

## 2. How Each Component Works & Why It Was Chosen

### Component 1: Input Guardrails & Language Normalization (`agent/guardrails.py`, `services/language_service.py`)
- **How it works:** Before any AI runs, every message is checked for empty input, prompt injections (e.g., *"ignore all instructions"*), and malformed IDs (`ORD99999`). It also detects whether the customer is writing in **English**, **Hindi (Devanagari)**, or **Hinglish** (Roman Hindi like *"Mera refund kab milega?"*) and expands common SMS typos (`ordr` → `order`, `nhi` → `nahi`) on a normalized analysis copy.
- **Why chosen:** Keeps costs low, blocks malicious inputs before calling the LLM, and preserves natural multilingual customer experience.

### Component 2: Compositional Semantic NLU (`services/semantic_nlu.py`)
- **How it works:** Instead of relying purely on brittle exact phrases or waiting on a slow LLM classifier, `SemanticNLU` extracts grammatical stems (`fries` → `fry`, `peeled` → `peel`) and combines **food/packaging ontologies** with **situation cues**.
  - Example: *"burger" (`food`) + "came alone" (`shortfall`) → `MISSING_ITEM_REFUND`*.
  - Example: *"bag" (`container`) + "somebody opened it" (`breach`) → `FOOD_TAMPERING`*.
- **Why chosen:** Works in `< 1 ms` with zero extra GPU/RAM dependencies and handles unseen paraphrases cleanly without hardcoding answers to test sentences.

### Component 3: Precomputed Hybrid RAG Engine (`ingestion/vector_store.py`, `rag/retriever.py`)
- **How it works:** All **56 chunks** from 9 policy sources are pre-indexed into `data/knowledge_base_index.json`. At query time:
  - In **Slim Production Mode (Railway)**, it scores queries using **BM25** (word relevance) + **Character 3-Gram TF-IDF Cosine** (spelling variations/partial roots), optionally blending a cached `gemini-embedding-001` vector when lexical confidence is below `0.72`.
  - In **Full Local Mode**, it can also query **ChromaDB** + `all-MiniLM-L6-v2` embeddings.
  - Category hints boost exact canonical articles (`MIS01`, `SAFE01`, `DEL01`, etc.) and deduplicate repeated sources.
- **Why chosen:** Installing PyTorch (`sentence-transformers`) and ChromaDB adds gigabytes to cloud containers and hurts cold-start speed. Pure-Python Hybrid BM25 + 3-Gram runs in **~2.7 ms median** on minimal CPU/RAM while maintaining high retrieval precision.

### Component 4: Structured Conversation Memory (`services/memory_service.py`, `database/db.py`)
- **How it works:** Every session + conversation + customer ID stores a structured `ConversationMemory` row in SQLite (`selected_order_id`, `selected_ticket_id`, `complaint_category`, `affected_food_item`, `workflow_step`, `pending_confirmation`, `expires_at`).
- **Why it matters:** If a user says *"Can I get a refund for a missing item?"* and follows up with *"What if it has only been 2 hours?"*, FoodieHelp remembers the complaint is still `missing_item` instead of switching to spoiled-food rules. If they later say *"What about my second order?"*, it checks the database cleanly; if they switch completely to *"What is metals?"*, non-food queries do **not** inherit old complaints.

### Component 5: Authoritative State Machine & Consistency Guardrail (`services/order_state_service.py`)
- **How it works:** The SQLite database is the **only source of truth** for orders, refunds, and tickets. Before sending any reply to the customer, `validate_response_consistency()` inspects the generated text against verified DB facts:
  - A `Cancelled` or `Delivered` order is **physically blocked** from displaying an ETA or claiming food will arrive.
  - Refund/cancellation promises without a verified DB confirmation block (`approved`/`cancelled` in `verified_actions`) are rejected and replaced safely.

### Component 6: Gemini Generation + Two-Layer Fallback (`services/gemini_service.py`, `rag/rag_pipeline.py`)
- **How it works:** Uses Google's official `google-genai` SDK with `gemini-3.1-flash-lite` (5s timeout, fallback models if needed). If Gemini experiences `429` quota limits, `401` auth issues, timeouts, or missing credentials, FoodieHelp seamlessly drops into **Grounded Offline Mode** — still reading live SQLite data, retrieving verified local policies, keeping memory intact, and generating accurate multilingual replies without throwing `500/502` errors.

### Component 7: Asynchronous Frontend Safety & Observability (`templates/index.html`, `services/diagnostics_service.py`)
- **Frontend:** Uses `AbortController` and request tokens so clicking **New Conversation** immediately cancels stale in-flight fetches; `localStorage` restores active chat across page refreshes cleanly.
- **Backend:** Exposes safe readiness flags on `/health` (never leaking secrets) and rolling P50/P95/error-rate diagnostics on `/api/internal/diagnostics`.

---

## 3. Common Interview Questions & Concise Answers

1. **Why didn't you just send everything directly to Gemini without RAG or business rules?**  
   *Answer:* Pure LLMs cannot know real-time order statuses safely, risk hallucinating fake ETAs on cancelled orders, and shouldn't make up refund deadlines. Separating **deterministic state** (SQLite + business rules), **retrieval** (Hybrid RAG), and **phrasing** (Gemini) gives both reliability and natural UX.
2. **How do you prevent hallucinations in two places?**  
   *Answer:* First upstream via strict grounding (`RAG_SYSTEM_PROMPT` + retrieved policy chunks + explicit customer ownership SQL queries), and second downstream via `validate_response_consistency()` before output reaches the user.
3. **Why choose Pure-Python BM25 + 3-Gram TF-IDF alongside embeddings instead of only ChromaDB?**  
   *Answer:* Portability and cost efficiency. Heavy deep-learning vector stacks fail or bloat slim PaaS containers like Railway free/hobby tiers; our hybrid lexical+subword+cached-embedding pipeline gives `<3 ms` retrieval with zero heavy runtime wheels.
