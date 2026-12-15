# FoodieHelp — Deployment & Railway Operations Report (`DEPLOYMENT_REPORT.md`)

**Target Live URL:** `https://foodiehelpchatbot-production.up.railway.app/`  
**Repository:** `https://github.com/NirajPawar2004/FoodieHelp_Chatbot` (`main` branch)  
**Recoverable Checkpoint Branch:** `checkpoint-pre-v10` (`f4a9693`)

---

## 1. Root Cause of V9 Production Issues (`ai_provider_configured: false` & `storage_mode: local`)

Live `/health` inspection on Railway before V10 rollout showed:
```json
{
  "status": "ok",
  "database": "ok",
  "knowledge_base_chunks": 56,
  "demo_mode": true,
  "ai_provider_configured": false,
  "storage_mode": "local"
}
```
Three exact environment/model gaps caused this behavior:
1. **Missing Cloud Secret in Railway Variables:** `.env` is intentionally excluded by `.gitignore`. `GEMINI_API_KEY` was present only locally and was never set in Railway Service **Variables**. Note: `config/settings.py` now also cleans accidental leading/trailing quotes or whitespace (`_clean_env`) and supports `GOOGLE_API_KEY` fallback.
2. **Gemini Model Availability Mismatch:** Testing all models on the current Google GenAI API key (`google-genai`) showed:
   - `gemini-3.5-flash-lite` → `429 RESOURCE_EXHAUSTED` (free quota limit reached)
   - `gemini-3.5-flash` → `503 UNAVAILABLE`
   - `gemini-2.5-*` / `gemini-2.0-*` → `404 NOT_FOUND`
   - **`gemini-3.1-flash-lite`** → **SUCCEEDED** (`gemini-3.1-flash-lite-preview` and `gemini-flash-latest` also succeed as fallback models in `services/gemini_service.py`).
3. **Ephemeral Container Storage (`storage_mode: local`):** No persistent Railway Volume is mounted at `/data` and `DATABASE_PATH` was not configured on Railway, causing SQLite writes (`foodiehelp.db`) to live inside ephemeral container storage that resets on service rebuilds.

---

## 2. Persistence & Slim Production Compatibility Implemented

- **Slim Container Footprint (`requirements.txt`):** Uses lightweight FastAPI, Uvicorn, Google GenAI, PyPDF, Python-DocX, and Pure-Python Hybrid BM25 + Character 3-Gram TF-IDF RAG (`ingestion/vector_store.py`) reading `data/knowledge_base_index.json` (56 chunks) directly — no PyTorch or ChromaDB required on Railway.
- **Volume-Aware SQLite Path Resolution (`config/settings.py`):** Checks explicit `DATABASE_PATH`, `DATA_DIR`, `RAILWAY_VOLUME_MOUNT_PATH`, and `/data` automatically, setting `/health` fields `storage_mode` (`"persistent_volume"` vs `"local"`) and `database_persistence` (`"persistent"` vs `"ephemeral_local"`).
- **Zero-Overwrite Startup & Pre-Migration Backup (`database/db.py`):** Tracks `schema_version = 2` in `schema_meta`, runs `sqlite3.Connection.backup()` to `.pre_migration.bak` prior to schema changes, and seeds only when tables are empty (`force_reseed=False`).

---

## 3. Manual Actions Required in the Railway Dashboard

Because local `@railway/cli` (`npx @railway/cli whoami`) is not authenticated in this shell, apply these **two one-time settings** in the Railway dashboard for `foodiehelpchatbot-production`:

### Step A — Add Required Environment Variables
In **Railway Project → Service → Variables**:
1. **`GEMINI_API_KEY`** = *(your Google AI Studio Gemini API key; do not include surrounding quotes)*
2. **`GEMINI_MODEL`** = `gemini-3.1-flash-lite`
3. *(Optional, recommended for protected diagnostics access)* **`ADMIN_DIAGNOSTICS_TOKEN`** = *(a random strong secret string)*
4. *(If attaching Volume below)* **`DATABASE_PATH`** = `/data/foodiehelp.db`

### Step B — Attach a Persistent Volume (SQLite Survival Across Redeploys)
In **Railway Project → Service → Volumes → Add Volume**:
1. **Mount Path:** `/data`
2. Ensure **`DATABASE_PATH=/data/foodiehelp.db`** is set in Variables (already matches `settings.resolve_database_path()`).
3. Click **Redeploy** (or push to GitHub `main` if Auto-Deploy is enabled).

---

## 4. Verification Checklist After Railway Redeploy

After GitHub push + Railway dashboard Variables/Volume update:
1. Open `https://foodiehelpchatbot-production.up.railway.app/health`:
   - Confirm `"ai_provider_configured": true`
   - Confirm `"ai_model": "gemini-3.1-flash-lite"`
   - Confirm `"storage_mode": "persistent_volume"` and `"database_persistence": "persistent"`
   - Confirm `"knowledge_base_chunks": 56` and `"retrieval_mode": "hybrid_semantic+lexical"`
2. Send live test probes in UI / `POST /api/chat`:
   - `"My fries never came with my burger yesterday. Can I get my money back?"` → `Missing Item` (asks for Order ID & details for review)
   - `"The bag looked like somebody opened it before it got here. What should I do?"` → `Food Safety` (warns do not eat + photograph seal)
   - `"Packet khula hua mila."` → Hinglish `Food Safety`
   - `"Status of ORD1001"` + `"What is the status of TIK-1001?"` → Verified SQLite responses

---

## 5. Rollback Instructions

If any production regression occurs after deployment:
1. Revert to the pre-V10 git checkpoint locally or on GitHub:
   ```bash
   git checkout checkpoint-pre-v10   # commit f4a9693
   ```
   Or create a clean revert commit on `main` without rewriting shared history:
   ```bash
   git revert --no-commit <v10_commit>..HEAD
   ```
2. If reverting database schema upgrades on a mounted volume, restore `foodiehelp.pre_migration.bak` over `foodiehelp.db` before booting the older revision.
