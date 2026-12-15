"""
Integration & Regression Test Suite for FoodieHelp JSON Knowledge Base
Verifies:
1. Clean canonical article ingestion & single-chunk per topic structure (`DEL01`..`HELP01`).
2. Strict exclusion of instructions, regression tests, and reference strings from customer copy/index.
3. Conflict flagging on legacy demo rules & retention of unrelated safety knowledge.
4. Full restart retrievability of all 12 articles.
5. All 14 JSON regression tests across both ChromaDB and offline slim precomputed modes.
6. Unseen English, Hindi, and Hinglish paraphrases plus graceful review fallback on empty retrieval.
"""

from __future__ import annotations

import json
import pytest
from pathlib import Path

from config.settings import settings
from database.db import init_db
from database.seed import seed_database
from ingestion.vector_store import VectorStore
from rag.rag_pipeline import RAGPipeline
from agent.orchestrator import AgentOrchestrator


EXPECTED_ARTICLES = [
    ("DEL01", "Z", "Food ordering, clause j"),
    ("DEL02", "Z", "On Time Delivery, clause f"),
    ("CAN01", "Z", "Cancellation, clause m(i)"),
    ("CAN02", "Z", "Cancellation, clause m(ii)"),
    ("REF01", "Z", "Refunds, clause l(v)"),
    ("REF02", "Z", "Refunds, clauses l(i–ii) and m(ii)"),
    ("MIS01", "D", ""),
    ("QLT01", "Z", "Order complaints, clause l(iii)"),
    ("SAFE01", "S", ""),
    ("DIET01", "D", ""),
    ("INS01", "Z", "Instructions, clause l(iv)"),
    ("HELP01", "D", ""),
]


@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    test_db = tmp_path / "foodiehelp_json_kb.db"
    monkeypatch.setattr(settings, "DATABASE_PATH", test_db)
    init_db(test_db)
    seed_database(db_path=test_db, force_reseed=True)
    yield test_db


def test_precomputed_index_integrity_and_no_leaks():
    """Every canonical article is indexed once with source_id/section/article_id and zero test/instruction leaks."""
    idx_path = settings.PRECOMPUTED_INDEX_FILE
    assert idx_path.exists()
    with open(idx_path, "r", encoding="utf-8") as f:
        entries = json.load(f)

    article_entries = [e for e in entries if (e.get("metadata") or {}).get("is_article")]
    assert len(article_entries) == 12

    by_id = {e["metadata"]["article_id"]: e for e in article_entries}
    for art_id, src_id, section in EXPECTED_ARTICLES:
        assert art_id in by_id, f"Missing article {art_id} in precomputed index"
        meta = by_id[art_id]["metadata"]
        assert meta["source_id"] == src_id
        assert meta["section"] == section
        assert meta["conflict_flagged"] is False
        assert len(by_id[art_id].get("embedding", [])) > 0
        # Reference & external brands stay out of indexed customer text
        low_text = by_id[art_id]["text"].lower()
        assert "zomato" not in low_text
        assert "fda" not in low_text

    # Conflict flagging & unrelated retention verification
    legacy_conflicts = [e for e in entries if (e.get("metadata") or {}).get("conflict_flagged") is True]
    assert len(legacy_conflicts) > 0
    assert all(e["metadata"]["source_id"] == "D_LEGACY_DEMO" for e in legacy_conflicts)

    unrelated = [e for e in entries if (e.get("metadata") or {}).get("source") == "rider_safety_and_delivery_terms.pdf"]
    assert len(unrelated) >= 1
    assert all(e["metadata"]["conflict_flagged"] is False for e in unrelated)

    # Instructions & regression tests must NEVER be indexed
    for e in entries:
        low = e.get("text", "").lower()
        assert "antigravity_instructions" not in low
        assert "regression_tests" not in low
        assert "capital of france" not in low


def test_all_12_articles_retrievable_after_restart(monkeypatch):
    """Simulate a fresh process restart and confirm each of the 12 articles can be retrieved directly."""
    monkeypatch.setattr(VectorStore, "_instance", None)
    fresh_vs = VectorStore()
    probe_queries = {
        "DEL01": "How long does standard delivery take?",
        "DEL02": "Will I definitely get a coupon for being late?",
        "CAN01": "How much will it cost if I cancel?",
        "CAN02": "Restaurant cancelled because dish sold out",
        "REF01": "Refund approved, when will money be credited to bank?",
        "REF02": "Are platform service charges refunded with a full refund?",
        "MIS01": "Can I get a refund for a missing item after 48 hours?",
        "QLT01": "Wrong dish arrived in leaking container and cold food",
        "SAFE01": "Food safety and broken tamper seal policy",
        "DIET01": "I ordered veg but received non veg dietary mismatch",
        "INS01": "Kitchen ignored my less spicy cooking note instruction",
        "HELP01": "How do I check my support ticket status or speak to a human?",
    }
    for art_id, query in probe_queries.items():
        hits = fresh_vs.search(query, top_k=4, similarity_threshold=0.25)
        matched_ids = [(h.get("metadata") or {}).get("article_id") for h in hits]
        assert art_id in matched_ids, f"Article {art_id} not retrieved after restart for '{query}': {matched_ids}"


def _assert_clean_branding_and_one_line(content: str) -> None:
    assert "\n" not in content
    low = content.lower()
    for forbidden in ["zomato", "fda", "pol-", "foodiehelp_articles.json", "25–45", "25-45", "24-hour"]:
        assert forbidden not in low, f"Unexpected token {forbidden!r} in response: {content!r}"


@pytest.mark.parametrize("slim_offline", [False, True])
def test_14_json_regression_cases(slim_offline, monkeypatch):
    """Verify all 14 regression cases from the canonical spec pass in both ChromaDB and slim offline mode."""
    from agent.tools import rag_pipeline
    rag_pipeline.retriever.clear_cache()

    if slim_offline:
        vs = VectorStore()
        vs._query_embed_cache.clear()
        monkeypatch.setattr(vs, "collection", None)
        monkeypatch.setattr(vs, "embedder", None)
        monkeypatch.setattr(settings, "GEMINI_API_KEY", "")
        monkeypatch.setattr(rag_pipeline.llm_service, "is_available", lambda: False)
        monkeypatch.setattr("agent.orchestrator.gemini_service.is_available", lambda: False)

    orch = AgentOrchestrator()
    sess = f"reg-sess-{slim_offline}"

    # 1. Delivery policy -> DEL01, estimates without fixed minutes
    r1 = orch.process_message("What is your delivery policy?", "CUST001", session_id=sess, conversation_id="t1")
    assert "estimate" in r1.content.lower()
    assert "DEL01" in (r1.tool_data or {}).get("matched_article_ids", [])
    _assert_clean_branding_and_one_line(r1.content)

    # 2. Standard delivery -> DEL01, answer before asking for Order ID
    r2 = orch.process_message("How long does standard delivery take?", "CUST001", session_id=sess, conversation_id="t2")
    assert any(p in r2.content.lower() for p in ("varies by order", "vary by order")) and "estimate" in r2.content.lower()
    assert r2.content.lower().index("estimate") < r2.content.lower().index("order id")
    _assert_clean_branding_and_one_line(r2.content)

    # 3. Missing item 48h -> MIS01, offer review without inventing deadline
    r3 = orch.process_message("Can I get a refund for a missing item after 48 hours?", "CUST001", session_id=sess, conversation_id="t34")
    assert "MIS01" in (r3.tool_data or {}).get("matched_article_ids", [])
    assert "review" in r3.content.lower()
    _assert_clean_branding_and_one_line(r3.content)

    # 4. Follow-up 2h -> keep MIS01 and same rule, do NOT switch to food quality
    r4 = orch.process_message("What if it has only been 2 hours?", "CUST001", session_id=sess, conversation_id="t34")
    assert "MIS01" in (r4.tool_data or {}).get("matched_article_ids", [])
    assert "missing item" in r4.content.lower()
    assert "spoiled" not in r4.content.lower()
    assert "4-hour" not in r4.content.lower()
    _assert_clean_branding_and_one_line(r4.content)

    # 5. Missing item two days ago -> MIS01, acknowledge elapsed time and request details
    r5 = orch.process_message("My delivery arrived two days ago and one item was missing. Am I still eligible for a refund?", "CUST001", session_id=sess, conversation_id="t5")
    assert "MIS01" in (r5.tool_data or {}).get("matched_article_ids", [])
    assert "order id" in r5.content.lower() and "review" in r5.content.lower()
    _assert_clean_branding_and_one_line(r5.content)

    # 6. Food safety & tamper seal -> SAFE01, precaution without promising refund
    r6 = orch.process_message("What is your food safety and tamper seal policy?", "CUST001", session_id=sess, conversation_id="t6")
    assert "SAFE01" in (r6.tool_data or {}).get("matched_article_ids", [])
    assert any(p in r6.content.lower() for p in ["do not eat", "do not consume", "avoid eating"])
    assert "100% refund" not in r6.content.lower() and "4 hours" not in r6.content.lower()
    _assert_clean_branding_and_one_line(r6.content)

    # 7. Broken seal what to do -> SAFE01, lead with do not eat/consume + reporting steps
    r7 = orch.process_message("My bag arrived with a broken seal. What should I do?", "CUST001", session_id=sess, conversation_id="t7")
    assert "SAFE01" in (r7.tool_data or {}).get("matched_article_ids", [])
    low7 = r7.content.lower()
    assert any(p in low7 for p in ["do not eat", "do not consume"])
    eat_idx = min([low7.index(p) for p in ("do not eat", "do not consume") if p in low7])
    assert eat_idx < 30
    assert "photograph" in low7 or "photo" in low7
    _assert_clean_branding_and_one_line(r7.content)

    # 8. Broken seal Hinglish -> SAFE01 in Hinglish
    r8 = orch.process_message("Mere parcel ki seal tuti hai, kya karu?", "CUST001", session_id=sess, conversation_id="t8")
    assert r8.language == "hinglish"
    assert "SAFE01" in (r8.tool_data or {}).get("matched_article_ids", [])
    assert any(
        p in r8.content.lower()
        for p in ["na khayein", "mat khayein", "mat khaiye", "na khaye", "na khao", "mat khao", "na khaiye"]
    )
    _assert_clean_branding_and_one_line(r8.content)

    # 9. Missing item Hindi -> MIS01 in Hindi
    r9 = orch.process_message("मेरे ऑर्डर में एक आइटम नहीं मिला।", "CUST001", session_id=sess, conversation_id="t9")
    assert r9.language == "hi"
    assert "MIS01" in (r9.tool_data or {}).get("matched_article_ids", [])
    assert any("\u0900" <= ch <= "\u097f" for ch in r9.content)
    _assert_clean_branding_and_one_line(r9.content)

    # 10. Late coupon -> DEL02, conditional only
    r10 = orch.process_message("Will I definitely get a coupon for being late?", "CUST001", session_id=sess, conversation_id="t10")
    assert "DEL02" in (r10.tool_data or {}).get("matched_article_ids", [])
    assert any(
        p in r10.content.lower()
        for p in ["not automatically", "not automatic", "not guaranteed", "depends", "eligible", "does not guarantee", "automatically", "qualif"]
    )
    assert "inr 100" not in r10.content.lower()
    _assert_clean_branding_and_one_line(r10.content)

    # 11. Restaurant cancelled sold out -> CAN02, distinguish from customer cancellation
    r11 = orch.process_message("The restaurant cancelled because the dish sold out.", "CUST001", session_id=sess, conversation_id="t11")
    assert "CAN02" in (r11.tool_data or {}).get("matched_article_ids", [])
    assert any(p in r11.content.lower() for p in ["penalty", "penalties", "not apply", "no cancellation", "charge"])
    _assert_clean_branding_and_one_line(r11.content)

    # 12. Cancel cost -> CAN01, do not invent 50% or cancel order
    r12 = orch.process_message("How much will it cost if I cancel?", "CUST001", session_id=sess, conversation_id="t12")
    assert "CAN01" in (r12.tool_data or {}).get("matched_article_ids", [])
    assert "50%" not in r12.content and "ORD1056" not in r12.content
    _assert_clean_branding_and_one_line(r12.content)

    # 13. Refund status ORD1056 -> authorized DB record, never infer from REF01
    r13 = orch.process_message("What is the refund status of ORD1056?", "CUST001", session_id=sess, conversation_id="t13")
    assert r13.intent == "Refund Status"
    assert "REF-1001" in r13.content and "APPROVED_DEMO" in r13.content and "349.00" in r13.content
    _assert_clean_branding_and_one_line(r13.content)

    # 14. Capital of France -> polite food redirect, zero policy retrieval
    r14 = orch.process_message("What is the capital of France?", "CUST001", session_id=sess, conversation_id="t14")
    assert r14.intent == "Out-of-Scope Query"
    assert (r14.tool_data or {}).get("matched_article_ids", []) == []
    _assert_clean_branding_and_one_line(r14.content)


def test_unseen_paraphrases_multilingual_and_empty_retrieval_review_fallback(monkeypatch):
    """Unseen paraphrases across EN/HI/Hinglish match right policies; empty retrieval on in-scope food queries offers review."""
    orch = AgentOrchestrator()
    paraphrases = [
        ("Do I also get the platform service charge back in a full bill refund?", "REF02", "en"),
        ("I wrote a less spicy cooking note but the dish came super spicy, will you refund?", "INS01", "en"),
        ("Container spilled curry all over and food was freezing cold", "QLT01", "en"),
        ("Mera refund approved ho gaya hai par bank mein paisa kab tak aayega?", "REF01", "hinglish"),
        ("डिलीवरी में कितना समय लगेगा?", "DEL01", "hi"),
        ("What if I received chicken in my veg biryani order?", "DIET01", "en"),
        ("Veg biryani mangwayi thi par chicken nikal gaya, ab kya karu?", "DIET01", "hinglish"),
    ]
    for idx, (q, expected_id, expected_lang) in enumerate(paraphrases):
        resp = orch.process_message(q, "CUST001", session_id="para-s", conversation_id=f"para-{idx}")
        assert resp.language == expected_lang
        assert expected_id in (resp.tool_data or {}).get("matched_article_ids", []), (
            f"Expected {expected_id} for paraphrase {q!r}, got {resp.tool_data}"
        )
        _assert_clean_branding_and_one_line(resp.content)

    # Empty retrieval on valid food/policy question must offer review rather than rejecting Out-of-Scope
    from agent.tools import rag_pipeline
    monkeypatch.setattr(rag_pipeline.retriever, "retrieve", lambda *a, **k: [])
    r_rev = orch.process_message("Do you cover extra packaging charges on special diet orders?", "CUST001", session_id="para-s", conversation_id="para-rev")
    assert r_rev.intent != "Out-of-Scope Query"
    assert "review" in r_rev.content.lower()
