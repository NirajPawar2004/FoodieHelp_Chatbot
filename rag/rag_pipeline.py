"""
RAG Pipeline for FoodieHelp AI
Orchestrates context-aware retrieval, category metadata boosting, multilingual grounded
generation via GeminiService, and strict safety/no-hallucination fallbacks.
"""

from __future__ import annotations

from typing import Dict, Any, List, Optional

from config.settings import settings
from agent.guardrails import Guardrails
from rag.retriever import PolicyRetriever
from rag.prompt_templates import RAG_SYSTEM_PROMPT, RAG_QUERY_PROMPT_TEMPLATE
from services.gemini_service import GeminiService, gemini_service
from services.language_service import language_service
from services.order_state_service import validate_response_consistency


class RAGPipeline:
    """End-to-end RAG orchestrator for policy questions."""

    def __init__(
        self,
        retriever: Optional[PolicyRetriever] = None,
        llm_service: Optional[GeminiService] = None,
    ):
        self.retriever = retriever or PolicyRetriever()
        self.llm_service = llm_service or gemini_service

    def answer_question(
        self,
        question: str,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
        category_hint: Optional[str] = None,
        lang: str = "en",
        search_query: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute context-aware RAG workflow grounded strictly in policy documents."""
        retrieval_q = search_query or question
        chunks = self.retriever.retrieve(
            query=retrieval_q,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            category_hint=category_hint,
        )

        sources = [
            {
                "source": c["metadata"].get("source", "Policy Doc"),
                "page": c["metadata"].get("page", 1),
                "similarity": c.get("similarity", 0.0),
                "excerpt": c["text"][:160] + "..." if len(c["text"]) > 160 else c["text"],
                "full_text": c["text"],
                "chunk_id": c.get("chunk_id", ""),
            }
            for c in chunks
        ]

        if not chunks:
            no_ctx = language_service.localize_template(
                "I checked our policy guidelines, but I don't see specific details covering that situation — please share your Order ID or ask to speak with a support supervisor.",
                "मैंने नीति दिशानिर्देश देखे, लेकिन इस स्थिति के लिए सटीक जानकारी नहीं मिली — कृपया अपना ऑर्डर आईडी साझा करें या सपोर्ट सुपरवाइजर से बात करने के लिए कहें।",
                "Maine policy guidelines check kiye par is situation ki exact details nahi mili — apna Order ID batayein ya support supervisor se connect karne ko kahein.",
                lang,
            )
            return {
                "answer": no_ctx,
                "sources": [],
                "context_used": "",
                "retrieved_count": 0,
                "grounded": False,
                "offline_fallback": False,
            }

        context = self.retriever.format_context(chunks)

        prompt = RAG_QUERY_PROMPT_TEMPLATE.format(
            context=context,
            category_hint=category_hint or "General food delivery policy",
            language_instruction=language_service.language_instruction(lang),
            question=question,
        )

        if self.llm_service.is_available():
            try:
                llm_result = self.llm_service.generate_response(
                    prompt=prompt,
                    system_instruction=RAG_SYSTEM_PROMPT,
                    temperature=settings.GEMINI_TEMPERATURE,
                )
            except Exception:
                llm_result = {"success": False}

            if llm_result.get("success"):
                candidate = Guardrails.enforce_one_line(llm_result["content"])
                # Policy Q&A never executes DB mutations, so ensure LLM didn't fabricate action claims
                consistency = validate_response_consistency(candidate, verified_order=None, verified_actions=set(), lang=lang)
                answer_text = consistency["sanitized_text"] if not consistency["valid"] else candidate
                return {
                    "answer": Guardrails.enforce_one_line(answer_text),
                    "sources": sources,
                    "context_used": context,
                    "retrieved_count": len(chunks),
                    "grounded": True,
                    "offline_fallback": False,
                }

        natural_summary = self._synthesize_natural_offline_answer(
            question=retrieval_q,
            chunks=chunks,
            category_hint=category_hint,
            lang=lang,
        )

        return {
            "answer": Guardrails.enforce_one_line(natural_summary),
            "sources": sources,
            "context_used": context,
            "retrieved_count": len(chunks),
            "grounded": True,
            "offline_fallback": True,
        }

    def _synthesize_natural_offline_answer(
        self,
        question: str,
        chunks: List[Dict[str, Any]],
        category_hint: Optional[str] = None,
        lang: str = "en",
    ) -> str:
        """Deterministic concise 1-line fallback strictly grounded in verified policy text."""
        from services.memory_service import memory_service
        q_lower = f"{question} {category_hint or ''}".lower()
        elapsed_hours = memory_service.extract_elapsed_hours(question)

        if any(w in q_lower for w in ["cancel", "cancellation"]):
            return language_service.localize_template(
                "Orders in the **Placed** stage qualify for a **100% full refund** and **Preparing** orders qualify for a **50% partial refund**, while orders Out for Delivery or Delivered cannot be cancelled.",
                "**Placed** स्थिति वाले ऑर्डर रद्द करने पर **100% रिफंड** और **Preparing** स्थिति पर **50% रिफंड** मिलता है, जबकि डिलीवरी के लिए निकलने के बाद ऑर्डर रद्द नहीं हो सकता।",
                "**Placed** stage par cancel karne par **100% refund** aur **Preparing** par **50% refund** milta hai, par Out for Delivery ke baad cancel nahi ho sakta.",
                lang,
            )

        if any(w in q_lower for w in ["missing_item", "missing item", "missing food", "item was missing", "missing"]):
            if elapsed_hours is not None and elapsed_hours > 24.0:
                return language_service.localize_template(
                    f"At **{elapsed_hours:.1f} hours**, a **missing item** claim exceeds our **24-hour** post-delivery reporting window and is not eligible for an automatic refund — share your **Order ID** if you need supervisor review.",
                    f"**{elapsed_hours:.1f} घंटे** के बाद गायब आइटम की रिपोर्ट हमारी **24 घंटे** की सीमा से अधिक है, इसलिए यह स्वतः रिफंड के लिए पात्र नहीं है — समीक्षा के लिए अपना **Order ID** दें।",
                    f"**{elapsed_hours:.1f} hours** ke baad missing item claim hamari **24-hour** limit se zyada hai, isliye auto-refund eligible nahi hai — review ke liye **Order ID** share karein.",
                    lang,
                )
            return language_service.localize_template(
                "Missing items reported within **24 hours** of delivery qualify for a **100% refund** (including taxes) in 3 to 5 business days — share your **Order ID** and item name to check eligibility.",
                "डिलीवरी के **24 घंटे** के भीतर रिपोर्ट किए गए गायब आइटम पर **100% रिफंड** मिलता है — पात्रता जांचने के लिए अपना **Order ID** साझा करें।",
                "Delivery ke **24 hours** ke andar report kiye gaye missing item par **100% refund** milta hai — eligibility check karne ke liye apna **Order ID** batayein.",
                lang,
            )

        if any(w in q_lower for w in ["dietary_violation", "wrong_item", "wrong item", "wrong food", "incorrect", "dietary", "non-veg", "veg"]):
            if elapsed_hours is not None and elapsed_hours > 24.0 and "dietary" not in q_lower:
                return language_service.localize_template(
                    f"At **{elapsed_hours:.1f} hours**, a **wrong item** claim exceeds our **24-hour** reporting window and cannot be auto-refunded.",
                    f"**{elapsed_hours:.1f} घंटे** के बाद गलत आइटम रिपोर्ट **24 घंटे** की समय-सीमा से अधिक है।",
                    f"**{elapsed_hours:.1f} hours** ke baad wrong item report **24-hour** window se zyada hai.",
                    lang,
                )
            return language_service.localize_template(
                "Incorrect items reported within 24 hours qualify for a **100% item refund or replacement**, while dietary violations qualify for a **100% full order refund** after sharing your **Order ID**.",
                "24 घंटे में रिपोर्ट किए गए गलत आइटम पर **100% आइटम रिफंड** और आहार उल्लंघन (non-veg/veg) पर **100% पूरा रिफंड** मिलता है — जांच के लिए **Order ID** दें।",
                "24 hours mein wrong item par **100% item refund** aur dietary violation (veg ki jagah non-veg) par **100% full order refund** milta hai — **Order ID** share karein.",
                lang,
            )

        if any(w in q_lower for w in ["tamper", "seal", "packaging", "hygiene", "damage", "spill", "safety", "food_safety", "damaged_food"]):
            if elapsed_hours is not None and elapsed_hours > 4.0:
                return language_service.localize_template(
                    f"Food safety, tamper-seal, and damaged packaging complaints must be reported within **4 hours** of delivery ({elapsed_hours:.1f}h exceeds the auto-refund window) — share your **Order ID** to open a review.",
                    f"सुरक्षा, सील या पैकेजिंग की शिकायत डिलीवरी के **4 घंटे** के भीतर करनी होती है ({elapsed_hours:.1f}h सीमा से अधिक है) — समीक्षा के लिए **Order ID** दें।",
                    f"Food safety, tamper seal ya damaged packaging complaint delivery ke **4 hours** mein karni hoti hai ({elapsed_hours:.1f}h se zyada par **Order ID** share karein).",
                    lang,
                )
            return language_service.localize_template(
                "If your order arrives with a broken tamper seal or damaged packaging, do not consume it and share your **Order ID** within **4 hours** for safety audit and a **100% refund or replacement**.",
                "यदि सील टूटी हुई हो या पैकेजिंग खराब हो, तो भोजन न करें और सुरक्षा जांच तथा **100% रिफंड** के लिए **4 घंटे** में अपना **Order ID** साझा करें।",
                "Agar tamper seal toota ho ya packaging damaged ho toh khana na khayein aur **4 hours** mein **Order ID** share karein.",
                lang,
            )

        if any(w in q_lower for w in ["food_quality", "quality", "stale", "spoiled"]):
            if elapsed_hours is not None and elapsed_hours > 4.0:
                return language_service.localize_template(
                    f"At **{elapsed_hours:.1f} hours**, spoiled or poor-quality food claims exceed our **4-hour** reporting window and are ineligible for an automatic refund.",
                    f"**{elapsed_hours:.1f} घंटे** के बाद खराब खाने की रिपोर्ट हमारी **4 घंटे** की सीमा से अधिक है।",
                    f"**{elapsed_hours:.1f} hours** ke baad spoiled food report **4-hour** limit se zyada hai.",
                    lang,
                )
            return language_service.localize_template(
                "Spoiled, stale, or poor-quality food must be reported within **4 hours** of delivery — share your **Order ID** and details to check eligibility.",
                "खराब या बासी खाने की शिकायत डिलीवरी के **4 घंटे** के भीतर करनी होती है — जांच के लिए अपना **Order ID** साझा करें।",
                "Kharab ya baasi khane ki complaint delivery ke **4 hours** ke andar karni hoti hai — check karne ke liye apna **Order ID** batayein.",
                lang,
            )

        if any(w in q_lower for w in ["delivery policy", "delivery rules", "delivery window", "delivery_policy", "late", "delay", "time", "how long", "weather", "traffic", "late_delivery"]):
            return language_service.localize_template(
                "Standard deliveries arrive within **25–45 minutes** (7 km radius, +15–20 mins in peak/weather); delays over 30 minutes past max EDT qualify for an **INR 100 or 10% late coupon** (weather exempt).",
                "सामान्य डिलीवरी **25–45 मिनट** (7 किमी दायरा; पीक/मौसम में +15–20 मिनट) में होती है; अधिकतम समय से 30+ मिनट देरी पर **INR 100 या 10% कूपन** मिलता है।",
                "Standard delivery **25–45 minutes** (7 km radius; peak/weather mein +15–20 mins) mein hoti hai; 30+ mins delay par **INR 100 ya 10% coupon** milta hai.",
                lang,
            )

        if any(w in q_lower for w in ["duplicate", "debited twice", "payment", "charged twice", "payment_issue"]):
            return language_service.localize_template(
                "Duplicate or failed payment deductions are eligible for a **100% reversal** within **3 to 5 business days** (24-48h for UPI, instant for Wallet) — share your **Order ID** to verify.",
                "दो बार कटे या असफल भुगतान पर **100% रिफंड** मिलता है (UPI 24-48 घंटे, कार्ड 3-5 कार्यदिवस) — सत्यापन के लिए **Order ID** दें।",
                "Duplicate payment deduction par **100% refund** milta hai (UPI 24-48 hours, Card 3-5 days) — check karne ke liye **Order ID** batayein.",
                lang,
            )

        if any(w in q_lower for w in ["refund policy", "refund rules", "refund criteria", "refunds", "refund"]):
            return language_service.localize_template(
                "Refunds cover missing/wrong items reported within **24 hours**, quality issues within **4 hours**, and pre-delivery cancellations (100% Placed / 50% Preparing) — share an **Order ID** to check eligibility.",
                "मिसिंग/गलत आइटम **24 घंटे** में, गुणवत्ता समस्या **4 घंटे** में और प्री-डिलीवरी रद्दीकरण पर रिफंड मिलता है — जांच के लिए **Order ID** दें।",
                "Missing/wrong items **24 hours** mein, quality issues **4 hours** mein aur cancellation par refund policy lagu hoti hai — eligibility ke liye **Order ID** dein.",
                lang,
            )

        clean_snippets = []
        for c in chunks[:2]:
            text = c.get("text", "")
            lines = []
            for l in text.split("\n"):
                l_str = l.strip()
                if not l_str or l_str.startswith("#"):
                    continue
                if any(hdr in l_str for hdr in ["Document ID:", "Effective Date:", "Version:", "POL-"]):
                    continue
                if any(hdr in l_str.lower() for hdr in ["table of contents", "confidential", "internal only"]):
                    continue
                lines.append(l_str)
            if lines:
                clean_snippets.append(" ".join(lines))

        if clean_snippets:
            return Guardrails.enforce_one_line(" ".join(clean_snippets))

        return (
            "I checked our policy guidelines, but I don't see specific details for that inquiry — "
            "please share your Order ID or ask to connect with a support supervisor."
        )


rag_pipeline = RAGPipeline()
