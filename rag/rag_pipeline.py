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


ARTICLE_LOCALIZATIONS: Dict[str, Dict[str, str]] = {
    "DEL01": {
        "en": "Delivery time varies by order and quoted times are estimates — check the estimate shown for your order, or share your FoodieHelp Order ID if you'd like me to check its current status.",
        "hi": "डिलीवरी समय हर ऑर्डर के अनुसार बदलता है और दिखाया गया समय केवल अनुमान है — अपने ऑर्डर का अनुमानित समय देखें, या स्थिति जांचने के लिए FoodieHelp Order ID साझा करें।",
        "hinglish": "Delivery time har order ke hisaab se alag hota hai aur dikhaya gaya time ek estimate hota hai — apne order ka estimate check karein ya status dekhne ke liye apna FoodieHelp Order ID share karein.",
    },
    "DEL02": {
        "en": "A late delivery does not automatically qualify for compensation — whether a delay coupon applies depends on whether your order included an eligible on-time offer and met its conditions, so share your Order ID for a review.",
        "hi": "डिलीवरी में देरी होने पर मुआवज़ा या कूपन अपने-आप नहीं मिलता — यह इस बात पर निर्भर करता है कि आपके ऑर्डर में पात्र ऑन-टाइम ऑफ़र शामिल था और उसकी शर्तें पूरी हुईं या नहीं; समीक्षा के लिए Order ID साझा करें।",
        "hinglish": "Late delivery par compensation ya coupon automatically nahi milta — yeh depend karta hai ki aapke order mein eligible on-time offer tha aur conditions poori hui thi ya nahi; review ke liye Order ID share karein.",
    },
    "CAN01": {
        "en": "Cancellation charges may apply depending on your order — check the fee amount shown before confirming, or share your Order ID and ask support to confirm any charge first.",
        "hi": "रद्दीकरण शुल्क लागू हो सकता है — कन्फ़र्म करने से पहले दिखने वाला शुल्क जांचें, और यदि कोई अनुमान उपलब्ध न हो तो पहले सपोर्ट से इसकी पुष्टि करें या Order ID साझा करें।",
        "hinglish": "Cancellation charges lag sakte hain — confirm karne se pehle dikhaya gaya amount check karein, aur agar fee estimate available nahi hai toh pehle support se confirm karein ya Order ID share karein.",
    },
    "CAN02": {
        "en": "If the restaurant, delivery partner, or platform caused the cancellation (such as an item selling out), customer cancellation penalties do not apply — share your Order ID so we can check your order and eligible refund record.",
        "hi": "यदि रेस्तरां, डिलीवरी पार्टनर या प्लेटफ़ॉर्म के कारण ऑर्डर रद्द हुआ है (जैसे डिश उपलब्ध न होना), तो ग्राहक पर कोई कैंसिलेशन शुल्क नहीं लगता — पात्र रिफंड रिकॉर्ड जांचने के लिए Order ID साझा करें।",
        "hinglish": "Agar restaurant, delivery partner ya platform ki wajah se cancellation hua hai (jaise item sold out hona), toh customer cancellation penalty nahi lagti — refund record check karne ke liye apna Order ID share karein.",
    },
    "REF01": {
        "en": "Approved refunds normally follow your original payment method unless issued as credits, and bank posting time varies by bank — share your Order ID if you'd like me to check the recorded refund status and reference.",
        "hi": "रिफंड सामान्यतः आपके भुगतान माध्यम के अनुसार आता है (जब तक क्रेडिट न दिया गया हो) और बैंक पोस्टिंग में समय बैंक पर निर्भर करता है — रिकॉर्ड जांचने के लिए अपना Order ID साझा करें।",
        "hinglish": "Approved refund aam taur par payment route se wapas aata hai (unless credits mile hon) aur bank posting bank par depend karti hai — refund record check karne ke liye Order ID share karein.",
    },
    "REF02": {
        "en": "A refund or replacement requires review, and platform service charges may be treated separately except in qualifying service-side cancellations — check the approved breakdown before assuming a full bill return.",
        "hi": "रिफंड या रिप्लेसमेंट समीक्षा पर निर्भर करता है और प्लेटफ़ॉर्म शुल्क को अलग माना जा सकता है — पूरे बिल की वापसी मानने से पहले स्वीकृत विवरण जांचें।",
        "hinglish": "Refund ya replacement review par depend karta hai aur platform fees alag treat ho sakti hain — full bill return maanne se pehle approved breakdown check karein.",
    },
    "MIS01": {
        "en": "Elapsed time alone does not confirm or deny a refund — please report the missing item promptly with your Order ID, missing item name, and quantity (plus your receipt or a photo if available) so support can review your order.",
        "hi": "केवल बीता हुआ समय रिफंड की पुष्टि या अस्वीकृति तय नहीं करता — कृपया गायब आइटम की रिपोर्ट जल्द से जल्द अपने Order ID, आइटम के नाम, मात्रा और उपलब्ध रसीद या फ़ोटो के साथ करें ताकि सपोर्ट ऑर्डर की समीक्षा कर सके।",
        "hinglish": "Sirf elapsed time se refund confirm ya deny nahi hota — kripya missing item ko jald report karein aur apna Order ID, missing item ka naam, quantity aur receipt ya photo share karein taaki support aapke order ka review kar sake.",
    },
    "QLT01": {
        "en": "For a wrong dish, leaking container, spillage, or poor food quality, please share your Order ID, what you expected versus what arrived, and clear photos of the items, packaging, and receipt for verification.",
        "hi": "गलत डिश, रिसाव या खराब गुणवत्ता के लिए कृपया अपना Order ID, अपेक्षित बनाम प्राप्त आइटम और पैकेजिंग व रसीद की स्पष्ट फ़ोटो साझा करें ताकि समीक्षा हो सके।",
        "hinglish": "Galat dish, leakage ya poor food quality ke liye apna Order ID, kya expected tha vs kya aaya, aur items, packaging aur receipt ki clear photos verification ke liye share karein.",
    },
    "SAFE01": {
        "en": "Do not eat the food if the tamper seal is broken or you suspect tampering — keep it separate, photograph the package and label if safe, and report it promptly with your Order ID so support can review the case.",
        "hi": "यदि सील टूटी हुई है या छेड़छाड़ का संदेह है, तो खाना बिल्कुल न खाएं — पैकेट को अलग रखें, सुरक्षित होने पर पैकेज और लेबल की फ़ोटो लें, और समीक्षा के लिए तुरंत अपने Order ID के साथ रिपोर्ट करें।",
        "hinglish": "Agar parcel ki seal tuti hai ya tampering ka shak hai, toh khana bilkul na khayein — packet alag rakhein, safe ho toh package aur label ki photo lein, aur review ke liye turant Order ID ke saath report karein.",
    },
    "DIET01": {
        "en": "Avoid eating any item that may conflict with your dietary needs, keep the label and receipt, and share your Order ID plus what was ordered versus received for priority review — a refund or complaint is confirmed only once recorded.",
        "hi": "अपनी आहार आवश्यकता से टकराने वाला आइटम न खाएं, लेबल और रसीद रखें, और प्राथमिकता समीक्षा के लिए Order ID व ऑर्डर बनाम प्राप्त विवरण साझा करें — शिकायत या रिफंड सिस्टम में दर्ज होने पर ही पक्का होता है।",
        "hinglish": "Apni dietary requirement se conflict karne wala item na khayein, label aur receipt sambhal kar rakhein, aur priority review ke liye Order ID aur ordered vs received share karein — refund ya complaint record hone par hi confirm hota hai.",
    },
    "INS01": {
        "en": "A missed special preparation or cooking preference alone does not guarantee a refund — if the dish itself is wrong or there is a dietary concern, please describe that separately with your Order ID for review.",
        "hi": "केवल विशेष कुकिंग निर्देश पूरा न होने पर रिफंड की गारंटी नहीं होती — यदि डिश ही गलत है या आहार संबंधी चिंता है, तो कृपया समीक्षा के लिए अलग से Order ID के साथ बताएं।",
        "hinglish": "Sirf cooking instruction miss hone par refund guarantee nahi hota — agar dish hi galat hai ya dietary concern hai, toh review ke liye Order ID ke saath alag se batayein.",
    },
    "HELP01": {
        "en": "Share an existing Ticket ID to check its recorded status, or describe your issue with the affected Order ID to open a review — a ticket is confirmed only when a reference is returned.",
        "hi": "दर्ज स्थिति जांचने के लिए अपना मौजूदा Ticket ID साझा करें, या नई समस्या व संबंधित Order ID बताएं — टिकट तभी कन्फ़र्म होता है जब रेफ़रेंस नंबर मिले।",
        "hinglish": "Recorded status check karne ke liye existing Ticket ID share karein, ya nayi problem aur Order ID batayein — ticket tabhi confirm hota hai jab reference number mile.",
    },
}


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

        sources = []
        matched_articles = []
        for c in chunks:
            meta = c.get("metadata", {}) or {}
            src_entry = {
                "source": meta.get("source", "Policy Doc"),
                "page": meta.get("page", 1),
                "similarity": c.get("similarity", 0.0),
                "excerpt": c["text"][:160] + "..." if len(c["text"]) > 160 else c["text"],
                "full_text": c["text"],
                "chunk_id": c.get("chunk_id", ""),
            }
            if meta.get("article_id"):
                art_meta = {
                    "article_id": meta["article_id"],
                    "source_id": meta.get("source_id", "D"),
                    "section": meta.get("section", ""),
                    "related": meta.get("related", ""),
                    "title": meta.get("title", ""),
                    "similarity": c.get("similarity", 0.0),
                }
                src_entry.update(art_meta)
                matched_articles.append(art_meta)
            sources.append(src_entry)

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
                "matched_articles": [],
                "context_used": "",
                "retrieved_count": 0,
                "grounded": False,
                "offline_fallback": False,
                "fallback_reason": "empty_retrieval",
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
                llm_result = {"success": False, "error": "exception"}

            if llm_result.get("success"):
                candidate = Guardrails.enforce_one_line(llm_result["content"])
                # Policy Q&A never executes DB mutations, so ensure LLM didn't fabricate action claims
                consistency = validate_response_consistency(candidate, verified_order=None, verified_actions=set(), lang=lang)
                answer_text = consistency["sanitized_text"] if not consistency["valid"] else candidate
                # Enforce customer language preference if the LLM drifted to plain English
                lang_ok = True
                if lang == "hi" and not any("\u0900" <= ch <= "\u097f" for ch in answer_text):
                    lang_ok = False
                elif lang == "hinglish" and language_service.detect_language(answer_text) == "en":
                    lang_ok = False
                if not lang_ok:
                    answer_text = self._synthesize_natural_offline_answer(
                        question=retrieval_q,
                        chunks=chunks,
                        category_hint=category_hint,
                        lang=lang,
                    )
                return {
                    "answer": Guardrails.enforce_one_line(answer_text),
                    "sources": sources,
                    "matched_articles": matched_articles,
                    "context_used": context,
                    "retrieved_count": len(chunks),
                    "grounded": True,
                    "offline_fallback": False,
                    "fallback_reason": "none",
                }
            fallback_reason = llm_result.get("error_category") or "ai_error"
            if fallback_reason == "ai_error":
                err_low = str(llm_result.get("error", "error")).lower()
                if "429" in err_low or "quota" in err_low or "exhausted" in err_low:
                    fallback_reason = "ai_quota_exceeded_429"
                elif "timeout" in err_low or "deadline" in err_low or "504" in err_low:
                    fallback_reason = "ai_timeout"
                elif "401" in err_low or "403" in err_low or "invalid" in err_low:
                    fallback_reason = "ai_auth_error"
        else:
            fallback_reason = "ai_not_configured"

        natural_summary = self._synthesize_natural_offline_answer(
            question=retrieval_q,
            chunks=chunks,
            category_hint=category_hint,
            lang=lang,
        )

        return {
            "answer": Guardrails.enforce_one_line(natural_summary),
            "sources": sources,
            "matched_articles": matched_articles,
            "context_used": context,
            "retrieved_count": len(chunks),
            "grounded": True,
            "offline_fallback": True,
            "fallback_reason": fallback_reason,
        }

    def _synthesize_natural_offline_answer(
        self,
        question: str,
        chunks: List[Dict[str, Any]],
        category_hint: Optional[str] = None,
        lang: str = "en",
    ) -> str:
        """Deterministic concise 1-line fallback strictly grounded in retrieved article/policy chunks."""
        from services.memory_service import memory_service
        elapsed_hours = memory_service.extract_elapsed_hours(question)

        # 1. Canonical article-driven synthesis (authoritative JSON KB)
        for chunk in chunks:
            meta = chunk.get("metadata") or {}
            art_id = meta.get("article_id")
            if art_id and art_id in ARTICLE_LOCALIZATIONS:
                loc = ARTICLE_LOCALIZATIONS[art_id]
                text = loc.get(lang) or loc["en"]
                if art_id == "MIS01" and elapsed_hours is not None and lang == "en":
                    return (
                        f"Even after **{elapsed_hours:.0f} hours**, elapsed time alone does not confirm or deny a refund — "
                        "please report the missing item promptly with your Order ID, missing item name, and quantity (plus your receipt or a photo if available) so support can review your order."
                    )
                return text
            canonical_ans = meta.get("canonical_answer")
            if canonical_ans:
                return Guardrails.enforce_one_line(canonical_ans)

        # 2. Non-article chunk fallback (e.g., rider_safety_and_delivery_terms.pdf or synthetic test fixtures)
        q_lower = f"{question} {category_hint or ''}".lower()
        if any(w in q_lower for w in ["cancel", "cancellation"]) and any(
            "cancellation_policy.txt" in (c.get("metadata") or {}).get("source", "") for c in chunks
        ):
            return language_service.localize_template(
                "Cancellation charges or eligibility depend on your order stage — please check the fee shown before confirming, or share your Order ID to review it.",
                "ऑर्डर रद्द करने की पात्रता और शुल्क ऑर्डर स्थिति पर निर्भर करते हैं — जांच के लिए Order ID साझा करें।",
                "Cancellation eligibility aur charges order stage par depend karte hain — confirm karne se pehle fee check karein ya Order ID batayein.",
                lang,
            )

        clean_snippets = []
        for c in chunks[:2]:
            text = c.get("text", "")
            lines = []
            for ln in text.split("\n"):
                l_str = ln.strip()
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

        return language_service.localize_template(
            "Please share your Order ID and issue details so FoodieHelp support can review your request.",
            "कृपया अपना Order ID और समस्या का विवरण साझा करें ताकि FoodieHelp सपोर्ट समीक्षा कर सके।",
            "Kripya apna Order ID aur issue details share karein taaki FoodieHelp support aapka case review kar sake.",
            lang,
        )


rag_pipeline = RAGPipeline()
