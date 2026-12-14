"""
RAG Pipeline for FoodieHelp AI
Orchestrates retrieval from ChromaDB and grounded generation via GeminiService.
"""

from __future__ import annotations

from typing import Dict, Any, List, Optional

from config.settings import settings
from agent.guardrails import Guardrails
from rag.retriever import PolicyRetriever
from rag.prompt_templates import RAG_SYSTEM_PROMPT, RAG_QUERY_PROMPT_TEMPLATE
from services.gemini_service import GeminiService, gemini_service


class RAGPipeline:
    """End-to-end RAG orchestrator for policy questions."""

    def __init__(
        self,
        retriever: Optional[PolicyRetriever] = None,
        llm_service: Optional[GeminiService] = None
    ):
        self.retriever = retriever or PolicyRetriever()
        self.llm_service = llm_service or gemini_service

    def answer_question(
        self,
        question: str,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Executes the 8-step RAG workflow:
        1. Receive question
        2. Embed question (via retriever/Chroma)
        3. Retrieve chunks
        4. Apply similarity threshold
        5. Prepare grounded context
        6. Query Gemini LLM
        7. Extract grounded answer
        8. Return answer with source document citations
        """
        # Step 2-4: Retrieve relevant chunks with thresholding
        chunks = self.retriever.retrieve(
            query=question,
            top_k=top_k,
            similarity_threshold=similarity_threshold
        )

        # Prepare source references for UI display & audit
        sources = [
            {
                "source": c["metadata"].get("source", "Policy Doc"),
                "page": c["metadata"].get("page", 1),
                "similarity": c.get("similarity", 0.0),
                "excerpt": c["text"][:160] + "..." if len(c["text"]) > 160 else c["text"],
                "full_text": c["text"],
                "chunk_id": c.get("chunk_id", "")
            }
            for c in chunks
        ]

        # Step 5: Check if relevant context was found
        if not chunks:
            return {
                "answer": (
                    "I checked our policy guidelines, but I don't see specific details covering that situation — "
                    "please share your Order ID or ask to speak with a support supervisor."
                ),
                "sources": [],
                "context_used": "",
                "retrieved_count": 0,
                "grounded": False,
                "offline_fallback": False
            }

        context = self.retriever.format_context(chunks)

        # Step 6: Generate grounded natural language answer via Gemini
        prompt = RAG_QUERY_PROMPT_TEMPLATE.format(context=context, question=question)

        if self.llm_service.is_available():
            llm_result = self.llm_service.generate_response(
                prompt=prompt,
                system_instruction=RAG_SYSTEM_PROMPT,
                temperature=settings.GEMINI_TEMPERATURE
            )

            if llm_result["success"]:
                return {
                    "answer": Guardrails.enforce_one_line(llm_result["content"]),
                    "sources": sources,
                    "context_used": context,
                    "retrieved_count": len(chunks),
                    "grounded": True,
                    "offline_fallback": False
                }

        # Offline / Fallback mode: synthesize concise 1-line grounded response
        natural_summary = self._synthesize_natural_offline_answer(question=question, chunks=chunks)

        return {
            "answer": Guardrails.enforce_one_line(natural_summary),
            "sources": sources,
            "context_used": context,
            "retrieved_count": len(chunks),
            "grounded": True,
            "offline_fallback": True
        }

    def _synthesize_natural_offline_answer(self, question: str, chunks: List[Dict[str, Any]]) -> str:
        """
        Synthesize a concise 1-line grounded customer support response
        from retrieved policy context without mentioning files, rule codes, or internal IDs.
        """
        q_lower = question.lower()

        # Cancellation inquiries
        if any(w in q_lower for w in ["cancel", "cancellation"]):
            return (
                "Orders in the **Placed** stage qualify for a **100% full refund** and **Preparing** orders qualify for a **50% partial refund**, "
                "while orders already Out for Delivery or Delivered cannot be cancelled."
            )

        # General Refund Policy
        if any(w in q_lower for w in ["refund policy", "refund rules", "refund criteria", "refunds", "refund"]):
            return (
                "Approved refunds cover missing/wrong items (100% within 24h), dietary violations or broken seals (100% full order), "
                "and pre-delivery cancellations (100% Placed / 50% Preparing) within 3 to 5 business days."
            )

        # Missing items
        if any(w in q_lower for w in ["missing item", "missing food", "item was missing", "missing"]):
            return (
                "Missing items reported within **24 hours** of delivery qualify for a **100% refund** (including taxes) in 3 to 5 business days — "
                "share your **Order ID** and item name to check eligibility."
            )

        # Wrong food / Dietary violation
        if any(w in q_lower for w in ["wrong item", "wrong food", "incorrect dish", "incorrect item", "dietary", "non-veg", "veg"]):
            return (
                "Incorrect items reported within 24 hours receive a **100% item refund or replacement**, while dietary violations receive an "
                "**immediate 100% full order refund** — share your **Order ID** to proceed."
            )

        # Packaging / Tamper seal / Food safety
        if any(w in q_lower for w in ["tamper", "seal", "packaging", "hygiene", "damage", "spill", "safety"]):
            return (
                "If your delivery arrives with a broken tamper seal or damaged packaging, please do not consume the food — "
                "share your **Order ID** for an **immediate 100% full refund or free re-delivery**."
            )

        # Delivery delays & compensation
        if any(w in q_lower for w in ["late", "delay", "time", "how long", "weather", "traffic"]):
            return (
                "Orders delayed past the estimated window may qualify for delay compensation or fee credits, while severe weather adjusts estimates "
                "for rider safety — share your **Order ID** for live tracking."
            )

        # Duplicate payments / Billing issues
        if any(w in q_lower for w in ["duplicate", "debited twice", "payment", "charged twice"]):
            return (
                "Duplicate payment deductions or failed-order charges receive an **automatic 100% refund** within **3 to 5 business days** — "
                "share your **Order ID** if you want us to verify it."
            )

        # General synthesis from retrieved chunks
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


# Global singleton instance
rag_pipeline = RAGPipeline()

