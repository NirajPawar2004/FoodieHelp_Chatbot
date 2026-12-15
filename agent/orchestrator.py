"""
Agent Orchestrator for FoodieHelp AI
Implements the complete multi-turn pipeline:
Input Validation -> Language Detection -> Context Retrieval -> Intent Classification ->
Entity Extraction -> Business Rule Validation -> DB/Policy Retrieval -> Response Generation ->
Consistency Validation -> Final 1-Line Customer Response & Cards.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import uuid
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field

routing_logger = logging.getLogger("foodiehelp.routing")

from agent.guardrails import Guardrails
from agent.tools import (
    tool_get_order_status,
    tool_get_multiple_orders,
    tool_get_customer_orders,
    tool_get_order_details,
    tool_check_refund_eligibility,
    tool_submit_refund_request,
    tool_get_customer_refunds,
    tool_cancel_order,
    tool_create_ticket,
    tool_get_ticket_status,
    tool_list_customer_tickets,
    tool_reopen_ticket,
    tool_escalate_to_human,
    tool_search_policies,
)
from database.db import get_order_for_customer, get_refunds_by_order
from database.models import ConversationMemory, Order
from services.gemini_service import gemini_service
from services.language_service import language_service
from services.memory_service import memory_service
from services.semantic_nlu import semantic_nlu, SemanticFrame
from services.order_service import ORDER_NOT_IN_ACCOUNT_MSG
from services.order_state_service import (
    build_order_view,
    normalize_order_status,
    validate_response_consistency,
)
from services.refund_service import refund_service
from services.ticket_service import TICKET_NOT_IN_ACCOUNT_MSG


@dataclass
class AgentResponse:
    """Structured response returned by the orchestrator to API, UI cards, and CLI."""
    content: str
    action_taken: str
    tool_used: Optional[str] = None
    tool_data: Optional[Dict[str, Any]] = None
    sources: List[Dict[str, Any]] = field(default_factory=list)
    pending_confirmation: Optional[Dict[str, Any]] = None
    suggested_replies: List[str] = field(default_factory=list)
    cards: List[Dict[str, Any]] = field(default_factory=list)
    intent: str = "Unknown Intent"
    language: str = "en"
    workflow_step: Optional[str] = None
    selected_order_id: Optional[str] = None
    selected_ticket_id: Optional[str] = None


class AgentOrchestrator:
    """Context-aware decision-maker, tool caller, and safety validator for FoodieHelp AI."""

    def __init__(self):
        self.guardrails = Guardrails()

    @staticmethod
    def reset_conversation(session_id: str, conversation_id: str, customer_id: str) -> bool:
        """Clear server-side context when starting a New Conversation."""
        return memory_service.reset_conversation(session_id, conversation_id, customer_id)

    def process_message(
        self,
        user_message: str,
        customer_id: str,
        session_state: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
    ) -> AgentResponse:
        """Main pipeline entry point for processing customer input."""
        clean_msg = self.guardrails.sanitize_text(user_message)
        detected_lang = language_service.detect_language(clean_msg)
        s_id = session_id or (session_state or {}).get("session_id") or f"session-{customer_id}"
        c_id = conversation_id or (session_state or {}).get("conversation_id") or f"conv-{customer_id}"

        try:
            # Load structured server-side session memory (isolated per session + conversation + customer)
            memory: ConversationMemory = memory_service.load_or_create(s_id, c_id, customer_id)
            lang = detected_lang if (detected_lang != "en" or not memory.language_preference) else memory.language_preference
            # If explicit English greeting/question with clear English markers, use English
            if detected_lang == "en" and len(clean_msg.split()) >= 3 and not memory_service.is_time_followup(clean_msg):
                lang = "en"
            memory.language_preference = lang

            # Sync client-supplied pending_confirmation if session memory has none
            if not memory.pending_confirmation and session_state and session_state.get("pending_confirmation"):
                memory.pending_confirmation = session_state.get("pending_confirmation")

            return self._run_pipeline(
                clean_msg=clean_msg,
                customer_id=customer_id,
                memory=memory,
                lang=lang,
            )
        except sqlite3.Error:
            err_msg = language_service.localize_template(
                "Our order database is temporarily unreachable right now — I can still explain general delivery, refund, or food safety policies, or you can retry in a moment.",
                "हमारा ऑर्डर डेटाबेस अभी अस्थायी रूप से अनुपलब्ध है — आप सामान्य नीति के बारे में पूछ सकते हैं या कुछ क्षण बाद पुनः प्रयास करें।",
                "Hamara order database abhi temporarily unreachable hai — aap general policies pooch sakte hain ya thodi der baad retry karein.",
                detected_lang,
            )
            return AgentResponse(
                content=self.guardrails.enforce_one_line(err_msg),
                action_taken="Database Unavailable Fallback",
                tool_data={
                    "intent": "System Error",
                    "semantic_intent": "DATABASE_UNAVAILABLE",
                    "matched_article_ids": [],
                    "retrieval_scores": [],
                    "fallback_reason": "database_failure",
                },
                sources=[],
                intent="System Error",
                language=detected_lang,
                suggested_replies=["What is your refund policy?", "What is your delivery policy?"],
            )

    def _run_pipeline(
        self,
        clean_msg: str,
        customer_id: str,
        memory: ConversationMemory,
        lang: str,
    ) -> AgentResponse:
        # Step 1: Empty input validation
        if not clean_msg:
            return AgentResponse(
                content=language_service.localize_template(
                    "Please type a food, order, refund, cancellation, or support question to get started.",
                    "कृपया अपना ऑर्डर, रिफंड या सहायता प्रश्न टाइप करें।",
                    "Please apna food order, refund ya support question type karein.",
                    lang,
                ),
                action_taken="None",
                intent="Unknown Intent",
                language=lang,
                suggested_replies=["Track my order", "What is your refund policy?", "View my recent orders"],
            )

        # Step 2: Prompt injection / security guardrail check
        is_violation, warning_msg = self.guardrails.check_for_injection(clean_msg)
        if is_violation:
            return AgentResponse(
                content=self.guardrails.enforce_one_line(warning_msg or "Input flagged by security guardrails."),
                action_taken="Security Alert",
                intent="Unknown Intent",
                language=lang,
                suggested_replies=["Track my order", "Refund policy"],
            )

        # Step 3: Semantic NLU + Entity Extraction (compositional food frames + context rewriting)
        frame: SemanticFrame = semantic_nlu.analyze(clean_msg, lang, memory=memory)
        norm_msg = frame.normalized_text
        order_entities = self.guardrails.extract_order_entities(clean_msg)
        ticket_entities = self.guardrails.extract_ticket_entities(clean_msg)
        valid_order_ids: List[str] = order_entities["valid_ids"]
        invalid_order_tokens: List[str] = order_entities["invalid_tokens"]
        valid_ticket_ids: List[str] = ticket_entities["valid_ids"]
        invalid_ticket_tokens: List[str] = ticket_entities["invalid_tokens"]
        elapsed_hours = memory_service.extract_elapsed_hours(f"{clean_msg} {norm_msg}")
        explicit_category = frame.category
        extracted_item = frame.extracted_item or self._extract_affected_item(clean_msg)
        search_q = frame.rewritten_query or norm_msg

        # Handle explicit customer corrections cleanly ("Actually it was wrong item", "Sorry I meant ORD1021")
        if frame.is_correction:
            if valid_order_ids:
                memory.selected_order_id = valid_order_ids[0]
            if explicit_category and explicit_category != "general_refund":
                memory.complaint_category = explicit_category
            if extracted_item:
                memory.affected_food_item = extracted_item

        # Preserve specific active complaint ONLY across contextual/food follow-ups (never leak onto unrelated non-food topic switches)
        effective_category = explicit_category
        is_followup_or_food = (
            frame.in_scope_food
            or bool(explicit_category)
            or bool(valid_order_ids)
            or bool(valid_ticket_ids)
            or memory_service.has_pronoun_or_followup_ref(f"{clean_msg} {norm_msg}")
            or memory_service.is_time_followup(f"{clean_msg} {norm_msg}")
        )
        if (
            explicit_category == "general_refund"
            and memory.complaint_category
            and memory.complaint_category not in {"general_refund", "cancellation"}
            and memory_service.has_pronoun_or_followup_ref(f"{clean_msg} {norm_msg}")
        ):
            effective_category = memory.complaint_category
        elif not is_followup_or_food:
            search_q = norm_msg

        def _attach_semantic(r: AgentResponse) -> AgentResponse:
            if r.tool_data is None:
                r.tool_data = {}
            if isinstance(r.tool_data, dict):
                if "semantic_intent" not in r.tool_data:
                    r.tool_data["semantic_intent"] = frame.semantic_intent
            return r

        verified_actions: set = set()
        verified_order: Optional[Order] = None

        # Step 4: Confirmation Gate Check (only consume confirmation if reply is confirm/decline OR explicit continuation)
        if memory.pending_confirmation:
            conf_resp = self._handle_pending_confirmation(
                norm_msg=norm_msg,
                clean_msg=clean_msg,
                customer_id=customer_id,
                memory=memory,
                lang=lang,
                verified_actions=verified_actions,
            )
            if conf_resp is not None:
                return self._finalize_response(conf_resp, memory, clean_msg, None, verified_actions, lang)
            # If user switched topics instead of replying yes/no, clear stale confirmation
            if valid_order_ids or valid_ticket_ids or self._is_explicit_topic_switch(norm_msg):
                memory.pending_confirmation = None

        # Step 5: Handle explicitly malformed Order IDs cleanly (BUG 03 fix — NEVER fall back to unrelated orders)
        if invalid_order_tokens and not valid_order_ids:
            resp = AgentResponse(
                content=ORDER_NOT_IN_ACCOUNT_MSG,
                action_taken="Order Validation Failed",
                intent="Order Tracking",
                language=lang,
                suggested_replies=["View my recent orders", "Track my order"],
            )
            return self._finalize_response(resp, memory, clean_msg, None, verified_actions, lang)

        # Handle explicitly malformed Ticket IDs cleanly (BUG 05 safety)
        if invalid_ticket_tokens and not valid_ticket_ids:
            resp = AgentResponse(
                content=TICKET_NOT_IN_ACCOUNT_MSG,
                action_taken="Ticket Validation Failed",
                intent="Ticket Tracking",
                language=lang,
                suggested_replies=["Show my previous complaints", "Speak to human"],
            )
            return self._finalize_response(resp, memory, clean_msg, None, verified_actions, lang)

        # Step 6: Context & Pronoun Resolution
        resolved_order_id: Optional[str] = valid_order_ids[0] if valid_order_ids else None
        resolved_ticket_id: Optional[str] = valid_ticket_ids[0] if valid_ticket_ids else None

        # Ordinal resolution from customer's recent list ("second one", "first one", "previous order", "second order")
        if not resolved_order_id:
            ordinal_oid = self._resolve_ordinal_order(norm_msg, memory, customer_id=customer_id)
            if ordinal_oid:
                resolved_order_id = ordinal_oid

        # Single-order pronoun resolution ("it", "this order", "why was it cancelled?", "will it arrive?")
        if not resolved_order_id and memory.selected_order_id and memory_service.has_pronoun_or_followup_ref(norm_msg):
            if not any(w in norm_msg for w in ["ticket", "tik-", "complaint"]):
                resolved_order_id = memory.selected_order_id

        # If user provides ONLY an Order ID while in an active refund/cancellation/complaint workflow, keep workflow intent
        if valid_order_ids and len(valid_order_ids) == 1 and len(clean_msg.split()) <= 3:
            if memory.workflow_step == "awaiting_order" and memory.complaint_category:
                if memory.complaint_category == "cancellation":
                    resp = self._handle_cancellation_request(clean_msg, norm_msg, customer_id, valid_order_ids[0], memory, lang)
                    return self._finalize_response(resp, memory, clean_msg, get_order_for_customer(valid_order_ids[0], customer_id), verified_actions, lang)
                else:
                    resp = self._handle_refund_request(
                        clean_msg, norm_msg, customer_id, valid_order_ids[0],
                        memory.complaint_category, extracted_item or memory.affected_food_item,
                        elapsed_hours, memory, lang,
                    )
                    return self._finalize_response(resp, memory, clean_msg, get_order_for_customer(valid_order_ids[0], customer_id), verified_actions, lang)

        # Step 7: Multiple Order IDs (BUG 03 multi-order support)
        if len(valid_order_ids) > 1 or (valid_order_ids and invalid_order_tokens):
            resp = self._handle_multiple_orders(valid_order_ids, invalid_order_tokens, customer_id, memory, lang)
            return self._finalize_response(resp, memory, clean_msg, None, verified_actions, lang)

        # Step 8: Explicit Ticket ID Lookup or Reopen (BUG 05 & Phase 6)
        if resolved_ticket_id:
            if any(w in norm_msg for w in ["reopen", "open again", "dubara", "फि‍र से खोलें", "दोबारा"]):
                resp = self._handle_reopen_ticket(resolved_ticket_id, clean_msg, customer_id, memory, lang)
            else:
                resp = self._handle_ticket_status(resolved_ticket_id, customer_id, memory, lang)
            return self._finalize_response(resp, memory, clean_msg, None, verified_actions, lang)

        # Step 9: Time-Threshold Follow-Up ("What if it has only been 2 hours?", "It happened yesterday." — BUG 02 & Multi-Turn!)
        if memory_service.is_time_followup(clean_msg if elapsed_hours is not None else norm_msg) and elapsed_hours is not None and not explicit_category and memory.complaint_category:
            resp = self._handle_time_followup(
                clean_msg=clean_msg,
                elapsed_hours=elapsed_hours,
                category=memory.complaint_category,
                order_id=resolved_order_id or memory.selected_order_id,
                customer_id=customer_id,
                memory=memory,
                lang=lang,
            )
            target_oid = resolved_order_id or memory.selected_order_id
            v_ord = get_order_for_customer(target_oid, customer_id) if target_oid else None
            return self._finalize_response(_attach_semantic(resp), memory, clean_msg, v_ord, verified_actions, lang)

        # Step 10: Ticket Listing / Tracking without explicit Ticket ID
        if self._is_ticket_listing_intent(norm_msg):
            resp = self._handle_ticket_listing(customer_id, memory, lang)
            return self._finalize_response(resp, memory, clean_msg, None, verified_actions, lang)

        # Step 11: Human Support Escalation
        if self._is_human_escalation_intent(norm_msg):
            resp = self._handle_human_escalation(clean_msg, customer_id, resolved_order_id or memory.selected_order_id, memory, lang, verified_actions)
            return self._finalize_response(resp, memory, clean_msg, None, verified_actions, lang)

        # Step 12: Direct Order-Aware Queries (with explicit OR pronoun-resolved Order ID)
        if resolved_order_id:
            verified_order = get_order_for_customer(resolved_order_id, customer_id)
            if not verified_order:
                resp = AgentResponse(
                    content=ORDER_NOT_IN_ACCOUNT_MSG,
                    action_taken="Order Validation Failed",
                    intent="Order Tracking",
                    language=lang,
                    suggested_replies=["View my recent orders"],
                )
                return self._finalize_response(resp, memory, clean_msg, None, verified_actions, lang)

            memory.selected_order_id = verified_order.order_id

            # Classify action requested on this verified order (use token boundary so 'cancelled' doesn't start a new cancel flow)
            norm_tokens = set(norm_msg.replace("?", " ").replace("!", " ").replace(".", " ").replace(",", " ").split())
            if (norm_tokens & {"cancel", "cancellation", "radd"} or "cancel order" in norm_msg) and "why was" not in norm_msg and "why is" not in norm_msg:
                resp = self._handle_cancellation_request(clean_msg, norm_msg, customer_id, verified_order.order_id, memory, lang)
                return self._finalize_response(resp, memory, clean_msg, verified_order, verified_actions, lang)

            if explicit_category in {"missing_item", "wrong_item", "dietary_violation", "damaged_food", "food_quality", "duplicate_payment"} or any(
                w in norm_msg for w in ["refund", "money back", "missing", "wrong", "non-veg", "dietary", "stale", "spoiled", "damaged", "spill", "debited", "duplicate"]
            ):
                # Check if asking general refund status on an order vs claiming defect
                if any(w in norm_msg for w in ["refund status", "what about refund", "what about my refund", "refund kab", "refund milega", "when refund"]):
                    resp = self._handle_refund_status_for_order(verified_order, customer_id, memory, lang)
                else:
                    cat = explicit_category or memory.complaint_category or "general_refund"
                    resp = self._handle_refund_request(
                        clean_msg, norm_msg, customer_id, verified_order.order_id,
                        cat, extracted_item, elapsed_hours, memory, lang,
                    )
                return self._finalize_response(resp, memory, clean_msg, verified_order, verified_actions, lang)

            if any(w in norm_msg for w in ["what should i do", "next step", "what now", "details", "items"]):
                resp = self._handle_order_details_or_next_steps(verified_order, norm_msg, memory, lang)
                return self._finalize_response(resp, memory, clean_msg, verified_order, verified_actions, lang)

            # Arrival / ETA / Why cancelled / Status follow-up on this order -> ALWAYS authoritative DB state (BUG 01 Fix!)
            resp = self._handle_order_status_request(clean_msg, customer_id, verified_order.order_id, memory, lang)
            return self._finalize_response(resp, memory, clean_msg, verified_order, verified_actions, lang)

        # Step 13: Greeting
        if self._is_greeting_intent(norm_msg, clean_msg):
            resp = self._handle_greeting(customer_id, memory, lang)
            return self._finalize_response(resp, memory, clean_msg, None, verified_actions, lang)

        # Step 14: Policy Inquiry vs Complaint/Action Routing (without explicit Order ID)
        norm_tokens = set(norm_msg.replace("?", " ").replace("!", " ").replace(".", " ").replace(",", " ").split())
        is_fee_policy_q = frame.is_cancellation_fee_policy or any(
            w in norm_msg
            for w in ["how much", "will it cost", "cost if", "cancellation charge", "cancellation charges", "cancellation fee", "cancellation policy", "charges apply"]
        )
        is_pure_policy_q = self._is_policy_question(clean_msg, norm_msg) or is_fee_policy_q

        # Unsupported live customer operations (e.g. direct courier GPS control, bank wire transfer, post-dispatch address change)
        if self._is_unsupported_live_request(clean_msg.lower(), norm_msg):
            unsup_msg = language_service.localize_template(
                "I can't directly reassign delivery partners, edit post-dispatch addresses, or execute direct bank transfers — please share your Order ID to create a priority support ticket or speak with a human agent.",
                "मैं सीधे डिलीवरी पार्टनर बदलने, डिस्पैच के बाद पता बदलने या बैंक ट्रांसफर करने में असमर्थ हूँ — प्राथमिकता टिकट या एजेंट सहायता के लिए कृपया अपना Order ID दें।",
                "Main directly delivery partner change, dispatch ke baad address edit ya manual bank transfer nahi kar sakta — support ticket ya human help ke liye Order ID batayein.",
                lang,
            )
            resp = AgentResponse(
                content=unsup_msg,
                action_taken="Unsupported Request Guidance",
                tool_data={
                    "intent": "General FAQ",
                    "semantic_intent": "UNSUPPORTED_REQUEST",
                    "matched_article_ids": ["HELP01"],
                    "retrieval_scores": [],
                    "fallback_reason": "unsupported_customer_request",
                },
                sources=[],
                intent="General FAQ",
                language=lang,
                suggested_replies=["Speak to a human", "View my recent orders"],
            )
            return self._finalize_response(resp, memory, clean_msg, None, verified_actions, lang)

        # Follow-up refund question preserving specific earlier defect ("Can I get money back for that?" after missing fries)
        if (
            explicit_category == "general_refund"
            and effective_category == memory.complaint_category
            and effective_category
            and memory_service.has_pronoun_or_followup_ref(f"{clean_msg} {norm_msg}")
        ):
            resp = self._handle_policy_inquiry(clean_msg, search_q, effective_category, memory, lang)
            return self._finalize_response(_attach_semantic(resp), memory, clean_msg, None, verified_actions, lang)

        # Restaurant / platform cancellation, preparation instructions, platform fee, or safety/tampering inquiries -> canonical RAG
        if effective_category in {"restaurant_cancellation", "preparation_instructions", "platform_fee", "food_safety"}:
            resp = self._handle_policy_inquiry(clean_msg, search_q, effective_category, memory, lang)
            return self._finalize_response(_attach_semantic(resp), memory, clean_msg, None, verified_actions, lang)

        # Active stalled delivery ("delivery guy hasn't moved for 20 minutes") -> Order tracking + active order check
        if frame.is_rider_live_delay:
            resp = self._handle_order_status_request(clean_msg, customer_id, None, memory, lang)
            return self._finalize_response(_attach_semantic(resp), memory, clean_msg, None, verified_actions, lang)

        # Late delivery coupon / compensation policy ("Will I definitely get a coupon for being late?") -> DEL02
        if effective_category == "late_delivery" and any(w in norm_msg for w in ["coupon", "compensation", "policy", "definitely", "eligible", "delay coupon"]):
            resp = self._handle_policy_inquiry(clean_msg, search_q, "late_delivery", memory, lang)
            return self._finalize_response(_attach_semantic(resp), memory, clean_msg, None, verified_actions, lang)

        # Delivery policy ("What is your delivery policy?", "How long does standard delivery take?") -> DEL01
        if effective_category == "delivery_policy" and not self._is_order_tracking_intent(norm_msg):
            resp = self._handle_policy_inquiry(clean_msg, search_q, "delivery_policy", memory, lang)
            return self._finalize_response(_attach_semantic(resp), memory, clean_msg, None, verified_actions, lang)

        if is_pure_policy_q and effective_category not in {"dietary_violation"} and not (
            (norm_tokens & {"cancel", "radd"} or any(w in norm_msg for w in ["cancel my order", "want to cancel"]))
            and not is_fee_policy_q
        ):
            if self._is_order_tracking_intent(norm_msg) and effective_category not in {"missing_item", "wrong_item", "food_safety", "damaged_food", "food_quality"}:
                resp = self._handle_order_status_request(clean_msg, customer_id, None, memory, lang)
                return self._finalize_response(_attach_semantic(resp), memory, clean_msg, None, verified_actions, lang)

            resp = self._handle_policy_inquiry(clean_msg, search_q, effective_category, memory, lang)
            return self._finalize_response(_attach_semantic(resp), memory, clean_msg, None, verified_actions, lang)

        # Refund Status ("Refund Status" quick action / "Mera refund kab milega?" / "Kal order kiya tha lekin paise wapas nahi aaye")
        if self._is_refund_status_intent(norm_msg):
            resp = self._handle_refund_status_overview(customer_id, memory, lang)
            return self._finalize_response(_attach_semantic(resp), memory, clean_msg, None, verified_actions, lang)

        # Handle unresolved contextual follow-ups cleanly without guessing an order ID
        if "why was" in norm_msg and ("cancel" in norm_msg or "cancelled" in norm_msg):
            resp = AgentResponse(
                content=language_service.localize_template(
                    "Please share the Order ID you are asking about so I can check why it was cancelled.",
                    "कृपया वह Order ID बताएं जिसके बारे में आप पूछ रहे हैं ताकि मैं जांच सकूं कि वह क्यों रद्द हुआ।",
                    "Kripya wo Order ID share karein jiske baare mein aap pooch rahe hain taaki main cancellation reason check kar sakun.",
                    lang,
                ),
                action_taken="Order Identification Needed",
                intent="Order Tracking",
                workflow_step="awaiting_order",
                selected_order_id=None,
                language=lang,
                suggested_replies=["View my recent orders", "Refund policy"],
            )
            return self._finalize_response(_attach_semantic(resp), memory, clean_msg, None, verified_actions, lang)

        # Cancellation action without explicit Order ID (exclude fee/policy questions and restaurant-caused cancellations)
        if not is_fee_policy_q and (
            norm_tokens & {"cancel", "cancellation", "radd"} or any(w in norm_msg for w in ["cancel order", "cancel my order", "want to cancel"])
        ) and "cancelled" not in norm_tokens:
            resp = self._handle_cancellation_request(clean_msg, norm_msg, customer_id, None, memory, lang)
            return self._finalize_response(_attach_semantic(resp), memory, clean_msg, None, verified_actions, lang)

        # Refund / Defect / Missing / Dietary / Quality / Duplicate Payment without explicit Order ID -> Grounded guidance + Order ID request
        if effective_category in {"missing_item", "wrong_item", "dietary_violation", "damaged_food", "food_quality", "duplicate_payment"} or any(
            w in norm_msg for w in ["refund", "money back", "missing", "wrong item", "wrong food", "non-veg", "dietary violation", "duplicate payment", "food quality", "stale", "spoiled", "damaged"]
        ):
            cat = effective_category or "general_refund"
            resp = self._handle_refund_request(
                clean_msg, search_q, customer_id, None,
                cat, extracted_item, elapsed_hours, memory, lang,
            )
            return self._finalize_response(_attach_semantic(resp), memory, clean_msg, None, verified_actions, lang)

        # Order Tracking / Recent Orders / Late Delivery without explicit Order ID
        if self._is_order_tracking_intent(norm_msg) or effective_category == "late_delivery":
            resp = self._handle_order_status_request(clean_msg, customer_id, None, memory, lang)
            return self._finalize_response(_attach_semantic(resp), memory, clean_msg, None, verified_actions, lang)

        # General Complaint / Ticket Logging
        if any(w in norm_msg for w in ["complaint", "raise ticket", "create ticket", "lodge a complaint", "bad service", "terrible"]):
            resp = self._handle_complaint_request(clean_msg, customer_id, memory.selected_order_id, memory, lang, verified_actions)
            return self._finalize_response(_attach_semantic(resp), memory, clean_msg, None, verified_actions, lang)

        # Contextual follow-up fallback ("what should I do now?")
        if memory_service.has_pronoun_or_followup_ref(norm_msg) and (memory.selected_order_id or memory.selected_ticket_id or memory.complaint_category):
            if memory.selected_order_id:
                ord_obj = get_order_for_customer(memory.selected_order_id, customer_id)
                if ord_obj:
                    resp = self._handle_order_details_or_next_steps(ord_obj, norm_msg, memory, lang)
                    return self._finalize_response(_attach_semantic(resp), memory, clean_msg, ord_obj, verified_actions, lang)
            if memory.selected_ticket_id:
                resp = self._handle_ticket_status(memory.selected_ticket_id, customer_id, memory, lang)
                return self._finalize_response(_attach_semantic(resp), memory, clean_msg, None, verified_actions, lang)

        # Check Hybrid Retrieval BEFORE rejecting policy or general queries (avoid mislabeling in-scope queries!)
        rag_attempt = tool_search_policies(clean_msg, lang=lang, category_hint=effective_category, search_query=search_q)
        if rag_attempt.get("grounded", False) and (rag_attempt.get("matched_articles") or frame.in_scope_food):
            matched_arts = rag_attempt.get("matched_articles", [])
            resolved_it = self._intent_from_article_or_category(matched_arts, effective_category, norm_msg)
            resp = AgentResponse(
                content=rag_attempt["answer"],
                action_taken="Support Inquiry",
                tool_used="tool_search_policies",
                tool_data={**self._safe_rag_trace(rag_attempt, resolved_it), "semantic_intent": frame.semantic_intent},
                sources=[],
                intent=resolved_it,
                language=lang,
                suggested_replies=["Track my order", "What is your refund policy?", "Speak to a human"],
            )
            return self._finalize_response(resp, memory, clean_msg, None, verified_actions, lang)

        # Uncertain / Ambiguous in-scope food query with no strong policy hit -> ask clarifying question + offer review
        if frame.in_scope_food or self._is_in_scope_food_query(norm_msg, effective_category):
            review_msg = language_service.localize_template(
                "Could you clarify whether your food question is about a missing or wrong item, broken packaging seal, delivery delay, or refund, and share your Order ID so support can assist or review?",
                "कृपया स्पष्ट करें कि आपका प्रश्न गायब/गलत आइटम, पैकेजिंग सील, डिलीवरी देरी या रिफंड से जुड़ा है, और सहायता के लिए Order ID साझा करें।",
                "Kripya batayein ki aapka sawal missing/wrong item, broken seal, delivery delay ya refund se juda hai, aur review ke liye apna Order ID share karein.",
                lang,
            )
            resp = AgentResponse(
                content=review_msg,
                action_taken="Clarification Requested",
                tool_used="tool_search_policies",
                tool_data={
                    "intent": "General FAQ",
                    "semantic_intent": frame.semantic_intent,
                    "matched_article_ids": [],
                    "retrieval_scores": [],
                    "fallback_reason": "no_relevant_policy_found",
                },
                sources=[],
                intent="General FAQ",
                workflow_step="clarification_requested",
                language=lang,
                suggested_replies=["Missing item", "Broken seal / safety", "Track my order", "Speak to a human"],
            )
            return self._finalize_response(resp, memory, clean_msg, None, verified_actions, lang)

        # Out-of-Scope / Unknown Intent Guardrail (only reached when retrieval found nothing and query is non-food)
        resp = self._handle_general_query(clean_msg, lang)
        return self._finalize_response(resp, memory, clean_msg, None, verified_actions, lang)

    # --- Intent Classification Helpers ---

    @staticmethod
    def _detect_complaint_category(norm_msg: str) -> Optional[str]:
        if any(w in norm_msg for w in ["dietary", "non-veg", "meat", "chicken", "mutton", "egg", "halal", "jain", "vegan", "non veg", "allergen"]):
            if any(w in norm_msg for w in ["veg", "vegetarian", "ordered", "instead", "wrong", "non-veg", "meat", "allergen", "conflict"]):
                return "dietary_violation"
        if any(w in norm_msg for w in ["missing", "didn't get", "didnt get", "did not receive", "not in bag", "left out", "without ", "wasn't delivered", "was not delivered", "not included", "wasn't included", "incomplete delivery"]):
            return "missing_item"
        if any(w in norm_msg for w in ["tamper", "broken seal", "seal", "packaging", "hygiene", "safety", "arrived open"]):
            return "food_safety"
        if any(w in norm_msg for w in ["restaurant cancelled", "partner cancelled", "platform cancelled", "technical cancellation", "out of stock", "sold out"]):
            return "restaurant_cancellation"
        if any(w in norm_msg for w in ["less spicy", "no onion", "cooking note", "preparation instruction", "special preparation", "cooking preference"]):
            return "preparation_instructions"
        if any(w in norm_msg for w in ["platform fee", "platform charge", "convenience fee", "service charge"]):
            return "platform_fee"
        if any(w in norm_msg for w in ["wrong item", "wrong food", "incorrect item", "incorrect dish", "different dish", "wrong dish"]):
            return "wrong_item"
        if any(w in norm_msg for w in ["damaged", "spilled", "spill", "crushed", "leaked", "leaking"]):
            return "damaged_food"
        if any(w in norm_msg for w in ["stale", "spoiled", "rotten", "cold", "uncooked", "burnt", "food quality", "bad food", "foreign object"]):
            return "food_quality"
        if any(w in norm_msg for w in ["duplicate", "debited twice", "charged twice", "payment issue", "payment failed"]):
            return "duplicate_payment"
        if any(w in norm_msg for w in ["delivery policy", "standard delivery", "how long does delivery", "how long does standard delivery", "standard delivery time"]):
            return "delivery_policy"
        if any(w in norm_msg for w in ["late", "delay", "not arrived", "running late", "slow delivery", "coupon"]):
            return "late_delivery"
        if any(w in norm_msg for w in ["cancel", "cancellation"]):
            return "cancellation"
        if "refund" in norm_msg:
            return "general_refund"
        return None

    @staticmethod
    def _extract_affected_item(text: str) -> Optional[str]:
        m = re.search(r"missing\s+(?:item\s+)?(?:was\s+|is\s+)?([A-Za-z][A-Za-z\s]{2,30}?)(?:\s+from|\s+in|[.,!?]|$)", text, re.IGNORECASE)
        if m:
            candidate = m.group(1).strip()
            if candidate.lower() not in {"item", "items", "food", "from", "my", "order"}:
                return candidate
        return None

    @staticmethod
    def _is_greeting_intent(norm_msg: str, clean_msg: str) -> bool:
        greeting_words = {
            "hi", "hello", "hey", "hii", "hlo", "help", "who are you",
            "what can you do", "good morning", "good evening", "good afternoon",
            "namaste", "नमस्ते", "हाय", "हेलो",
        }
        lower = clean_msg.strip().lower()
        return lower in greeting_words or norm_msg in greeting_words or any(lower.startswith(g + " ") for g in ["hi", "hello", "hey", "namaste"])

    @staticmethod
    def _is_human_escalation_intent(norm_msg: str) -> bool:
        return any(kw in norm_msg for kw in [
            "speak to human", "speak to a human", "speak with human", "talk to human", "talk to a human",
            "human agent", "real person", "escalate", "agent support", "customer care executive",
            "representative", "supervisor", "support agent", "human",
        ])

    @staticmethod
    def _is_ticket_listing_intent(norm_msg: str) -> bool:
        return any(kw in norm_msg for kw in [
            "track my ticket", "my tickets", "ticket status", "previous complaints",
            "my complaints", "has my complaint been resolved", "show my tickets", "view tickets",
        ])

    @staticmethod
    def _is_refund_status_intent(norm_msg: str) -> bool:
        return any(kw in norm_msg for kw in [
            "refund status", "status of my refund", "where is my refund",
            "when refund status timeline", "check refund", "track refund",
        ])

    @staticmethod
    def _is_order_tracking_intent(norm_msg: str) -> bool:
        if any(p in norm_msg for p in ["delivery policy", "standard delivery", "how long does", "coupon", "compensation"]):
            return False
        return any(kw in norm_msg for kw in [
            "track my order", "where is my order", "where is status", "my order",
            "my orders", "recent orders", "order status", "check orders",
            "when will arrive", "not arrived",
        ])

    @staticmethod
    def _is_policy_question(clean_msg: str, norm_msg: str) -> bool:
        from services.memory_service import memory_service

        has_q = clean_msg.strip().endswith("?")
        policy_markers = [
            "policy", "policies", "faq", "rules", "rule", "terms", "condition",
            "can i", "do you", "how do", "how does", "how can", "how long", "how much",
            "will i", "will it cost", "charges", "charge", "fee", "fees",
            "what is", "what if", "what happens", "what should i do", "is it possible",
            "after 48", "eligible", "tamper", "seal", "hygiene", "packaging",
            "weather", "compensation", "coupon", "sold out", "out of stock",
            "restaurant cancelled", "cooking note", "less spicy", "platform fee",
        ]
        personal_action_markers = ["where is my order", "track my order", "my recent order", "from ord", "in ord", "ord1", "tik-", "why was it"]
        if any(pm in norm_msg for pm in personal_action_markers):
            return False
        explicit_policy_terms = [
            "policy", "policies", "rule", "rules", "faq", "terms", "condition",
            "standard delivery", "how long", "how much", "what happens", "what should i do",
            "broken seal", "tamper", "sold out", "coupon", "platform fee",
        ]
        if (
            memory_service.has_pronoun_or_followup_ref(norm_msg)
            and not any(term in norm_msg for term in explicit_policy_terms)
        ):
            return False
        return has_q or any(kw in norm_msg for kw in policy_markers)

    @staticmethod
    def _is_unsupported_live_request(raw_low: str, norm_msg: str) -> bool:
        unsupported_patterns = [
            "change delivery address", "change my address", "edit address", "update address",
            "change phone number", "reassign rider", "change driver", "assign delivery partner",
            "call the restaurant", "transfer money directly", "add another item to placed order",
        ]
        return any(p in raw_low or p in norm_msg for p in unsupported_patterns)

    @staticmethod
    def _is_in_scope_food_query(norm_msg: str, explicit_category: Optional[str]) -> bool:
        if explicit_category:
            return True
        from services.semantic_nlu import semantic_nlu
        return semantic_nlu.analyze(norm_msg, "en").in_scope_food

    @staticmethod
    def _safe_rag_trace(rag_res: Dict[str, Any], resolved_intent: str) -> Dict[str, Any]:
        arts = rag_res.get("matched_articles") or []
        return {
            "intent": resolved_intent,
            "matched_article_ids": [a.get("article_id") for a in arts if a.get("article_id")],
            "retrieval_scores": [
                {
                    "id": a.get("article_id"),
                    "source_id": a.get("source_id"),
                    "section": a.get("section"),
                    "score": a.get("similarity"),
                }
                for a in arts
            ],
            "fallback_reason": rag_res.get("fallback_reason", "none"),
        }

    @staticmethod
    def _intent_from_article_or_category(
        matched_articles: List[Dict[str, Any]],
        explicit_category: Optional[str],
        norm_msg: str,
    ) -> str:
        art_map = {
            "DEL01": "Delivery Policy",
            "DEL02": "Late Delivery",
            "CAN01": "Order Cancellation",
            "CAN02": "Order Cancellation",
            "REF01": "Refund Status",
            "REF02": "Refund Eligibility",
            "MIS01": "Missing Item",
            "QLT01": "Damaged Food",
            "SAFE01": "Food Safety",
            "DIET01": "Dietary Violation",
            "INS01": "General FAQ",
            "HELP01": "Ticket Tracking",
        }
        if matched_articles:
            top_id = matched_articles[0].get("article_id", "")
            if top_id in art_map:
                return art_map[top_id]
        cat_map = {
            "missing_item": "Missing Item",
            "wrong_item": "Wrong Food",
            "dietary_violation": "Dietary Violation",
            "food_safety": "Food Safety",
            "damaged_food": "Damaged Food",
            "food_quality": "Damaged Food",
            "delivery_policy": "Delivery Policy",
            "late_delivery": "Late Delivery",
            "cancellation": "Order Cancellation",
            "restaurant_cancellation": "Order Cancellation",
            "platform_fee": "Refund Eligibility",
            "preparation_instructions": "General FAQ",
        }
        if explicit_category in cat_map:
            return cat_map[explicit_category]
        if "refund" in norm_msg:
            return "Refund Eligibility"
        if "delivery" in norm_msg:
            return "Delivery Policy"
        if "restaurant" in norm_msg:
            return "Restaurant Information"
        return "General FAQ"

    @staticmethod
    def _is_explicit_topic_switch(norm_msg: str) -> bool:
        return any(w in norm_msg for w in ["track", "status of", "policy", "refund policy", "hi", "hello", "speak to human", "ticket"])

    @staticmethod
    def _resolve_ordinal_order(
        norm_msg: str,
        memory: ConversationMemory,
        customer_id: Optional[str] = None,
    ) -> Optional[str]:
        recent_ids: List[str] = []
        if isinstance(memory.last_db_result, dict):
            recent_ids = memory.last_db_result.get("recent_order_ids") or []
        if not recent_ids and customer_id and any(
            w in norm_msg
            for w in ["first one", "1st one", "first order", "second one", "2nd one", "second order", "third one", "3rd one", "third order", "previous order", "last order", "earlier order"]
        ):
            orders = tool_get_customer_orders(customer_id).get("orders", [])
            recent_ids = [o["order_id"] for o in orders[:5]]
            if recent_ids:
                memory.last_db_result = {"recent_order_ids": recent_ids}
        if not recent_ids:
            return None
        if any(w in norm_msg for w in ["first one", "1st one", "first order"]):
            return recent_ids[0]
        if any(w in norm_msg for w in ["second one", "2nd one", "second order"]) and len(recent_ids) >= 2:
            return recent_ids[1]
        if any(w in norm_msg for w in ["third one", "3rd one", "third order"]) and len(recent_ids) >= 3:
            return recent_ids[2]
        if any(w in norm_msg for w in ["previous order", "last order", "earlier order"]):
            if len(recent_ids) >= 2 and memory.selected_order_id == recent_ids[0]:
                return recent_ids[1]
            return recent_ids[-1]
        return None

    # --- Handler Implementations ---

    def _handle_pending_confirmation(
        self,
        norm_msg: str,
        clean_msg: str,
        customer_id: str,
        memory: ConversationMemory,
        lang: str,
        verified_actions: set,
    ) -> Optional[AgentResponse]:
        lower = clean_msg.lower().strip()
        pending = memory.pending_confirmation or {}
        action_type = pending.get("type")

        confirm_words = ["yes", "confirm", "proceed", "cancel it", "cancel order", "confirm refund", "ok", "sure", "yep", "haan", "ha", "kar do", "kardo"]
        decline_words = ["no", "keep", "abort", "don't cancel", "do not", "stop", "nevermind", "wait", "nahi", "nhi", "mat"]

        is_confirm = any(w in lower for w in confirm_words)
        is_decline = any(w in lower for w in decline_words)

        if not is_confirm and not is_decline:
            return None

        if action_type == "cancel_order":
            order_id = pending.get("order_id")
            memory.pending_confirmation = None
            if is_confirm:
                result = tool_cancel_order(order_id=order_id, customer_id=customer_id, confirmed=True)
                if result.get("success"):
                    verified_actions.add("order_cancelled")
                cards = [result["card"]] if result.get("card") else []
                return AgentResponse(
                    content=result["message"],
                    action_taken="Order Cancelled" if result.get("success") else "Cancellation Failed",
                    tool_used="tool_cancel_order",
                    tool_data=result,
                    cards=cards,
                    intent="Order Cancellation",
                    workflow_step="completed",
                    selected_order_id=order_id,
                    suggested_replies=["Check my recent orders", "What is your refund timeline?"],
                )
            else:
                return AgentResponse(
                    content=f"Understood — order **{order_id}** has NOT been cancelled and remains unchanged.",
                    action_taken="Cancellation Aborted by Customer",
                    intent="Order Cancellation",
                    workflow_step="aborted",
                    selected_order_id=order_id,
                    suggested_replies=[f"Status of {order_id}", "View my recent orders"],
                )

        if action_type == "submit_refund":
            order_id = pending.get("order_id")
            memory.pending_confirmation = None
            if is_confirm:
                res = tool_submit_refund_request(
                    order_id=order_id,
                    customer_id=customer_id,
                    issue_type=pending.get("issue_type", "general_refund"),
                    item_name=pending.get("item_name"),
                    hours_since_delivery=pending.get("hours_since_delivery"),
                    is_dietary_violation=bool(pending.get("is_dietary_violation", False)),
                    idempotency_key=pending.get("idempotency_key"),
                )
                if res.get("success"):
                    verified_actions.add("refund_created")
                cards = [res["card"]] if res.get("card") else []
                return AgentResponse(
                    content=res["message"],
                    action_taken="Refund Request Recorded (Demo)" if res.get("success") else "Refund Request Blocked",
                    tool_used="tool_submit_refund_request",
                    tool_data=res,
                    cards=cards,
                    intent="Refund Eligibility",
                    workflow_step="completed",
                    selected_order_id=order_id,
                    suggested_replies=[f"Status of {order_id}", "View my recent orders"],
                )
            else:
                return AgentResponse(
                    content=f"No problem — no refund request was submitted for order **{order_id}**.",
                    action_taken="Refund Request Aborted by Customer",
                    intent="Refund Eligibility",
                    workflow_step="aborted",
                    selected_order_id=order_id,
                    suggested_replies=[f"Status of {order_id}", "Speak to a human"],
                )

        return None

    def _handle_multiple_orders(
        self,
        valid_ids: List[str],
        invalid_tokens: List[str],
        customer_id: str,
        memory: ConversationMemory,
        lang: str,
    ) -> AgentResponse:
        res = tool_get_multiple_orders(valid_ids, customer_id, lang=lang)
        cards = res.get("cards", [])
        parts: List[str] = []
        authorized_ids: List[str] = []
        for item in res.get("results", []):
            if item.get("success"):
                oid = item["order_id"]
                authorized_ids.append(oid)
                st = item["order_status"]
                eta_note = f", ETA {item['estimated_delivery_time']}" if item.get("estimated_delivery_time") else ""
                parts.append(f"**{oid}** ({item['restaurant_name']}): `{st}` (₹{item['order_amount']:.2f}{eta_note})")
            else:
                parts.append(f"**{item['order_id']}**: not found in your account")

        for inv in invalid_tokens:
            parts.append(f"**{inv}**: not found in your account")

        if len(authorized_ids) == 1:
            memory.selected_order_id = authorized_ids[0]
        elif authorized_ids:
            memory.last_db_result = {"recent_order_ids": authorized_ids}

        summary = "; ".join(parts) + "."
        return AgentResponse(
            content=summary,
            action_taken="Multiple Order Lookup",
            tool_used="tool_get_multiple_orders",
            tool_data=res,
            cards=cards,
            intent="Order Tracking",
            language=lang,
            suggested_replies=[f"Details of {oid}" for oid in authorized_ids[:2]] or ["View my recent orders"],
        )

    def _handle_order_status_request(
        self,
        clean_msg: str,
        customer_id: str,
        order_id: Optional[str],
        memory: ConversationMemory,
        lang: str,
    ) -> AgentResponse:
        if order_id:
            status_data = tool_get_order_status(order_id=order_id, customer_id=customer_id, lang=lang)
            if not status_data.get("success"):
                return AgentResponse(
                    content=status_data.get("message", ORDER_NOT_IN_ACCOUNT_MSG),
                    action_taken="Order Lookup Failed",
                    tool_used="tool_get_order_status",
                    tool_data=status_data,
                    intent="Order Tracking",
                    language=lang,
                    suggested_replies=["View my recent orders", "What is your delivery policy?"],
                )

            memory.selected_order_id = status_data["order_id"]
            memory.last_db_result = status_data
            card = status_data.get("card")
            replies = [f"Cancel order {order_id}", "Check refund policy"] if status_data["order_status"] in ["Placed", "Preparing"] else ["Missing item", "Wrong food", "View my recent orders"]
            return AgentResponse(
                content=status_data["message"],
                action_taken="Order Status Lookup",
                tool_used="tool_get_order_status",
                tool_data=status_data,
                cards=[card] if card else [],
                intent="Order Tracking",
                language=lang,
                selected_order_id=status_data["order_id"],
                suggested_replies=replies,
            )

        # No Order ID given -> list customer's recent orders with OrderCards (never assume single active order unless requested)
        cust_orders = tool_get_customer_orders(customer_id)
        orders = cust_orders.get("orders", [])
        if not orders:
            return AgentResponse(
                content=language_service.localize_template(
                    "You currently have no food orders recorded under this account.",
                    "आपके खाते में अभी कोई फूड ऑर्डर नहीं मिला है।",
                    "Aapke account mein abhi koi food order record nahi mila.",
                    lang,
                ),
                action_taken="Customer Orders Lookup",
                tool_used="tool_get_customer_orders",
                intent="Order Tracking",
                language=lang,
                suggested_replies=["What can you do?", "What is your delivery policy?"],
            )

        latest_orders = orders[:3]
        recent_ids = [o["order_id"] for o in latest_orders]
        memory.last_db_result = {"recent_order_ids": recent_ids}

        cards = []
        for o in latest_orders:
            ord_obj = get_order_for_customer(o["order_id"], customer_id)
            if ord_obj:
                cards.append(build_order_view(ord_obj, lang=lang)["card"])

        summary_items = ", ".join(
            f"**{o['order_id']}** ({o['restaurant_name']}, `{o['order_status']}`, ₹{o['order_amount']:.2f})"
            for o in latest_orders
        )
        if len(orders) > len(latest_orders):
            msg = language_service.localize_template(
                f"You have {len(orders)} orders on file (showing the {len(latest_orders)} most recent: {summary_items}) — share any specific Order ID to check older or full details.",
                f"आपके खाते में {len(orders)} ऑर्डर हैं (नवीनतम {len(latest_orders)} दिखाए जा रहे हैं: {summary_items}) — पुराने या अन्य ऑर्डर के लिए Order ID बताएं।",
                f"Aapke account mein {len(orders)} orders hain (latest {len(latest_orders)} dikhaye ja rahe hain: {summary_items}) — purane orders ke liye Order ID batayein.",
                lang,
            )
        else:
            msg = language_service.localize_template(
                f"You have {len(orders)} order(s) on file ({summary_items}) — select or share an Order ID to check live details.",
                f"आपके खाते में {len(orders)} ऑर्डर हैं ({summary_items}) — विवरण जानने के लिए Order ID चुनें या लिखें।",
                f"Aapke account mein {len(orders)} orders hain ({summary_items}) — details ke liye koi Order ID select ya type karein.",
                lang,
            )
        return AgentResponse(
            content=msg,
            action_taken="Customer Orders Listing",
            tool_used="tool_get_customer_orders",
            tool_data={"count": len(orders), "recent_order_ids": recent_ids},
            cards=cards,
            intent="Order Tracking",
            language=lang,
            suggested_replies=[f"Status of {oid}" for oid in recent_ids[:2]] + ["Refund policy"],
        )

    def _handle_order_details_or_next_steps(
        self,
        order: Order,
        norm_msg: str,
        memory: ConversationMemory,
        lang: str,
    ) -> AgentResponse:
        view = build_order_view(order, lang=lang)
        items_str = ", ".join(f"{it.get('quantity', 1)}x {it.get('item_name')}" for it in order.ordered_items)
        st = normalize_order_status(order.order_status)
        if st == "Cancelled":
            msg = f"Order **#{order.order_id}** is **Cancelled** ({items_str}) — it will not arrive; check refund status or speak with support if you have billing questions."
        elif st == "Refunded":
            msg = f"Order **#{order.order_id}** ({items_str}) is **Refunded** for ₹{order.refund_amount:.2f} (`{order.refund_reference}`) — allow normal payment timelines to reflect."
        elif st == "Delivered":
            msg = f"Order **#{order.order_id}** ({items_str}) was **Delivered** on {order.delivered_at or order.order_date_time} — share any missing, wrong, or quality issue to check refund eligibility."
        else:
            msg = f"Order **#{order.order_id}** ({items_str}) is currently **`{st}`** with ETA {view['estimated_delivery_time']} — you can track or manage it from the card below."

        return AgentResponse(
            content=msg,
            action_taken="Order Details Lookup",
            tool_used="tool_get_order_details",
            cards=[view["card"]],
            intent="Order Tracking",
            language=lang,
            selected_order_id=order.order_id,
            suggested_replies= [a["prompt"] for a in view["card"].get("actions", [])[:3]],
        )

    def _handle_cancellation_request(
        self,
        clean_msg: str,
        norm_msg: str,
        customer_id: str,
        order_id: Optional[str],
        memory: ConversationMemory,
        lang: str,
    ) -> AgentResponse:
        if not order_id:
            cust_orders = order_service_orders = tool_get_customer_orders(customer_id).get("orders", [])
            cancellable = [o for o in order_service_orders if o["order_status"] in ["Placed", "Preparing"]]
            memory.complaint_category = "cancellation"
            memory.workflow_step = "awaiting_order"

            if cancellable:
                ids = ", ".join(f"**{o['order_id']}** (`{o['order_status']}`)" for o in cancellable[:3])
                memory.last_db_result = {"recent_order_ids": [o["order_id"] for o in cancellable[:3]]}
                return AgentResponse(
                    content=language_service.localize_template(
                        f"Which order would you like to cancel ({ids})? Please share or select the exact Order ID.",
                        f"आप कौन सा ऑर्डर रद्द करना चाहते हैं ({ids})? कृपया सटीक Order ID बताएं या चुनें।",
                        f"Aap kaunsa order cancel karna chahte hain ({ids})? Kripya exact Order ID batayein ya select karein.",
                        lang,
                    ),
                    action_taken="Order Identification Needed",
                    intent="Order Cancellation",
                    workflow_step="awaiting_order",
                    selected_order_id=None,
                    language=lang,
                    suggested_replies=[f"Cancel order {o['order_id']}" for o in cancellable[:3]],
                )
            elif cust_orders:
                first = cust_orders[0]
                return AgentResponse(
                    content=f"Your latest order **{first['order_id']}** is `{first['order_status']}` — only Placed or Preparing orders can be cancelled; share an Order ID if needed.",
                    action_taken="Order Identification Needed",
                    intent="Order Cancellation",
                    language=lang,
                    suggested_replies=[f"Status of {first['order_id']}", "What is your refund policy?"],
                )
            else:
                return AgentResponse(
                    content="You do not have any active orders eligible for cancellation.",
                    action_taken="Cancellation Check",
                    intent="Order Cancellation",
                    language=lang,
                    suggested_replies=["View my recent orders", "Help"],
                )

        result = tool_cancel_order(order_id=order_id, customer_id=customer_id, confirmed=False)
        memory.selected_order_id = order_id

        if result.get("requires_confirmation"):
            pending = {"type": "cancel_order", "order_id": order_id}
            memory.pending_confirmation = pending
            ord_obj = get_order_for_customer(order_id, customer_id)
            cards = [build_order_view(ord_obj, lang=lang)["card"]] if ord_obj else []
            return AgentResponse(
                content=result["message"],
                action_taken="Cancellation Confirmation Required",
                tool_used="tool_cancel_order",
                tool_data=result,
                pending_confirmation=pending,
                cards=cards,
                intent="Order Cancellation",
                workflow_step="awaiting_confirmation",
                selected_order_id=order_id,
                language=lang,
                suggested_replies=["Confirm Cancel", "No, keep order"],
            )

        ord_obj = get_order_for_customer(order_id, customer_id)
        cards = [build_order_view(ord_obj, lang=lang)["card"]] if ord_obj else []
        return AgentResponse(
            content=result["message"],
            action_taken="Cancellation Policy Check",
            tool_used="tool_cancel_order",
            tool_data=result,
            cards=cards,
            intent="Order Cancellation",
            selected_order_id=order_id,
            language=lang,
            suggested_replies=["Check my recent orders", "Refund policy", "Speak to a human"],
        )

    def _handle_refund_request(
        self,
        clean_msg: str,
        norm_msg: str,
        customer_id: str,
        order_id: Optional[str],
        category: str,
        item_name: Optional[str],
        elapsed_hours: Optional[float],
        memory: ConversationMemory,
        lang: str,
    ) -> AgentResponse:
        memory.complaint_category = category
        if item_name:
            memory.affected_food_item = item_name

        intent_map = {
            "missing_item": "Missing Item",
            "wrong_item": "Wrong Food",
            "dietary_violation": "Dietary Violation",
            "damaged_food": "Damaged Food",
            "food_quality": "Damaged Food",
            "duplicate_payment": "Payment Issue",
        }
        intent_name = intent_map.get(category, "Refund Eligibility")

        # Step 2: Request Order ID if not provided/selected — grounded in canonical RAG guidance (never invent cutoffs)
        if not order_id:
            memory.workflow_step = "awaiting_order"
            cust_orders = tool_get_customer_orders(customer_id).get("orders", [])
            recent_ids = [o["order_id"] for o in cust_orders[:3]]
            if recent_ids:
                memory.last_db_result = {"recent_order_ids": recent_ids}

            rag_res = tool_search_policies(clean_msg, lang=lang, category_hint=category, search_query=norm_msg)
            # Grounded guidance for defect / duplicate payment queries before Order ID selection
            if rag_res.get("grounded") and category in {"missing_item", "dietary_violation", "wrong_item", "damaged_food", "food_quality", "duplicate_payment"}:
                msg = rag_res["answer"]
                if item_name and category == "missing_item" and item_name.lower() not in msg.lower():
                    if lang == "en":
                        msg = f"Got it regarding your missing **{item_name}** — {msg}"
            elif recent_ids:
                id_list_str = ", ".join(f"`{oid}`" for oid in recent_ids)
                cat_phrase = "refund" if category == "general_refund" else f"{category.replace('_', ' ')} refund"
                guidance = f"{rag_res['answer']} " if (rag_res.get("grounded") and elapsed_hours is not None) else ""
                msg = guidance + language_service.localize_template(
                    f"Please share your **Order ID** (recent orders: {id_list_str}) so I can verify {cat_phrase} eligibility.",
                    f"कृपया अपना **Order ID** साझा करें (हाल के ऑर्डर: {id_list_str}) ताकि मैं रिफंड पात्रता जांच सकूं।",
                    f"Please apna **Order ID** share karein (recent orders: {id_list_str}) taaki main refund eligibility check kar sakun.",
                    lang,
                )
            else:
                msg = rag_res["answer"] if rag_res.get("grounded") else "To check refund eligibility, please share your **Order ID** and what happened with your meal."

            return AgentResponse(
                content=msg,
                action_taken="Refund Assistance - Order ID Needed",
                tool_used="tool_search_policies" if rag_res.get("grounded") else None,
                tool_data=self._safe_rag_trace(rag_res, intent_name) if rag_res.get("grounded") else None,
                intent=intent_name,
                workflow_step="awaiting_order",
                language=lang,
                suggested_replies=[f"{category.replace('_', ' ').title()} for {oid}" for oid in recent_ids[:2]] + ["What is your refund policy?"],
            )

        # Step 3: Verify ownership from authoritative DB
        order = get_order_for_customer(order_id, customer_id)
        if not order:
            return AgentResponse(
                content=ORDER_NOT_IN_ACCOUNT_MSG,
                action_taken="Order Validation Failed",
                intent=intent_name,
                language=lang,
                suggested_replies=["View my recent orders"],
            )

        memory.selected_order_id = order.order_id

        # Step 4: If user only wrote generic "Refund for ORD1021" with no complaint category, ask clarifying category
        if category == "general_refund":
            memory.workflow_step = "awaiting_complaint_category"
            return AgentResponse(
                content=f"I found order **{order.order_id}** ({order.restaurant_name}, `{order.order_status}`) — what issue occurred: missing item, wrong food, quality defect, or duplicate payment?",
                action_taken="Refund Details Needed",
                cards=[build_order_view(order, lang=lang)["card"]],
                intent=intent_name,
                workflow_step="awaiting_complaint_category",
                selected_order_id=order.order_id,
                language=lang,
                suggested_replies=[
                    f"Missing item in {order.order_id}",
                    f"Wrong food in {order.order_id}",
                    f"Food quality issue in {order.order_id}",
                ],
            )

        is_dietary = category == "dietary_violation" or any(w in norm_msg for w in ["dietary", "non-veg", "meat", "vegetarian"])
        eval_res = refund_service.evaluate_refund(
            order_id=order.order_id,
            customer_id=customer_id,
            issue_type=category,
            item_name=item_name or memory.affected_food_item,
            hours_since_delivery=elapsed_hours,
            is_dietary_violation=is_dietary,
        )

        # Step 8: If eligible, request confirmation before executing simulated refund request (NEVER auto-claim!)
        if eval_res.eligible:
            idem_key = f"{order.order_id}:{customer_id}:{category}:{uuid.uuid4().hex[:8]}"
            pending = {
                "type": "submit_refund",
                "order_id": order.order_id,
                "issue_type": category,
                "item_name": eval_res.item_name or item_name,
                "hours_since_delivery": elapsed_hours,
                "is_dietary_violation": is_dietary,
                "idempotency_key": idem_key,
            }
            memory.pending_confirmation = pending
            memory.workflow_step = "awaiting_confirmation"
            clean_reason = eval_res.reason.replace("POL-", "")
            msg = language_service.localize_template(
                f"Order **{order.order_id}** qualifies for a simulated demo refund of **₹{eval_res.refund_amount:.2f} ({eval_res.refund_percentage:.0f}%)** ({clean_reason}) — reply **Confirm Refund** to submit this refund request.",
                f"ऑर्डर **{order.order_id}** **₹{eval_res.refund_amount:.2f} ({eval_res.refund_percentage:.0f}%)** के डेमो रिफंड अनुरोध के लिए पात्र है — सबमिट करने के लिए **Confirm Refund** लिखें।",
                f"Order **{order.order_id}** **₹{eval_res.refund_amount:.2f} ({eval_res.refund_percentage:.0f}%)** ke demo refund request ke liye eligible hai — submit karne ke liye **Confirm Refund** bolein.",
                lang,
            )
            return AgentResponse(
                content=msg,
                action_taken="Refund Confirmation Required",
                tool_used="tool_check_refund_eligibility",
                tool_data={"evaluation": eval_res.to_dict()},
                pending_confirmation=pending,
                cards=[build_order_view(order, lang=lang)["card"]],
                intent=intent_name,
                workflow_step="awaiting_confirmation",
                selected_order_id=order.order_id,
                language=lang,
                suggested_replies=["Confirm Refund", "No, keep as is", "Speak to a human"],
            )

        # Ineligible or Duplicate refund already exists
        cards = [build_order_view(order, lang=lang)["card"]]
        if eval_res.existing_refund:
            ex = eval_res.existing_refund
            cards.append({
                "card_type": "refund",
                "refund_id": ex["refund_id"],
                "order_id": ex["order_id"],
                "eligible_amount": ex["eligible_amount"],
                "approved_amount": ex["approved_amount"],
                "refund_percentage": ex["refund_percentage"],
                "refund_status": ex["refund_status"],
                "transaction_reference": ex["transaction_reference"],
                "processing_timeline": ex["processing_timeline"],
                "is_simulated": ex.get("is_simulated", True),
            })

        return AgentResponse(
            content=f"{eval_res.reason} Let me know if you'd like to open a supervisor review ticket.",
            action_taken="Refund Inquiry",
            tool_used="tool_check_refund_eligibility",
            tool_data={"evaluation": eval_res.to_dict()},
            cards=cards,
            intent=intent_name,
            workflow_step="evaluated_ineligible",
            selected_order_id=order.order_id,
            language=lang,
            suggested_replies=[f"Create support ticket for {order.order_id}", "Speak to a human", "Check order status"],
        )

    def _handle_refund_status_for_order(
        self,
        order: Order,
        customer_id: str,
        memory: ConversationMemory,
        lang: str,
    ) -> AgentResponse:
        refunds = get_refunds_by_order(order.order_id, customer_id)
        if refunds:
            ref = refunds[0]
            card = {
                "card_type": "refund",
                "refund_id": ref.refund_id,
                "order_id": ref.order_id,
                "eligible_amount": ref.eligible_amount,
                "approved_amount": ref.approved_amount,
                "refund_percentage": ref.refund_percentage,
                "refund_status": ref.refund_status,
                "transaction_reference": ref.transaction_reference,
                "processing_timeline": ref.processing_timeline,
                "is_simulated": ref.is_simulated,
            }
            msg = language_service.localize_template(
                f"Refund **`{ref.refund_id}`** for order **{order.order_id}** is **{ref.refund_status}** for **₹{ref.approved_amount:.2f}** (Ref: `{ref.transaction_reference}`, Est: {ref.processing_timeline}).",
                f"ऑर्डर **{order.order_id}** का रिफंड **`{ref.refund_id}`** अभी **{ref.refund_status}** है — राशि **₹{ref.approved_amount:.2f}**, रेफ़रेंस `{ref.transaction_reference}`।",
                f"Order **{order.order_id}** ka refund **`{ref.refund_id}`** abhi **{ref.refund_status}** hai — ₹{ref.approved_amount:.2f}, Ref: `{ref.transaction_reference}`, Est: {ref.processing_timeline}.",
                lang,
            )
            return AgentResponse(
                content=msg,
                action_taken="Refund Status Lookup",
                tool_used="tool_get_customer_refunds",
                cards=[card],
                intent="Refund Status",
                selected_order_id=order.order_id,
                language=lang,
                suggested_replies=[f"Status of {order.order_id}", "What is your refund policy?"],
            )

        view = build_order_view(order, refunds=[], lang=lang)
        return AgentResponse(
            content=f"No refund request is recorded yet for order **{order.order_id}** (`{order.order_status}`) — let me know which issue occurred if you want to check eligibility.",
            action_taken="Refund Status Lookup",
            tool_used="tool_get_customer_refunds",
            cards=[view["card"]],
            intent="Refund Status",
            selected_order_id=order.order_id,
            language=lang,
            suggested_replies=[f"Missing item in {order.order_id}", f"Cancel order {order.order_id}"],
        )

    def _handle_refund_status_overview(self, customer_id: str, memory: ConversationMemory, lang: str) -> AgentResponse:
        if memory.selected_order_id:
            ord_obj = get_order_for_customer(memory.selected_order_id, customer_id)
            if ord_obj:
                return self._handle_refund_status_for_order(ord_obj, customer_id, memory, lang)

        refunds = tool_get_customer_refunds(customer_id).get("refunds", [])
        if refunds:
            latest = refunds[0]
            card = {
                "card_type": "refund",
                "refund_id": latest["refund_id"],
                "order_id": latest["order_id"],
                "eligible_amount": latest["eligible_amount"],
                "approved_amount": latest["approved_amount"],
                "refund_percentage": latest["refund_percentage"],
                "refund_status": latest["refund_status"],
                "transaction_reference": latest["transaction_reference"],
                "processing_timeline": latest["processing_timeline"],
                "is_simulated": latest.get("is_simulated", True),
            }
            msg = language_service.localize_template(
                f"Your latest refund **`{latest['refund_id']}`** for order **{latest['order_id']}** is **{latest['refund_status']}** (₹{latest['approved_amount']:.2f}, Ref: `{latest['transaction_reference']}`, Est: {latest['processing_timeline']}).",
                f"आपका नवीनतम रिफंड **`{latest['refund_id']}`** (ऑर्डर **{latest['order_id']}**) अभी **{latest['refund_status']}** है — ₹{latest['approved_amount']:.2f}।",
                f"Aapka latest refund **`{latest['refund_id']}`** (Order **{latest['order_id']}**) abhi **{latest['refund_status']}** hai — ₹{latest['approved_amount']:.2f}, Est: {latest['processing_timeline']}.",
                lang,
            )
            return AgentResponse(
                content=msg,
                action_taken="Refund Status Lookup",
                tool_used="tool_get_customer_refunds",
                cards=[card],
                intent="Refund Status",
                selected_order_id=latest["order_id"],
                language=lang,
                suggested_replies=["View my recent orders", "What is your refund policy?"],
            )

        return AgentResponse(
            content=language_service.localize_template(
                "You have no active refund requests on file — FoodiePay Wallet refunds take <15 mins, UPI takes 24-48h, and cards take 3-5 business days once approved.",
                "आपके खाते में अभी कोई सक्रिय रिफंड अनुरोध नहीं है — स्वीकृत रिफंड UPI में 24-48 घंटे और कार्ड में 3-5 कार्यदिवस लेते हैं।",
                "Aapke account mein koi refund request nahi hai — approved refund UPI mein 24-48 hours aur Card mein 3-5 business days lete hain.",
                lang,
            ),
            action_taken="Refund Status Lookup",
            tool_used="tool_get_customer_refunds",
            intent="Refund Status",
            language=lang,
            suggested_replies=["View my recent orders", "Missing item refund"],
        )

    def _handle_time_followup(
        self,
        clean_msg: str,
        elapsed_hours: float,
        category: str,
        order_id: Optional[str],
        customer_id: str,
        memory: ConversationMemory,
        lang: str,
    ) -> AgentResponse:
        # Check against specific verified order if one is selected in context
        if order_id:
            ord_obj = get_order_for_customer(order_id, customer_id)
            if ord_obj:
                eval_res = refund_service.evaluate_refund(
                    order_id=ord_obj.order_id,
                    customer_id=customer_id,
                    issue_type=category,
                    item_name=memory.affected_food_item,
                    hours_since_delivery=elapsed_hours,
                )
                return AgentResponse(
                    content=f"At **{elapsed_hours:.1f} hours** for **{category.replace('_', ' ')}** on **{ord_obj.order_id}**: {eval_res.reason}",
                    action_taken="Follow-Up Policy Check",
                    tool_used="tool_check_refund_eligibility",
                    cards=[build_order_view(ord_obj, lang=lang)["card"]],
                    intent=memory.current_intent or "Refund Eligibility",
                    selected_order_id=ord_obj.order_id,
                    language=lang,
                    suggested_replies=[f"Refund for {ord_obj.order_id}", "What is your refund policy?"],
                )

        # Pure multi-turn policy follow-up preserving previous complaint category & canonical rule consistently (BUG 02!)
        cat_label = category.replace("_", " ")
        rag_res = tool_search_policies(
            query=f"{clean_msg} ({cat_label})",
            lang=lang,
            category_hint=category,
            search_query=f"{cat_label} reporting refund review policy",
        )
        resolved_intent = memory.current_intent or self._intent_from_article_or_category(
            rag_res.get("matched_articles", []), category, clean_msg.lower()
        )
        if category == "missing_item" and rag_res.get("grounded"):
            msg = language_service.localize_template(
                f"At **{elapsed_hours:.1f} hours**, the same missing item rule applies: elapsed time alone does not confirm or deny a refund — share your **Order ID**, missing item, and quantity (plus receipt or photo if available) so support can review the order.",
                f"**{elapsed_hours:.1f} घंटे** पर भी गायब आइटम की वही नीति लागू होती है: केवल बीता समय रिफंड तय नहीं करता — कृपया अपना Order ID, आइटम व मात्रा साझा करें ताकि सपोर्ट समीक्षा कर सके।",
                f"**{elapsed_hours:.1f} hours** par bhi missing item ka wahi rule lagu hota hai: sirf time se refund confirm ya deny nahi hota — Order ID aur missing item details share karein taaki support review kar sake.",
                lang,
            )
        else:
            msg = rag_res["answer"]

        return AgentResponse(
            content=msg,
            action_taken="Follow-Up Policy Evaluation",
            tool_used="tool_search_policies",
            tool_data=self._safe_rag_trace(rag_res, resolved_intent),
            intent=resolved_intent,
            language=lang,
            suggested_replies=["View my recent orders", "What is your refund policy?"],
        )

    def _handle_policy_inquiry(
        self,
        clean_msg: str,
        norm_msg: str,
        explicit_category: Optional[str],
        memory: ConversationMemory,
        lang: str,
    ) -> AgentResponse:
        if explicit_category:
            memory.complaint_category = explicit_category
            memory.workflow_step = "policy_explained"

        rag_res = tool_search_policies(
            query=clean_msg,
            lang=lang,
            category_hint=explicit_category or memory.complaint_category,
            search_query=norm_msg,
        )

        matched_arts = rag_res.get("matched_articles", [])
        intent = self._intent_from_article_or_category(matched_arts, explicit_category, norm_msg)

        if rag_res.get("grounded", False) and (matched_arts or self._is_in_scope_food_query(norm_msg, explicit_category)):
            action_name = "Refund Policy Inquiry" if ("refund" in norm_msg or explicit_category == "missing_item") else "Support Inquiry"
            return AgentResponse(
                content=rag_res["answer"],
                action_taken=action_name,
                tool_used="tool_search_policies",
                tool_data=self._safe_rag_trace(rag_res, intent),
                sources=[],
                intent=intent,
                language=lang,
                suggested_replies=["Track my order", "What is your refund policy?", "Can I cancel my order?"],
            )

        # In-scope policy domain with empty retrieval -> offer support review; non-food domain -> polite redirect
        if not self._is_in_scope_food_query(norm_msg, explicit_category):
            return self._handle_general_query(clean_msg, lang)

        review_msg = language_service.localize_template(
            "I'd like to have our FoodieHelp support team review that policy question for you — please share your Order ID or ask to speak with a support agent.",
            "कृपया अपना Order ID साझा करें ताकि FoodieHelp सपोर्ट टीम आपकी सहायता और समीक्षा कर सके।",
            "Kripya apna Order ID share karein ya support agent se connect karne ko kahein taaki FoodieHelp aapke sawal ka review kar sake.",
            lang,
        )
        return AgentResponse(
            content=review_msg,
            action_taken="Support Review Offered",
            tool_used="tool_search_policies",
            tool_data={
                "intent": intent,
                "matched_article_ids": [],
                "retrieval_scores": [],
                "fallback_reason": "empty_retrieval_in_scope_review",
            },
            sources=[],
            intent=intent,
            workflow_step="review_offered",
            language=lang,
            suggested_replies=["Track my order", "Speak to a human", "What is your refund policy?"],
        )

    def _handle_ticket_status(self, ticket_id: str, customer_id: str, memory: ConversationMemory, lang: str) -> AgentResponse:
        res = tool_get_ticket_status(ticket_id=ticket_id, customer_id=customer_id, lang=lang)
        if not res.get("found"):
            return AgentResponse(
                content=res["message"],
                action_taken="Ticket Lookup Failed",
                tool_used="tool_get_ticket_status",
                intent="Ticket Tracking",
                language=lang,
                suggested_replies=["Show my previous complaints", "Speak to human"],
            )

        memory.selected_ticket_id = ticket_id
        return AgentResponse(
            content=res["message"],
            action_taken="Ticket Status Lookup",
            tool_used="tool_get_ticket_status",
            tool_data=res,
            cards=[res["card"]],
            intent="Ticket Tracking",
            selected_ticket_id=ticket_id,
            language=lang,
            suggested_replies=["Show my previous complaints", "Speak to a human"],
        )

    def _handle_ticket_listing(self, customer_id: str, memory: ConversationMemory, lang: str) -> AgentResponse:
        res = tool_list_customer_tickets(customer_id)
        tickets = res.get("tickets", [])
        if not tickets:
            return AgentResponse(
                content="You don't have any support tickets on file yet — let me know if you'd like to log a complaint or speak with support.",
                action_taken="Ticket Listing",
                tool_used="tool_list_customer_tickets",
                intent="Ticket Tracking",
                language=lang,
                suggested_replies=["View my recent orders", "Speak to a human"],
            )
        memory.selected_ticket_id = tickets[0]["ticket_id"]
        cards = [t["card"] for t in tickets[:3]]
        summary = ", ".join(f"**{t['ticket_id']}** ({t['issue_category']}, `{t['canonical_status']}`)" for t in tickets[:3])
        ticket_content = (
            f"You have {len(tickets)} support tickets on file (showing the {len(cards)} most recent: {summary}) — share a Ticket ID for older entries."
            if len(tickets) > len(cards)
            else f"You have {len(tickets)} support ticket(s) on file: {summary}."
        )
        return AgentResponse(
            content=ticket_content,
            action_taken="Ticket Listing",
            tool_used="tool_list_customer_tickets",
            tool_data=res,
            cards=cards,
            intent="Ticket Tracking",
            selected_ticket_id=tickets[0]["ticket_id"],
            language=lang,
            suggested_replies=[f"Status of {tickets[0]['ticket_id']}", "View my recent orders"],
        )

    def _handle_reopen_ticket(self, ticket_id: str, clean_msg: str, customer_id: str, memory: ConversationMemory, lang: str) -> AgentResponse:
        res = tool_reopen_ticket(ticket_id=ticket_id, customer_id=customer_id, reason=clean_msg)
        cards = [res["card"]] if res.get("card") else []
        memory.selected_ticket_id = ticket_id if res.get("success") else memory.selected_ticket_id
        return AgentResponse(
            content=res["message"],
            action_taken="Ticket Reopened" if res.get("success") else "Ticket Reopen Check",
            tool_used="tool_reopen_ticket",
            tool_data=res,
            cards=cards,
            intent="Ticket Tracking",
            selected_ticket_id=ticket_id,
            language=lang,
            suggested_replies=[f"Status of {ticket_id}", "Speak to a human"],
        )

    def _handle_complaint_request(
        self,
        clean_msg: str,
        customer_id: str,
        order_id: Optional[str],
        memory: ConversationMemory,
        lang: str,
        verified_actions: set,
    ) -> AgentResponse:
        category = "Customer Complaint"
        lower = clean_msg.lower()
        if "cold" in lower or "quality" in lower or "stale" in lower:
            category = "Food Quality"
        elif "late" in lower or "delay" in lower:
            category = "Late Delivery"
        elif "rider" in lower or "driver" in lower:
            category = "Delivery Partner Feedback"

        ticket_res = tool_create_ticket(
            customer_id=customer_id,
            issue_category=category,
            description=clean_msg,
            order_id=order_id,
            priority="Medium",
        )
        if ticket_res.get("success"):
            verified_actions.add("ticket_created")
            memory.selected_ticket_id = ticket_res["ticket"]["ticket_id"]

        cards = [ticket_res["card"]] if ticket_res.get("card") else []
        return AgentResponse(
            content=ticket_res["message"],
            action_taken="Support Ticket Creation",
            tool_used="tool_create_ticket",
            tool_data=ticket_res,
            cards=cards,
            intent="Ticket Tracking",
            selected_ticket_id=memory.selected_ticket_id,
            language=lang,
            suggested_replies=["Speak to a human", "Check my recent orders"],
        )

    def _handle_human_escalation(
        self,
        clean_msg: str,
        customer_id: str,
        order_id: Optional[str],
        memory: ConversationMemory,
        lang: str,
        verified_actions: set,
    ) -> AgentResponse:
        esc = tool_escalate_to_human(customer_id=customer_id, reason=clean_msg, order_id=order_id)
        if esc.get("escalated"):
            verified_actions.add("escalated")
            memory.selected_ticket_id = esc.get("ticket_id")

        cards = [esc["card"]] if esc.get("card") else []
        return AgentResponse(
            content=esc["message"],
            action_taken="Human Support Escalation",
            tool_used="tool_escalate_to_human",
            tool_data=esc,
            cards=cards,
            intent="Human Escalation",
            selected_ticket_id=memory.selected_ticket_id,
            language=lang,
            suggested_replies=[f"Status of {esc.get('ticket_id')}", "View my recent orders"],
        )

    def _handle_greeting(self, customer_id: str, memory: ConversationMemory, lang: str) -> AgentResponse:
        msg = language_service.localize_template(
            "Hello! Welcome to **FoodieHelp Support** — share your Order ID, Ticket ID, or ask about food orders, cancellations, refunds, or delivery policies.",
            "नमस्ते! **FoodieHelp Support** में आपका स्वागत है — अपना Order ID या Ticket ID साझा करें, या ऑर्डर, रिफंड और नीतियों के बारे में पूछें।",
            "Hello! **FoodieHelp Support** mein aapka swagat hai — apna Order ID, Ticket ID share karein ya food order, refund aur policy ke baare mein poochein.",
            lang,
        )
        return AgentResponse(
            content=msg,
            action_taken="Welcome",
            sources=[],
            intent="Greeting",
            language=lang,
            suggested_replies=["Track my order", "What is your refund policy?", "View my recent orders"],
        )

    def _handle_general_query(self, clean_msg: str, lang: str) -> AgentResponse:
        if gemini_service.is_available():
            system_instruction = (
                "You are FoodieHelp AI Assistant, dedicated EXCLUSIVELY to food delivery customer support, "
                "partner restaurants, food items, orders, refunds, cancellations, support tickets, and delivery/safety policies.\n"
                "CRITICAL SCOPE RESTRICTION: Do NOT answer external topics (metals, science, math, trivia, politics, coding). "
                "Politely decline external topics and guide the customer back to food orders, restaurants, refunds, or policies.\n"
                "STRICT NO-FABRICATION RULE: Never claim to have issued a refund, cancelled an order, logged a ticket, or contacted a restaurant.\n"
                f"{language_service.language_instruction(lang)}\n"
                "STRICT FORMAT RULE: Always respond in ONE single concise line (zero newlines, zero bullets)."
            )
            try:
                res = gemini_service.generate_response(
                    prompt=f'User asked: "{clean_msg}"',
                    system_instruction=system_instruction,
                    temperature=0.2,
                )
            except Exception:
                res = {"success": False}
            if res.get("success") and res.get("content"):
                return AgentResponse(
                    content=self.guardrails.enforce_one_line(res["content"]),
                    action_taken="Customer Support Inquiry",
                    sources=[],
                    intent="Out-of-Scope Query",
                    language=lang,
                    suggested_replies=["Track my order", "What is your refund policy?", "View my recent orders"],
                )

        fallback = language_service.localize_template(
            "I am **FoodieHelp AI Assistant**, dedicated exclusively to food orders, restaurants, refunds, cancellations, and delivery policies — please ask a food or order question.",
            "मैं **FoodieHelp AI Assistant** हूँ और केवल फूड ऑर्डर, रेस्तरां, रिफंड, कैंसिलेशन और डिलीवरी नीतियों में सहायता करता हूँ।",
            "Main **FoodieHelp AI Assistant** hoon aur sirf food orders, restaurants, refunds aur delivery policies mein help karta hoon.",
            lang,
        )
        return AgentResponse(
            content=fallback,
            action_taken="Support Inquiry",
            tool_data={
                "intent": "Out-of-Scope Query",
                "matched_article_ids": [],
                "retrieval_scores": [],
                "fallback_reason": "out_of_scope_no_policy_match",
            },
            sources=[],
            intent="Out-of-Scope Query",
            language=lang,
            suggested_replies=["Track my order", "What is your refund policy?", "View my recent orders"],
        )

    # --- Final Validation & Memory Persistence ---

    def _finalize_response(
        self,
        resp: AgentResponse,
        memory: ConversationMemory,
        user_msg: str,
        verified_order: Optional[Order],
        verified_actions: set,
        lang: str,
    ) -> AgentResponse:
        # Enforce consistency validation against verified DB state and actual executed actions
        validation = validate_response_consistency(
            response_text=resp.content,
            verified_order=verified_order,
            verified_actions=verified_actions,
            lang=lang,
        )
        if not validation["valid"]:
            resp.content = validation["sanitized_text"]

        # Enforce strict 1-line formatting & zero document leaks
        resp.content = self.guardrails.enforce_one_line(resp.content)
        resp.sources = []
        resp.language = lang

        # Log routing trace (intent, matched article IDs, retrieval scores, fallback reason) WITHOUT PII or secrets
        trace = resp.tool_data if isinstance(resp.tool_data, dict) else {}
        routing_logger.info(
            "route_trace intent=%s matched_articles=%s retrieval_scores=%s fallback_reason=%s",
            resp.intent,
            trace.get("matched_article_ids", []),
            trace.get("retrieval_scores", []),
            trace.get("fallback_reason", "none"),
        )

        # Update structured memory & persist
        if resp.intent != memory.current_intent:
            memory.previous_intent = memory.current_intent
        memory.current_intent = resp.intent
        if resp.selected_order_id:
            memory.selected_order_id = resp.selected_order_id
        if resp.selected_ticket_id:
            memory.selected_ticket_id = resp.selected_ticket_id
        if resp.workflow_step:
            memory.workflow_step = resp.workflow_step

        memory_service.append_turn(
            memory,
            user_text=user_msg,
            assistant_text=resp.content,
            intent=resp.intent,
            entities={
                "order_id": memory.selected_order_id,
                "ticket_id": memory.selected_ticket_id,
                "complaint_category": memory.complaint_category,
            },
        )
        memory_service.save(memory)
        return resp


# Global singleton instance
agent_orchestrator = AgentOrchestrator()
