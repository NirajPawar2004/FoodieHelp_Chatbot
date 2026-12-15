"""
Agent Tools for FoodieHelp AI
Defines callable Python tools with strict argument validation, authorization checks,
and deterministic database/RAG orchestration.
"""

from __future__ import annotations

import re
from typing import Dict, Any, Optional, List

from services.order_service import order_service
from services.refund_service import refund_service
from services.ticket_service import ticket_service
from rag.rag_pipeline import rag_pipeline


def validate_order_id_format(order_id: str) -> bool:
    """Validate that order_id matches expected alphanumeric/ORD format."""
    if not order_id:
        return False
    cleaned = order_id.strip()
    # Accept test patterns like ord-204 as well as ORD1001..ORD999999
    if cleaned.upper().startswith("ORD"):
        digits = re.sub(r"[-_]", "", cleaned[3:])
        return digits.isdigit() and 3 <= len(digits) <= 6
    return bool(re.match(r"^[A-Za-z0-9\-_]{3,20}$", cleaned))


def validate_customer_id_format(customer_id: str) -> bool:
    """Validate customer_id format."""
    if not customer_id:
        return False
    return bool(re.match(r"^[A-Za-z0-9\-_]{3,20}$", customer_id.strip()))


def validate_ticket_id_format(ticket_id: str) -> bool:
    """Validate ticket_id format like TIK-1001 or TIK-8806."""
    if not ticket_id:
        return False
    return bool(re.match(r"^TIK-\d{3,8}$", ticket_id.strip(), re.IGNORECASE))


# --- Order Tools ---

def tool_get_order_status(order_id: str, customer_id: str, lang: str = "en") -> Dict[str, Any]:
    """Retrieve live DB status and timeline card for a specific customer order."""
    if not validate_order_id_format(order_id):
        return {
            "success": False,
            "error": "INVALID_ARGUMENT",
            "message": "I couldn't find that order in your account. Please check your Order ID and try again.",
        }
    if not validate_customer_id_format(customer_id):
        return {
            "success": False,
            "error": "INVALID_ARGUMENT",
            "message": "Invalid customer ID provided.",
        }
    return order_service.get_order_status(order_id=order_id, customer_id=customer_id, lang=lang)


def tool_get_multiple_orders(order_ids: List[str], customer_id: str, lang: str = "en") -> Dict[str, Any]:
    """Retrieve individual verified order status views for multiple Order IDs."""
    if not validate_customer_id_format(customer_id):
        return {"results": [], "cards": []}
    return order_service.get_multiple_orders_status(order_ids=order_ids, customer_id=customer_id, lang=lang)


def tool_get_customer_orders(customer_id: str) -> Dict[str, Any]:
    """List recent orders belonging to the customer."""
    if not validate_customer_id_format(customer_id):
        return {"success": False, "orders": [], "message": "Invalid customer ID."}
    orders = order_service.get_customer_orders(customer_id=customer_id)
    return {
        "success": True,
        "count": len(orders),
        "orders": orders,
        "message": f"Found {len(orders)} orders for customer {customer_id}.",
    }


def tool_get_order_details(order_id: str, customer_id: str) -> Dict[str, Any]:
    """Retrieve full itemized bill and details of an order."""
    if not validate_order_id_format(order_id):
        return {"success": False, "error": "INVALID_ORDER_ID"}
    return order_service.get_order_details(order_id=order_id, customer_id=customer_id)


def tool_cancel_order(
    order_id: str,
    customer_id: str,
    confirmed: bool = False,
    reason: Optional[str] = None,
) -> Dict[str, Any]:
    """Simulate cancellation under business rules gated by explicit confirmation."""
    if not validate_order_id_format(order_id):
        return {
            "success": False,
            "error": "INVALID_ORDER_ID",
            "message": "I couldn't find that order in your account. Please check your Order ID and try again.",
        }

    res = order_service.process_cancellation(
        order_id=order_id,
        customer_id=customer_id,
        confirmed=confirmed,
        reason=reason,
    )
    return {
        "success": res.success,
        "cancellation": res.to_dict(),
        "requires_confirmation": not confirmed and not res.success and res.refund_percentage > 0,
        "card": res.order_data,
        "message": res.message,
    }


# --- Refund Tools ---

def tool_check_refund_eligibility(
    order_id: str,
    customer_id: str,
    issue_type: str,
    item_name: Optional[str] = None,
    hours_since_delivery: Optional[float] = None,
    is_dietary_violation: bool = False,
) -> Dict[str, Any]:
    """Evaluate refund eligibility via deterministic Python business rules."""
    if not validate_order_id_format(order_id):
        return {
            "success": False,
            "error": "INVALID_ORDER_ID",
            "message": "I couldn't find that order in your account. Please check your Order ID and try again.",
        }

    result = refund_service.evaluate_refund(
        order_id=order_id,
        customer_id=customer_id,
        issue_type=issue_type,
        item_name=item_name,
        hours_since_delivery=hours_since_delivery,
        is_dietary_violation=is_dietary_violation,
    )
    # Retrieve policy chunks directly without triggering an extra Gemini LLM call (~2-4s latency savings)
    retrieved = rag_pipeline.retriever.retrieve(
        query=f"What is the refund policy for {issue_type}?",
        category_hint=issue_type,
    )
    return {
        "success": True,
        "evaluation": result.to_dict(),
        "policy_context": rag_pipeline.retriever.format_context(retrieved),
        "policy_sources": [c.get("metadata", {}) for c in retrieved],
    }


def tool_submit_refund_request(
    order_id: str,
    customer_id: str,
    issue_type: str,
    item_name: Optional[str] = None,
    hours_since_delivery: Optional[float] = None,
    is_dietary_violation: bool = False,
    idempotency_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Submit verified simulated refund request after confirmation."""
    return refund_service.submit_refund_request(
        order_id=order_id,
        customer_id=customer_id,
        issue_type=issue_type,
        item_name=item_name,
        hours_since_delivery=hours_since_delivery,
        is_dietary_violation=is_dietary_violation,
        idempotency_key=idempotency_key,
    )


def tool_get_customer_refunds(customer_id: str, order_id: Optional[str] = None) -> Dict[str, Any]:
    """List verified refund requests recorded for customer/order."""
    refunds = refund_service.get_customer_refunds(customer_id=customer_id, order_id=order_id)
    return {"success": True, "refunds": refunds}


# --- Ticket Tools ---

def tool_create_ticket(
    customer_id: str,
    issue_category: str,
    description: str,
    order_id: Optional[str] = None,
    priority: str = "Medium",
    prevent_duplicate: bool = True,
) -> Dict[str, Any]:
    """Log a formal customer support ticket with duplicate prevention."""
    if not description or len(description.strip()) < 5:
        return {"success": False, "message": "Please provide a brief description of the issue so I can log your ticket."}

    if prevent_duplicate:
        res = ticket_service.create_or_reuse_ticket(
            customer_id=customer_id,
            issue_category=issue_category,
            description=description,
            order_id=order_id,
            priority=priority,
        )
        return {
            "success": True,
            "created": res["created"],
            "duplicate": res["duplicate"],
            "ticket": res["ticket"].to_dict(),
            "card": res["card"],
            "message": res["message"],
        }

    ticket = ticket_service.create_support_ticket(
        customer_id=customer_id,
        issue_category=issue_category,
        description=description,
        order_id=order_id,
        priority=priority,
        status="Open",
    )
    return {
        "success": True,
        "created": True,
        "duplicate": False,
        "ticket": ticket.to_dict(),
        "card": ticket_service.build_ticket_card(ticket),
        "message": (
            f"🎫 Support Ticket **`{ticket.ticket_id}`** logged under **{ticket.issue_category}** (Priority: {ticket.priority}, Status: {ticket.status}) — track it anytime with this Ticket ID."
        ),
    }


def tool_get_ticket_status(ticket_id: str, customer_id: str, lang: str = "en") -> Dict[str, Any]:
    """Retrieve customer-isolated ticket status and TicketCard."""
    return ticket_service.get_ticket_status(ticket_id=ticket_id, customer_id=customer_id, lang=lang)


def tool_list_customer_tickets(customer_id: str) -> Dict[str, Any]:
    """Retrieve all support tickets for customer."""
    tickets = ticket_service.list_customer_tickets(customer_id=customer_id)
    return {"success": True, "count": len(tickets), "tickets": tickets}


def tool_reopen_ticket(ticket_id: str, customer_id: str, reason: Optional[str] = None) -> Dict[str, Any]:
    """Reopen a resolved/closed customer ticket."""
    return ticket_service.reopen_customer_ticket(ticket_id=ticket_id, customer_id=customer_id, reason=reason)


def tool_escalate_to_human(
    customer_id: str,
    reason: str,
    order_id: Optional[str] = None,
    prevent_duplicate: bool = True,
) -> Dict[str, Any]:
    """Escalate unresolved issue into FoodieHelp support ticket queue."""
    return ticket_service.escalate_to_human(
        customer_id=customer_id,
        reason=reason,
        order_id=order_id,
        prevent_duplicate=prevent_duplicate,
    )


def tool_search_policies(
    query: str,
    lang: str = "en",
    category_hint: Optional[str] = None,
    search_query: Optional[str] = None,
) -> Dict[str, Any]:
    """Retrieve grounded knowledge and answer from policy docs with internal article metadata."""
    res = rag_pipeline.answer_question(
        question=query,
        lang=lang,
        category_hint=category_hint,
        search_query=search_query,
    )
    return res
