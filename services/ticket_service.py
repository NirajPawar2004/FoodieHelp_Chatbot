"""
Ticket Service for FoodieHelp AI
Manages support ticket creation, unique references, duplicate prevention,
customer ownership validation, status tracking, reopening, and human escalation.
"""

from __future__ import annotations

import uuid
from typing import Optional, Dict, Any, List
from datetime import datetime

from database.db import (
    create_ticket as db_create_ticket,
    get_ticket_by_id,
    get_ticket_for_customer,
    get_active_duplicate_ticket,
    get_tickets_by_customer,
    update_ticket_status,
    reopen_ticket as db_reopen_ticket,
    normalize_ticket_status,
)
from database.models import SupportTicket


TICKET_NOT_IN_ACCOUNT_MSG = (
    "I couldn't find that support ticket in your account. Please check your Ticket ID and try again."
)


class TicketService:
    """Handles support ticket workflows, tracking, deduplication, and escalations."""

    @staticmethod
    def _generate_ticket_id() -> str:
        """Generate a unique human-readable support ticket ID."""
        return f"TIK-{uuid.uuid4().hex[:5].upper()}"

    @staticmethod
    def build_ticket_card(ticket: SupportTicket) -> Dict[str, Any]:
        """Build reusable interactive TicketCard payload."""
        canonical = normalize_ticket_status(ticket.status)
        actions = [{"label": "View Details", "prompt": f"Status of ticket {ticket.ticket_id}"}]
        if canonical in {"RESOLVED", "CLOSED"}:
            actions.append({"label": "Reopen Ticket", "prompt": f"Reopen ticket {ticket.ticket_id}"})
        if ticket.order_id:
            actions.append({"label": f"Check {ticket.order_id}", "prompt": f"Status of {ticket.order_id}"})

        return {
            "card_type": "ticket",
            "ticket_id": ticket.ticket_id,
            "order_id": ticket.order_id,
            "issue_category": ticket.issue_category,
            "priority": ticket.priority,
            "status": canonical,
            "raw_status": ticket.status,
            "description": ticket.description,
            "created_at": ticket.created_at,
            "updated_at": ticket.updated_at or ticket.created_at,
            "resolution_notes": ticket.resolution_notes,
            "reopen_count": ticket.reopen_count,
            "actions": actions,
        }

    @classmethod
    def create_support_ticket(
        cls,
        customer_id: str,
        issue_category: str,
        description: str,
        order_id: Optional[str] = None,
        priority: str = "Medium",
        status: str = "Open",
        prevent_duplicate: bool = False,
    ) -> SupportTicket:
        """Create and persist a new customer support ticket (with optional duplicate prevention)."""
        clean_cust = customer_id.strip()
        clean_cat = issue_category.strip()
        clean_order_id = order_id.strip().upper() if order_id else None

        if prevent_duplicate:
            existing = get_active_duplicate_ticket(clean_cust, clean_cat, clean_order_id)
            if existing:
                return existing

        ticket_id = cls._generate_ticket_id()
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        ticket = SupportTicket(
            ticket_id=ticket_id,
            customer_id=clean_cust,
            order_id=clean_order_id,
            issue_category=clean_cat,
            description=description.strip(),
            priority=priority.strip(),
            status=status.strip(),
            created_at=now_str,
            updated_at=now_str,
            resolution_notes=None,
            assigned_agent=None,
            reopen_count=0,
        )

        db_create_ticket(ticket)
        return ticket

    @classmethod
    def create_or_reuse_ticket(
        cls,
        customer_id: str,
        issue_category: str,
        description: str,
        order_id: Optional[str] = None,
        priority: str = "Medium",
        status: str = "OPEN",
    ) -> Dict[str, Any]:
        """Duplicate-safe ticket creation returning ticket, duplicate flag, and TicketCard."""
        clean_cust = customer_id.strip()
        clean_cat = issue_category.strip()
        clean_order = order_id.strip().upper() if order_id else None

        existing = get_active_duplicate_ticket(clean_cust, clean_cat, clean_order)
        if existing:
            card = cls.build_ticket_card(existing)
            return {
                "created": False,
                "duplicate": True,
                "ticket": existing,
                "card": card,
                "message": (
                    f"An active support ticket **`{existing.ticket_id}`** ({existing.issue_category}, Status: `{normalize_ticket_status(existing.status)}`) "
                    f"is already open for this request — ask `Status of {existing.ticket_id}` anytime to track it."
                ),
            }

        ticket = cls.create_support_ticket(
            customer_id=clean_cust,
            issue_category=clean_cat,
            description=description,
            order_id=clean_order,
            priority=priority,
            status=status,
            prevent_duplicate=False,
        )
        card = cls.build_ticket_card(ticket)
        return {
            "created": True,
            "duplicate": False,
            "ticket": ticket,
            "card": card,
            "message": (
                f"🎫 Support Ticket **`{ticket.ticket_id}`** created under **{ticket.issue_category}** "
                f"(Priority: {ticket.priority}, Status: `{normalize_ticket_status(ticket.status)}`) — track it anytime using this Ticket ID."
            ),
        }

    @classmethod
    def escalate_to_human(
        cls,
        customer_id: str,
        reason: str,
        order_id: Optional[str] = None,
        conversation_summary: Optional[str] = None,
        prevent_duplicate: bool = True,
    ) -> Dict[str, Any]:
        """
        Human support escalation handoff (demo queue workflow).
        Never falsely claims an external live agent will call back if only a support queue ticket is logged.
        """
        full_desc = f"Escalated Reason: {reason}"
        if conversation_summary:
            full_desc += f" | Context: {conversation_summary}"

        clean_order = order_id.strip().upper() if order_id else None
        existing = get_active_duplicate_ticket(customer_id.strip(), "Human Escalation", clean_order) if prevent_duplicate else None
        if existing:
            card = cls.build_ticket_card(existing)
            return {
                "escalated": True,
                "duplicate": True,
                "ticket_id": existing.ticket_id,
                "status": existing.status,
                "canonical_status": normalize_ticket_status(existing.status),
                "priority": existing.priority,
                "card": card,
                "message": (
                    f"🤝 Escalation ticket **`{existing.ticket_id}`** (`{normalize_ticket_status(existing.status)}`, Priority: {existing.priority}) "
                    f"is already active in the FoodieHelp demo support queue — ask `Status of {existing.ticket_id}` anytime to check progress."
                ),
            }

        ticket = cls.create_support_ticket(
            customer_id=customer_id,
            issue_category="Human Escalation",
            description=full_desc,
            order_id=clean_order,
            priority="High",
            status="Escalated",
        )
        card = cls.build_ticket_card(ticket)

        return {
            "escalated": True,
            "duplicate": False,
            "ticket_id": ticket.ticket_id,
            "status": ticket.status,
            "canonical_status": normalize_ticket_status(ticket.status),
            "priority": ticket.priority,
            "card": card,
            "message": (
                f"🤝 Support escalation ticket **`{ticket.ticket_id}`** (`ESCALATED`, Priority: {ticket.priority}) is logged in the FoodieHelp demo support queue — "
                f"track it anytime by asking `Status of {ticket.ticket_id}`."
            ),
        }

    @classmethod
    def get_ticket_status(cls, ticket_id: str, customer_id: str, lang: str = "en") -> Dict[str, Any]:
        """Retrieve a specific ticket enforcing customer ownership isolation."""
        clean_id = ticket_id.strip().upper()
        ticket = get_ticket_for_customer(clean_id, customer_id.strip())
        if not ticket:
            return {
                "found": False,
                "message": TICKET_NOT_IN_ACCOUNT_MSG,
            }

        canonical = normalize_ticket_status(ticket.status)
        card = cls.build_ticket_card(ticket)
        notes = f" — Resolution: {ticket.resolution_notes}" if ticket.resolution_notes else ""
        order_ref = f" for order **{ticket.order_id}**" if ticket.order_id else ""

        if lang == "hi":
            msg = f"🎫 टिकट **`{ticket.ticket_id}`** ({ticket.issue_category}{order_ref}) की स्थिति **`{canonical}`** (Priority: {ticket.priority}) है{notes}।"
        elif lang == "hinglish":
            msg = f"🎫 Ticket **`{ticket.ticket_id}`** ({ticket.issue_category}{order_ref}) abhi **`{canonical}`** hai (Priority: {ticket.priority}){notes}."
        else:
            msg = (
                f"🎫 Ticket **`{ticket.ticket_id}`** ({ticket.issue_category}{order_ref}) is **`{canonical}`** "
                f"(Priority: {ticket.priority}, Updated: {ticket.updated_at or ticket.created_at}){notes}."
            )

        return {
            "found": True,
            "ticket": ticket.to_dict(),
            "canonical_status": canonical,
            "card": card,
            "message": msg,
        }

    @classmethod
    def reopen_customer_ticket(cls, ticket_id: str, customer_id: str, reason: Optional[str] = None) -> Dict[str, Any]:
        """Reopen a resolved/closed ticket owned by customer."""
        clean_id = ticket_id.strip().upper()
        existing = get_ticket_for_customer(clean_id, customer_id.strip())
        if not existing:
            return {"success": False, "message": TICKET_NOT_IN_ACCOUNT_MSG}

        canonical = normalize_ticket_status(existing.status)
        if canonical not in {"RESOLVED", "CLOSED"}:
            return {
                "success": False,
                "card": cls.build_ticket_card(existing),
                "message": f"🎫 Ticket **`{existing.ticket_id}`** is already active with status **`{canonical}`**.",
            }

        reopened = db_reopen_ticket(clean_id, customer_id.strip(), reason=reason)
        if not reopened:
            return {"success": False, "message": TICKET_NOT_IN_ACCOUNT_MSG}

        return {
            "success": True,
            "ticket": reopened.to_dict(),
            "card": cls.build_ticket_card(reopened),
            "message": f"🎫 Ticket **`{reopened.ticket_id}`** has been reopened (`OPEN`, reopen count: {reopened.reopen_count}).",
        }

    @staticmethod
    def get_ticket(ticket_id: str) -> Optional[Dict[str, Any]]:
        """Internal ticket lookup by ID."""
        ticket = get_ticket_by_id(ticket_id)
        return ticket.to_dict() if ticket else None

    @classmethod
    def list_customer_tickets(cls, customer_id: str) -> List[Dict[str, Any]]:
        """List all tickets owned by a customer with normalized status and TicketCard metadata."""
        tickets = get_tickets_by_customer(customer_id)
        out = []
        for t in tickets:
            d = t.to_dict()
            d["canonical_status"] = normalize_ticket_status(t.status)
            d["card"] = cls.build_ticket_card(t)
            out.append(d)
        return out

    @staticmethod
    def resolve_ticket(ticket_id: str, notes: str) -> bool:
        """Mark a ticket as RESOLVED with resolution notes."""
        return update_ticket_status(ticket_id, "RESOLVED", resolution_notes=notes)


ticket_service = TicketService()
