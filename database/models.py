"""
Data Models for FoodieHelp AI
Defines structured dataclasses and type hints for customers, orders, refunds, tickets,
conversation memory, and service results.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any


@dataclass
class Customer:
    """Represents a customer in the FoodieHelp ecosystem."""
    customer_id: str
    name: str
    email: str
    phone: str
    address: str
    created_at: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class OrderItem:
    """Represents an individual item inside an order."""
    item_name: str
    quantity: int
    price: float
    subtotal: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Order:
    """Represents a food delivery order."""
    order_id: str
    customer_id: str
    customer_name: str
    restaurant_name: str
    ordered_items: List[Dict[str, Any]]
    order_amount: float
    order_date_time: str
    payment_method: str
    order_status: str  # Placed, Preparing, Out for Delivery, Delivered, Cancelled, Refunded
    estimated_delivery_time: str
    delivery_address: str
    cancellation_reason: Optional[str] = None
    cancelled_at: Optional[str] = None
    delivered_at: Optional[str] = None
    refund_status: Optional[str] = None
    refund_amount: float = 0.0
    refund_reference: Optional[str] = None

    def items_as_json(self) -> str:
        """Serialize ordered items to a JSON string for database storage."""
        return json.dumps(self.ordered_items)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SupportTicket:
    """Represents a customer support issue or escalated case."""
    ticket_id: str
    customer_id: str
    issue_category: str
    description: str
    priority: str  # Low, Medium, High, Critical
    status: str  # OPEN, IN_PROGRESS, AWAITING_CUSTOMER, ESCALATED, RESOLVED, CLOSED (plus legacy mixed-case)
    created_at: str
    order_id: Optional[str] = None
    updated_at: Optional[str] = None
    resolution_notes: Optional[str] = None
    assigned_agent: Optional[str] = None
    reopen_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RefundRecord:
    """Represents a verified persisted refund request / simulated refund demonstration record."""
    refund_id: str
    idempotency_key: str
    order_id: str
    customer_id: str
    issue_category: str
    eligible_amount: float
    approved_amount: float
    refund_percentage: float
    refund_status: str  # REQUESTED, APPROVED_DEMO, REJECTED, PROCESSING, COMPLETED_DEMO
    transaction_reference: str
    processing_timeline: str
    reason: str
    created_at: str
    updated_at: str
    affected_item: Optional[str] = None
    is_simulated: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ConversationMemory:
    """Structured session-scoped conversation memory persisted across turns and refreshes."""
    session_id: str
    conversation_id: str
    customer_id: str
    current_intent: Optional[str] = None
    previous_intent: Optional[str] = None
    selected_order_id: Optional[str] = None
    selected_ticket_id: Optional[str] = None
    complaint_category: Optional[str] = None
    affected_food_item: Optional[str] = None
    workflow_step: Optional[str] = None
    pending_info: Dict[str, Any] = field(default_factory=dict)
    pending_confirmation: Optional[Dict[str, Any]] = None
    history: List[Dict[str, Any]] = field(default_factory=list)
    last_db_result: Optional[Dict[str, Any]] = None
    language_preference: str = "en"
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    expires_at: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RefundEligibilityResult:
    """Outcome of business-rule refund evaluation."""
    eligible: bool
    refund_percentage: float
    refund_amount: float
    reason: str
    applicable_rule: str
    required_next_action: str
    order_id: Optional[str] = None
    item_name: Optional[str] = None
    existing_refund: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CancellationResult:
    """Outcome of order cancellation attempt."""
    success: bool
    order_id: str
    previous_status: str
    current_status: str
    refund_percentage: float
    refund_amount: float
    message: str
    cancelled_at: Optional[str] = None
    order_data: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
