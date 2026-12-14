"""
Refund Service for FoodieHelp AI
Enforces deterministic Python business rules for refund eligibility,
prevents duplicate refund transactions via SQLite idempotency,
and records clearly labeled simulated demonstration refund requests.
"""

from __future__ import annotations

import uuid
from typing import Optional, Dict, Any
from datetime import datetime

from database.db import (
    get_order_by_id,
    get_refunds_by_order,
    get_refunds_by_customer,
    create_refund_transaction,
)
from database.models import RefundEligibilityResult, RefundRecord
from services.order_state_service import _processing_timeline_for_payment, normalize_order_status


class RefundService:
    """Evaluates and persists refund requests against deterministic FoodieHelp rules."""

    @staticmethod
    def evaluate_refund(
        order_id: str,
        customer_id: str,
        issue_type: str,
        item_name: Optional[str] = None,
        hours_since_delivery: Optional[float] = None,
        is_dietary_violation: bool = False
    ) -> RefundEligibilityResult:
        """Evaluate refund eligibility using strict deterministic business logic."""
        clean_order_id = order_id.strip().upper()
        clean_cust_id = customer_id.strip()
        normalized_issue = (issue_type or "general_refund").strip().lower()

        order = get_order_by_id(clean_order_id)
        if not order:
            return RefundEligibilityResult(
                eligible=False,
                refund_percentage=0.0,
                refund_amount=0.0,
                reason=f"Order '{clean_order_id}' was not found in our database.",
                applicable_rule="POL-REF-001: General Verification",
                required_next_action="Verify your order ID from 'My Orders' and try again.",
                order_id=clean_order_id,
            )

        if order.customer_id != clean_cust_id:
            return RefundEligibilityResult(
                eligible=False,
                refund_percentage=0.0,
                refund_amount=0.0,
                reason=f"Access Denied: Order '{clean_order_id}' does not belong to customer {clean_cust_id}.",
                applicable_rule="POL-SEC-001: Customer Data Isolation",
                required_next_action="Log in with the account that placed this order.",
                order_id=clean_order_id,
            )

        order_status = normalize_order_status(order.order_status)

        # Duplicate refund check: prevent repeated refund submissions on the same order/category
        existing_refunds = get_refunds_by_order(clean_order_id, clean_cust_id)
        for ref in existing_refunds:
            if ref.refund_status != "REJECTED" and (
                ref.issue_category.lower() == normalized_issue
                or order_status == "Refunded"
                or normalized_issue in {"general_refund", "cancellation"}
            ):
                return RefundEligibilityResult(
                    eligible=False,
                    refund_percentage=0.0,
                    refund_amount=0.0,
                    reason=(
                        f"A refund request ({ref.refund_id}, ₹{ref.approved_amount:.2f}, status {ref.refund_status}) "
                        f"already exists for order {clean_order_id}."
                    ),
                    applicable_rule="POL-REF-DUP: Duplicate Refund Prevention",
                    required_next_action=f"Track existing refund reference {ref.transaction_reference}.",
                    order_id=clean_order_id,
                    existing_refund=ref.to_dict(),
                )

        if order_status == "Refunded":
            return RefundEligibilityResult(
                eligible=False,
                refund_percentage=0.0,
                refund_amount=0.0,
                reason=f"Order {clean_order_id} is already Refunded (₹{order.refund_amount:.2f}, ref {order.refund_reference or 'N/A'}).",
                applicable_rule="POL-REF-DUP: Already Refunded",
                required_next_action="Allow processing timeline to complete.",
                order_id=clean_order_id,
            )

        if hours_since_delivery is None:
            ref_time_str = order.delivered_at or order.order_date_time
            try:
                order_dt = datetime.strptime(ref_time_str, "%Y-%m-%d %H:%M:%S")
                hours_since_delivery = max(0.0, (datetime.now() - order_dt).total_seconds() / 3600.0)
            except Exception:
                hours_since_delivery = 2.0

        # 1. MISSING ITEM RULE (24-hour window, Delivered required)
        if "missing" in normalized_issue:
            if order_status != "Delivered":
                return RefundEligibilityResult(
                    eligible=False,
                    refund_percentage=0.0,
                    refund_amount=0.0,
                    reason=f"Order {clean_order_id} is currently '{order_status}', not 'Delivered'. Missing items can only be claimed after delivery.",
                    applicable_rule="POL-MIS-004 Section 1: Pre-requisite Delivery Verification",
                    required_next_action="Wait for delivery or check status if delayed.",
                    order_id=clean_order_id,
                )

            if hours_since_delivery > 24.0:
                return RefundEligibilityResult(
                    eligible=False,
                    refund_percentage=0.0,
                    refund_amount=0.0,
                    reason=f"The 24-hour reporting window has expired ({hours_since_delivery:.1f} hours elapsed since delivery).",
                    applicable_rule="POL-MIS-004 Section 2: 24-Hour Time Limit",
                    required_next_action="No automatic refund possible after 24 hours; contact human support if needed.",
                    order_id=clean_order_id,
                )

            matched_item_price = 0.0
            found_name = None
            if item_name:
                for it in order.ordered_items:
                    if item_name.strip().lower() in it.get("item_name", "").lower():
                        matched_item_price = float(it.get("subtotal", it.get("price", 0.0)))
                        found_name = it.get("item_name")
                        break

            if matched_item_price > 0:
                refund_amt = round(matched_item_price, 2)
            else:
                first_item = order.ordered_items[0] if order.ordered_items else {}
                refund_amt = round(float(first_item.get("subtotal", order.order_amount * 0.4)), 2)
                found_name = found_name or first_item.get("item_name", "Item")

            return RefundEligibilityResult(
                eligible=True,
                refund_percentage=100.0,
                refund_amount=refund_amt,
                reason=f"100% item refund eligible for missing item '{found_name}' (reported within 24h window).",
                applicable_rule="POL-MIS-004 Section 3: Instant Item Refund Policy",
                required_next_action=f"Confirm simulated refund request of ₹{refund_amt:.2f} to {order.payment_method}.",
                order_id=clean_order_id,
                item_name=found_name,
            )

        # 2. WRONG ITEM / DIETARY VIOLATION RULE
        if "wrong" in normalized_issue or "incorrect" in normalized_issue or "dietary" in normalized_issue:
            if order_status != "Delivered":
                return RefundEligibilityResult(
                    eligible=False,
                    refund_percentage=0.0,
                    refund_amount=0.0,
                    reason=f"Order {clean_order_id} is in stage '{order_status}'. Wrong items can only be evaluated after delivery.",
                    applicable_rule="POL-WRG-005 Section 1: Delivery Prerequisite",
                    required_next_action="Track your order until arrival.",
                    order_id=clean_order_id,
                )

            if hours_since_delivery > 24.0:
                return RefundEligibilityResult(
                    eligible=False,
                    refund_percentage=0.0,
                    refund_amount=0.0,
                    reason=f"Reporting window expired ({hours_since_delivery:.1f} hours since delivery).",
                    applicable_rule="POL-WRG-005 Section 3: Time Limitation",
                    required_next_action="Submit wrong item claims within 24 hours.",
                    order_id=clean_order_id,
                )

            if is_dietary_violation or "non-veg" in normalized_issue or "dietary" in normalized_issue:
                return RefundEligibilityResult(
                    eligible=True,
                    refund_percentage=100.0,
                    refund_amount=round(order.order_amount, 2),
                    reason="CRITICAL DIETARY VIOLATION: Non-vegetarian or restricted food delivered in place of vegetarian meal. 100% full order refund eligible.",
                    applicable_rule="POL-WRG-005 Section 2: Critical Dietary Safety Guarantee",
                    required_next_action="Confirm immediate simulated full-order refund request and quality complaint ticket.",
                    order_id=clean_order_id,
                    item_name=item_name,
                )

            first_item = order.ordered_items[0] if order.ordered_items else {}
            refund_amt = round(float(first_item.get("subtotal", order.order_amount * 0.5)), 2)
            item_lbl = item_name or first_item.get("item_name", "Item")
            return RefundEligibilityResult(
                eligible=True,
                refund_percentage=100.0,
                refund_amount=refund_amt,
                reason=f"100% refund eligible for incorrect item '{item_lbl}' reported within 24 hours.",
                applicable_rule="POL-WRG-005 Section 3: Wrong Item Replacement or Refund",
                required_next_action=f"Confirm refund request of ₹{refund_amt:.2f}.",
                order_id=clean_order_id,
                item_name=item_lbl,
            )

        # 3. CANCELLATION RULE
        if "cancel" in normalized_issue:
            if order_status == "Placed":
                return RefundEligibilityResult(
                    eligible=True,
                    refund_percentage=100.0,
                    refund_amount=round(order.order_amount, 2),
                    reason="Order is in 'Placed' stage before kitchen preparation has started.",
                    applicable_rule="POL-CAN-002 Stage 1: Full Refund Cancellation",
                    required_next_action="Customer must confirm cancellation to trigger 100% refund.",
                    order_id=clean_order_id,
                )
            if order_status == "Preparing":
                refund_amt = round(order.order_amount * 0.50, 2)
                return RefundEligibilityResult(
                    eligible=True,
                    refund_percentage=50.0,
                    refund_amount=refund_amt,
                    reason="Order is currently 'Preparing'. 50% kitchen preparation fee is deducted.",
                    applicable_rule="POL-CAN-002 Stage 2: Partial Refund with Preparation Fee",
                    required_next_action="Customer must confirm deduction of 50% fee before cancellation.",
                    order_id=clean_order_id,
                )
            if order_status == "Cancelled":
                return RefundEligibilityResult(
                    eligible=False,
                    refund_percentage=0.0,
                    refund_amount=0.0,
                    reason=f"Order {clean_order_id} is already cancelled.",
                    applicable_rule="POL-CAN-002 Stage 5: Repeat Cancellation Prevention",
                    required_next_action="Check your payment account or wallet for refund status.",
                    order_id=clean_order_id,
                )
            return RefundEligibilityResult(
                eligible=False,
                refund_percentage=0.0,
                refund_amount=0.0,
                reason=f"Order is '{order_status}'. Cancellation and refund are not permitted once rider is on the way or delivered.",
                applicable_rule="POL-CAN-002 Stage 3 & 4: In-Transit Restriction",
                required_next_action="Wait for delivery or report an item defect after delivery.",
                order_id=clean_order_id,
            )

        # 4. DUPLICATE OR FAILED PAYMENT
        if "duplicate" in normalized_issue or "payment" in normalized_issue:
            return RefundEligibilityResult(
                eligible=True,
                refund_percentage=100.0,
                refund_amount=round(order.order_amount, 2),
                reason="Duplicate payment transaction eligible for automatic reversal.",
                applicable_rule="POL-REF-001 Section 2E: Duplicate Payment Reversal",
                required_next_action="Confirm simulated duplicate-payment refund request for 3-5 business day reversal.",
                order_id=clean_order_id,
            )

        # 5. FOOD QUALITY / DAMAGED / SPILLED / STALE FOOD (4-hour window, Delivered required)
        if any(k in normalized_issue for k in ["quality", "spill", "stale", "damage", "tamper"]):
            if order_status != "Delivered":
                return RefundEligibilityResult(
                    eligible=False,
                    refund_percentage=0.0,
                    refund_amount=0.0,
                    reason=f"Order {clean_order_id} is currently '{order_status}', not 'Delivered'. Food quality or damage claims require delivery first.",
                    applicable_rule="POL-REF-001 Section 2C: Delivery Prerequisite",
                    required_next_action="Report the issue after delivery arrives.",
                    order_id=clean_order_id,
                )

            if hours_since_delivery > 4.0:
                return RefundEligibilityResult(
                    eligible=False,
                    refund_percentage=0.0,
                    refund_amount=0.0,
                    reason=f"Food quality issues must be reported within 4 hours of delivery ({hours_since_delivery:.1f} hours elapsed).",
                    applicable_rule="POL-REF-001 Section 2C: 4-Hour Food Quality Window",
                    required_next_action="Complaints after 4 hours require manual support review.",
                    order_id=clean_order_id,
                )

            pct = 100.0 if ("damage" in normalized_issue or "tamper" in normalized_issue) else 75.0
            refund_amt = round(order.order_amount * (pct / 100.0), 2)
            return RefundEligibilityResult(
                eligible=True,
                refund_percentage=pct,
                refund_amount=refund_amt,
                reason="Food quality or packaging defect reported within 4-hour window.",
                applicable_rule="POL-REF-001 Section 2C: Defect & Spillage Compensation",
                required_next_action=f"Confirm simulated refund request of ₹{refund_amt:.2f}.",
                order_id=clean_order_id,
            )

        # Fallback general inquiry
        return RefundEligibilityResult(
            eligible=False,
            refund_percentage=0.0,
            refund_amount=0.0,
            reason=f"Issue category '{issue_type}' does not meet automatic refund criteria.",
            applicable_rule="POL-REF-001: General Review",
            required_next_action="Specify missing item, wrong item, dietary violation, quality issue, or duplicate payment.",
            order_id=clean_order_id,
        )

    @staticmethod
    def submit_refund_request(
        order_id: str,
        customer_id: str,
        issue_type: str,
        item_name: Optional[str] = None,
        hours_since_delivery: Optional[float] = None,
        is_dietary_violation: bool = False,
        idempotency_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Execute Step 9-11 of Refund Workflow ONLY after customer confirmation.
        Performs DB revalidation, enforces idempotency/duplicate protection, and logs a
        clearly labeled simulated demonstration refund request.
        """
        eval_res = RefundService.evaluate_refund(
            order_id=order_id,
            customer_id=customer_id,
            issue_type=issue_type,
            item_name=item_name,
            hours_since_delivery=hours_since_delivery,
            is_dietary_violation=is_dietary_violation,
        )

        if not eval_res.eligible:
            return {
                "success": False,
                "duplicate": eval_res.existing_refund is not None,
                "evaluation": eval_res.to_dict(),
                "refund_record": eval_res.existing_refund,
                "message": eval_res.reason,
            }

        order = get_order_by_id(order_id.strip().upper())
        if not order or order.customer_id != customer_id.strip():
            return {
                "success": False,
                "duplicate": False,
                "evaluation": eval_res.to_dict(),
                "refund_record": None,
                "message": "I couldn't find that order in your account. Please check your Order ID and try again.",
            }

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        refund_id = f"REF-{uuid.uuid4().hex[:6].upper()}"
        txn_ref = f"SIM-TXN-{uuid.uuid4().hex[:8].upper()}"
        idem_key = idempotency_key or f"{order.order_id}:{customer_id.strip()}:{issue_type.strip().lower()}"
        timeline = _processing_timeline_for_payment(order.payment_method)

        record = RefundRecord(
            refund_id=refund_id,
            idempotency_key=idem_key,
            order_id=order.order_id,
            customer_id=order.customer_id,
            issue_category=issue_type.strip().lower(),
            affected_item=eval_res.item_name or item_name,
            eligible_amount=eval_res.refund_amount,
            approved_amount=eval_res.refund_amount,
            refund_percentage=eval_res.refund_percentage,
            refund_status="APPROVED_DEMO",
            transaction_reference=txn_ref,
            processing_timeline=timeline,
            reason=eval_res.reason,
            created_at=now_str,
            updated_at=now_str,
            is_simulated=True,
        )

        mark_refunded = eval_res.refund_percentage >= 100.0 and eval_res.refund_amount >= round(order.order_amount, 2)
        tx_res = create_refund_transaction(record, mark_order_refunded=mark_refunded)
        saved_rec = tx_res["record"]

        if tx_res["duplicate"]:
            return {
                "success": False,
                "duplicate": True,
                "evaluation": eval_res.to_dict(),
                "refund_record": saved_rec.to_dict(),
                "message": (
                    f"Duplicate refund prevented — refund request **`{saved_rec.refund_id}`** (₹{saved_rec.approved_amount:.2f}, status {saved_rec.refund_status}, ref `{saved_rec.transaction_reference}`) already exists for order **{order.order_id}**."
                ),
            }

        card = {
            "card_type": "refund",
            "refund_id": saved_rec.refund_id,
            "order_id": saved_rec.order_id,
            "eligible_amount": saved_rec.eligible_amount,
            "approved_amount": saved_rec.approved_amount,
            "refund_percentage": saved_rec.refund_percentage,
            "refund_status": saved_rec.refund_status,
            "transaction_reference": saved_rec.transaction_reference,
            "processing_timeline": saved_rec.processing_timeline,
            "is_simulated": True,
        }

        return {
            "success": True,
            "duplicate": False,
            "evaluation": eval_res.to_dict(),
            "refund_record": saved_rec.to_dict(),
            "card": card,
            "message": (
                f"✅ Simulated demo refund request **`{saved_rec.refund_id}`** logged for order **{saved_rec.order_id}** "
                f"(₹{saved_rec.approved_amount:.2f}, Status: {saved_rec.refund_status}, Ref: `{saved_rec.transaction_reference}`, Est. {saved_rec.processing_timeline}; no real bank transfer occurs in demo mode)."
            ),
        }

    @staticmethod
    def get_customer_refunds(customer_id: str, order_id: Optional[str] = None) -> list:
        if order_id:
            return [r.to_dict() for r in get_refunds_by_order(order_id, customer_id)]
        return [r.to_dict() for r in get_refunds_by_customer(customer_id)]


# Global singleton instance
refund_service = RefundService()
