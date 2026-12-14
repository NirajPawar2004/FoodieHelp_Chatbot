"""
Order Service for FoodieHelp AI
Provides authoritative order lookup, strict customer ownership isolation,
status-specific views, multi-order resolution, and confirmation-gated cancellations.
"""

from __future__ import annotations

from typing import Dict, Any, List, Optional
from datetime import datetime

from database.db import (
    get_order_by_id,
    get_orders_by_customer,
    get_refunds_by_order,
    update_order_status,
)
from database.models import CancellationResult
from services.order_state_service import build_order_view, normalize_order_status


ORDER_NOT_IN_ACCOUNT_MSG = (
    "I couldn't find that order in your account. Please check your Order ID and try again."
)


class OrderService:
    """Manages order inquiries, security isolation, and status transitions."""

    @staticmethod
    def get_order_status(order_id: str, customer_id: str, lang: str = "en") -> Dict[str, Any]:
        """
        Lookup order status from database with customer ownership verification.
        Never reveals whether an inaccessible order belongs to another customer.
        """
        clean_order_id = order_id.strip().upper()
        clean_cust_id = customer_id.strip()

        order = get_order_by_id(clean_order_id)
        if not order:
            return {
                "success": False,
                "error": "ORDER_NOT_FOUND",
                "order_id": clean_order_id,
                "message": ORDER_NOT_IN_ACCOUNT_MSG,
            }

        if order.customer_id != clean_cust_id:
            return {
                "success": False,
                "error": "UNAUTHORIZED_ACCESS",
                "order_id": clean_order_id,
                "message": ORDER_NOT_IN_ACCOUNT_MSG,
            }

        refunds = get_refunds_by_order(order.order_id, clean_cust_id)
        return build_order_view(order, refunds=refunds, lang=lang)

    @staticmethod
    def get_multiple_orders_status(order_ids: List[str], customer_id: str, lang: str = "en") -> Dict[str, Any]:
        """Resolve multiple order IDs individually while preserving customer authorization boundaries."""
        results: List[Dict[str, Any]] = []
        cards: List[Dict[str, Any]] = []
        for oid in order_ids:
            view = OrderService.get_order_status(oid, customer_id, lang=lang)
            results.append(view)
            if view.get("success") and view.get("card"):
                cards.append(view["card"])
        return {"results": results, "cards": cards}

    @staticmethod
    def get_order_details(order_id: str, customer_id: str) -> Dict[str, Any]:
        """Retrieve full details of an order with strict customer ownership validation."""
        clean_order_id = order_id.strip().upper()
        clean_cust_id = customer_id.strip()

        order = get_order_by_id(clean_order_id)
        if not order:
            return {
                "success": False,
                "error": "ORDER_NOT_FOUND",
                "message": ORDER_NOT_IN_ACCOUNT_MSG,
            }

        if order.customer_id != clean_cust_id:
            return {
                "success": False,
                "error": "UNAUTHORIZED_ACCESS",
                "message": ORDER_NOT_IN_ACCOUNT_MSG,
            }

        refunds = get_refunds_by_order(order.order_id, clean_cust_id)
        view = build_order_view(order, refunds=refunds)
        return {
            "success": True,
            "order": order.to_dict(),
            "card": view["card"],
            "message": view["message"],
        }

    @staticmethod
    def get_customer_orders(customer_id: str) -> List[Dict[str, Any]]:
        """List all orders associated with a customer (clearing ETA for terminal states)."""
        orders = get_orders_by_customer(customer_id.strip())
        out: List[Dict[str, Any]] = []
        for o in orders:
            d = o.to_dict()
            if normalize_order_status(o.order_status) in {"Delivered", "Cancelled", "Refunded"}:
                d["estimated_delivery_time"] = None
            out.append(d)
        return out

    @staticmethod
    def process_cancellation(
        order_id: str,
        customer_id: str,
        confirmed: bool = False,
        reason: Optional[str] = None
    ) -> CancellationResult:
        """
        Simulate order cancellation under strict business policies:
        - 'Placed': 100% refund, cancellable with confirmation.
        - 'Preparing': 50% refund (50% kitchen fee), cancellable with confirmation.
        - 'Out for Delivery' / 'Delivered' / 'Cancelled' / 'Refunded': Cannot be cancelled.
        """
        clean_order_id = order_id.strip().upper()
        clean_cust_id = customer_id.strip()

        order = get_order_by_id(clean_order_id)
        if not order or order.customer_id != clean_cust_id:
            return CancellationResult(
                success=False,
                order_id=clean_order_id,
                previous_status="Unknown",
                current_status="Unknown",
                refund_percentage=0.0,
                refund_amount=0.0,
                message=ORDER_NOT_IN_ACCOUNT_MSG,
            )

        current_status = normalize_order_status(order.order_status)

        if current_status == "Cancelled":
            reason_note = f" ({order.cancellation_reason})" if order.cancellation_reason else ""
            return CancellationResult(
                success=False,
                order_id=clean_order_id,
                previous_status="Cancelled",
                current_status="Cancelled",
                refund_percentage=0.0,
                refund_amount=0.0,
                message=f"Order {clean_order_id} was already cancelled{reason_note} and will not be delivered.",
            )

        if current_status == "Refunded":
            return CancellationResult(
                success=False,
                order_id=clean_order_id,
                previous_status="Refunded",
                current_status="Refunded",
                refund_percentage=0.0,
                refund_amount=0.0,
                message=f"Order {clean_order_id} is already Refunded (₹{order.refund_amount:.2f}) and cannot be cancelled.",
            )

        if current_status == "Out for Delivery":
            return CancellationResult(
                success=False,
                order_id=clean_order_id,
                previous_status=current_status,
                current_status=current_status,
                refund_percentage=0.0,
                refund_amount=0.0,
                message=(
                    f"Order {clean_order_id} cannot be cancelled because it is already **Out for Delivery** — contact us after delivery if you need assistance."
                ),
            )

        if current_status == "Delivered":
            return CancellationResult(
                success=False,
                order_id=clean_order_id,
                previous_status=current_status,
                current_status=current_status,
                refund_percentage=0.0,
                refund_amount=0.0,
                message=(
                    f"Order {clean_order_id} cannot be cancelled because it has already been **Delivered** — share any missing or wrong item issue to check refund eligibility."
                ),
            )

        if current_status == "Placed":
            refund_pct = 100.0
            refund_amt = round(order.order_amount, 2)
            policy_notice = (
                f"Order **{clean_order_id}** is **Placed**, so under our Cancellation Policy "
                f"you qualify for a **100% full refund** (**₹{refund_amt:.2f}**)."
            )
        elif current_status == "Preparing":
            refund_pct = 50.0
            refund_amt = round(order.order_amount * 0.50, 2)
            policy_notice = (
                f"Order **{clean_order_id}** is **Preparing**, so under our Cancellation Policy a 50% kitchen fee applies "
                f"for a **50% partial refund** (**₹{refund_amt:.2f}**)."
            )
        else:
            return CancellationResult(
                success=False,
                order_id=clean_order_id,
                previous_status=current_status,
                current_status=current_status,
                refund_percentage=0.0,
                refund_amount=0.0,
                message=f"Order status '{current_status}' is not eligible for cancellation.",
            )

        if not confirmed:
            return CancellationResult(
                success=False,
                order_id=clean_order_id,
                previous_status=current_status,
                current_status=current_status,
                refund_percentage=refund_pct,
                refund_amount=refund_amt,
                message=(
                    f"{policy_notice} ⚠️ **Confirmation Required:** Reply **'Confirm Cancel'** to cancel **{clean_order_id}**."
                ),
            )

        # Re-read DB immediately before mutation (consequential action revalidation)
        latest_order = get_order_by_id(clean_order_id)
        if not latest_order or normalize_order_status(latest_order.order_status) not in {"Placed", "Preparing"}:
            return CancellationResult(
                success=False,
                order_id=clean_order_id,
                previous_status=current_status,
                current_status=latest_order.order_status if latest_order else "Unknown",
                refund_percentage=0.0,
                refund_amount=0.0,
                message=f"Order {clean_order_id} changed state and can no longer be cancelled.",
            )

        cancellation_msg = reason or f"Customer requested cancellation during '{current_status}' stage."
        success = update_order_status(clean_order_id, "Cancelled", cancellation_reason=cancellation_msg)

        if not success:
            return CancellationResult(
                success=False,
                order_id=clean_order_id,
                previous_status=current_status,
                current_status=current_status,
                refund_percentage=0.0,
                refund_amount=0.0,
                message="Failed to update order status in database. Please try again.",
            )

        updated_order = get_order_by_id(clean_order_id)
        now_str = (updated_order.cancelled_at if updated_order and updated_order.cancelled_at else datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        view = build_order_view(updated_order) if updated_order else None

        return CancellationResult(
            success=True,
            order_id=clean_order_id,
            previous_status=current_status,
            current_status="Cancelled",
            refund_percentage=refund_pct,
            refund_amount=refund_amt,
            message=(
                f"✅ Order **{clean_order_id}** (previously {current_status}) has been cancelled for a **{refund_pct:.0f}% refund (₹{refund_amt:.2f})** via {order.payment_method} (at {now_str})."
            ),
            cancelled_at=now_str,
            order_data=view["card"] if view else None,
        )


# Global singleton instance
order_service = OrderService()
