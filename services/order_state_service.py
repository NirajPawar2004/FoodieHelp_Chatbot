"""
Centralized Order-State Management & Final Response Consistency Validator for FoodieHelp AI.
Treats the SQLite database as the single authoritative source of order state, generates
non-contradictory status views/timelines, and validates every response against verified facts.
"""

from __future__ import annotations

import re
from typing import Dict, Any, List, Optional

from database.models import Order, RefundRecord, SupportTicket
from database.db import get_refunds_by_order


ACTIVE_STATUSES = {"Placed", "Preparing", "Out for Delivery"}
TERMINAL_STATUSES = {"Delivered", "Cancelled", "Refunded"}


def normalize_order_status(status: Optional[str]) -> str:
    """Canonicalize database order status strings."""
    if not status:
        return "Placed"
    s = status.strip().lower()
    mapping = {
        "placed": "Placed",
        "confirmed": "Placed",
        "preparing": "Preparing",
        "out for delivery": "Out for Delivery",
        "out_for_delivery": "Out for Delivery",
        "delivered": "Delivered",
        "cancelled": "Cancelled",
        "canceled": "Cancelled",
        "refunded": "Refunded",
    }
    return mapping.get(s, status.strip())


def build_delivery_timeline(order: Order, refunds: Optional[List[RefundRecord]] = None) -> Dict[str, Any]:
    """
    Build stage timeline strictly backed by verified backend order & refund state.
    Uses distinct timelines for active/delivered vs Cancelled vs Refunded orders.
    """
    status = normalize_order_status(order.order_status)
    refunds = refunds or []
    latest_refund = refunds[0] if refunds else None

    if status == "Cancelled":
        has_refund = bool(latest_refund or (order.refund_amount and order.refund_amount > 0) or order.refund_status)
        return {
            "mode": "cancelled",
            "stages": [
                {"label": "Order placed", "state": "completed", "detail": order.order_date_time},
                {"label": "Cancelled", "state": "current" if not has_refund else "completed", "detail": order.cancelled_at or "Confirmed"},
                {
                    "label": "Refund processed" if has_refund else "No future delivery",
                    "state": "completed" if has_refund else "terminal",
                    "detail": (
                        f"₹{order.refund_amount:.2f} ({order.refund_status})"
                        if has_refund
                        else "Order stopped"
                    ),
                },
            ],
        }

    if status == "Refunded":
        ref_amt = latest_refund.approved_amount if latest_refund else order.refund_amount
        ref_status = latest_refund.refund_status if latest_refund else (order.refund_status or "APPROVED_DEMO")
        return {
            "mode": "refunded",
            "stages": [
                {"label": "Order placed", "state": "completed", "detail": order.order_date_time},
                {"label": "Completed / Closed", "state": "completed", "detail": order.delivered_at or order.cancelled_at or "Verified"},
                {"label": "Refund recorded", "state": "completed", "detail": f"₹{ref_amt:.2f}"},
                {"label": ref_status.replace("_", " ").title(), "state": "current", "detail": latest_refund.processing_timeline if latest_refund else "Per payment policy"},
            ],
        }

    stage_defs = [
        ("Order placed", "Placed"),
        ("Confirmed", "Placed"),
        ("Preparing", "Preparing"),
        ("Picked up", "Out for Delivery"),
        ("Out for delivery", "Out for Delivery"),
        ("Delivered", "Delivered"),
    ]
    progress_rank = {"Placed": 1, "Preparing": 2, "Out for Delivery": 4, "Delivered": 5}
    cur_idx = progress_rank.get(status, 0)

    stages = []
    for idx, (label, _) in enumerate(stage_defs):
        if status == "Delivered":
            state = "completed"
        elif idx < cur_idx:
            state = "completed"
        elif idx == cur_idx:
            state = "current"
        else:
            state = "upcoming"
        stages.append({"label": label, "state": state})

    return {"mode": "standard", "stages": stages}


def _processing_timeline_for_payment(payment_method: str) -> str:
    pm = (payment_method or "").lower()
    if "wallet" in pm or "foodiepay" in pm:
        return "Instant (within 15 minutes) to FoodiePay Wallet"
    if "upi" in pm:
        return "24 to 48 hours to your UPI account"
    return "3 to 5 business days to your original payment method"


def build_order_view(order: Order, refunds: Optional[List[RefundRecord]] = None, lang: str = "en") -> Dict[str, Any]:
    """
    Build authoritative order status view, interactive OrderCard payload, and status-specific summary.
    Guarantees Cancelled, Delivered, and Refunded orders NEVER surface an ETA or future delivery promise.
    """
    status = normalize_order_status(order.order_status)
    refunds = refunds if refunds is not None else get_refunds_by_order(order.order_id, order.customer_id)
    latest_refund = refunds[0] if refunds else None
    timeline = build_delivery_timeline(order, refunds)

    # Strictly compute allowed ETA and status message per DB state
    eta: Optional[str] = None
    summary: str = ""
    actions: List[Dict[str, str]] = []

    if status == "Placed":
        eta = order.estimated_delivery_time or "20-35 mins"
        summary = (
            f"Order **#{order.order_id}** from **{order.restaurant_name}** is confirmed (**Placed**) — "
            f"₹{order.order_amount:.2f}, estimated delivery in **{eta}**."
        )
        actions = [
            {"label": "Cancel Order", "prompt": f"Cancel order {order.order_id}"},
            {"label": "Check Items", "prompt": f"Details of {order.order_id}"},
        ]

    elif status == "Preparing":
        eta = order.estimated_delivery_time or "20-35 mins"
        summary = (
            f"Order **#{order.order_id}** from **{order.restaurant_name}** is currently **Preparing** in the kitchen — "
            f"₹{order.order_amount:.2f}, estimated delivery in **{eta}**."
        )
        actions = [
            {"label": "Cancel Order (50% Refund)", "prompt": f"Cancel order {order.order_id}"},
            {"label": "Speak to Human", "prompt": f"Speak to human about {order.order_id}"},
        ]

    elif status == "Out for Delivery":
        eta = order.estimated_delivery_time or "10-20 mins"
        summary = (
            f"Order **#{order.order_id}** from **{order.restaurant_name}** is **Out for Delivery** to {order.delivery_address} — "
            f"₹{order.order_amount:.2f}, estimated arrival in **{eta}**."
        )
        actions = [
            {"label": "Late Delivery Help", "prompt": f"My order {order.order_id} is late"},
            {"label": "Speak to Human", "prompt": f"Speak to human about {order.order_id}"},
        ]

    elif status == "Delivered":
        eta = None  # NEVER expose an ETA for Delivered orders
        delivered_time = order.delivered_at or order.order_date_time
        summary = (
            f"Order **#{order.order_id}** from **{order.restaurant_name}** was **Delivered** on **{delivered_time}** "
            f"(₹{order.order_amount:.2f}) — need help with a missing, wrong, or quality issue?"
        )
        actions = [
            {"label": "Missing Item", "prompt": f"Missing item in {order.order_id}"},
            {"label": "Wrong Food", "prompt": f"Wrong food in {order.order_id}"},
            {"label": "Request Refund", "prompt": f"Refund for {order.order_id}"},
        ]

    elif status == "Cancelled":
        eta = None  # NEVER expose an ETA for Cancelled orders
        reason = order.cancellation_reason or "Cancellation recorded in system"
        if latest_refund:
            refund_note = f"Refund status: {latest_refund.refund_status} (₹{latest_refund.approved_amount:.2f}, ref `{latest_refund.transaction_reference}`)"
        elif order.refund_status or order.refund_amount > 0:
            refund_note = f"Refund status: {order.refund_status or 'Recorded'} (₹{order.refund_amount:.2f})"
        else:
            refund_note = f"If any pre-payment applied ({order.payment_method}), refunds reflect in {_processing_timeline_for_payment(order.payment_method)}"
        summary = (
            f"Order **#{order.order_id}** ({order.restaurant_name}) is **Cancelled** ({reason}) and will not be delivered — {refund_note}."
        )
        actions = [
            {"label": "Refund Status", "prompt": f"What about refund for {order.order_id}?"},
            {"label": "Speak to Human", "prompt": f"Speak to human about {order.order_id}"},
        ]

    elif status == "Refunded":
        eta = None  # NEVER expose an ETA for Refunded orders
        ref_amt = latest_refund.approved_amount if latest_refund else order.refund_amount
        ref_status = latest_refund.refund_status if latest_refund else (order.refund_status or "APPROVED_DEMO")
        ref_txn = latest_refund.transaction_reference if latest_refund else (order.refund_reference or "N/A")
        ref_timeline = latest_refund.processing_timeline if latest_refund else _processing_timeline_for_payment(order.payment_method)
        summary = (
            f"Order **#{order.order_id}** ({order.restaurant_name}) is **Refunded** for **₹{ref_amt:.2f}** "
            f"(Status: {ref_status}, Ref: `{ref_txn}`, Timeline: {ref_timeline})."
        )
        actions = [
            {"label": "View Other Orders", "prompt": "View my recent orders"},
            {"label": "Speak to Human", "prompt": f"Speak to human about {order.order_id}"},
        ]

    else:
        summary = f"Order **#{order.order_id}** ({order.restaurant_name}) currently has status `{status}` (₹{order.order_amount:.2f})."

    # Translate brief status text for Hindi/Hinglish if requested while keeping IDs/amounts identical
    if lang == "hi":
        summary = _localize_order_summary_hi(status, order, eta, latest_refund)
    elif lang == "hinglish":
        summary = _localize_order_summary_hinglish(status, order, eta, latest_refund)

    card = {
        "card_type": "order",
        "order_id": order.order_id,
        "restaurant_name": order.restaurant_name,
        "status": status,
        "order_amount": round(float(order.order_amount), 2),
        "order_date_time": order.order_date_time,
        "payment_method": order.payment_method,
        "delivery_address": order.delivery_address,
        "estimated_delivery_time": eta,
        "delivered_at": order.delivered_at if status == "Delivered" else None,
        "cancellation_reason": order.cancellation_reason if status == "Cancelled" else None,
        "cancelled_at": order.cancelled_at if status == "Cancelled" else None,
        "refund_status": (latest_refund.refund_status if latest_refund else order.refund_status),
        "refund_amount": round(float(latest_refund.approved_amount if latest_refund else order.refund_amount), 2),
        "refund_reference": (latest_refund.transaction_reference if latest_refund else order.refund_reference),
        "ordered_items": order.ordered_items,
        "timeline": timeline,
        "actions": actions,
    }

    return {
        "success": True,
        "order_id": order.order_id,
        "restaurant_name": order.restaurant_name,
        "order_status": status,
        "order_amount": round(float(order.order_amount), 2),
        "estimated_delivery_time": eta,
        "order_date_time": order.order_date_time,
        "delivered_at": order.delivered_at if status == "Delivered" else None,
        "cancellation_reason": order.cancellation_reason if status == "Cancelled" else None,
        "cancelled_at": order.cancelled_at if status == "Cancelled" else None,
        "refund_status": card["refund_status"],
        "refund_amount": card["refund_amount"],
        "refund_reference": card["refund_reference"],
        "items_count": len(order.ordered_items),
        "message": summary,
        "card": card,
    }


def _localize_order_summary_hi(status: str, order: Order, eta: Optional[str], latest_refund: Optional[RefundRecord]) -> str:
    if status == "Placed":
        return f"आपका ऑर्डर **#{order.order_id}** ({order.restaurant_name}) कन्फर्म (**Placed**) है — ₹{order.order_amount:.2f}, अनुमानित डिलीवरी: **{eta}**।"
    if status == "Preparing":
        return f"आपका ऑर्डर **#{order.order_id}** ({order.restaurant_name}) अभी किचन में तैयार हो रहा है (**Preparing**) — ₹{order.order_amount:.2f}, अनुमानित समय: **{eta}**।"
    if status == "Out for Delivery":
        return f"आपका ऑर्डर **#{order.order_id}** ({order.restaurant_name}) डिलीवरी के लिए निकल चुका है (**Out for Delivery**) — ₹{order.order_amount:.2f}, अनुमानित समय: **{eta}**।"
    if status == "Delivered":
        dt = order.delivered_at or order.order_date_time
        return f"आपका ऑर्डर **#{order.order_id}** ({order.restaurant_name}) **{dt}** को **Delivered** हो चुका है (₹{order.order_amount:.2f})।"
    if status == "Cancelled":
        reason = order.cancellation_reason or "ऑर्डर रद्द हो चुका है"
        return f"आपका ऑर्डर **#{order.order_id}** ({order.restaurant_name}) **Cancelled** है ({reason}) और डिलीवर नहीं होगा।"
    if status == "Refunded":
        amt = latest_refund.approved_amount if latest_refund else order.refund_amount
        ref = latest_refund.transaction_reference if latest_refund else (order.refund_reference or "N/A")
        return f"आपका ऑर्डर **#{order.order_id}** **Refunded** है — राशि **₹{amt:.2f}**, रेफ़रेंस `{ref}`।"
    return f"ऑर्डर **#{order.order_id}** की स्थिति `{status}` है।"


def _localize_order_summary_hinglish(status: str, order: Order, eta: Optional[str], latest_refund: Optional[RefundRecord]) -> str:
    if status == "Placed":
        return f"Aapka order **#{order.order_id}** ({order.restaurant_name}) **Placed** hai — ₹{order.order_amount:.2f}, ETA: **{eta}**."
    if status == "Preparing":
        return f"Aapka order **#{order.order_id}** ({order.restaurant_name}) kitchen mein **Preparing** stage mein hai — ₹{order.order_amount:.2f}, ETA: **{eta}**."
    if status == "Out for Delivery":
        return f"Aapka order **#{order.order_id}** ({order.restaurant_name}) **Out for Delivery** hai — ₹{order.order_amount:.2f}, ETA: **{eta}**."
    if status == "Delivered":
        dt = order.delivered_at or order.order_date_time
        return f"Aapka order **#{order.order_id}** ({order.restaurant_name}) **{dt}** ko **Delivered** ho chuka hai (₹{order.order_amount:.2f})."
    if status == "Cancelled":
        reason = order.cancellation_reason or "Order cancel ho chuka hai"
        return f"Aapka order **#{order.order_id}** ({order.restaurant_name}) **Cancelled** hai ({reason}) aur deliver nahi hoga."
    if status == "Refunded":
        amt = latest_refund.approved_amount if latest_refund else order.refund_amount
        ref = latest_refund.transaction_reference if latest_refund else (order.refund_reference or "N/A")
        return f"Aapka order **#{order.order_id}** **Refunded** hai — ₹{amt:.2f}, Reference: `{ref}`."
    return f"Order **#{order.order_id}** abhi `{status}` status mein hai."


# --- Final Consistency Validator (Phases 1 & 4) ---

_CONTRADICTORY_ETA_PATTERN = re.compile(
    r"(?:eta\s*:|\bestimated\s+(?:delivery|arrival)\b|\bwill\s+(?:still\s+)?arrive\b|\bwill\s+be\s+delivered\b|\barrive\s+within\b|\bon\s+the\s+way\b|\bwithin\s+\d+\s*[-–to]*\s*\d*\s*min)",
    re.IGNORECASE,
)

_FAKE_ACTION_PATTERNS = [
    ("refund_created", re.compile(r"\b(?:immediately\s+issuing|have\s+issued|we\s+have\s+initiated|issued\s+a\s+\d+%?\s*refund|processed\s+(?:your\s+)?refund|refund\s+has\s+been\s+issued)\b", re.IGNORECASE)),
    ("order_cancelled", re.compile(r"\b(?:has\s+been\s+(?:successfully\s+)?cancelled|we\s+have\s+cancelled\s+your\s+order)\b", re.IGNORECASE)),
    ("complaint_created", re.compile(r"\b(?:lodging\s+a\s+formal\s+complaint|lodged\s+a\s+formal\s+complaint|have\s+logged\s+your\s+complaint)\b", re.IGNORECASE)),
    ("agent_assigned", re.compile(r"\b(?:assigned\s+a\s+delivery\s+(?:agent|partner)|contacted\s+the\s+restaurant)\b", re.IGNORECASE)),
    ("escalated", re.compile(r"\b(?:have\s+escalated|transferred\s+your\s+case)\b", re.IGNORECASE)),
    ("payment_processed", re.compile(r"\b(?:payment\s+has\s+been\s+transferred|money\s+has\s+been\s+transferred)\b", re.IGNORECASE)),
]


def validate_response_consistency(
    response_text: str,
    verified_order: Optional[Order] = None,
    verified_actions: Optional[set] = None,
    lang: str = "en",
) -> Dict[str, Any]:
    """
    Inspect generated output against authoritative DB state and actual executed backend actions.
    Blocks contradictory ETA/arrival promises on terminal orders and unverified action claims.
    """
    verified_actions = verified_actions or set()
    issues: List[str] = []
    text = response_text or ""

    # 1. Prevent contradictory ETA/delivery claims on Cancelled / Delivered / Refunded orders
    if verified_order:
        status = normalize_order_status(verified_order.order_status)
        if status in TERMINAL_STATUSES:
            # Allow explicit negation like "will not be delivered" / "cannot be delivered", flag positive arrival/ETA claims
            negated = bool(re.search(r"\bwill\s+not\s+(?:be\s+delivered|arrive)\b|\bnot\s+arrive\b|\bno\s+longer\b", text, re.IGNORECASE))
            if not negated and _CONTRADICTORY_ETA_PATTERN.search(text):
                issues.append(f"contradictory_eta_for_{status.lower()}")
                view = build_order_view(verified_order, lang=lang)
                return {
                    "valid": False,
                    "issues": issues,
                    "sanitized_text": view["message"],
                }

    # 2. Prevent AI hallucinated transaction / action confirmations without verified backend write
    for required_action, pattern in _FAKE_ACTION_PATTERNS:
        if required_action not in verified_actions and pattern.search(text):
            issues.append(f"unverified_action_{required_action}")
            if verified_order:
                safe_msg = (
                    f"Order **#{verified_order.order_id}** is `{verified_order.order_status}` — "
                    "please confirm which issue applies and confirm before I submit a verified demo refund or support request."
                )
            else:
                safe_msg = (
                    "I haven't submitted any refund or complaint yet — please share your Order ID and issue details so I can verify eligibility with our system first."
                )
            return {
                "valid": False,
                "issues": issues,
                "sanitized_text": safe_msg,
            }

    return {"valid": True, "issues": [], "sanitized_text": text}
