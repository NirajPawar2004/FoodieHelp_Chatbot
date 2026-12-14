"""
Database Seeder for FoodieHelp AI
Initializes SQLite tables and seeds synthetic demo customers, orders, tickets, and refund demos.
Never destroys existing user data unless force_reseed=True is explicitly requested.
"""

from __future__ import annotations

import json
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional

from config.settings import settings
from database.db import get_connection, init_db


def _ensure_demo_refund_fixture(cursor) -> None:
    """Idempotently add the synthetic Refunded demo order/refund for CUST001 if absent."""
    has_cust = cursor.execute("SELECT 1 FROM customers WHERE customer_id = 'CUST001'").fetchone()
    if not has_cust:
        return
    refunded_at = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute(
        """
        INSERT OR IGNORE INTO orders (
            order_id, customer_id, customer_name, restaurant_name,
            ordered_items, order_amount, order_date_time, payment_method,
            order_status, estimated_delivery_time, delivery_address,
            cancellation_reason, cancelled_at, delivered_at,
            refund_status, refund_amount, refund_reference
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "ORD1056",
            "CUST001",
            "Aarav Sharma",
            "Green Bowl Bistro",
            json.dumps([{"item_name": "Paneer Tikka Bowl", "quantity": 1, "price": 349.0, "subtotal": 349.0}]),
            349.0,
            refunded_at,
            "UPI",
            "Refunded",
            "Refunded",
            "Flat 402, Sunshine Apartments, Indiranagar, Bengaluru",
            None,
            None,
            refunded_at,
            "APPROVED_DEMO",
            349.0,
            "SIM-TXN-1001",
        ),
    )
    cursor.execute(
        """
        INSERT OR IGNORE INTO refunds (
            refund_id, idempotency_key, order_id, customer_id, issue_category,
            affected_item, eligible_amount, approved_amount, refund_percentage,
            refund_status, transaction_reference, processing_timeline,
            is_simulated, reason, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "REF-1001",
            "seed-refund-ORD1056-CUST001",
            "ORD1056",
            "CUST001",
            "wrong_item",
            "Paneer Tikka Bowl",
            349.0,
            349.0,
            100.0,
            "APPROVED_DEMO",
            "SIM-TXN-1001",
            "24 to 48 hours (UPI)",
            1,
            "Demo simulated refund record for dietary violation.",
            refunded_at,
            refunded_at,
        ),
    )


def seed_database(db_path: Optional[Path] = None, force_reseed: bool = False) -> None:
    """Populate the database with fictional customers, orders, tickets, and demo refunds."""
    init_db(db_path)

    with get_connection(db_path) as conn:
        cursor = conn.cursor()

        existing_customers = cursor.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
        if existing_customers > 0 and not force_reseed:
            _ensure_demo_refund_fixture(cursor)
            conn.commit()
            print("Database already contains data. Skipping reseed (use force_reseed=True to overwrite).")
            return

        if force_reseed:
            cursor.execute("DELETE FROM chat_feedback")
            cursor.execute("DELETE FROM conversation_sessions")
            cursor.execute("DELETE FROM refunds")
            cursor.execute("DELETE FROM support_tickets")
            cursor.execute("DELETE FROM orders")
            cursor.execute("DELETE FROM customers")

        # 1. Load and insert customers
        customers_path = settings.SAMPLE_CUSTOMERS_FILE
        if not customers_path.exists():
            raise FileNotFoundError(f"Customer dataset not found at {customers_path}")

        with open(customers_path, "r", encoding="utf-8") as f:
            customers_data = json.load(f)

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for c in customers_data:
            cursor.execute(
                """
                INSERT OR REPLACE INTO customers (customer_id, name, email, phone, address, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (c["customer_id"], c["name"], c["email"], c["phone"], c["address"], c.get("created_at", now_str))
            )

        # 2. Load and insert orders
        orders_path = settings.SAMPLE_ORDERS_FILE
        if not orders_path.exists():
            raise FileNotFoundError(f"Orders dataset not found at {orders_path}")

        with open(orders_path, "r", encoding="utf-8") as f:
            orders_data = json.load(f)

        for o in orders_data:
            st = o["order_status"]
            delivered_at = o["order_date_time"] if st == "Delivered" else None
            eta = st if st in ("Delivered", "Cancelled", "Refunded") else o["estimated_delivery_time"]
            cursor.execute(
                """
                INSERT OR REPLACE INTO orders (
                    order_id, customer_id, customer_name, restaurant_name,
                    ordered_items, order_amount, order_date_time, payment_method,
                    order_status, estimated_delivery_time, delivery_address,
                    cancellation_reason, cancelled_at, delivered_at,
                    refund_status, refund_amount, refund_reference
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    o["order_id"],
                    o["customer_id"],
                    o["customer_name"],
                    o["restaurant_name"],
                    json.dumps(o["ordered_items"]),
                    float(o["order_amount"]),
                    o["order_date_time"],
                    o["payment_method"],
                    st,
                    eta,
                    o["delivery_address"],
                    o.get("cancellation_reason"),
                    o.get("cancelled_at"),
                    delivered_at,
                    None,
                    0.0,
                    None,
                )
            )

        # Synthetic Refunded demo order for CUST001 so all 6 states are testable out of the box
        _ensure_demo_refund_fixture(cursor)

        # 3. Seed initial realistic support tickets
        initial_tickets = [
            (
                "TIK-1001", "CUST001", "ORD1001", "Late Delivery",
                "Order delayed by over 45 minutes beyond delivery window due to rain.",
                "Medium", "RESOLVED", (datetime.now() - timedelta(days=2)).strftime("%Y-%m-%d %H:%M:%S"),
                (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S"),
                "Issued INR 100 late delivery compensation coupon to FoodiePay Wallet.",
                None, 0
            ),
            (
                "TIK-1002", "CUST003", "ORD1003", "Missing Item",
                "Customer reported missing Garlic Naan from their dinner order.",
                "High", "RESOLVED", (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S"),
                (datetime.now() - timedelta(hours=18)).strftime("%Y-%m-%d %H:%M:%S"),
                "Verified missing item with restaurant. Refunded INR 75 to UPI account.",
                None, 0
            ),
            (
                "TIK-1003", "CUST005", "ORD1005", "Wrong Item",
                "Ordered Veg Hakka Noodles but received Chicken Noodles (Dietary violation).",
                "Critical", "ESCALATED", (datetime.now() - timedelta(hours=3)).strftime("%Y-%m-%d %H:%M:%S"),
                (datetime.now() - timedelta(hours=2)).strftime("%Y-%m-%d %H:%M:%S"),
                "Escalated to Senior Quality Lead. Restaurant partner notified of audit.",
                None, 0
            ),
            (
                "TIK-1004", "CUST007", "ORD1007", "Cancellation Inquiry",
                "Customer wanted to know if cancellation fee applies while preparing.",
                "Low", "OPEN", (datetime.now() - timedelta(minutes=40)).strftime("%Y-%m-%d %H:%M:%S"),
                None, None, None, 0
            ),
            (
                "TIK-1005", "CUST010", "ORD1010", "Payment Issue",
                "Amount deducted twice during UPI transaction checkout.",
                "High", "IN_PROGRESS", (datetime.now() - timedelta(hours=5)).strftime("%Y-%m-%d %H:%M:%S"),
                None, "Duplicate payment under verification with payment gateway.",
                None, 0
            )
        ]

        for t in initial_tickets:
            cursor.execute(
                """
                INSERT OR REPLACE INTO support_tickets (
                    ticket_id, customer_id, order_id, issue_category,
                    description, priority, status, created_at, updated_at,
                    resolution_notes, assigned_agent, reopen_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                t
            )

        conn.commit()
        print(f"Database seeded successfully with {len(customers_data)} customers, {len(orders_data) + 1} orders, and {len(initial_tickets)} tickets.")


if __name__ == "__main__":
    seed_database(force_reseed=True)
