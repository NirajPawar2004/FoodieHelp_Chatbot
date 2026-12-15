"""
SQLite Database Layer for FoodieHelp AI
Manages thread-safe SQLite interactions, additive schema migrations, transactions,
and parameterized CRUD operations across customers, orders, refunds, tickets, and sessions.
"""

from __future__ import annotations

import sqlite3
import json
from pathlib import Path
from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta

from config.settings import settings
from database.models import (
    Customer,
    Order,
    SupportTicket,
    RefundRecord,
    ConversationMemory,
)


TICKET_STATUS_MAP = {
    "open": "OPEN",
    "in progress": "IN_PROGRESS",
    "in_progress": "IN_PROGRESS",
    "awaiting customer": "AWAITING_CUSTOMER",
    "awaiting_customer": "AWAITING_CUSTOMER",
    "escalated": "ESCALATED",
    "resolved": "RESOLVED",
    "closed": "CLOSED",
}


def normalize_ticket_status(status: Optional[str]) -> str:
    """Normalize ticket statuses into canonical uppercase identifiers."""
    if not status:
        return "OPEN"
    return TICKET_STATUS_MAP.get(status.strip().lower(), status.strip().upper().replace(" ", "_"))


def get_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    """Open a thread-safe SQLite connection with foreign keys and busy timeout enabled."""
    target_path = Path(db_path) if db_path else settings.DATABASE_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target_path), check_same_thread=False, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 10000;")
    return conn


def _ensure_column(conn: sqlite3.Connection, table_name: str, column_name: str, column_def: str) -> None:
    """Idempotently add a missing column to an existing table without touching existing data."""
    cols = {r["name"] for r in conn.execute(f"PRAGMA table_info({table_name})").fetchall()}
    if column_name not in cols:
        conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_def};")


def _create_pre_migration_backup(db_path: Path) -> Optional[Path]:
    """Create a safe SQLite online backup before running schema migrations on an existing DB."""
    if not db_path.exists() or db_path.stat().st_size == 0:
        return None
    backup_path = db_path.with_suffix(".pre_migration.bak")
    try:
        src = sqlite3.connect(str(db_path), timeout=10.0)
        dst = sqlite3.connect(str(backup_path), timeout=10.0)
        src.backup(dst)
        dst.close()
        src.close()
        return backup_path
    except Exception:
        return None


CURRENT_SCHEMA_VERSION = 2


def init_db(db_path: Optional[Path] = None) -> None:
    """Initialize tables, indexes, and non-destructive additive column migrations."""
    target_path = Path(db_path) if db_path else settings.DATABASE_PATH
    # Only create pre-migration backup if schema_meta is absent or older than CURRENT_SCHEMA_VERSION
    if target_path.exists() and target_path.stat().st_size > 0:
        try:
            with sqlite3.connect(str(target_path), timeout=5.0) as chk:
                has_meta = chk.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='schema_meta'"
                ).fetchone()
                cur_ver = 0
                if has_meta:
                    row = chk.execute("SELECT value FROM schema_meta WHERE key='schema_version'").fetchone()
                    cur_ver = int(row[0]) if row else 1
            if cur_ver < CURRENT_SCHEMA_VERSION:
                _create_pre_migration_backup(target_path)
        except Exception:
            pass

    with get_connection(db_path) as conn:
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS schema_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS customers (
                customer_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                email TEXT NOT NULL,
                phone TEXT NOT NULL,
                address TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS orders (
                order_id TEXT PRIMARY KEY,
                customer_id TEXT NOT NULL,
                customer_name TEXT NOT NULL,
                restaurant_name TEXT NOT NULL,
                ordered_items TEXT NOT NULL,
                order_amount REAL NOT NULL,
                order_date_time TEXT NOT NULL,
                payment_method TEXT NOT NULL,
                order_status TEXT NOT NULL,
                estimated_delivery_time TEXT NOT NULL,
                delivery_address TEXT NOT NULL,
                cancellation_reason TEXT,
                cancelled_at TEXT,
                delivered_at TEXT,
                refund_status TEXT,
                refund_amount REAL DEFAULT 0.0,
                refund_reference TEXT,
                FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
            );
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS support_tickets (
                ticket_id TEXT PRIMARY KEY,
                customer_id TEXT NOT NULL,
                order_id TEXT,
                issue_category TEXT NOT NULL,
                description TEXT NOT NULL,
                priority TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT,
                resolution_notes TEXT,
                assigned_agent TEXT,
                reopen_count INTEGER DEFAULT 0,
                FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
            );
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS refunds (
                refund_id TEXT PRIMARY KEY,
                idempotency_key TEXT UNIQUE NOT NULL,
                order_id TEXT NOT NULL,
                customer_id TEXT NOT NULL,
                issue_category TEXT NOT NULL,
                affected_item TEXT,
                eligible_amount REAL NOT NULL,
                approved_amount REAL NOT NULL,
                refund_percentage REAL NOT NULL,
                refund_status TEXT NOT NULL,
                transaction_reference TEXT NOT NULL,
                processing_timeline TEXT NOT NULL,
                is_simulated INTEGER NOT NULL DEFAULT 1,
                reason TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (order_id) REFERENCES orders(order_id),
                FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
            );
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS conversation_sessions (
                session_id TEXT NOT NULL,
                conversation_id TEXT NOT NULL,
                customer_id TEXT NOT NULL,
                current_intent TEXT,
                previous_intent TEXT,
                selected_order_id TEXT,
                selected_ticket_id TEXT,
                complaint_category TEXT,
                affected_food_item TEXT,
                workflow_step TEXT,
                pending_info TEXT,
                pending_confirmation TEXT,
                history TEXT,
                last_db_result TEXT,
                language_preference TEXT DEFAULT 'en',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                PRIMARY KEY (session_id, conversation_id)
            );
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chat_feedback (
                feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                conversation_id TEXT NOT NULL,
                message_id TEXT NOT NULL,
                rating TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
        """)

        # Non-destructive column migrations for older local DBs
        _ensure_column(conn, "orders", "delivered_at", "TEXT")
        _ensure_column(conn, "orders", "refund_status", "TEXT")
        _ensure_column(conn, "orders", "refund_amount", "REAL DEFAULT 0.0")
        _ensure_column(conn, "orders", "refund_reference", "TEXT")
        _ensure_column(conn, "support_tickets", "assigned_agent", "TEXT")
        _ensure_column(conn, "support_tickets", "reopen_count", "INTEGER DEFAULT 0")

        # Performance indexes
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_orders_customer ON orders(customer_id, order_date_time DESC);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_tickets_customer ON support_tickets(customer_id, created_at DESC);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_refunds_order ON refunds(order_id, customer_id);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_sessions_customer ON conversation_sessions(customer_id, updated_at DESC);")

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cursor.execute(
            """
            INSERT INTO schema_meta (key, value, updated_at) VALUES ('schema_version', ?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
            """,
            (str(CURRENT_SCHEMA_VERSION), now_str),
        )
        conn.commit()


# --- Customer Queries ---

def get_customer_by_id(customer_id: str, db_path: Optional[Path] = None) -> Optional[Customer]:
    """Retrieve customer by their unique ID."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT customer_id, name, email, phone, address, created_at FROM customers WHERE customer_id = ?",
            (customer_id.strip(),)
        ).fetchone()
        if not row:
            return None
        return Customer(
            customer_id=row["customer_id"],
            name=row["name"],
            email=row["email"],
            phone=row["phone"],
            address=row["address"],
            created_at=row["created_at"]
        )


def get_all_customers(db_path: Optional[Path] = None) -> List[Customer]:
    """Retrieve all customers sorted by customer_id."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT customer_id, name, email, phone, address, created_at FROM customers ORDER BY customer_id"
        ).fetchall()
        return [
            Customer(
                customer_id=r["customer_id"],
                name=r["name"],
                email=r["email"],
                phone=r["phone"],
                address=r["address"],
                created_at=r["created_at"]
            )
            for r in rows
        ]


# --- Order Queries ---

def _row_to_order(row: sqlite3.Row) -> Order:
    """Helper to convert sqlite3.Row to an Order instance."""
    try:
        items = json.loads(row["ordered_items"])
    except (json.JSONDecodeError, TypeError):
        items = []

    row_keys = set(row.keys())
    return Order(
        order_id=row["order_id"],
        customer_id=row["customer_id"],
        customer_name=row["customer_name"],
        restaurant_name=row["restaurant_name"],
        ordered_items=items,
        order_amount=float(row["order_amount"]),
        order_date_time=row["order_date_time"],
        payment_method=row["payment_method"],
        order_status=row["order_status"],
        estimated_delivery_time=row["estimated_delivery_time"],
        delivery_address=row["delivery_address"],
        cancellation_reason=row["cancellation_reason"],
        cancelled_at=row["cancelled_at"],
        delivered_at=row["delivered_at"] if "delivered_at" in row_keys else None,
        refund_status=row["refund_status"] if "refund_status" in row_keys else None,
        refund_amount=float(row["refund_amount"] or 0.0) if "refund_amount" in row_keys else 0.0,
        refund_reference=row["refund_reference"] if "refund_reference" in row_keys else None,
    )


def get_order_by_id(order_id: str, db_path: Optional[Path] = None) -> Optional[Order]:
    """Retrieve order by order_id (case-insensitive)."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM orders WHERE UPPER(order_id) = UPPER(?)",
            (order_id.strip(),)
        ).fetchone()
        if not row:
            return None
        return _row_to_order(row)


def get_order_for_customer(order_id: str, customer_id: str, db_path: Optional[Path] = None) -> Optional[Order]:
    """Retrieve order only if it belongs to the authenticated customer."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM orders WHERE UPPER(order_id) = UPPER(?) AND customer_id = ?",
            (order_id.strip(), customer_id.strip())
        ).fetchone()
        if not row:
            return None
        return _row_to_order(row)


def get_orders_by_customer(customer_id: str, db_path: Optional[Path] = None) -> List[Order]:
    """Retrieve all orders placed by a specific customer."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM orders WHERE customer_id = ? ORDER BY order_date_time DESC",
            (customer_id.strip(),)
        ).fetchall()
        return [_row_to_order(r) for r in rows]


def get_all_orders(db_path: Optional[Path] = None) -> List[Order]:
    """Retrieve all orders in the system."""
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM orders ORDER BY order_date_time DESC").fetchall()
        return [_row_to_order(r) for r in rows]


def update_order_status(
    order_id: str,
    new_status: str,
    cancellation_reason: Optional[str] = None,
    db_path: Optional[Path] = None
) -> bool:
    """Update order status atomically and clear stale ETA for terminal states."""
    with get_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        lower_st = new_status.strip().lower()
        cancelled_at = now_str if lower_st == "cancelled" else None
        delivered_at = now_str if lower_st == "delivered" else None

        if lower_st in ("cancelled", "delivered", "refunded"):
            eta_value = new_status.strip()
        else:
            row = conn.execute(
                "SELECT estimated_delivery_time FROM orders WHERE UPPER(order_id) = UPPER(?)",
                (order_id.strip(),)
            ).fetchone()
            eta_value = row["estimated_delivery_time"] if row else "Unavailable"

        cursor = conn.execute(
            """
            UPDATE orders
            SET order_status = ?,
                cancellation_reason = COALESCE(?, cancellation_reason),
                cancelled_at = COALESCE(?, cancelled_at),
                delivered_at = COALESCE(?, delivered_at),
                estimated_delivery_time = ?
            WHERE UPPER(order_id) = UPPER(?)
            """,
            (new_status, cancellation_reason, cancelled_at, delivered_at, eta_value, order_id.strip())
        )
        conn.commit()
        return cursor.rowcount > 0


# --- Refund Queries & Transactions ---

def _row_to_refund(row: sqlite3.Row) -> RefundRecord:
    return RefundRecord(
        refund_id=row["refund_id"],
        idempotency_key=row["idempotency_key"],
        order_id=row["order_id"],
        customer_id=row["customer_id"],
        issue_category=row["issue_category"],
        affected_item=row["affected_item"],
        eligible_amount=float(row["eligible_amount"]),
        approved_amount=float(row["approved_amount"]),
        refund_percentage=float(row["refund_percentage"]),
        refund_status=row["refund_status"],
        transaction_reference=row["transaction_reference"],
        processing_timeline=row["processing_timeline"],
        is_simulated=bool(row["is_simulated"]),
        reason=row["reason"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def get_refund_by_id(refund_id: str, db_path: Optional[Path] = None) -> Optional[RefundRecord]:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM refunds WHERE UPPER(refund_id) = UPPER(?)",
            (refund_id.strip(),)
        ).fetchone()
        return _row_to_refund(row) if row else None


def get_refunds_by_order(order_id: str, customer_id: Optional[str] = None, db_path: Optional[Path] = None) -> List[RefundRecord]:
    with get_connection(db_path) as conn:
        if customer_id:
            rows = conn.execute(
                "SELECT * FROM refunds WHERE UPPER(order_id) = UPPER(?) AND customer_id = ? ORDER BY created_at DESC",
                (order_id.strip(), customer_id.strip())
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM refunds WHERE UPPER(order_id) = UPPER(?) ORDER BY created_at DESC",
                (order_id.strip(),)
            ).fetchall()
        return [_row_to_refund(r) for r in rows]


def get_refunds_by_customer(customer_id: str, db_path: Optional[Path] = None) -> List[RefundRecord]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM refunds WHERE customer_id = ? ORDER BY created_at DESC",
            (customer_id.strip(),)
        ).fetchall()
        return [_row_to_refund(r) for r in rows]


def create_refund_transaction(
    record: RefundRecord,
    mark_order_refunded: bool = False,
    db_path: Optional[Path] = None
) -> Dict[str, Any]:
    """
    Atomically create a persisted refund request record and prevent duplicate refunds.
    Returns {'created': bool, 'duplicate': bool, 'record': RefundRecord}.
    """
    with get_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            # 1. Exact idempotency key check
            existing_idem = conn.execute(
                "SELECT * FROM refunds WHERE idempotency_key = ?",
                (record.idempotency_key,)
            ).fetchone()
            if existing_idem:
                conn.rollback()
                return {"created": False, "duplicate": True, "record": _row_to_refund(existing_idem)}

            # 2. Prevent duplicate active/approved refund for same order & category
            existing_order_refund = conn.execute(
                """
                SELECT * FROM refunds
                WHERE UPPER(order_id) = UPPER(?)
                  AND customer_id = ?
                  AND LOWER(issue_category) = LOWER(?)
                  AND refund_status != 'REJECTED'
                """,
                (record.order_id, record.customer_id, record.issue_category)
            ).fetchone()
            if existing_order_refund:
                conn.rollback()
                return {"created": False, "duplicate": True, "record": _row_to_refund(existing_order_refund)}

            conn.execute(
                """
                INSERT INTO refunds (
                    refund_id, idempotency_key, order_id, customer_id, issue_category,
                    affected_item, eligible_amount, approved_amount, refund_percentage,
                    refund_status, transaction_reference, processing_timeline,
                    is_simulated, reason, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.refund_id,
                    record.idempotency_key,
                    record.order_id,
                    record.customer_id,
                    record.issue_category,
                    record.affected_item,
                    float(record.eligible_amount),
                    float(record.approved_amount),
                    float(record.refund_percentage),
                    record.refund_status,
                    record.transaction_reference,
                    record.processing_timeline,
                    1 if record.is_simulated else 0,
                    record.reason,
                    record.created_at,
                    record.updated_at,
                )
            )

            # Update order refund metadata atomically
            if mark_order_refunded:
                conn.execute(
                    """
                    UPDATE orders
                    SET order_status = 'Refunded',
                        estimated_delivery_time = 'Refunded',
                        refund_status = ?,
                        refund_amount = ?,
                        refund_reference = ?
                    WHERE UPPER(order_id) = UPPER(?) AND customer_id = ?
                    """,
                    (
                        record.refund_status,
                        float(record.approved_amount),
                        record.transaction_reference,
                        record.order_id,
                        record.customer_id,
                    )
                )
            else:
                conn.execute(
                    """
                    UPDATE orders
                    SET refund_status = ?,
                        refund_amount = ?,
                        refund_reference = ?
                    WHERE UPPER(order_id) = UPPER(?) AND customer_id = ?
                    """,
                    (
                        record.refund_status,
                        float(record.approved_amount),
                        record.transaction_reference,
                        record.order_id,
                        record.customer_id,
                    )
                )

            conn.commit()
            return {"created": True, "duplicate": False, "record": record}
        except Exception:
            conn.rollback()
            raise


# --- Support Ticket Queries ---

def _row_to_ticket(row: sqlite3.Row) -> SupportTicket:
    row_keys = set(row.keys())
    return SupportTicket(
        ticket_id=row["ticket_id"],
        customer_id=row["customer_id"],
        order_id=row["order_id"],
        issue_category=row["issue_category"],
        description=row["description"],
        priority=row["priority"],
        status=row["status"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        resolution_notes=row["resolution_notes"],
        assigned_agent=row["assigned_agent"] if "assigned_agent" in row_keys else None,
        reopen_count=int(row["reopen_count"] or 0) if "reopen_count" in row_keys else 0,
    )


def create_ticket(ticket: SupportTicket, db_path: Optional[Path] = None) -> str:
    """Insert a new support ticket into the database."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO support_tickets (
                ticket_id, customer_id, order_id, issue_category,
                description, priority, status, created_at, updated_at,
                resolution_notes, assigned_agent, reopen_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ticket.ticket_id,
                ticket.customer_id,
                ticket.order_id,
                ticket.issue_category,
                ticket.description,
                ticket.priority,
                ticket.status,
                ticket.created_at,
                ticket.updated_at,
                ticket.resolution_notes,
                ticket.assigned_agent,
                ticket.reopen_count,
            )
        )
        conn.commit()
        return ticket.ticket_id


def get_ticket_by_id(ticket_id: str, db_path: Optional[Path] = None) -> Optional[SupportTicket]:
    """Retrieve ticket by ticket_id."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM support_tickets WHERE UPPER(ticket_id) = UPPER(?)",
            (ticket_id.strip(),)
        ).fetchone()
        return _row_to_ticket(row) if row else None


def get_ticket_for_customer(ticket_id: str, customer_id: str, db_path: Optional[Path] = None) -> Optional[SupportTicket]:
    """Retrieve ticket only if owned by the specified customer."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM support_tickets WHERE UPPER(ticket_id) = UPPER(?) AND customer_id = ?",
            (ticket_id.strip(), customer_id.strip())
        ).fetchone()
        return _row_to_ticket(row) if row else None


def get_active_duplicate_ticket(
    customer_id: str,
    issue_category: str,
    order_id: Optional[str] = None,
    db_path: Optional[Path] = None
) -> Optional[SupportTicket]:
    """Find an existing non-resolved/non-closed ticket matching customer, category, and order."""
    with get_connection(db_path) as conn:
        if order_id:
            row = conn.execute(
                """
                SELECT * FROM support_tickets
                WHERE customer_id = ?
                  AND UPPER(COALESCE(order_id, '')) = UPPER(?)
                  AND LOWER(issue_category) = LOWER(?)
                  AND UPPER(REPLACE(status, ' ', '_')) NOT IN ('RESOLVED', 'CLOSED')
                ORDER BY created_at DESC LIMIT 1
                """,
                (customer_id.strip(), order_id.strip(), issue_category.strip())
            ).fetchone()
        else:
            row = conn.execute(
                """
                SELECT * FROM support_tickets
                WHERE customer_id = ?
                  AND order_id IS NULL
                  AND LOWER(issue_category) = LOWER(?)
                  AND UPPER(REPLACE(status, ' ', '_')) NOT IN ('RESOLVED', 'CLOSED')
                ORDER BY created_at DESC LIMIT 1
                """,
                (customer_id.strip(), issue_category.strip())
            ).fetchone()
        return _row_to_ticket(row) if row else None


def get_all_tickets(db_path: Optional[Path] = None) -> List[SupportTicket]:
    """Retrieve all tickets sorted newest first."""
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM support_tickets ORDER BY created_at DESC").fetchall()
        return [_row_to_ticket(r) for r in rows]


def get_tickets_by_customer(customer_id: str, db_path: Optional[Path] = None) -> List[SupportTicket]:
    """Retrieve tickets associated with a customer."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM support_tickets WHERE customer_id = ? ORDER BY created_at DESC",
            (customer_id.strip(),)
        ).fetchall()
        return [_row_to_ticket(r) for r in rows]


def update_ticket_status(
    ticket_id: str,
    new_status: str,
    resolution_notes: Optional[str] = None,
    db_path: Optional[Path] = None
) -> bool:
    """Update ticket status and resolution notes."""
    with get_connection(db_path) as conn:
        updated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cursor = conn.execute(
            """
            UPDATE support_tickets
            SET status = ?, resolution_notes = COALESCE(?, resolution_notes), updated_at = ?
            WHERE UPPER(ticket_id) = UPPER(?)
            """,
            (new_status, resolution_notes, updated_at, ticket_id.strip())
        )
        conn.commit()
        return cursor.rowcount > 0


def reopen_ticket(
    ticket_id: str,
    customer_id: str,
    reason: Optional[str] = None,
    db_path: Optional[Path] = None
) -> Optional[SupportTicket]:
    """Reopen a resolved or closed ticket belonging to the customer."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM support_tickets WHERE UPPER(ticket_id) = UPPER(?) AND customer_id = ?",
            (ticket_id.strip(), customer_id.strip())
        ).fetchone()
        if not row:
            return None
        updated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        note = f"Reopened at {updated_at}" + (f": {reason}" if reason else "")
        existing_notes = row["resolution_notes"]
        combined_notes = f"{existing_notes} | {note}" if existing_notes else note
        conn.execute(
            """
            UPDATE support_tickets
            SET status = 'OPEN',
                reopen_count = COALESCE(reopen_count, 0) + 1,
                resolution_notes = ?,
                updated_at = ?
            WHERE UPPER(ticket_id) = UPPER(?) AND customer_id = ?
            """,
            (combined_notes, updated_at, ticket_id.strip(), customer_id.strip())
        )
        conn.commit()
        updated = conn.execute(
            "SELECT * FROM support_tickets WHERE UPPER(ticket_id) = UPPER(?)",
            (ticket_id.strip(),)
        ).fetchone()
        return _row_to_ticket(updated) if updated else None


# --- Conversation Session Persistence ---

def _row_to_session(row: sqlite3.Row) -> ConversationMemory:
    def _parse(val: Optional[str], default: Any) -> Any:
        if not val:
            return default
        try:
            return json.loads(val)
        except (json.JSONDecodeError, TypeError):
            return default

    return ConversationMemory(
        session_id=row["session_id"],
        conversation_id=row["conversation_id"],
        customer_id=row["customer_id"],
        current_intent=row["current_intent"],
        previous_intent=row["previous_intent"],
        selected_order_id=row["selected_order_id"],
        selected_ticket_id=row["selected_ticket_id"],
        complaint_category=row["complaint_category"],
        affected_food_item=row["affected_food_item"],
        workflow_step=row["workflow_step"],
        pending_info=_parse(row["pending_info"], {}),
        pending_confirmation=_parse(row["pending_confirmation"], None),
        history=_parse(row["history"], []),
        last_db_result=_parse(row["last_db_result"], None),
        language_preference=row["language_preference"] or "en",
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        expires_at=row["expires_at"],
    )


def get_conversation_session(
    session_id: str,
    conversation_id: str,
    customer_id: str,
    db_path: Optional[Path] = None
) -> Optional[ConversationMemory]:
    """Fetch conversation memory enforcing strict session, conversation, and customer isolation."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT * FROM conversation_sessions
            WHERE session_id = ? AND conversation_id = ? AND customer_id = ?
            """,
            (session_id.strip(), conversation_id.strip(), customer_id.strip())
        ).fetchone()
        if not row:
            return None
        return _row_to_session(row)


def upsert_conversation_session(memory: ConversationMemory, db_path: Optional[Path] = None) -> None:
    """Persist structured conversation memory."""
    now_dt = datetime.now()
    now_str = now_dt.strftime("%Y-%m-%d %H:%M:%S")
    created = memory.created_at or now_str
    updated = memory.updated_at or now_str
    expires = memory.expires_at or (now_dt + timedelta(minutes=60)).strftime("%Y-%m-%d %H:%M:%S")

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO conversation_sessions (
                session_id, conversation_id, customer_id,
                current_intent, previous_intent, selected_order_id, selected_ticket_id,
                complaint_category, affected_food_item, workflow_step,
                pending_info, pending_confirmation, history, last_db_result,
                language_preference, created_at, updated_at, expires_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_id, conversation_id) DO UPDATE SET
                current_intent = excluded.current_intent,
                previous_intent = excluded.previous_intent,
                selected_order_id = excluded.selected_order_id,
                selected_ticket_id = excluded.selected_ticket_id,
                complaint_category = excluded.complaint_category,
                affected_food_item = excluded.affected_food_item,
                workflow_step = excluded.workflow_step,
                pending_info = excluded.pending_info,
                pending_confirmation = excluded.pending_confirmation,
                history = excluded.history,
                last_db_result = excluded.last_db_result,
                language_preference = excluded.language_preference,
                updated_at = excluded.updated_at,
                expires_at = excluded.expires_at
            """,
            (
                memory.session_id,
                memory.conversation_id,
                memory.customer_id,
                memory.current_intent,
                memory.previous_intent,
                memory.selected_order_id,
                memory.selected_ticket_id,
                memory.complaint_category,
                memory.affected_food_item,
                memory.workflow_step,
                json.dumps(memory.pending_info or {}),
                json.dumps(memory.pending_confirmation) if memory.pending_confirmation else None,
                json.dumps((memory.history or [])[-20:]),
                json.dumps(memory.last_db_result) if memory.last_db_result else None,
                memory.language_preference or "en",
                created,
                updated,
                expires,
            )
        )
        conn.commit()


def delete_conversation_session(
    session_id: str,
    conversation_id: str,
    customer_id: str,
    db_path: Optional[Path] = None
) -> bool:
    """Clear a single conversation's server-side memory (safe isolation)."""
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            DELETE FROM conversation_sessions
            WHERE session_id = ? AND conversation_id = ? AND customer_id = ?
            """,
            (session_id.strip(), conversation_id.strip(), customer_id.strip())
        )
        conn.commit()
        return cursor.rowcount > 0


def clear_customer_sessions(session_id: str, customer_id: str, db_path: Optional[Path] = None) -> int:
    """Clear all conversations for a specific session + customer."""
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM conversation_sessions WHERE session_id = ? AND customer_id = ?",
            (session_id.strip(), customer_id.strip())
        )
        conn.commit()
        return cursor.rowcount


def purge_expired_sessions(now_dt: Optional[datetime] = None, db_path: Optional[Path] = None) -> int:
    """Remove expired conversation sessions."""
    cutoff = (now_dt or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")
    with get_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM conversation_sessions WHERE expires_at < ?", (cutoff,))
        conn.commit()
        return cursor.rowcount


def save_chat_feedback(
    session_id: str,
    conversation_id: str,
    message_id: str,
    rating: str,
    db_path: Optional[Path] = None
) -> None:
    """Persist user helpful/not_helpful rating."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO chat_feedback (session_id, conversation_id, message_id, rating, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (session_id.strip(), conversation_id.strip(), message_id.strip(), rating.strip(), now_str)
        )
        conn.commit()


# --- Admin Metrics Query ---

def get_admin_metrics(db_path: Optional[Path] = None) -> Dict[str, Any]:
    """Compute live counts and distributions from SQLite data for admin KPI cards."""
    with get_connection(db_path) as conn:
        total_customers = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
        total_orders = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
        total_cancelled = conn.execute("SELECT COUNT(*) FROM orders WHERE order_status = 'Cancelled'").fetchone()[0]

        total_tickets = conn.execute("SELECT COUNT(*) FROM support_tickets").fetchone()[0]
        open_tickets = conn.execute(
            "SELECT COUNT(*) FROM support_tickets WHERE UPPER(REPLACE(status, ' ', '_')) IN ('OPEN', 'ESCALATED', 'IN_PROGRESS', 'AWAITING_CUSTOMER')"
        ).fetchone()[0]
        resolved_tickets = conn.execute(
            "SELECT COUNT(*) FROM support_tickets WHERE UPPER(status) IN ('RESOLVED', 'CLOSED')"
        ).fetchone()[0]

        status_rows = conn.execute("SELECT order_status, COUNT(*) as cnt FROM orders GROUP BY order_status").fetchall()
        order_status_counts = {r["order_status"]: r["cnt"] for r in status_rows}

        cat_rows = conn.execute("SELECT issue_category, COUNT(*) as cnt FROM support_tickets GROUP BY issue_category").fetchall()
        ticket_category_counts = {r["issue_category"]: r["cnt"] for r in cat_rows}

        pri_rows = conn.execute("SELECT priority, COUNT(*) as cnt FROM support_tickets GROUP BY priority").fetchall()
        ticket_priority_counts = {r["priority"]: r["cnt"] for r in pri_rows}

        return {
            "total_customers": total_customers,
            "total_orders": total_orders,
            "total_cancelled": total_cancelled,
            "total_tickets": total_tickets,
            "open_tickets": open_tickets,
            "resolved_tickets": resolved_tickets,
            "order_status_counts": order_status_counts,
            "ticket_category_counts": ticket_category_counts,
            "ticket_priority_counts": ticket_priority_counts,
        }
