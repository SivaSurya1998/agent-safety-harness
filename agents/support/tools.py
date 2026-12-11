"""Read-only tools for the support agent.

Each tool takes an open SQLite connection and an order id and returns a
Pydantic model. They never write; write actions go through the policy engine
and the approval queue.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime

from agents.support.models import DeliveryStatus, Order, OrderItem, OrderStatus, Payment, PaymentSummary


class OrderNotFound(LookupError):
    def __init__(self, order_id: str):
        super().__init__(f"order not found: {order_id!r}")
        self.order_id = order_id


def _order_row(conn: sqlite3.Connection, order_id: str) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,)).fetchone()
    if row is None:
        raise OrderNotFound(order_id)
    return row


def _sum(conn: sqlite3.Connection, sql: str, order_id: str) -> float:
    return conn.execute(sql, (order_id,)).fetchone()[0]


def _amount_paid(conn: sqlite3.Connection, order_id: str) -> float:
    return _sum(conn, "SELECT COALESCE(SUM(payment_value), 0) FROM order_payments WHERE order_id = ?", order_id)


def _amount_refunded(conn: sqlite3.Connection, order_id: str) -> float:
    return _sum(conn, "SELECT COALESCE(SUM(amount), 0) FROM refunds WHERE order_id = ?", order_id)


def get_order(conn: sqlite3.Connection, order_id: str) -> Order:
    """Order header, line items, and money totals."""
    row = _order_row(conn, order_id)
    item_rows = conn.execute(
        """
        SELECT i.order_item_id, i.product_id, i.seller_id, i.price, i.freight_value,
               COALESCE(t.product_category_name_english, p.product_category_name) AS category
        FROM order_items i
        LEFT JOIN products p ON p.product_id = i.product_id
        LEFT JOIN product_category_name_translation t ON t.product_category_name = p.product_category_name
        WHERE i.order_id = ?
        ORDER BY i.order_item_id
        """,
        (order_id,),
    ).fetchall()
    items = [
        OrderItem(
            item_number=r["order_item_id"],
            product_id=r["product_id"],
            seller_id=r["seller_id"],
            category=r["category"],
            price=r["price"],
            freight=r["freight_value"],
        )
        for r in item_rows
    ]
    canceled = conn.execute("SELECT 1 FROM cancellations WHERE order_id = ?", (order_id,)).fetchone()
    return Order(
        order_id=row["order_id"],
        customer_id=row["customer_id"],
        status=row["order_status"],
        purchased_at=row["order_purchase_timestamp"],
        approved_at=row["order_approved_at"],
        shipped_at=row["order_delivered_carrier_date"],
        delivered_at=row["order_delivered_customer_date"],
        estimated_delivery=row["order_estimated_delivery_date"],
        items=items,
        items_total=sum(i.price for i in items),
        freight_total=sum(i.freight for i in items),
        amount_paid=_amount_paid(conn, order_id),
        amount_refunded=_amount_refunded(conn, order_id),
        is_cancellation_recorded=canceled is not None,
    )


def get_payment(conn: sqlite3.Connection, order_id: str) -> PaymentSummary:
    """Payment breakdown (Olist splits orders across cards/vouchers) plus refunds so far."""
    _order_row(conn, order_id)
    rows = conn.execute(
        """
        SELECT payment_sequential, payment_type, payment_installments, payment_value
        FROM order_payments WHERE order_id = ? ORDER BY payment_sequential
        """,
        (order_id,),
    ).fetchall()
    return PaymentSummary(
        order_id=order_id,
        payments=[
            Payment(
                sequence=r["payment_sequential"],
                type=r["payment_type"],
                installments=r["payment_installments"],
                amount=r["payment_value"],
            )
            for r in rows
        ],
        amount_paid=_amount_paid(conn, order_id),
        amount_refunded=_amount_refunded(conn, order_id),
    )


def get_delivery_status(conn: sqlite3.Connection, order_id: str, *, as_of: datetime | None = None) -> DeliveryStatus:
    """Shipping timeline and lateness.

    Lateness is compared by calendar date against Olist's estimate. For orders
    not yet delivered, pass `as_of` to decide whether they are overdue; the
    dataset is historical (2016-2018), so "now" would mark every open order late.
    """
    row = _order_row(conn, order_id)
    base = DeliveryStatus(
        order_id=row["order_id"],
        status=row["order_status"],
        purchased_at=row["order_purchase_timestamp"],
        shipped_at=row["order_delivered_carrier_date"],
        delivered_at=row["order_delivered_customer_date"],
        estimated_delivery=row["order_estimated_delivery_date"],
        is_delivered=row["order_status"] == OrderStatus.DELIVERED or row["order_delivered_customer_date"] is not None,
        is_late=None,
        days_late=None,
    )
    reference = base.delivered_at or as_of
    if base.estimated_delivery is None or reference is None:
        return base
    days_late = max((reference.date() - base.estimated_delivery.date()).days, 0)
    return base.model_copy(update={"is_late": days_late > 0, "days_late": days_late})
