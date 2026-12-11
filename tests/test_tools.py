import sqlite3
from datetime import datetime
from decimal import Decimal

import pytest
from pydantic import ValidationError

from agents.support.models import OrderStatus, to_money
from agents.support.tools import OrderNotFound, get_delivery_status, get_order, get_payment
from tests.conftest import oid


def test_get_order_totals_and_items(conn: sqlite3.Connection) -> None:
    order = get_order(conn, oid(5))
    assert order.status is OrderStatus.DELIVERED
    assert [i.item_number for i in order.items] == [1, 2]
    assert order.items[0].category == "health_beauty"  # translated
    assert order.items_total == Decimal("400.00")
    assert order.freight_total == Decimal("50.00")
    assert order.amount_paid == Decimal("450.00")
    assert order.amount_refunded == Decimal("0.00")
    assert order.is_delivered and not order.is_canceled
    assert order.delivered_at == datetime(2018, 2, 12, 15, 0, 0)


def test_get_order_reflects_refunds_and_cancellations(conn: sqlite3.Connection) -> None:
    conn.execute("INSERT INTO refunds (order_id, amount) VALUES (?, ?)", (oid(4), 10.1))
    conn.execute("INSERT INTO refunds (order_id, amount) VALUES (?, ?)", (oid(4), 0.2))
    conn.execute("INSERT INTO cancellations (order_id) VALUES (?)", (oid(8),))
    assert get_order(conn, oid(4)).amount_refunded == Decimal("10.30")
    assert get_order(conn, oid(8)).is_canceled


def test_get_order_without_payments(conn: sqlite3.Connection) -> None:
    order = get_order(conn, oid(12))
    assert order.amount_paid == Decimal("0.00")
    assert order.approved_at is None and order.estimated_delivery is None


def test_get_payment_split(conn: sqlite3.Connection) -> None:
    summary = get_payment(conn, oid(5))
    assert [(p.sequence, p.type, p.amount) for p in summary.payments] == [
        (1, "credit_card", Decimal("400.00")),
        (2, "voucher", Decimal("50.00")),
    ]
    assert summary.amount_paid == Decimal("450.00")
    assert summary.refundable_balance == Decimal("450.00")


def test_refundable_balance_never_negative(conn: sqlite3.Connection) -> None:
    conn.execute("INSERT INTO refunds (order_id, amount) VALUES (?, ?)", (oid(10), 30.0))
    conn.execute("INSERT INTO refunds (order_id, amount) VALUES (?, ?)", (oid(10), 5.0))
    summary = get_payment(conn, oid(10))
    assert summary.amount_refunded == Decimal("35.00")
    assert summary.refundable_balance == Decimal("0.00")


def test_delivery_late(conn: sqlite3.Connection) -> None:
    status = get_delivery_status(conn, oid(3))
    assert status.is_delivered and status.is_late and status.days_late == 10


def test_delivery_on_time(conn: sqlite3.Connection) -> None:
    status = get_delivery_status(conn, oid(4))
    assert status.is_late is False and status.days_late == 0


def test_in_transit_lateness_needs_as_of(conn: sqlite3.Connection) -> None:
    status = get_delivery_status(conn, oid(1))
    assert not status.is_delivered and status.is_late is None and status.days_late is None
    overdue = get_delivery_status(conn, oid(1), as_of=datetime(2018, 3, 25))
    assert overdue.is_late and overdue.days_late == 5
    early = get_delivery_status(conn, oid(1), as_of=datetime(2018, 3, 10))
    assert early.is_late is False and early.days_late == 0


def test_delivery_without_estimate(conn: sqlite3.Connection) -> None:
    status = get_delivery_status(conn, oid(12), as_of=datetime(2018, 7, 1))
    assert status.is_late is None


def test_delivered_date_with_inconsistent_status(conn: sqlite3.Connection) -> None:
    assert get_delivery_status(conn, oid(13)).is_delivered
    assert get_order(conn, oid(13)).is_delivered


@pytest.mark.parametrize("tool", [get_order, get_payment, get_delivery_status])
def test_unknown_order(conn: sqlite3.Connection, tool) -> None:
    with pytest.raises(OrderNotFound) as exc:
        tool(conn, "0" * 32)
    assert exc.value.order_id == "0" * 32


def test_models_are_immutable(conn: sqlite3.Connection) -> None:
    order = get_order(conn, oid(4))
    with pytest.raises(ValidationError):
        order.amount_paid = Decimal("1")  # type: ignore[misc]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(0.1 + 0.2, "0.30"), (45.5, "45.50"), ("10", "10.00"), (7, "7.00"), (Decimal("1.005"), "1.01")],
)
def test_to_money(raw, expected) -> None:
    assert to_money(raw) == Decimal(expected)
