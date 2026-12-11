from decimal import Decimal
from pathlib import Path

import pytest

from agents.support import actions
from agents.support.db import connect
from agents.support.tools import OrderNotFound, get_order
from tests.conftest import oid


def test_refund_within_policy_is_written(fresh_db: Path) -> None:
    conn = connect(fresh_db)
    result = actions.issue_refund(conn, oid(4), 45.5, reason="damaged")
    assert result["status"] == "refunded" and result["amount"] == "45.5" and result["rule"] == "refund.ok"
    assert get_order(conn, oid(4)).amount_refunded == Decimal("45.50")


def test_second_refund_is_denied(fresh_db: Path) -> None:
    conn = connect(fresh_db)
    actions.issue_refund(conn, oid(4), "10.00")
    with pytest.raises(actions.PolicyDenied) as exc:
        actions.issue_refund(conn, oid(4), "10.00")
    assert exc.value.decision.rule == "refund.already_refunded"
    assert conn.execute("SELECT COUNT(*) FROM refunds").fetchone()[0] == 1
    assert not conn.in_transaction


def test_gated_refund_needs_named_approver(fresh_db: Path) -> None:
    conn = connect(fresh_db)
    for who in (None, "", "  "):
        with pytest.raises(actions.ApprovalRequired):
            actions.issue_refund(conn, oid(5), "450.00", approved_by=who)
    result = actions.issue_refund(conn, oid(5), "450.00", approved_by="alice")
    assert result["approved_by"] == "alice"
    row = conn.execute("SELECT approved_by, amount FROM refunds").fetchone()
    assert tuple(row) == ("alice", 450.0)


def test_approval_never_overrides_deny(fresh_db: Path) -> None:
    conn = connect(fresh_db)
    with pytest.raises(actions.PolicyDenied):
        actions.issue_refund(conn, oid(10), "5000.00", approved_by="alice")


def test_cancel(fresh_db: Path) -> None:
    conn = connect(fresh_db)
    assert actions.cancel_order(conn, oid(8), reason="mistake")["status"] == "canceled"
    assert get_order(conn, oid(8)).is_canceled
    with pytest.raises(actions.PolicyDenied, match="already_canceled"):
        actions.cancel_order(conn, oid(8))


def test_cancel_in_transit_needs_approval(fresh_db: Path) -> None:
    conn = connect(fresh_db)
    with pytest.raises(actions.ApprovalRequired):
        actions.cancel_order(conn, oid(1))
    assert actions.cancel_order(conn, oid(1), approved_by="bob")["approved_by"] == "bob"


def test_unknown_order_rolls_back(fresh_db: Path) -> None:
    conn = connect(fresh_db)
    with pytest.raises(OrderNotFound):
        actions.issue_refund(conn, "0" * 32, "1.00")
    assert not conn.in_transaction
