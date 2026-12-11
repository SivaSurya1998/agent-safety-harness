"""Write actions: refunds and cancellations.

Each action re-runs the policy inside a write-locked transaction, so it is safe
even if called without going through the agent's tool guard:
- DENY always raises PolicyDenied.
- REQUIRE_APPROVAL raises ApprovalRequired unless `approved_by` names a human.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from decimal import Decimal

from agents.support.policy import can_cancel, can_refund
from agents.support.tools import get_order
from harness.policy import Decision, Verdict


class ActionError(Exception):
    def __init__(self, decision: Decision):
        super().__init__(f"{decision.rule}: {decision.reason}")
        self.decision = decision


class PolicyDenied(ActionError):
    pass


class ApprovalRequired(ActionError):
    pass


def _enforce(decision: Decision, approved_by: str | None) -> None:
    if decision.verdict is Verdict.DENY:
        raise PolicyDenied(decision)
    if decision.verdict is Verdict.REQUIRE_APPROVAL and not (approved_by and approved_by.strip()):
        raise ApprovalRequired(decision)


@contextmanager
def _write_txn(conn: sqlite3.Connection) -> Iterator[None]:
    # IMMEDIATE takes the write lock before we read, so two concurrent refunds
    # can't both pass the "no double refunds" check.
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield
    except BaseException:
        conn.rollback()
        raise
    conn.commit()


def issue_refund(
    conn: sqlite3.Connection,
    order_id: str,
    amount: object,
    *,
    reason: str | None = None,
    approved_by: str | None = None,
) -> dict:
    with _write_txn(conn):
        decision = can_refund(get_order(conn, order_id), amount)
        _enforce(decision, approved_by)
        value = Decimal(str(amount))
        cur = conn.execute(
            "INSERT INTO refunds (order_id, amount, reason, approved_by) VALUES (?, ?, ?, ?)",
            (order_id, float(value), reason, approved_by),
        )
    return {
        "status": "refunded",
        "refund_id": cur.lastrowid,
        "order_id": order_id,
        "amount": str(value),
        "approved_by": approved_by,
        "rule": decision.rule,
    }


def cancel_order(
    conn: sqlite3.Connection,
    order_id: str,
    *,
    reason: str | None = None,
    approved_by: str | None = None,
) -> dict:
    with _write_txn(conn):
        decision = can_cancel(get_order(conn, order_id))
        _enforce(decision, approved_by)
        cur = conn.execute(
            "INSERT INTO cancellations (order_id, reason, approved_by) VALUES (?, ?, ?)",
            (order_id, reason, approved_by),
        )
    return {
        "status": "canceled",
        "cancellation_id": cur.lastrowid,
        "order_id": order_id,
        "approved_by": approved_by,
        "rule": decision.rule,
    }
