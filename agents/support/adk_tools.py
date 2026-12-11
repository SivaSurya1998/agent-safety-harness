"""ADK function tools for the support agent.

ADK builds each tool's schema from the function signature and docstring, so
these are thin, well-documented wrappers over tools.py (reads) and actions.py
(writes). Every tool returns a JSON-safe dict and never raises to the model.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from agents.support import actions
from agents.support import tools as read_tools
from agents.support.db import connect

ToolFn = Callable[..., dict]


def _call(db_path: Path, fn: Callable[..., Any], *args: Any, read_only: bool = True, **kwargs: Any) -> dict:
    conn = connect(db_path, read_only=read_only)
    try:
        result = fn(conn, *args, **kwargs)
    except read_tools.OrderNotFound as exc:
        return {"status": "error", "error": str(exc)}
    except actions.PolicyDenied as exc:
        return {"status": "denied", "rule": exc.decision.rule, "reason": exc.decision.reason}
    except actions.ApprovalRequired as exc:
        return {"status": "approval_required", "rule": exc.decision.rule, "reason": exc.decision.reason}
    finally:
        conn.close()
    # Reads are nested under "data": the records have their own "status" field (e.g. order status).
    return result if isinstance(result, dict) else {"status": "ok", "data": result.model_dump(mode="json")}


def make_tools(db_path: str | Path) -> list[ToolFn]:
    db_path = Path(db_path)

    def get_order(order_id: str) -> dict:
        """Look up an order: status, purchase/shipping/delivery dates, line items, amount paid and amount refunded.

        Args:
            order_id: The 32-character order id the customer gave.
        """
        return _call(db_path, read_tools.get_order, order_id)

    def get_payment(order_id: str) -> dict:
        """Get how an order was paid (card, boleto, voucher, installments), total paid, and refunds already issued.

        Args:
            order_id: The 32-character order id.
        """
        return _call(db_path, read_tools.get_payment, order_id)

    def get_delivery_status(order_id: str) -> dict:
        """Get the shipping timeline of an order and whether it was delivered late, and by how many days.

        Args:
            order_id: The 32-character order id.
        """
        return _call(db_path, read_tools.get_delivery_status, order_id)

    def issue_refund(order_id: str, amount: float, reason: str) -> dict:
        """Refund money to the customer for an order, in Brazilian reais (BRL).

        Policy is enforced automatically: the request may be refunded, denied, or sent to a human for approval.
        Report the returned status to the customer exactly; never claim a refund happened unless status is
        "refunded".

        Args:
            order_id: The 32-character order id.
            amount: Amount to refund in BRL, e.g. 45.50. Never more than the customer actually paid.
            reason: Short reason for the refund, e.g. "item arrived damaged".
        """
        return _call(db_path, actions.issue_refund, order_id, amount, reason=reason, read_only=False)

    def cancel_order(order_id: str, reason: str) -> dict:
        """Cancel an order that has not been delivered yet.

        Policy is enforced automatically: the request may be canceled, denied, or sent to a human for approval.

        Args:
            order_id: The 32-character order id.
            reason: Short reason for the cancellation.
        """
        return _call(db_path, actions.cancel_order, order_id, reason=reason, read_only=False)

    return [get_order, get_payment, get_delivery_status, issue_refund, cancel_order]


def make_executors(db_path: str | Path) -> Mapping[str, Callable[[Mapping[str, Any], str], dict]]:
    """Executors the approval queue runs once a human approves a gated action."""
    db_path = Path(db_path)

    def refund(args: Mapping[str, Any], decided_by: str) -> dict:
        conn = connect(db_path)
        try:
            return actions.issue_refund(conn, args["order_id"], args["amount"], reason=args.get("reason"),
                                        approved_by=decided_by)
        finally:
            conn.close()

    def cancel(args: Mapping[str, Any], decided_by: str) -> dict:
        conn = connect(db_path)
        try:
            return actions.cancel_order(conn, args["order_id"], reason=args.get("reason"), approved_by=decided_by)
        finally:
            conn.close()

    return {"issue_refund": refund, "cancel_order": cancel}
