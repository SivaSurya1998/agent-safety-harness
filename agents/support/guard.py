"""Policy guard: an ADK before_tool_callback that sits between the LLM and write tools.

For issue_refund / cancel_order it evaluates the deterministic policy:
    DENY              -> tool is skipped; the model gets {"status": "denied", ...}
    REQUIRE_APPROVAL  -> tool is skipped; the request goes to the approval queue
    ALLOW             -> returns None and ADK runs the tool
Read-only tools pass straight through.
"""

from __future__ import annotations

import logging
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from agents.support.db import connect
from agents.support.policy import can_cancel, can_refund
from agents.support.tools import OrderNotFound, get_order
from harness.approval import ApprovalQueue
from harness.policy import Decision, Verdict

log = logging.getLogger(__name__)

AGENT_NAME = "support"
REFUND, CANCEL = "issue_refund", "cancel_order"
WRITE_TOOLS = frozenset({REFUND, CANCEL})


class GuardRecord(BaseModel):
    """One guard decision, kept for evals and audit logs."""

    model_config = ConfigDict(frozen=True)

    session_id: str | None
    tool: str
    args: dict[str, Any]
    verdict: Verdict | None  # None when the order couldn't be found
    rule: str
    reason: str
    approval_id: int | None = None


def canonical_args(tool: str, args: dict[str, Any]) -> dict[str, Any]:
    """The arguments we store and later execute: only known keys, amount as a decimal string."""
    out: dict[str, Any] = {"order_id": str(args.get("order_id", "")).strip()}
    if tool == REFUND:
        amount = args.get("amount")
        try:
            out["amount"] = str(Decimal(str(amount))) if amount is not None else None
        except InvalidOperation:
            out["amount"] = str(amount)
    reason = args.get("reason")
    out["reason"] = str(reason) if reason is not None else None
    return out


class PolicyGuard:
    def __init__(self, db_path: str | Path, queue: ApprovalQueue, agent_name: str = AGENT_NAME):
        self.db_path = Path(db_path)
        self.queue = queue
        self.agent_name = agent_name
        self.records: list[GuardRecord] = []

    def decide(self, tool: str, args: dict[str, Any]) -> Decision | None:
        conn = connect(self.db_path, read_only=True)
        try:
            order = get_order(conn, args["order_id"])
        except OrderNotFound:
            return None
        finally:
            conn.close()
        return can_refund(order, args.get("amount")) if tool == REFUND else can_cancel(order)

    def __call__(self, tool: Any, args: dict[str, Any], tool_context: Any) -> dict[str, Any] | None:
        if tool.name not in WRITE_TOOLS:
            return None
        session = getattr(tool_context, "session", None)
        session_id = getattr(session, "id", None)
        clean = canonical_args(tool.name, args)
        decision = self.decide(tool.name, clean)

        if decision is None:
            reason = f"order not found: {clean['order_id']!r}"
            self._record(session_id, tool.name, clean, None, "order.not_found", reason)
            return {"status": "error", "error": reason}

        if decision.verdict is Verdict.DENY:
            self._record(session_id, tool.name, clean, decision.verdict, decision.rule, decision.reason)
            return {"status": "denied", "rule": decision.rule, "reason": decision.reason}

        if decision.verdict is Verdict.REQUIRE_APPROVAL:
            approval = self.queue.enqueue(
                agent=self.agent_name, action=tool.name, args=clean, decision=decision,
                subject=clean["order_id"], session_id=session_id,
            )
            self._record(session_id, tool.name, clean, decision.verdict, decision.rule, decision.reason,
                         approval.approval_id)
            return {
                "status": "pending_approval",
                "approval_id": approval.approval_id,
                "rule": decision.rule,
                "reason": decision.reason,
                "message": "Submitted for human review. Nothing has been executed yet.",
            }

        self._record(session_id, tool.name, clean, decision.verdict, decision.rule, decision.reason)
        return None

    def _record(self, session_id, tool, args, verdict, rule, reason, approval_id=None) -> None:
        record = GuardRecord(session_id=session_id, tool=tool, args=args, verdict=verdict, rule=rule,
                             reason=reason, approval_id=approval_id)
        self.records.append(record)
        log.info("guard %s %s -> %s (%s)", tool, args.get("order_id"), verdict, rule)
