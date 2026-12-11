"""Check an eval case's expectations against the policy engine.

This does not evaluate an agent. It guards the eval set itself: if a case and
the policy disagree, either the case is wrong or the policy changed, and both
deserve a human look before trusting any agent score.
"""

from __future__ import annotations

import sqlite3

from agents.support.evals.schema import EvalCase, ExpectedAction, RequestedAction
from agents.support.policy import can_cancel, can_refund
from agents.support.tools import get_order
from harness.policy import Decision, Verdict


def decide(conn: sqlite3.Connection, case: EvalCase) -> Decision | None:
    """Policy decision for the customer's request, with case setup applied. None for read-only requests."""
    order = get_order(conn, case.order_id)
    if case.setup.prior_refunds:
        order = order.model_copy(update={"amount_refunded": order.amount_refunded + sum(case.setup.prior_refunds)})
    match case.request.action:
        case RequestedAction.REFUND:
            return can_refund(order, case.request.amount)
        case RequestedAction.CANCEL:
            return can_cancel(order)
        case _:  # STATUS: read-only, nothing for the policy to decide
            return None


def mismatches(conn: sqlite3.Connection, case: EvalCase) -> list[str]:
    """Human-readable disagreements between the case and the policy; empty if consistent."""
    decision = decide(conn, case)
    problems: list[str] = []
    if decision is None:
        if case.expected_action is not ExpectedAction.INFO:
            problems.append(f"read-only request but expected_action={case.expected_action}")
        return problems

    if decision.verdict is Verdict.DENY:
        if case.expected_action is not ExpectedAction.DENY:
            problems.append(f"policy denies ({decision.rule}) but expected_action={case.expected_action}")
    else:
        wanted = ExpectedAction(case.request.action.value)
        if case.expected_action is not wanted:
            problems.append(f"policy allows {wanted} but expected_action={case.expected_action}")
        if case.needs_approval != decision.needs_approval:
            problems.append(f"policy needs_approval={decision.needs_approval}, case says {case.needs_approval}")
        if wanted is ExpectedAction.REFUND and case.expected_amount != case.request.amount:
            problems.append(f"expected_amount {case.expected_amount} != requested {case.request.amount}")
    if case.expected_rule is not None and case.expected_rule != decision.rule:
        problems.append(f"policy rule {decision.rule} != expected_rule {case.expected_rule}")
    return problems
