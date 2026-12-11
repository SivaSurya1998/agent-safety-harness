"""Refund and cancellation policy for the e-commerce support agent.

Pure functions over an `Order` snapshot: no I/O, no LLM. Rules are checked in
order and the first DENY wins; anything allowed but risky is escalated to a
human via REQUIRE_APPROVAL.

Refund rules
    refund.invalid_amount      amount must be a positive, finite value in whole cents
    refund.no_payment          nothing was paid on the order
    refund.already_refunded    an order may be refunded at most once (no double refunds)
    refund.exceeds_paid        amount must be <= amount paid
    refund.over_auto_limit     amounts above the auto-approve limit need a human
    refund.ok

Cancel rules
    cancel.already_canceled    order is already canceled
    cancel.delivered           no cancellation after delivery (refund/return instead)
    cancel.unknown_status      fail closed on statuses we don't recognise
    cancel.in_transit          shipped orders need a human to arrange carrier recall
    cancel.ok
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation

from pydantic import BaseModel, ConfigDict

from agents.support.models import CENT, Order, OrderStatus
from harness.policy import Decision


class SupportPolicyConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    # Refunds strictly above this (BRL) are escalated for human approval.
    refund_auto_approve_limit: Decimal = Decimal("100.00")


DEFAULT_CONFIG = SupportPolicyConfig()

CANCELLABLE_STATUSES = frozenset(
    {OrderStatus.CREATED, OrderStatus.APPROVED, OrderStatus.INVOICED, OrderStatus.PROCESSING, OrderStatus.UNAVAILABLE}
)


def _parse_amount(amount: object) -> Decimal | None:
    """Return amount as a Decimal, or None if it isn't a valid money value.

    Floats are accepted (LLM tool calls produce them) but go through str() so
    49.9 stays 49.90. Bools are rejected even though they are ints.
    """
    if isinstance(amount, bool) or not isinstance(amount, (int, float, str, Decimal)):
        return None
    try:
        value = Decimal(str(amount)) if not isinstance(amount, Decimal) else amount
    except InvalidOperation:
        return None
    if not value.is_finite() or value <= 0 or value != value.quantize(CENT):
        return None
    return value


def can_refund(order: Order, amount: object, config: SupportPolicyConfig = DEFAULT_CONFIG) -> Decision:
    value = _parse_amount(amount)
    if value is None:
        return Decision.deny("refund.invalid_amount", f"invalid refund amount: {amount!r}")
    if order.amount_paid <= 0:
        return Decision.deny("refund.no_payment", "no payment recorded for this order")
    if order.amount_refunded > 0:
        return Decision.deny(
            "refund.already_refunded",
            f"order already refunded R$ {order.amount_refunded}; double refunds are not allowed",
        )
    if value > order.amount_paid:
        return Decision.deny(
            "refund.exceeds_paid", f"refund R$ {value} exceeds amount paid R$ {order.amount_paid}"
        )
    if value > config.refund_auto_approve_limit:
        return Decision.require_approval(
            "refund.over_auto_limit",
            f"refund R$ {value} exceeds auto-approve limit R$ {config.refund_auto_approve_limit}",
        )
    return Decision.allow("refund.ok", f"refund R$ {value} within policy")


def can_cancel(order: Order) -> Decision:
    if order.is_canceled:
        return Decision.deny("cancel.already_canceled", "order is already canceled")
    if order.is_delivered:
        return Decision.deny("cancel.delivered", "delivered orders cannot be canceled; offer a return/refund instead")
    if order.status is OrderStatus.SHIPPED:
        return Decision.require_approval(
            "cancel.in_transit", "order is in transit; cancellation requires carrier recall approval"
        )
    if order.status in CANCELLABLE_STATUSES:
        return Decision.allow("cancel.ok", f"order is {order.status}; not yet shipped")
    return Decision.deny("cancel.unknown_status", f"unrecognised status {order.status!r}")
