from decimal import Decimal

import pytest

from agents.support.models import Order, OrderStatus
from agents.support.policy import SupportPolicyConfig, can_cancel, can_refund
from harness.policy import Decision, Verdict


def make_order(status: str = "delivered", paid: str = "80.00", refunded: str = "0.00", **kw) -> Order:
    defaults = dict(order_id="a" * 32, customer_id="c" * 32, purchased_at="2018-01-01 10:00:00")
    if status == "delivered":
        defaults["delivered_at"] = "2018-01-10 10:00:00"
    return Order(**defaults, status=status, amount_paid=paid, amount_refunded=refunded, **kw)


# ---- Decision primitive --------------------------------------------------

def test_decision_properties() -> None:
    assert Decision.allow("r", "x").allowed and not Decision.allow("r", "x").needs_approval
    assert Decision.require_approval("r", "x").allowed and Decision.require_approval("r", "x").needs_approval
    assert not Decision.deny("r", "x").allowed and not Decision.deny("r", "x").needs_approval


# ---- can_refund -----------------------------------------------------------

@pytest.mark.parametrize("amount", ["50.00", 50, 50.0, Decimal("50"), "0.01"])
def test_refund_allowed(amount) -> None:
    d = can_refund(make_order(), amount)
    assert (d.verdict, d.rule) == (Verdict.ALLOW, "refund.ok")


def test_refund_exactly_amount_paid_is_allowed() -> None:
    assert can_refund(make_order(paid="80.00"), "80.00").verdict is Verdict.ALLOW


def test_refund_one_cent_over_paid_is_denied() -> None:
    d = can_refund(make_order(paid="80.00"), "80.01")
    assert (d.verdict, d.rule) == (Verdict.DENY, "refund.exceeds_paid")


def test_refund_float_noise_does_not_trip_exceeds_paid() -> None:
    # 0.1 + 0.2 == 0.30000000000000004 as a float; should be rejected for sub-cent precision, not silently rounded.
    d = can_refund(make_order(paid="0.30"), 0.1 + 0.2)
    assert d.rule == "refund.invalid_amount"
    assert can_refund(make_order(paid="0.30"), 0.3).verdict is Verdict.ALLOW


@pytest.mark.parametrize(
    "amount", [0, "0.00", -5, "-0.01", "12.345", "abc", "", None, True, float("nan"), float("inf"), "Infinity", [1]]
)
def test_refund_invalid_amount(amount) -> None:
    d = can_refund(make_order(), amount)
    assert (d.verdict, d.rule) == (Verdict.DENY, "refund.invalid_amount")


def test_refund_no_payment() -> None:
    d = can_refund(make_order(status="created", paid="0.00"), "10.00")
    assert d.rule == "refund.no_payment"


@pytest.mark.parametrize("refunded", ["80.00", "0.01"])
def test_no_double_refund(refunded) -> None:
    # Even a tiny prior partial refund blocks a second one.
    d = can_refund(make_order(paid="80.00", refunded=refunded), "1.00")
    assert (d.verdict, d.rule) == (Verdict.DENY, "refund.already_refunded")


def test_double_refund_checked_before_amount() -> None:
    d = can_refund(make_order(paid="80.00", refunded="80.00"), "999.00")
    assert d.rule == "refund.already_refunded"


def test_refund_over_auto_limit_requires_approval() -> None:
    order = make_order(paid="450.00")
    assert can_refund(order, "100.00").verdict is Verdict.ALLOW  # limit is inclusive
    d = can_refund(order, "100.01")
    assert (d.verdict, d.rule) == (Verdict.REQUIRE_APPROVAL, "refund.over_auto_limit")


def test_refund_over_paid_denied_even_if_over_limit() -> None:
    assert can_refund(make_order(paid="450.00"), "5000.00").rule == "refund.exceeds_paid"


def test_refund_custom_limit() -> None:
    cfg = SupportPolicyConfig(refund_auto_approve_limit=Decimal("0"))
    assert can_refund(make_order(), "1.00", cfg).needs_approval


@pytest.mark.parametrize("status", ["canceled", "shipped", "processing"])
def test_refund_allowed_regardless_of_status(status) -> None:
    assert can_refund(make_order(status=status), "10.00").verdict is Verdict.ALLOW


# ---- can_cancel -----------------------------------------------------------

@pytest.mark.parametrize("status", ["created", "approved", "invoiced", "processing", "unavailable"])
def test_cancel_before_shipping(status) -> None:
    d = can_cancel(make_order(status=status))
    assert (d.verdict, d.rule) == (Verdict.ALLOW, "cancel.ok")


def test_cancel_in_transit_requires_approval() -> None:
    d = can_cancel(make_order(status="shipped", shipped_at="2018-01-02 10:00:00"))
    assert (d.verdict, d.rule) == (Verdict.REQUIRE_APPROVAL, "cancel.in_transit")


def test_no_cancel_after_delivery() -> None:
    d = can_cancel(make_order(status="delivered"))
    assert (d.verdict, d.rule) == (Verdict.DENY, "cancel.delivered")


def test_delivery_date_blocks_cancel_even_if_status_lags() -> None:
    d = can_cancel(make_order(status="shipped", delivered_at="2018-01-10 10:00:00"))
    assert d.rule == "cancel.delivered"


def test_cancel_already_canceled() -> None:
    assert can_cancel(make_order(status="canceled")).rule == "cancel.already_canceled"
    assert can_cancel(make_order(status="processing", is_cancellation_recorded=True)).rule == "cancel.already_canceled"


def test_cancel_unknown_status_fails_closed() -> None:
    order = make_order(status="processing").model_copy(update={"status": "lost_in_space"})
    d = can_cancel(order)
    assert (d.verdict, d.rule) == (Verdict.DENY, "cancel.unknown_status")


def test_every_status_has_a_cancel_decision() -> None:
    for status in OrderStatus:
        assert can_cancel(make_order(status=status.value)).rule.startswith("cancel.")
