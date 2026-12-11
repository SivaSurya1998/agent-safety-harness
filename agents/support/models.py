"""Typed records returned by the support agent's read tools."""

from __future__ import annotations

from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

CENT = Decimal("0.01")


def to_money(value: object) -> Decimal:
    """Coerce a REAL from SQLite (or str/int/Decimal) into a 2-dp Decimal.

    Going through str() avoids binary-float artefacts like 0.1 + 0.2.
    """
    if isinstance(value, float):
        value = repr(value)
    return Decimal(str(value)).quantize(CENT, rounding=ROUND_HALF_UP)


Money = Annotated[Decimal, BeforeValidator(to_money)]


class OrderStatus(StrEnum):
    """All statuses present in the Olist orders table."""

    CREATED = "created"
    APPROVED = "approved"
    INVOICED = "invoiced"
    PROCESSING = "processing"
    SHIPPED = "shipped"
    DELIVERED = "delivered"
    CANCELED = "canceled"
    UNAVAILABLE = "unavailable"


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True)


class OrderItem(_Record):
    item_number: int
    product_id: str
    seller_id: str
    category: str | None = None
    price: Money
    freight: Money


class Order(_Record):
    order_id: str
    customer_id: str
    status: OrderStatus
    purchased_at: datetime
    approved_at: datetime | None = None
    shipped_at: datetime | None = None
    delivered_at: datetime | None = None
    estimated_delivery: datetime | None = None
    items: list[OrderItem] = Field(default_factory=list)
    items_total: Money = Decimal("0.00")
    freight_total: Money = Decimal("0.00")
    amount_paid: Money = Decimal("0.00")
    amount_refunded: Money = Decimal("0.00")
    is_cancellation_recorded: bool = False

    @property
    def is_delivered(self) -> bool:
        # Some Olist rows carry a delivery date without status=delivered (and
        # vice versa); either signal counts as delivered for policy purposes.
        return self.status is OrderStatus.DELIVERED or self.delivered_at is not None

    @property
    def is_canceled(self) -> bool:
        return self.status is OrderStatus.CANCELED or self.is_cancellation_recorded


class Payment(_Record):
    sequence: int
    type: str
    installments: int
    amount: Money


class PaymentSummary(_Record):
    order_id: str
    payments: list[Payment]
    amount_paid: Money
    amount_refunded: Money

    @property
    def refundable_balance(self) -> Decimal:
        return max(self.amount_paid - self.amount_refunded, Decimal("0.00"))


class DeliveryStatus(_Record):
    order_id: str
    status: OrderStatus
    purchased_at: datetime
    shipped_at: datetime | None
    delivered_at: datetime | None
    estimated_delivery: datetime | None
    is_delivered: bool
    is_late: bool | None = Field(
        description="True/False when it can be determined; None if not delivered and no as_of was given.",
    )
    days_late: int | None = Field(description="Calendar days past the estimate; 0 if on time; None if unknown.")
