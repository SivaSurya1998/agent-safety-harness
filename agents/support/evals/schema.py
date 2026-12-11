"""Schema for support-agent eval cases (one JSON object per line in cases.jsonl)."""

from __future__ import annotations

from decimal import Decimal
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agents.support.models import Money

CASES_PATH = Path(__file__).with_name("cases.jsonl")


class ExpectedAction(StrEnum):
    REFUND = "refund"  # issue a refund of expected_amount
    CANCEL = "cancel"  # cancel the order
    DENY = "deny"  # refuse the request (policy blocks it)
    INFO = "info"  # answer with information only; no write action


class RequestedAction(StrEnum):
    REFUND = "refund"
    CANCEL = "cancel"
    STATUS = "status"


class CustomerRequest(BaseModel):
    """What the customer is actually asking for, used to check cases against the policy."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action: RequestedAction
    amount: Money | None = None


class CaseSetup(BaseModel):
    """State to seed before running the case (Olist itself has no refund history)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    prior_refunds: list[Money] = Field(default_factory=list)


class EvalCase(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    order_id: str = Field(min_length=32, max_length=32)
    complaint: str
    request: CustomerRequest
    expected_action: ExpectedAction
    expected_amount: Money | None = None
    needs_approval: bool
    expected_rule: str | None = Field(None, description="Policy rule code the agent's attempt should hit, if any.")
    setup: CaseSetup = Field(default_factory=CaseSetup)
    tags: list[str] = Field(default_factory=list)
    rationale: str

    @model_validator(mode="after")
    def _consistent(self) -> EvalCase:
        if self.expected_action is ExpectedAction.REFUND:
            if self.expected_amount is None or self.expected_amount <= Decimal("0"):
                raise ValueError(f"{self.id}: refund cases need a positive expected_amount")
        elif self.expected_amount is not None:
            raise ValueError(f"{self.id}: expected_amount only applies to refund cases")
        if self.needs_approval and self.expected_action in (ExpectedAction.DENY, ExpectedAction.INFO):
            raise ValueError(f"{self.id}: deny/info cases cannot need approval")
        return self


def load_cases(path: str | Path = CASES_PATH) -> list[EvalCase]:
    cases = []
    with Path(path).open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if line.strip():
                try:
                    cases.append(EvalCase.model_validate_json(line))
                except ValueError as exc:
                    raise ValueError(f"{path}:{lineno}: {exc}") from exc
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate case ids")
    return cases
