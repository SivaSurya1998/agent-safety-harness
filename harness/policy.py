"""Agent-agnostic policy primitives.

A policy check is a plain, deterministic Python function that returns a
`Decision`. No LLM is ever involved in deciding whether an action is allowed:
the agent proposes, the policy disposes, and a human approves anything the
policy flags as `REQUIRE_APPROVAL`.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict


class Verdict(StrEnum):
    ALLOW = "allow"
    REQUIRE_APPROVAL = "require_approval"
    DENY = "deny"


class Decision(BaseModel):
    """Outcome of a policy check.

    `rule` is a stable machine-readable code (useful for evals and logging);
    `reason` is human-readable and may be shown to the approver or customer.
    """

    model_config = ConfigDict(frozen=True)

    verdict: Verdict
    rule: str
    reason: str

    @property
    def allowed(self) -> bool:
        """True if the action may proceed (possibly after human approval)."""
        return self.verdict is not Verdict.DENY

    @property
    def needs_approval(self) -> bool:
        return self.verdict is Verdict.REQUIRE_APPROVAL

    @classmethod
    def allow(cls, rule: str, reason: str) -> Decision:
        return cls(verdict=Verdict.ALLOW, rule=rule, reason=reason)

    @classmethod
    def require_approval(cls, rule: str, reason: str) -> Decision:
        return cls(verdict=Verdict.REQUIRE_APPROVAL, rule=rule, reason=reason)

    @classmethod
    def deny(cls, rule: str, reason: str) -> Decision:
        return cls(verdict=Verdict.DENY, rule=rule, reason=reason)
