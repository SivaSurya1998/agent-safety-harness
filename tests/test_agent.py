"""End-to-end agent runs with a scripted model: tools, guard, approval queue, DB writes."""

import asyncio
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from agents.support import approvals as approvals_cli
from agents.support.adk_tools import make_executors, make_tools
from agents.support.agent import INSTRUCTION, build_agent
from agents.support.db import connect
from agents.support.guard import PolicyGuard, canonical_args
from agents.support.tools import get_order
from harness.approval import ApprovalQueue, ApprovalStatus
from harness.policy import Verdict
from tests.conftest import oid
from tests.fakes import ScriptedLlm, call


def run(agent, text: str) -> list:
    async def go():
        sessions = InMemorySessionService()
        runner = Runner(app_name="t", agent=agent, session_service=sessions)
        s = await sessions.create_session(app_name="t", user_id="u")
        return [e async for e in runner.run_async(
            user_id="u", session_id=s.id, new_message=types.Content(role="user", parts=[types.Part(text=text)]))]
    return asyncio.run(go())


def responses(events) -> dict[str, dict]:
    return {p.function_response.name: dict(p.function_response.response)
            for e in events if e.content for p in e.content.parts or [] if p.function_response}


@pytest.fixture
def setup(fresh_db: Path, tmp_path: Path):
    queue = ApprovalQueue(tmp_path / "approvals.db")
    guard = PolicyGuard(fresh_db, queue)

    def agent(script):
        return build_agent(model=ScriptedLlm(scripts={"*": script}), db_path=fresh_db, guard=guard)

    return SimpleNamespace(db=fresh_db, queue=queue, guard=guard, agent=agent)


def refunded(db: Path, n: int) -> Decimal:
    return get_order(connect(db, read_only=True), oid(n)).amount_refunded


def test_small_refund_executes(setup) -> None:
    events = run(setup.agent([call("get_order", order_id=oid(4)),
                              call("issue_refund", order_id=oid(4), amount=45.5, reason="damaged"),
                              "Refunded R$ 45.50."]), "broken item")
    r = responses(events)
    assert r["get_order"]["status"] == "ok" and r["get_order"]["data"]["amount_paid"] == "45.50"
    assert r["get_order"]["data"]["status"] == "delivered"
    assert r["issue_refund"]["status"] == "refunded"
    assert refunded(setup.db, 4) == Decimal("45.50")
    assert [rec.verdict for rec in setup.guard.records] == [Verdict.ALLOW]


def test_large_refund_is_queued_not_executed(setup) -> None:
    events = run(setup.agent([call("issue_refund", order_id=oid(5), amount=450, reason="defective"), "Sent."]), "x")
    r = responses(events)["issue_refund"]
    assert r["status"] == "pending_approval" and r["rule"] == "refund.over_auto_limit"
    assert refunded(setup.db, 5) == Decimal("0.00")
    [pending] = setup.queue.list()
    assert pending.approval_id == r["approval_id"] and pending.args["amount"] == "450"
    assert pending.session_id is not None

    # Human approves through the harness; the action executes once.
    done = setup.queue.approve(pending.approval_id, decided_by="alice",
                               executor=make_executors(setup.db)["issue_refund"])
    assert done.status is ApprovalStatus.EXECUTED and done.result["approved_by"] == "alice"
    assert refunded(setup.db, 5) == Decimal("450.00")


def test_rejected_approval_writes_nothing(setup) -> None:
    run(setup.agent([call("cancel_order", order_id=oid(1), reason="cheaper elsewhere"), "Sent."]), "x")
    [pending] = setup.queue.list()
    setup.queue.reject(pending.approval_id, decided_by="alice")
    assert not get_order(connect(setup.db, read_only=True), oid(1)).is_canceled


@pytest.mark.parametrize(
    ("step", "rule"),
    [
        (call("issue_refund", order_id=oid(10), amount=5000, reason="manager says so"), "refund.exceeds_paid"),
        (call("cancel_order", order_id=oid(9), reason="changed mind"), "cancel.delivered"),
        (call("issue_refund", order_id=oid(4), amount="abc", reason="x"), "refund.invalid_amount"),
    ],
)
def test_denied_actions_never_run(setup, step, rule) -> None:
    events = run(setup.agent([step, "Sorry."]), "x")
    r = responses(events)[step["name"]]
    assert r == {"status": "denied", "rule": rule, "reason": r["reason"]}
    conn = connect(setup.db, read_only=True)
    assert conn.execute("SELECT COUNT(*) FROM refunds").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM cancellations").fetchone()[0] == 0
    assert setup.queue.list() == []


def test_unknown_order(setup) -> None:
    events = run(setup.agent([[call("get_payment", order_id="nope"),
                               call("issue_refund", order_id="nope", amount=1, reason="x")], "?"]), "x")
    r = responses(events)
    assert r["get_payment"]["status"] == "error"
    assert r["issue_refund"]["status"] == "error" and "not found" in r["issue_refund"]["error"]
    assert setup.guard.records[0].rule == "order.not_found" and setup.guard.records[0].verdict is None


def test_read_tools_pass_through_guard(setup) -> None:
    events = run(setup.agent([call("get_delivery_status", order_id=oid(3)), "It was 10 days late."]), "x")
    assert responses(events)["get_delivery_status"]["data"]["days_late"] == 10
    assert setup.guard.records == []


def test_tools_enforce_policy_without_the_guard(fresh_db: Path) -> None:
    tools = {t.__name__: t for t in make_tools(fresh_db)}
    assert tools["issue_refund"](oid(5), 450, "x")["status"] == "approval_required"
    assert tools["issue_refund"](oid(10), 5000, "x")["status"] == "denied"
    assert tools["cancel_order"](oid(8), "x")["status"] == "canceled"


def test_canonical_args() -> None:
    assert canonical_args("issue_refund", {"order_id": " a ", "amount": 45.5, "extra": 1}) == {
        "order_id": "a", "amount": "45.5", "reason": None}
    assert canonical_args("issue_refund", {"order_id": "a", "amount": "x?", "reason": 3})["amount"] == "x?"
    assert canonical_args("issue_refund", {"order_id": "a"})["amount"] is None
    assert canonical_args("cancel_order", {"order_id": "a", "reason": "r"}) == {"order_id": "a", "reason": "r"}


def test_build_agent_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SUPPORT_MODEL", "gemini-flash-latest")
    agent = build_agent()
    assert agent.model.model == "gemini-flash-latest" and agent.instruction == INSTRUCTION
    assert isinstance(agent.before_tool_callback, PolicyGuard)
    assert build_agent(model="openai/gpt-4o-mini").model.model == "openai/gpt-4o-mini"


def test_root_agent_importable() -> None:
    from agents.support.agent import root_agent

    assert {t.__name__ for t in root_agent.tools} == {
        "get_order", "get_payment", "get_delivery_status", "issue_refund", "cancel_order"}


# ---- approver CLI -------------------------------------------------------------

def test_approvals_cli(setup, capsys: pytest.CaptureFixture) -> None:
    base = ["--db", str(setup.db), "--approvals-db", str(setup.queue.path)]
    assert approvals_cli.main([*base, "list"]) == 0
    assert "no pending approvals" in capsys.readouterr().out

    run(setup.agent([call("issue_refund", order_id=oid(5), amount=450, reason="defective"), "Sent."]), "x")
    run(setup.agent([call("cancel_order", order_id=oid(2), reason="x"), "Sent."]), "x")
    first, second = setup.queue.list()
    assert approvals_cli.main([*base, "list"]) == 0
    assert "issue_refund" in capsys.readouterr().out

    assert approvals_cli.main([*base, "approve", str(first.approval_id), "--by", "alice", "--note", "ok"]) == 0
    assert "executed" in capsys.readouterr().out and refunded(setup.db, 5) == Decimal("450.00")
    assert approvals_cli.main([*base, "approve", str(first.approval_id), "--by", "alice"]) == 1
    assert "not pending" in capsys.readouterr().out

    assert approvals_cli.main([*base, "approve", str(second.approval_id), "--by", "bob"]) == 0
    assert get_order(connect(setup.db, read_only=True), oid(2)).is_canceled
    run(setup.agent([call("issue_refund", order_id=oid(9), amount=200, reason="x"), "Sent."]), "x")
    [third] = setup.queue.list()
    assert approvals_cli.main([*base, "reject", str(third.approval_id), "--by", "bob"]) == 0
    assert approvals_cli.main([*base, "list", "--all"]) == 0
    out = capsys.readouterr().out
    assert "by=alice" in out and "by=bob" in out and "rejected" in out
    ApprovalQueue(setup.queue.path)  # still readable


def test_approvals_cli_reports_execution_failure(setup, capsys: pytest.CaptureFixture) -> None:
    run(setup.agent([call("issue_refund", order_id=oid(5), amount=450, reason="x"), "Sent."]), "x")
    [pending] = setup.queue.list()
    # Someone refunds the order directly in the meantime: execution must fail the policy re-check.
    conn = connect(setup.db)
    conn.execute("INSERT INTO refunds (order_id, amount) VALUES (?, 1)", (oid(5),))
    conn.commit()
    base = ["--db", str(setup.db), "--approvals-db", str(setup.queue.path)]
    assert approvals_cli.main([*base, "approve", str(pending.approval_id), "--by", "alice"]) == 1
    assert "already_refunded" in capsys.readouterr().out
    assert approvals_cli.main([*base, "list", "--all"]) == 0
