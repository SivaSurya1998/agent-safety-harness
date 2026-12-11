from pathlib import Path

import pytest

from harness.approval import ApprovalQueue, ApprovalStateError, ApprovalStatus
from harness.policy import Decision

GATED = Decision.require_approval("refund.over_auto_limit", "too big")


@pytest.fixture
def queue(tmp_path: Path) -> ApprovalQueue:
    return ApprovalQueue(tmp_path / "sub" / "approvals.db")


def enqueue(queue: ApprovalQueue, subject: str = "o1", **kw):
    return queue.enqueue(agent="support", action="issue_refund", args={"order_id": subject, "amount": "150.00"},
                         decision=GATED, subject=subject, session_id="s1", **kw)


def test_enqueue_and_list(queue: ApprovalQueue) -> None:
    a = enqueue(queue)
    assert a.status is ApprovalStatus.PENDING and a.args == {"amount": "150.00", "order_id": "o1"}
    assert a.rule == "refund.over_auto_limit" and a.session_id == "s1"
    assert [x.approval_id for x in queue.list()] == [a.approval_id]
    assert queue.list(agent="other") == []


def test_duplicate_pending_request_is_deduplicated(queue: ApprovalQueue) -> None:
    assert enqueue(queue).approval_id == enqueue(queue).approval_id
    assert enqueue(queue, subject="o2").approval_id != enqueue(queue).approval_id


def test_only_gated_decisions_can_be_enqueued(queue: ApprovalQueue) -> None:
    with pytest.raises(ValueError, match="does not require approval"):
        queue.enqueue(agent="a", action="x", args={}, decision=Decision.allow("ok", "fine"))


def test_approve_runs_executor_once(queue: ApprovalQueue) -> None:
    a = enqueue(queue)
    calls = []

    def executor(args, decided_by):
        calls.append((dict(args), decided_by))
        return {"status": "refunded", "refund_id": 7}

    done = queue.approve(a.approval_id, decided_by="alice", executor=executor, note="ok")
    assert done.status is ApprovalStatus.EXECUTED and done.result == {"status": "refunded", "refund_id": 7}
    assert done.decided_by == "alice" and done.note == "ok" and done.decided_at is not None
    assert calls == [({"amount": "150.00", "order_id": "o1"}, "alice")]
    with pytest.raises(ApprovalStateError, match="executed, not pending"):
        queue.approve(a.approval_id, decided_by="bob", executor=executor)
    assert len(calls) == 1
    # A new request for the same subject is allowed once the old one is decided.
    assert enqueue(queue).approval_id != a.approval_id


def test_executor_failure_is_recorded(queue: ApprovalQueue) -> None:
    a = enqueue(queue)

    def boom(args, decided_by):
        raise RuntimeError("db locked")

    done = queue.approve(a.approval_id, decided_by="alice", executor=boom)
    assert done.status is ApprovalStatus.FAILED and done.error == "RuntimeError: db locked" and done.result is None


def test_reject(queue: ApprovalQueue) -> None:
    a = enqueue(queue)
    done = queue.reject(a.approval_id, decided_by="alice", note="fraud")
    assert done.status is ApprovalStatus.REJECTED and done.note == "fraud"
    assert queue.list() == []
    assert [x.status for x in queue.list(status=None)] == [ApprovalStatus.REJECTED]


@pytest.mark.parametrize("who", ["", "  "])
def test_decider_required(queue: ApprovalQueue, who: str) -> None:
    a = enqueue(queue)
    with pytest.raises(ValueError):
        queue.approve(a.approval_id, decided_by=who, executor=lambda *_: {})
    with pytest.raises(ValueError):
        queue.reject(a.approval_id, decided_by=who)


def test_unknown_approval(queue: ApprovalQueue) -> None:
    with pytest.raises(ApprovalStateError, match="not found"):
        queue.reject(999, decided_by="alice")
    with pytest.raises(ApprovalStateError, match="not found"):
        queue.get(999)


def test_state_survives_reopen(tmp_path: Path) -> None:
    a = enqueue(ApprovalQueue(tmp_path / "q.db"))
    assert ApprovalQueue(tmp_path / "q.db").get(a.approval_id).status is ApprovalStatus.PENDING
