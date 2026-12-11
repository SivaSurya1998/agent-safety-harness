"""Durable human-approval queue (agent-agnostic).

When a policy check returns REQUIRE_APPROVAL, the agent's request is parked
here instead of executing. A human (CLI today, Streamlit later) approves or
rejects it; on approval the *harness* runs the action through an executor the
agent registered, so the LLM never performs a gated action itself.

State lives in SQLite so pending approvals survive restarts. We deliberately
don't use ADK's built-in tool confirmation: it doesn't support
DatabaseSessionService, so pending confirmations would be lost on restart.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from harness.policy import Decision

SCHEMA = """
CREATE TABLE IF NOT EXISTS approvals (
    approval_id INTEGER PRIMARY KEY AUTOINCREMENT,
    agent       TEXT NOT NULL,
    action      TEXT NOT NULL,
    subject     TEXT,
    args        TEXT NOT NULL,
    rule        TEXT NOT NULL,
    reason      TEXT NOT NULL,
    session_id  TEXT,
    status      TEXT NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending', 'approved', 'rejected', 'executed', 'failed')),
    decided_by  TEXT,
    note        TEXT,
    result      TEXT,
    error       TEXT,
    created_at  TEXT NOT NULL DEFAULT (datetime('now')),
    decided_at  TEXT
);
CREATE INDEX IF NOT EXISTS idx_approvals_status ON approvals(status);
"""

Executor = Callable[[Mapping[str, Any], str], Mapping[str, Any]]
"""Runs an approved action: (args, decided_by) -> JSON-serialisable result."""


class ApprovalStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"  # claimed by an approver, executor running
    REJECTED = "rejected"
    EXECUTED = "executed"
    FAILED = "failed"


class Approval(BaseModel):
    model_config = ConfigDict(frozen=True)

    approval_id: int
    agent: str
    action: str
    subject: str | None
    args: dict[str, Any]
    rule: str
    reason: str
    session_id: str | None
    status: ApprovalStatus
    decided_by: str | None
    note: str | None
    result: dict[str, Any] | None
    error: str | None
    created_at: datetime
    decided_at: datetime | None


class ApprovalStateError(RuntimeError):
    """The approval doesn't exist or is no longer pending."""


class ApprovalQueue:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        try:
            conn.executescript(SCHEMA)
            yield conn
        finally:
            conn.close()

    @staticmethod
    def _row(row: sqlite3.Row) -> Approval:
        data = dict(row)
        data["args"] = json.loads(data["args"])
        data["result"] = json.loads(data["result"]) if data["result"] else None
        return Approval.model_validate(data)

    def enqueue(
        self,
        *,
        agent: str,
        action: str,
        args: Mapping[str, Any],
        decision: Decision,
        subject: str | None = None,
        session_id: str | None = None,
    ) -> Approval:
        """Park a gated action. A duplicate pending request for the same subject returns the existing one."""
        if not decision.needs_approval:
            raise ValueError(f"decision {decision.verdict} does not require approval")
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT * FROM approvals WHERE agent = ? AND action = ? AND subject IS ? AND status = 'pending'",
                (agent, action, subject),
            ).fetchone()
            if existing is not None:
                conn.rollback()
                return self._row(existing)
            cur = conn.execute(
                "INSERT INTO approvals (agent, action, subject, args, rule, reason, session_id) VALUES (?,?,?,?,?,?,?)",
                (agent, action, subject, json.dumps(dict(args), sort_keys=True), decision.rule, decision.reason,
                 session_id),
            )
            conn.commit()
            return self._get(conn, cur.lastrowid)

    def _get(self, conn: sqlite3.Connection, approval_id: int) -> Approval:
        row = conn.execute("SELECT * FROM approvals WHERE approval_id = ?", (approval_id,)).fetchone()
        if row is None:
            raise ApprovalStateError(f"approval {approval_id} not found")
        return self._row(row)

    def get(self, approval_id: int) -> Approval:
        with self._connect() as conn:
            return self._get(conn, approval_id)

    def list(self, status: ApprovalStatus | None = ApprovalStatus.PENDING, agent: str | None = None) -> list[Approval]:
        sql, params = "SELECT * FROM approvals WHERE 1=1", []
        if status is not None:
            sql += " AND status = ?"
            params.append(status.value)
        if agent is not None:
            sql += " AND agent = ?"
            params.append(agent)
        with self._connect() as conn:
            return [self._row(r) for r in conn.execute(sql + " ORDER BY approval_id", params)]

    def _claim(self, approval_id: int, new_status: ApprovalStatus, decided_by: str, note: str | None) -> None:
        """Atomically move pending -> new_status, so two approvers can't both act."""
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE approvals SET status = ?, decided_by = ?, note = ?, decided_at = datetime('now') "
                "WHERE approval_id = ? AND status = 'pending'",
                (new_status.value, decided_by, note, approval_id),
            )
            conn.commit()
            if cur.rowcount == 0:
                status = self._get(conn, approval_id).status  # raises if missing
                raise ApprovalStateError(f"approval {approval_id} is {status}, not pending")

    def approve(self, approval_id: int, *, decided_by: str, executor: Executor, note: str | None = None) -> Approval:
        if not decided_by.strip():
            raise ValueError("decided_by is required")
        self._claim(approval_id, ApprovalStatus.APPROVED, decided_by, note)
        approval = self.get(approval_id)
        try:
            result = dict(executor(approval.args, decided_by))
        except Exception as exc:  # record any executor failure; the approver sees it
            self._finish(approval_id, ApprovalStatus.FAILED, error=f"{type(exc).__name__}: {exc}")
        else:
            self._finish(approval_id, ApprovalStatus.EXECUTED, result=result)
        return self.get(approval_id)

    def reject(self, approval_id: int, *, decided_by: str, note: str | None = None) -> Approval:
        if not decided_by.strip():
            raise ValueError("decided_by is required")
        self._claim(approval_id, ApprovalStatus.REJECTED, decided_by, note)
        return self.get(approval_id)

    def _finish(self, approval_id: int, status: ApprovalStatus, *, result: dict | None = None,
                error: str | None = None) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE approvals SET status = ?, result = ?, error = ? WHERE approval_id = ?",
                (status.value, json.dumps(result, default=str) if result is not None else None, error, approval_id),
            )
            conn.commit()
