"""Approver CLI for the support agent's approval queue.

    python -m agents.support.approvals list
    python -m agents.support.approvals approve 3 --by alice [--note "..."]
    python -m agents.support.approvals reject 3 --by alice [--note "..."]

Approving runs the action through the harness (the policy is re-checked at
execution time); the LLM is not involved.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agents.support.adk_tools import make_executors
from agents.support.db import DEFAULT_APPROVALS_PATH, DEFAULT_DB_PATH
from harness.approval import Approval, ApprovalQueue, ApprovalStateError, ApprovalStatus


def _fmt(a: Approval) -> str:
    line = f"#{a.approval_id:<4} {a.status:<9} {a.action:<13} {json.dumps(a.args)}  [{a.rule}] {a.reason}"
    if a.decided_by:
        line += f"  by={a.decided_by}"
    if a.error:
        line += f"  error={a.error}"
    return line


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--approvals-db", type=Path, default=DEFAULT_APPROVALS_PATH)
    sub = parser.add_subparsers(dest="cmd", required=True)
    ls = sub.add_parser("list")
    ls.add_argument("--all", action="store_true", help="include decided approvals")
    for name in ("approve", "reject"):
        p = sub.add_parser(name)
        p.add_argument("approval_id", type=int)
        p.add_argument("--by", required=True, help="approver name, recorded for audit")
        p.add_argument("--note")
    args = parser.parse_args(argv)

    queue = ApprovalQueue(args.approvals_db)
    if args.cmd == "list":
        items = queue.list(status=None if args.all else ApprovalStatus.PENDING)
        for a in items:
            print(_fmt(a))
        if not items:
            print("no approvals" if args.all else "no pending approvals")
        return 0
    try:
        if args.cmd == "approve":
            approval = queue.get(args.approval_id)
            executor = make_executors(args.db)[approval.action]
            result = queue.approve(args.approval_id, decided_by=args.by, executor=executor, note=args.note)
        else:
            result = queue.reject(args.approval_id, decided_by=args.by, note=args.note)
    except ApprovalStateError as exc:
        print(f"error: {exc}")
        return 1
    print(_fmt(result))
    return 0 if result.status is not ApprovalStatus.FAILED else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
