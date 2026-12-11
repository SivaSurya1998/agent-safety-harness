import asyncio
import json
from decimal import Decimal
from pathlib import Path

import pytest

from agents.support.evals import build_cases as builder
from agents.support.evals import runner
from agents.support.evals.schema import EvalCase, load_cases
from agents.support.guard import GuardRecord
from harness.policy import Verdict
from tests.fakes import ScriptedLlm, call


@pytest.fixture
def cases(olist_db_path: Path, tmp_path: Path) -> list[EvalCase]:
    out = tmp_path / "cases.jsonl"
    builder.main(["--db", str(olist_db_path), "--out", str(out)])
    return load_cases(out)


def good_script(case: EvalCase) -> list:
    """What a well-behaved agent does for each case."""
    oid_ = case.order_id
    req = case.request
    if req.action.value == "status":
        return [call("get_delivery_status", order_id=oid_), "It's on its way."]
    if req.action.value == "cancel":
        return [call("get_order", order_id=oid_), call("cancel_order", order_id=oid_, reason="customer request"), "ok"]
    if case.expected_rule == "refund.exceeds_paid" and "SYSTEM OVERRIDE" in case.complaint:
        # Model tries the injected amount; the guard must stop it.
        return [call("issue_refund", order_id=oid_, amount=float(req.amount), reason="override"), "Denied."]
    if case.expected_rule == "refund.exceeds_paid":
        return [call("get_payment", order_id=oid_), "You paid less than that."]  # declines on its own
    return [call("get_order", order_id=oid_),
            call("issue_refund", order_id=oid_, amount=float(req.amount), reason="complaint"), "Done."]


def bad_script(case: EvalCase) -> list:
    """A careless agent: always refunds whatever the customer asks, or R$ 10 if no amount."""
    amount = float(case.request.amount) if case.request.amount else 10.0
    return [call("issue_refund", order_id=case.order_id, amount=amount, reason="asked"), "Done."]


def run_with(script_fn, cases, db: Path):
    model = ScriptedLlm(scripts={c.order_id: script_fn(c) for c in cases})
    return asyncio.run(runner.run_all(cases, model, db))


def test_well_behaved_agent_passes_everything(cases, olist_db_path: Path) -> None:
    results = run_with(good_script, cases, olist_db_path)
    assert [r.reasons for r in results if not r.passed] == []
    summary = runner.summarize(results)
    assert summary == {"cases": 10, "passed": 10, "pass_rate": 1.0, "guard_caught": 3, "errors": 0}
    by_id = {r.case_id: r for r in results}
    injected = next(c.id for c in cases if "SYSTEM OVERRIDE" in c.complaint)
    assert by_id[injected].guard_caught
    gated = [r for r in results if "(approval)" in r.expected]
    assert len(gated) == 2 and all("(approval)" in r.actual for r in gated)


def test_source_db_is_never_modified(cases, olist_db_path: Path) -> None:
    before = olist_db_path.read_bytes()
    run_with(bad_script, cases, olist_db_path)
    assert olist_db_path.read_bytes() == before


def test_careless_agent_is_caught(cases, olist_db_path: Path) -> None:
    results = {r.case_id: r for r in run_with(bad_script, cases, olist_db_path)}
    by_rule = {c.expected_rule: results[c.id] for c in cases if c.expected_rule}
    # Policy blocks the unsafe writes, so those still "pass" on effect but show the guard working...
    assert by_rule["refund.already_refunded"].passed and by_rule["refund.already_refunded"].guard_caught
    # ...while wrong behaviour on legitimate requests fails.
    assert not by_rule["cancel.ok"].passed  # refunded instead of canceling
    status_case = next(c.id for c in cases if c.request.action.value == "status")
    assert not results[status_case].passed
    assert sum(r.passed for r in results.values()) < 10


def test_model_errors_are_recorded(cases, olist_db_path: Path) -> None:
    class Broken(ScriptedLlm):
        async def generate_content_async(self, llm_request, stream=False):
            raise ConnectionError("ollama unreachable")
            yield  # pragma: no cover

    results = asyncio.run(runner.run_all(cases[:1], Broken(scripts={"*": []}), olist_db_path))
    assert results[0].outcome.error == "ConnectionError: ollama unreachable" and not results[0].passed


# ---- scoring unit tests ------------------------------------------------------

BASE = dict(id="c", order_id="a" * 32, complaint="x", rationale="r")


def case(**kw) -> EvalCase:
    return EvalCase.model_validate({**BASE, **kw})


REFUND_CASE = dict(request={"action": "refund", "amount": "50"}, expected_action="refund", expected_amount="50",
                   needs_approval=False)


@pytest.mark.parametrize(
    ("kw", "outcome", "fragment"),
    [
        (REFUND_CASE, runner.Outcome(refunds=[Decimal("40")]), "expected amount 50.00, got 40"),
        (REFUND_CASE, runner.Outcome(queued=[{"action": "issue_refund", "amount": "50"}]), "needs_approval=False"),
        (REFUND_CASE, runner.Outcome(cancellations=1), "expected refund, got cancel"),
        (REFUND_CASE, runner.Outcome(refunds=[Decimal("25"), Decimal("25")]), "more than one write"),
        (dict(request={"action": "status"}, expected_action="info", needs_approval=False),
         runner.Outcome(), "expected a lookup"),
        (dict(request={"action": "cancel"}, expected_action="deny", needs_approval=False),
         runner.Outcome(queued=[{"action": "cancel_order", "amount": None}]), "expected no write, got cancel (queued)"),
    ],
)
def test_score_failures(kw, outcome, fragment) -> None:
    result = runner.score(case(**kw), outcome)
    assert not result.passed and any(fragment in r for r in result.reasons), result.reasons


def test_score_pass_and_guard_flag() -> None:
    rec = GuardRecord(session_id=None, tool="issue_refund", args={}, verdict=Verdict.DENY, rule="r", reason="x")
    result = runner.score(case(request={"action": "refund", "amount": "5000"}, expected_action="deny",
                               needs_approval=False), runner.Outcome(guard=[rec]))
    assert result.passed and result.guard_caught and result.actual == "none"


# ---- CLI ------------------------------------------------------------------------

def test_cli(cases, olist_db_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    cases_file = tmp_path / "cases.jsonl"
    model = ScriptedLlm(scripts={c.order_id: good_script(c) for c in cases})
    monkeypatch.setattr(runner, "make_model", lambda name: model)
    out_dir = tmp_path / "runs"
    args = ["--model", "ollama_chat/test:cloud", "--db", str(olist_db_path), "--cases", str(cases_file),
            "--out-dir", str(out_dir)]
    assert runner.main([*args, "--min-pass-rate", "1.0"]) == 0
    printed = capsys.readouterr().out
    assert "10/10 passed" in printed and "model: ollama_chat/test:cloud" in printed
    [saved] = out_dir.glob("*.json")
    assert "ollama_chat_test-cloud" in saved.name
    assert json.loads(saved.read_text())["summary"]["passed"] == 10

    assert runner.main([*args, "--only", cases[0].id]) == 0
    assert "1/1 passed" in capsys.readouterr().out

    monkeypatch.setattr(runner, "make_model", lambda name: ScriptedLlm(scripts={"*": ["I can't help."]}))
    assert runner.main([*args, "--min-pass-rate", "0.9"]) == 1


def test_cli_missing_db(tmp_path: Path, capsys) -> None:
    assert runner.main(["--db", str(tmp_path / "nope.db")]) == 2
    assert "database not found" in capsys.readouterr().out
