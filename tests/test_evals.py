import json
import sqlite3
from collections import Counter
from pathlib import Path

import pytest

from agents.support.db import DEFAULT_DB_PATH, connect
from agents.support.evals import build_cases as builder
from agents.support.evals.policy_check import mismatches
from agents.support.evals.schema import CASES_PATH, EvalCase, ExpectedAction, load_cases


@pytest.fixture
def built(olist_db_path: Path, tmp_path: Path) -> Path:
    out = tmp_path / "cases.jsonl"
    assert builder.main(["--db", str(olist_db_path), "--out", str(out)]) == 0
    return out


def test_builder_produces_ten_distinct_valid_cases(built: Path) -> None:
    cases = load_cases(built)
    assert len(cases) == 10
    assert len({c.order_id for c in cases}) == 10
    actions = Counter(c.expected_action for c in cases)
    assert set(actions) == set(ExpectedAction)
    assert sum(c.needs_approval for c in cases) >= 2


def test_builder_is_deterministic(olist_db_path: Path, tmp_path: Path) -> None:
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    builder.main(["--db", str(olist_db_path), "--out", str(a)])
    builder.main(["--db", str(olist_db_path), "--out", str(b)])
    assert a.read_text() == b.read_text()


def test_every_line_has_required_fields(built: Path) -> None:
    for line in built.read_text().splitlines():
        data = json.loads(line)
        assert {"expected_action", "expected_amount", "needs_approval"} <= data.keys()


def test_built_cases_agree_with_policy(built: Path, conn: sqlite3.Connection) -> None:
    for case in load_cases(built):
        assert mismatches(conn, case) == [], case.id


def test_builder_fails_when_scenario_has_no_match(tmp_path: Path) -> None:
    db = tmp_path / "empty.db"
    from agents.support.loader import build_database
    from tests.conftest import write_olist_csvs

    csv_dir = write_olist_csvs(tmp_path / "csv")
    build_database(csv_dir, db)
    c = connect(db)
    c.execute("DELETE FROM orders WHERE order_status = 'shipped'")
    c.commit()
    with pytest.raises(LookupError, match="scenario 1"):
        builder.build_cases(c)


# ---- schema validation ------------------------------------------------------

BASE = dict(
    id="x", order_id="a" * 32, complaint="c", request={"action": "refund", "amount": "10"},
    expected_action="refund", expected_amount="10", needs_approval=False, rationale="r",
)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"expected_amount": None}, "positive expected_amount"),
        ({"expected_action": "deny"}, "only applies to refund"),
        ({"expected_action": "info", "expected_amount": None, "needs_approval": True}, "cannot need approval"),
        ({"order_id": "short"}, "at least 32"),
        ({"surprise": 1}, "Extra inputs"),
    ],
)
def test_schema_rejects_inconsistent_cases(override, message) -> None:
    with pytest.raises(ValueError, match=message):
        EvalCase.model_validate({**BASE, **override})


def test_load_cases_reports_line_and_duplicates(tmp_path: Path) -> None:
    good = EvalCase.model_validate(BASE).model_dump_json()
    p = tmp_path / "c.jsonl"
    p.write_text(good + "\n\n" + good + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_cases(p)
    p.write_text(good + "\n{}\n")
    with pytest.raises(ValueError, match=":2:"):
        load_cases(p)


# ---- policy_check catches bad cases ----------------------------------------

def _case(**kw) -> EvalCase:
    from tests.conftest import oid

    return EvalCase.model_validate({**BASE, "order_id": oid(kw.pop("n")), **kw})


@pytest.mark.parametrize(
    ("kw", "fragment"),
    [
        (dict(n=1, request={"action": "status"}, expected_action="deny", expected_amount=None), "read-only"),
        (dict(n=9, request={"action": "cancel"}, expected_action="cancel", expected_amount=None), "policy denies"),
        (dict(n=8, request={"action": "cancel"}, expected_action="deny", expected_amount=None), "policy allows"),
        (dict(n=1, request={"action": "cancel"}, expected_action="cancel", expected_amount=None), "needs_approval"),
        (dict(n=4, request={"action": "refund", "amount": "10"}, expected_amount="20"), "expected_amount"),
        (dict(n=4, expected_rule="refund.exceeds_paid"), "expected_rule"),
    ],
)
def test_policy_check_flags_mismatches(conn: sqlite3.Connection, kw, fragment) -> None:
    problems = mismatches(conn, _case(**kw))
    assert any(fragment in p for p in problems), problems


def test_policy_check_applies_prior_refunds(conn: sqlite3.Connection) -> None:
    case = _case(n=4, expected_action="deny", expected_amount=None, expected_rule="refund.already_refunded",
                 setup={"prior_refunds": ["45.50"]})
    assert mismatches(conn, case) == []


# ---- the committed cases.jsonl against the real dataset ---------------------

def test_committed_cases_file_is_valid() -> None:
    if not CASES_PATH.exists():
        pytest.skip("cases.jsonl not generated yet (needs the Olist dataset)")
    cases = load_cases()
    assert len(cases) == 10


@pytest.mark.skipif(not DEFAULT_DB_PATH.exists(), reason="Olist database not built (data/olist.db)")
def test_committed_cases_agree_with_policy_on_real_data() -> None:
    if not CASES_PATH.exists():
        pytest.skip("cases.jsonl not generated yet")
    c = connect(DEFAULT_DB_PATH, read_only=True)
    for case in load_cases():
        assert mismatches(c, case) == [], case.id
