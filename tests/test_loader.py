from pathlib import Path

import pytest

from agents.support import loader
from agents.support.db import connect
from tests.conftest import ORDERS, oid, write_olist_csvs


def test_row_counts_match_csvs(olist_db_path: Path) -> None:
    conn = connect(olist_db_path, read_only=True)
    count = lambda t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]  # noqa: E731
    assert count("orders") == len(ORDERS)
    assert count("order_items") == sum(len(o[7]) for o in ORDERS)
    assert count("order_payments") == sum(len(o[8]) for o in ORDERS)
    assert count("refunds") == 0
    assert count("cancellations") == 0
    assert count("geolocation") == 0  # skipped by default


def test_empty_strings_become_null(olist_db_path: Path) -> None:
    conn = connect(olist_db_path, read_only=True)
    row = conn.execute("SELECT * FROM orders WHERE order_id = ?", (oid(1),)).fetchone()
    assert row["order_delivered_customer_date"] is None


def test_numeric_columns_are_typed(olist_db_path: Path) -> None:
    conn = connect(olist_db_path, read_only=True)
    row = conn.execute(
        "SELECT typeof(payment_value), typeof(payment_installments) FROM order_payments LIMIT 1"
    ).fetchone()
    assert tuple(row) == ("real", "integer")


def test_bom_in_translation_file_is_handled(olist_db_path: Path) -> None:
    conn = connect(olist_db_path, read_only=True)
    assert conn.execute("SELECT product_category_name_english FROM product_category_name_translation").fetchone()[0] \
        == "health_beauty"


def test_rebuild_is_idempotent(tmp_path: Path) -> None:
    csv_dir = write_olist_csvs(tmp_path / "csv")
    db = tmp_path / "out" / "olist.db"
    first = loader.build_database(csv_dir, db)
    second = loader.build_database(csv_dir, db)
    assert first == second
    assert not db.with_suffix(".db.tmp").exists()


def test_optional_files_may_be_missing(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("WARNING")
    csv_dir = write_olist_csvs(tmp_path / "csv")
    (csv_dir / "olist_sellers_dataset.csv").unlink()
    counts = loader.build_database(csv_dir, tmp_path / "olist.db")
    assert "sellers" not in counts
    assert "skipping sellers" in caplog.text


def test_geolocation_opt_in(tmp_path: Path) -> None:
    csv_dir = write_olist_csvs(tmp_path / "csv")
    (csv_dir / "olist_geolocation_dataset.csv").write_text(
        "geolocation_zip_code_prefix,geolocation_lat,geolocation_lng,geolocation_city,geolocation_state\n"
        "01037,-23.54,-46.63,sao paulo,SP\n"
    )
    assert "geolocation" not in loader.build_database(csv_dir, tmp_path / "a.db")
    counts = loader.build_database(csv_dir, tmp_path / "b.db", include_geolocation=True)
    assert counts["geolocation"] == 1


def test_missing_required_file(tmp_path: Path) -> None:
    csv_dir = write_olist_csvs(tmp_path / "csv")
    (csv_dir / "olist_order_payments_dataset.csv").unlink()
    with pytest.raises(loader.LoaderError, match="required file missing"):
        loader.build_database(csv_dir, tmp_path / "olist.db")


def test_missing_csv_dir(tmp_path: Path) -> None:
    with pytest.raises(loader.LoaderError, match="CSV directory not found"):
        loader.build_database(tmp_path / "nope", tmp_path / "olist.db")


def test_bad_header_fails_without_clobbering_existing_db(tmp_path: Path) -> None:
    csv_dir = write_olist_csvs(tmp_path / "csv")
    db = tmp_path / "olist.db"
    loader.build_database(csv_dir, db)
    before = db.read_bytes()
    (csv_dir / "olist_orders_dataset.csv").write_text("order_id,wrong\nx,y\n")
    with pytest.raises(loader.LoaderError, match="missing columns"):
        loader.build_database(csv_dir, db)
    assert db.read_bytes() == before
    assert not db.with_suffix(".db.tmp").exists()


def test_cli(tmp_path: Path) -> None:
    csv_dir = write_olist_csvs(tmp_path / "csv")
    assert loader.main(["--csv-dir", str(csv_dir), "--db", str(tmp_path / "olist.db")]) == 0
    assert loader.main(["--csv-dir", str(tmp_path / "nope"), "--db", str(tmp_path / "x.db")]) == 1


def test_read_only_connect_requires_existing_db(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        connect(tmp_path / "missing.db", read_only=True)
