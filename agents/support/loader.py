"""Load the Olist Brazilian E-Commerce CSVs into SQLite.

Usage:
    python -m agents.support.loader --csv-dir data/olist --db data/olist.db

Download the dataset from
https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce and unzip it into
--csv-dir. The build writes to a temp file and atomically replaces --db, so a
failed load never leaves a half-built database behind.
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import sqlite3
from collections.abc import Iterator
from pathlib import Path

from agents.support.db import ACTIONS_SCHEMA, DEFAULT_DB_PATH, OLIST_SCHEMA

log = logging.getLogger(__name__)

# table name -> CSV file name
TABLE_FILES: dict[str, str] = {
    "customers": "olist_customers_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "product_category_name_translation": "product_category_name_translation.csv",
    "geolocation": "olist_geolocation_dataset.csv",
}
REQUIRED_TABLES = ("orders", "order_items", "order_payments")
# geolocation is ~1M rows and unused by the support agent; opt in with --geolocation.
OPTIONAL_BY_DEFAULT_SKIPPED = ("geolocation",)


class LoaderError(RuntimeError):
    pass


def _table_columns(conn: sqlite3.Connection, table: str) -> list[str]:
    return [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]


def _rows(csv_path: Path, columns: list[str]) -> Iterator[tuple]:
    # utf-8-sig strips the BOM that product_category_name_translation.csv ships with.
    with csv_path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        header = set(reader.fieldnames or [])
        missing = [c for c in columns if c not in header]
        if missing:
            raise LoaderError(f"{csv_path.name}: missing columns {missing}")
        for record in reader:
            # Empty strings become NULL so "not delivered yet" is NULL, not "".
            yield tuple(record[c] if record[c] != "" else None for c in columns)


def load_table(conn: sqlite3.Connection, table: str, csv_path: Path) -> int:
    columns = _table_columns(conn, table)
    placeholders = ", ".join("?" for _ in columns)
    sql = f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({placeholders})"
    cur = conn.executemany(sql, _rows(csv_path, columns))
    return cur.rowcount


def build_database(
    csv_dir: str | Path,
    db_path: str | Path = DEFAULT_DB_PATH,
    *,
    include_geolocation: bool = False,
) -> dict[str, int]:
    """Build a fresh SQLite database from the CSVs. Returns row counts per table."""
    csv_dir, db_path = Path(csv_dir), Path(db_path)
    if not csv_dir.is_dir():
        raise LoaderError(f"CSV directory not found: {csv_dir}")
    for table in REQUIRED_TABLES:
        if not (csv_dir / TABLE_FILES[table]).exists():
            raise LoaderError(f"required file missing: {csv_dir / TABLE_FILES[table]}")

    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = db_path.with_suffix(db_path.suffix + ".tmp")
    tmp_path.unlink(missing_ok=True)

    counts: dict[str, int] = {}
    conn = sqlite3.connect(tmp_path)
    try:
        conn.executescript(OLIST_SCHEMA)
        conn.executescript(ACTIONS_SCHEMA)
        with conn:
            for table, filename in TABLE_FILES.items():
                if table in OPTIONAL_BY_DEFAULT_SKIPPED and not include_geolocation:
                    continue
                path = csv_dir / filename
                if not path.exists():
                    log.warning("skipping %s: %s not found", table, path.name)
                    continue
                counts[table] = load_table(conn, table, path)
                log.info("loaded %-35s %8d rows", table, counts[table])
        conn.execute("ANALYZE")
    except Exception:
        conn.close()
        tmp_path.unlink(missing_ok=True)
        raise
    conn.close()
    os.replace(tmp_path, db_path)
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv-dir", default="data/olist", type=Path)
    parser.add_argument("--db", default=DEFAULT_DB_PATH, type=Path)
    parser.add_argument("--geolocation", action="store_true", help="also load the 1M-row geolocation table")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        counts = build_database(args.csv_dir, args.db, include_geolocation=args.geolocation)
    except LoaderError as exc:
        log.error("error: %s", exc)
        return 1
    log.info("wrote %s (%d tables, %d rows)", args.db, len(counts), sum(counts.values()))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
