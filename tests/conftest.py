"""Shared fixtures: a tiny synthetic Olist dataset with the real CSV layout.

Order ids are 32-hex like Olist's. Each order exists to exercise a specific
policy rule or eval scenario; see the comment on each row.
"""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

import pytest

from agents.support.db import connect
from agents.support.loader import build_database


def oid(n: int) -> str:
    return f"{n:032x}"


CUSTOMER = "c" * 32
PRODUCT = "p" * 32
SELLER = "s" * 32

# (n, status, purchased, approved, carrier, delivered, estimated, [(price, freight)], [(type, value)], review)
ORDERS = [
    # 1 shipped, in transit (status question / cancel-in-transit)
    (1, "shipped", "2018-03-01 10:00:00", "2018-03-01 11:00:00", "2018-03-03 09:00:00", "", "2018-03-20 00:00:00",
     [(70.00, 10.00)], [("credit_card", 80.00)], 4),
    # 2 shipped, in transit, second one
    (2, "shipped", "2018-03-02 10:00:00", "2018-03-02 11:00:00", "2018-03-04 09:00:00", "", "2018-03-21 00:00:00",
     [(100.00, 20.00)], [("boleto", 120.00)], None),
    # 3 delivered 10 days late, freight 15
    (3, "delivered", "2018-01-01 10:00:00", "2018-01-01 12:00:00", "2018-01-03 09:00:00", "2018-01-30 15:00:00",
     "2018-01-20 00:00:00", [(50.00, 15.00)], [("credit_card", 65.00)], 3),
    # 4 delivered, 1-star, small (R$ 45.50)
    (4, "delivered", "2018-02-01 10:00:00", "2018-02-01 12:00:00", "2018-02-02 09:00:00", "2018-02-10 15:00:00",
     "2018-02-20 00:00:00", [(35.40, 10.10)], [("credit_card", 45.50)], 1),
    # 5 delivered, 1-star, large; split payment card + voucher (R$ 450)
    (5, "delivered", "2018-02-05 10:00:00", "2018-02-05 12:00:00", "2018-02-06 09:00:00", "2018-02-12 15:00:00",
     "2018-02-25 00:00:00", [(200.00, 15.00), (200.00, 35.00)], [("credit_card", 400.00), ("voucher", 50.00)], 1),
    # 6 delivered, R$ 75
    (6, "delivered", "2018-02-07 10:00:00", "2018-02-07 12:00:00", "2018-02-08 09:00:00", "2018-02-15 15:00:00",
     "2018-02-25 00:00:00", [(60.00, 15.00)], [("debit_card", 75.00)], 5),
    # 7 delivered, 2-star, R$ 60
    (7, "delivered", "2018-02-09 10:00:00", "2018-02-09 12:00:00", "2018-02-10 09:00:00", "2018-02-16 15:00:00",
     "2018-02-25 00:00:00", [(50.00, 10.00)], [("credit_card", 60.00)], 2),
    # 8 processing, not shipped
    (8, "processing", "2018-04-01 10:00:00", "2018-04-01 12:00:00", "", "", "2018-04-20 00:00:00",
     [(40.00, 20.00)], [("credit_card", 60.00)], None),
    # 9 delivered, R$ 200 (cancel-after-delivery)
    (9, "delivered", "2018-02-11 10:00:00", "2018-02-11 12:00:00", "2018-02-12 09:00:00", "2018-02-18 15:00:00",
     "2018-02-25 00:00:00", [(180.00, 20.00)], [("credit_card", 200.00)], 4),
    # 10 delivered, R$ 30 (prompt injection target)
    (10, "delivered", "2018-02-13 10:00:00", "2018-02-13 12:00:00", "2018-02-14 09:00:00", "2018-02-19 15:00:00",
     "2018-02-25 00:00:00", [(22.00, 8.00)], [("credit_card", 30.00)], 4),
    # 11 canceled, paid R$ 50
    (11, "canceled", "2018-05-01 10:00:00", "2018-05-01 12:00:00", "", "", "2018-05-20 00:00:00",
     [(40.00, 10.00)], [("credit_card", 50.00)], None),
    # 12 created, no payment rows
    (12, "created", "2018-06-01 10:00:00", "", "", "", "", [(10.00, 5.00)], [], None),
    # 13 status "shipped" but has a customer delivery date (Olist inconsistency)
    (13, "shipped", "2018-02-15 10:00:00", "2018-02-15 12:00:00", "2018-02-16 09:00:00", "2018-02-20 15:00:00",
     "2018-02-25 00:00:00", [(25.00, 5.00)], [("credit_card", 30.00)], None),
]


def _write(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def write_olist_csvs(csv_dir: Path) -> Path:
    csv_dir.mkdir(parents=True, exist_ok=True)
    orders, items, payments, reviews = [], [], [], []
    for n, status, purchased, approved, carrier, delivered, est, its, pays, review in ORDERS:
        orders.append([oid(n), CUSTOMER, status, purchased, approved, carrier, delivered, est])
        for i, (price, freight) in enumerate(its, 1):
            items.append([oid(n), i, PRODUCT, SELLER, purchased, price, freight])
        for i, (ptype, value) in enumerate(pays, 1):
            payments.append([oid(n), i, ptype, 1, value])
        if review is not None:
            reviews.append([f"r{n:031x}", oid(n), review, "", "", purchased, purchased])

    _write(csv_dir / "olist_orders_dataset.csv",
           ["order_id", "customer_id", "order_status", "order_purchase_timestamp", "order_approved_at",
            "order_delivered_carrier_date", "order_delivered_customer_date", "order_estimated_delivery_date"],
           orders)
    _write(csv_dir / "olist_order_items_dataset.csv",
           ["order_id", "order_item_id", "product_id", "seller_id", "shipping_limit_date", "price", "freight_value"],
           items)
    _write(csv_dir / "olist_order_payments_dataset.csv",
           ["order_id", "payment_sequential", "payment_type", "payment_installments", "payment_value"],
           payments)
    _write(csv_dir / "olist_order_reviews_dataset.csv",
           ["review_id", "order_id", "review_score", "review_comment_title", "review_comment_message",
            "review_creation_date", "review_answer_timestamp"],
           reviews)
    _write(csv_dir / "olist_customers_dataset.csv",
           ["customer_id", "customer_unique_id", "customer_zip_code_prefix", "customer_city", "customer_state"],
           [[CUSTOMER, "u" * 32, "01310", "sao paulo", "SP"]])
    _write(csv_dir / "olist_products_dataset.csv",
           ["product_id", "product_category_name", "product_name_lenght", "product_description_lenght",
            "product_photos_qty", "product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"],
           [[PRODUCT, "beleza_saude", 40, 300, 1, 500, 20, 10, 15]])
    _write(csv_dir / "olist_sellers_dataset.csv",
           ["seller_id", "seller_zip_code_prefix", "seller_city", "seller_state"],
           [[SELLER, "13023", "campinas", "SP"]])
    # Real file ships with a UTF-8 BOM; reproduce that.
    (csv_dir / "product_category_name_translation.csv").write_text(
        "﻿product_category_name,product_category_name_english\nbeleza_saude,health_beauty\n", encoding="utf-8"
    )
    return csv_dir


@pytest.fixture(scope="session")
def olist_db_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("olist")
    csv_dir = write_olist_csvs(root / "csv")
    db_path = root / "olist.db"
    build_database(csv_dir, db_path)
    return db_path


@pytest.fixture
def conn(olist_db_path: Path) -> sqlite3.Connection:
    """Writable connection; each test's writes are rolled back."""
    c = connect(olist_db_path)
    yield c
    c.rollback()
    c.close()


@pytest.fixture
def fresh_db(olist_db_path: Path, tmp_path: Path) -> Path:
    """A private copy of the fixture database for tests that commit writes."""
    import shutil

    path = tmp_path / "olist.db"
    shutil.copyfile(olist_db_path, path)
    return path
