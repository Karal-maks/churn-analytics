import pytest
from sqlalchemy import text

from src.db import get_engine


@pytest.fixture(scope="module")
def conn():
    engine = get_engine()
    try:
        c = engine.connect()
        c.execute(text("SELECT 1 FROM snapshot_features LIMIT 1"))
    except Exception:
        pytest.skip("database not built; run the load and SQL steps first")
    yield c
    c.close()


def scalar(conn, sql):
    return conn.execute(text(sql)).scalar()


def test_one_row_per_customer_and_snapshot(conn):
    assert scalar(conn, """SELECT count(*) - count(DISTINCT (cutoff, customer_id))
                           FROM snapshot_features""") == 0


def test_features_use_only_past_data(conn):
    assert scalar(conn, "SELECT min(recency_days) FROM snapshot_features") >= 1


def test_active_customers_bought_within_180_days(conn):
    assert scalar(conn, "SELECT max(recency_days) FROM snapshot_features") <= 180


def test_label_matches_future_invoices(conn):
    bad = scalar(conn, """
        SELECT count(*) FROM (
            SELECT f.churned,
                   (SELECT count(*) FROM invoices i
                    WHERE i.customer_id = f.customer_id
                      AND i.invoice_date >= f.cutoff
                      AND i.invoice_date <  f.cutoff + interval '90 days') AS n
            FROM snapshot_features f) t
        WHERE (n = 0) <> (churned = 1)""")
    assert bad == 0


def test_no_non_purchase_rows_in_invoices(conn):
    assert scalar(conn, "SELECT count(*) FROM invoices WHERE revenue <= 0") == 0