import pytest
from sqlalchemy import text

from src.db import get_engine


@pytest.fixture(scope="module")
def conn():
    engine = get_engine()
    try:
        c = engine.connect()
        c.execute(text("SELECT 1 FROM snapshot_features_v2 LIMIT 1"))
    except Exception:
        pytest.skip("snapshot_features_v2 not built; run sql/04_features_v2.sql")
    yield c
    c.close()


def scalar(conn, sql):
    return conn.execute(text(sql)).scalar()


def test_no_rows_lost_or_duplicated(conn):
    assert scalar(conn, """SELECT (SELECT count(*) FROM snapshot_features_v2)
                                - (SELECT count(*) FROM snapshot_features)""") == 0
    assert scalar(conn, """SELECT count(*) - count(DISTINCT (cutoff, customer_id))
                           FROM snapshot_features_v2""") == 0


def test_feature_ranges(conn):
    assert scalar(conn, "SELECT min(avg_gap_days) FROM snapshot_features_v2") >= 0
    assert scalar(conn, "SELECT min(n_products) FROM snapshot_features_v2") >= 1
    assert scalar(conn, "SELECT min(n_returns) FROM snapshot_features_v2") >= 0


def test_returns_count_matches_raw_data_before_cutoff(conn):
    bad = scalar(conn, """
        SELECT count(*) FROM (
            SELECT f.n_returns,
                   (SELECT count(DISTINCT r.invoice) FROM raw_transactions r
                    WHERE r.customer_id = f.customer_id AND r.invoice ~ '^C'
                      AND r.invoice_date < f.cutoff) AS expected
            FROM (SELECT * FROM snapshot_features_v2 ORDER BY customer_id, cutoff LIMIT 300) f) t
        WHERE n_returns <> expected""")
    assert bad == 0