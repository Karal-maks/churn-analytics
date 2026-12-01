import pandas as pd

from src.db import get_engine

QUERIES = {
    "overview": """
        SELECT count(*) AS rows,
               count(DISTINCT customer_id) AS customers,
               min(invoice_date) AS first_date, max(invoice_date) AS last_date,
               count(*) FILTER (WHERE customer_id IS NULL) AS rows_without_customer
        FROM raw_transactions""",
    "problem rows": """
        SELECT count(*) FILTER (WHERE invoice ~ '^C') AS cancellation_lines,
               count(*) FILTER (WHERE invoice !~ '^C' AND quantity <= 0) AS non_positive_qty,
               count(*) FILTER (WHERE unit_price <= 0) AS non_positive_price,
               count(*) FILTER (WHERE stock_code !~ '^[0-9]{5}') AS non_product_codes
        FROM raw_transactions""",
    "most common non-product codes": """
        SELECT stock_code, count(*) AS n FROM raw_transactions
        WHERE stock_code !~ '^[0-9]{5}' GROUP BY stock_code ORDER BY n DESC LIMIT 10""",
}

if __name__ == "__main__":
    engine = get_engine()
    for name, sql in QUERIES.items():
        print(f"\n== {name} ==")
        print(pd.read_sql(sql, engine).to_string(index=False))