import pandas as pd

from src.db import get_engine

sql = """
SELECT date_trunc('month', invoice_date)::date AS month,
       count(*) AS invoices,
       count(DISTINCT customer_id) AS buying_customers,
       round(sum(revenue)::numeric, 0) AS revenue
FROM invoices GROUP BY 1 ORDER BY 1
"""
print(pd.read_sql(sql, get_engine()).to_string(index=False))