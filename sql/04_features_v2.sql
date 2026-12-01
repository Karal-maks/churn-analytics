DROP TABLE IF EXISTS snapshot_features_v2;
DROP TABLE IF EXISTS return_invoices;

CREATE INDEX IF NOT EXISTS raw_customer ON raw_transactions (customer_id);
CREATE INDEX IF NOT EXISTS purchases_cust_date ON purchases (customer_id, invoice_date);

CREATE TABLE return_invoices AS
SELECT customer_id, invoice, min(invoice_date) AS invoice_date
FROM raw_transactions
WHERE customer_id IS NOT NULL AND invoice ~ '^C'
GROUP BY customer_id, invoice;
CREATE INDEX return_invoices_cust_date ON return_invoices (customer_id, invoice_date);

ANALYZE return_invoices;
ANALYZE purchases;

CREATE TABLE snapshot_features_v2 AS
WITH hist AS (
    SELECT l.cutoff, l.customer_id, i.country,
           i.invoice_date::date - lag(i.invoice_date::date) OVER (
               PARTITION BY l.cutoff, l.customer_id ORDER BY i.invoice_date) AS gap_days
    FROM snapshot_labels l
    JOIN invoices i ON i.customer_id = l.customer_id AND i.invoice_date < l.cutoff
),
gap_stats AS (
    SELECT cutoff, customer_id,
           avg(gap_days)::float8         AS avg_gap_days,
           stddev_samp(gap_days)::float8 AS std_gap_days,
           bool_or(country = 'United Kingdom')::int AS is_uk
    FROM hist
    GROUP BY cutoff, customer_id
),
prod AS (
    SELECT l.cutoff, l.customer_id,
           count(DISTINCT p.stock_code) AS n_products,
           sum(p.line_revenue) FILTER (
               WHERE p.invoice_date >= l.cutoff - interval '180 days'
                 AND p.invoice_date <  l.cutoff - interval '90 days') AS monetary_prev90d
    FROM snapshot_labels l
    JOIN purchases p ON p.customer_id = l.customer_id AND p.invoice_date < l.cutoff
    GROUP BY l.cutoff, l.customer_id
),
ret AS (
    SELECT l.cutoff, l.customer_id, count(*) AS n_returns
    FROM snapshot_labels l
    JOIN return_invoices r ON r.customer_id = l.customer_id AND r.invoice_date < l.cutoff
    GROUP BY l.cutoff, l.customer_id
)
SELECT f.*,
       g.avg_gap_days, g.std_gap_days, g.is_uk,
       p.n_products,
       coalesce(p.monetary_prev90d, 0) AS monetary_prev90d,
       coalesce(r.n_returns, 0)        AS n_returns,
       f.recency_days::float8 / nullif(g.avg_gap_days, 0) AS recency_gap_ratio
FROM snapshot_features f
JOIN gap_stats g USING (cutoff, customer_id)
JOIN prod p USING (cutoff, customer_id)
LEFT JOIN ret r USING (cutoff, customer_id);

CREATE INDEX snapshot_features_v2_cutoff ON snapshot_features_v2 (cutoff);
ANALYZE snapshot_features_v2;