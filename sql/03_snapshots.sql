DROP TABLE IF EXISTS snapshot_features;
DROP TABLE IF EXISTS snapshot_labels;

CREATE TABLE snapshot_labels AS
WITH cutoffs AS (
    SELECT d::date AS cutoff
    FROM generate_series('2010-06-01'::date, '2011-09-01'::date, interval '1 month') AS d
),
active AS (
    SELECT DISTINCT c.cutoff, i.customer_id
    FROM cutoffs c
    JOIN invoices i
      ON i.invoice_date >= c.cutoff - interval '180 days'
     AND i.invoice_date <  c.cutoff
)
SELECT a.cutoff, a.customer_id,
       CASE WHEN EXISTS (
            SELECT 1 FROM invoices f
            WHERE f.customer_id = a.customer_id
              AND f.invoice_date >= a.cutoff
              AND f.invoice_date <  a.cutoff + interval '90 days'
       ) THEN 0 ELSE 1 END AS churned
FROM active a;

CREATE TABLE snapshot_features AS
SELECT l.cutoff, l.customer_id, l.churned,
       (l.cutoff - max(i.invoice_date)::date)  AS recency_days,
       (l.cutoff - min(i.invoice_date)::date)  AS tenure_days,
       count(*)                                AS frequency_total,
       count(*) FILTER (WHERE i.invoice_date >= l.cutoff - interval '90 days') AS frequency_90d,
       count(*) FILTER (WHERE i.invoice_date >= l.cutoff - interval '30 days') AS frequency_30d,
       sum(i.revenue)                          AS monetary_total,
       coalesce(sum(i.revenue) FILTER (WHERE i.invoice_date >= l.cutoff - interval '90 days'), 0) AS monetary_90d,
       avg(i.revenue)                          AS avg_order_value
FROM snapshot_labels l
JOIN invoices i
  ON i.customer_id = l.customer_id
 AND i.invoice_date < l.cutoff
GROUP BY l.cutoff, l.customer_id, l.churned;

CREATE INDEX snapshot_features_cutoff ON snapshot_features (cutoff);
ANALYZE snapshot_features;