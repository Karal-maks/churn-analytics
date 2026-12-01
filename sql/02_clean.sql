DROP TABLE IF EXISTS invoices;
DROP TABLE IF EXISTS purchases;

CREATE TABLE purchases AS
SELECT invoice, stock_code, quantity, invoice_date, unit_price, customer_id, country,
       quantity * unit_price AS line_revenue
FROM raw_transactions
WHERE customer_id IS NOT NULL
  AND invoice ~ '^[0-9]+$'
  AND quantity > 0
  AND unit_price > 0
  AND stock_code ~ '^[0-9]{5}';

CREATE TABLE invoices AS
SELECT invoice, customer_id,
       min(invoice_date) AS invoice_date,
       min(country)      AS country,
       sum(line_revenue) AS revenue,
       sum(quantity)     AS n_units,
       count(*)          AS n_lines
FROM purchases
GROUP BY invoice, customer_id;

CREATE INDEX invoices_customer_date ON invoices (customer_id, invoice_date);
ANALYZE invoices;