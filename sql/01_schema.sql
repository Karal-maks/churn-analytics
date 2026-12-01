DROP TABLE IF EXISTS raw_transactions CASCADE;
CREATE TABLE raw_transactions (
    invoice       text,
    stock_code    text,
    description   text,
    quantity      integer,
    invoice_date  timestamp,
    unit_price    numeric(12,3),
    customer_id   integer,
    country       text
);