import sys
from pathlib import Path

import pandas as pd
import psycopg

from src.db import PG

XLSX = Path("data/online_retail_II.xlsx")
CSV = Path("data/online_retail.csv")
COLUMNS = ["invoice", "stock_code", "description", "quantity",
           "invoice_date", "unit_price", "customer_id", "country"]
RENAME = {"Invoice": "invoice", "StockCode": "stock_code", "Description": "description",
          "Quantity": "quantity", "InvoiceDate": "invoice_date", "Price": "unit_price",
          "Customer ID": "customer_id", "Country": "country"}


def build_csv():
    if CSV.exists():
        print(f"{CSV} already exists, skipping Excel conversion")
        return
    if not XLSX.exists():
        sys.exit(f"missing {XLSX}; run scripts/download_data.ps1 first")
    print("reading Excel (slow: a few minutes)...")
    sheets = list(pd.read_excel(XLSX, sheet_name=None, engine="openpyxl").values())
    sheets = [s.rename(columns=RENAME)[COLUMNS] for s in sheets]
    first, second = sheets[0], sheets[1]

    cut = first["invoice_date"].max()
    in_first = first[first["invoice_date"] >= second["invoice_date"].min()]
    in_second = second[second["invoice_date"] <= cut]
    print(f"overlap window: sheet 1 has {len(in_first)} rows, sheet 2 has {len(in_second)} rows")
    if len(in_first) != len(in_second):
        print("WARNING: the overlap is not an exact copy; check before trusting row counts")
    second = second[second["invoice_date"] > cut]

    df = pd.concat([first, second], ignore_index=True)
    df["invoice"] = df["invoice"].astype("string")
    df["stock_code"] = df["stock_code"].astype("string")
    df["customer_id"] = df["customer_id"].astype("Int64")
    df.to_csv(CSV, index=False)
    print(f"wrote {len(df)} rows to {CSV}")


def load():
    with psycopg.connect(**PG) as conn:
        with conn.cursor() as cur:
            cur.execute(Path("sql/01_schema.sql").read_text())
            with cur.copy("COPY raw_transactions FROM STDIN WITH (FORMAT csv, HEADER true)") as cp:
                with open(CSV, "rb") as f:
                    while chunk := f.read(1 << 20):
                        cp.write(chunk)
            cur.execute("SELECT count(*) FROM raw_transactions")
            print("rows in raw_transactions:", cur.fetchone()[0])


if __name__ == "__main__":
    build_csv()
    load()