"""Create the company tables in PostgreSQL and load the CSV files.

Usage:
    python feed_db.py           # create tables and indexes, load into empty tables
    python feed_db.py --reset   # empty these six tables first, then reload
"""
import os
import sys
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from psycopg import sql

# ---------- Configuration ----------
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DATABASE_URL = os.getenv("DATABASE_URL")
CSV_DIR = BASE_DIR / os.getenv("CSV_DIR", "company_data")

# Parents come before children, so foreign keys are satisfied while loading
TABLES = ["employees", "customers", "products", "orders", "order_items", "payments"]

# ---------- Schema ----------
SCHEMA = """
CREATE TABLE IF NOT EXISTS employees (
    employee_id       INTEGER PRIMARY KEY,
    full_name         TEXT NOT NULL,
    department        TEXT NOT NULL CHECK (department IN
                      ('Sales','Marketing','Engineering','Support','Operations','HR')),
    city              TEXT NOT NULL,
    hire_date         DATE NOT NULL,
    annual_salary_inr INTEGER NOT NULL CHECK (annual_salary_inr > 0)
);

CREATE TABLE IF NOT EXISTS customers (
    customer_id INTEGER PRIMARY KEY,
    full_name   TEXT NOT NULL,
    city        TEXT NOT NULL,
    region      TEXT NOT NULL CHECK (region IN ('North','South','East','West')),
    segment     TEXT NOT NULL CHECK (segment IN ('Consumer','Small Business','Enterprise')),
    signup_date DATE NOT NULL
);

CREATE TABLE IF NOT EXISTS products (
    product_id     INTEGER PRIMARY KEY,
    product_name   TEXT NOT NULL UNIQUE,
    category       TEXT NOT NULL CHECK (category IN ('Electronics','Furniture','Stationery')),
    unit_price_inr NUMERIC(10,2) NOT NULL CHECK (unit_price_inr > 0),
    unit_cost_inr  NUMERIC(10,2) NOT NULL CHECK (unit_cost_inr > 0)
);

CREATE TABLE IF NOT EXISTS orders (
    order_id    INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers,
    employee_id INTEGER NOT NULL REFERENCES employees,
    order_date  DATE NOT NULL,
    status      TEXT NOT NULL CHECK (status IN ('Delivered','Cancelled','Returned','Shipped'))
);

CREATE TABLE IF NOT EXISTS order_items (
    order_item_id  INTEGER PRIMARY KEY,
    order_id       INTEGER NOT NULL REFERENCES orders ON DELETE CASCADE,
    product_id     INTEGER NOT NULL REFERENCES products,
    quantity       INTEGER NOT NULL CHECK (quantity > 0),
    unit_price_inr NUMERIC(10,2) NOT NULL CHECK (unit_price_inr > 0),
    discount_pct   NUMERIC(5,2) NOT NULL DEFAULT 0 CHECK (discount_pct BETWEEN 0 AND 100),
    UNIQUE (order_id, product_id)
);

CREATE TABLE IF NOT EXISTS payments (
    payment_id     INTEGER PRIMARY KEY,
    order_id       INTEGER NOT NULL UNIQUE REFERENCES orders ON DELETE CASCADE,
    payment_date   DATE NOT NULL,
    method         TEXT NOT NULL CHECK (method IN
                   ('UPI','Credit Card','Debit Card','Net Banking','COD')),
    amount_inr     NUMERIC(12,2) NOT NULL CHECK (amount_inr >= 0),
    payment_status TEXT NOT NULL CHECK (payment_status IN ('Paid','Refunded'))
);
"""

# Primary keys and UNIQUE constraints are indexed automatically
INDEXES = """
CREATE INDEX IF NOT EXISTS idx_orders_customer     ON orders (customer_id);
CREATE INDEX IF NOT EXISTS idx_orders_employee     ON orders (employee_id);
CREATE INDEX IF NOT EXISTS idx_orders_date         ON orders (order_date);
CREATE INDEX IF NOT EXISTS idx_orders_status       ON orders (status);
CREATE INDEX IF NOT EXISTS idx_order_items_product ON order_items (product_id);
CREATE INDEX IF NOT EXISTS idx_payments_date       ON payments (payment_date);
CREATE INDEX IF NOT EXISTS idx_customers_region    ON customers (region);
"""


# ---------- Database ----------
def connect():
    if not DATABASE_URL:
        sys.exit("DATABASE_URL is missing. Add it to your .env file.")
    return psycopg.connect(DATABASE_URL)


def load_csv(cur, table):
    path = CSV_DIR / f"{table}.csv"
    with path.open("rb") as f:
        columns = f.readline().decode("utf-8-sig").strip().split(",")
        query = sql.SQL("COPY {} ({}) FROM STDIN WITH (FORMAT csv)").format(
            sql.Identifier(table), sql.SQL(", ").join(map(sql.Identifier, columns))
        )
        with cur.copy(query) as copy:
            while chunk := f.read(65536):
                copy.write(chunk)
    print(f"{table:<12} {cur.rowcount:>6} rows")


def main():
    missing = [t for t in TABLES if not (CSV_DIR / f"{t}.csv").is_file()]
    if missing:
        sys.exit(f"CSV files not found in {CSV_DIR}: {', '.join(missing)}")

    # One transaction: everything commits together, or nothing does
    with connect() as conn, conn.cursor() as cur:
        cur.execute(SCHEMA)
        cur.execute(INDEXES)

        if "--reset" in sys.argv:
            cur.execute(f"TRUNCATE {', '.join(TABLES)}")
        else:
            for table in TABLES:
                cur.execute(f"SELECT EXISTS (SELECT 1 FROM {table})")
                if cur.fetchone()[0]:
                    sys.exit(f"Table '{table}' already has data. Use --reset to reload.")

        for table in TABLES:
            load_csv(cur, table)
        cur.execute(f"ANALYZE {', '.join(TABLES)}")

    print("Done.")


if __name__ == "__main__":
    main()