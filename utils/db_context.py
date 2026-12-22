"""Build the database context that is sent to the LLM.

    build_context()                        # all tables
    build_context(["orders", "payments"])  # only these tables
"""
import os
import sys
from functools import lru_cache
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import psycopg
from dotenv import load_dotenv

load_dotenv(ROOT_DIR / ".env")

MAX_DISTINCT = 10  # list a text column's values only if it has this many or fewer

BUSINESS_RULES = """\
- Revenue = SUM(order_items.quantity * order_items.unit_price_inr
  * (1 - order_items.discount_pct / 100)), only for orders.status = 'Delivered'.
- Profit = revenue - SUM(order_items.quantity * products.unit_cost_inr),
  only for delivered orders. It uses the current product cost.
- Use order_items.unit_price_inr for sales, not products.unit_price_inr.
- All money is in Indian rupees (INR).
- Read "last N months" relative to the latest order date, not today's date."""


def describe_table(conn, table):
    lines = [f"Table {table}:"]

    columns = conn.execute(
        """SELECT column_name, data_type FROM information_schema.columns
           WHERE table_schema = 'public' AND table_name = %s
           ORDER BY ordinal_position""",
        (table,),
    ).fetchall()

    for column, data_type in columns:
        line = f"  {column} {data_type}"

        if data_type == "text":
            rows = conn.execute(
                f'SELECT DISTINCT "{column}" FROM "{table}" '
                f'WHERE "{column}" IS NOT NULL ORDER BY 1 LIMIT {MAX_DISTINCT + 1}'
            ).fetchall()
            if 0 < len(rows) <= MAX_DISTINCT:
                line += " -- values: " + ", ".join(repr(r[0]) for r in rows)

        if data_type == "date":
            low, high = conn.execute(
                f'SELECT MIN("{column}"), MAX("{column}") FROM "{table}"'
            ).fetchone()
            if low:
                line += f" -- from {low} to {high}"

        lines.append(line)

    keys = conn.execute(
        """SELECT pg_get_constraintdef(oid) FROM pg_constraint
           WHERE conrelid = %s::regclass AND contype IN ('p', 'f', 'u')""",
        (f'public."{table}"',),
    ).fetchall()
    lines += [f"  {key[0]}" for key in keys]

    return "\n".join(lines)


@lru_cache(maxsize=16)
def _build_context_cached(tables: tuple[str, ...] | None = None) -> str:
    url = os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL is missing. Add it to your .env file.")

    with psycopg.connect(url) as conn:
        conn.read_only = True

        rows = conn.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'public' ORDER BY tablename"
        ).fetchall()
        available = [row[0] for row in rows]

        selected = available if tables is None else tables
        unknown = set(selected) - set(available)
        if unknown:
            raise ValueError(f"Unknown tables: {', '.join(sorted(unknown))}")

        schema_text = "\n\n".join(describe_table(conn, t) for t in selected)

    return (
        "DATABASE: PostgreSQL\n\n"
        f"SCHEMA\n{schema_text}\n\n"
        f"BUSINESS RULES\n{BUSINESS_RULES}"
    )


def build_context(tables=None):
    key = None if tables is None else tuple(tables)
    return _build_context_cached(key)


build_context.cache_clear = _build_context_cached.cache_clear


if __name__ == "__main__":
    context = build_context()
    print(context)
    print(f"\n[about {len(context) // 4} tokens]")