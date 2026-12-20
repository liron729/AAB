"""Load repeatable demonstration products and historical sales."""

from decimal import Decimal
from typing import Optional

from db import DatabasePath, init_db, transaction


PRODUCTS = (
    ("KAFE-250", "Kafe e bluar 250 g", 450, 18, 5),
    ("CAJ-100", "Çaj mali 100 g", 280, 12, 4),
    ("VAJ-1L", "Vaj luledielli 1 L", 190, 24, 6),
    ("SHEQER-1K", "Sheqer 1 kg", 120, 20, 5),
    ("ORIZ-1K", "Oriz 1 kg", 160, 14, 4),
    ("BISK-300", "Biskota 300 g", 110, 3, 5),
    ("UJE-1.5L", "Ujë 1.5 L", 50, 30, 8),
)

HISTORICAL_SALES = (
    (
        "2026-11-15 09:20:00",
        (("KAFE-250", 2), ("SHEQER-1K", 1), ("UJE-1.5L", 3)),
    ),
    (
        "2026-11-22 13:45:00",
        (("VAJ-1L", 2), ("ORIZ-1K", 2), ("BISK-300", 2)),
    ),
    (
        "2026-12-01 11:10:00",
        (("KAFE-250", 1), ("CAJ-100", 2), ("BISK-300", 1)),
    ),
)


def seed_demo_data(database_path: Optional[DatabasePath] = None) -> None:
    """Insert demo data once while keeping subsequent runs idempotent."""
    with transaction(database_path, immediate=True) as connection:
        connection.executemany(
            """
            INSERT INTO products (sku, name, price, stock_qty, min_stock)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(sku) DO NOTHING
            """,
            PRODUCTS,
        )

        for created_at, items in HISTORICAL_SALES:
            exists = connection.execute(
                "SELECT 1 FROM sales WHERE created_at = ?", (created_at,)
            ).fetchone()
            if exists:
                continue

            sale_items = []
            total = Decimal("0.00")
            for sku, quantity in items:
                product = connection.execute(
                    "SELECT id, price FROM products WHERE sku = ?", (sku,)
                ).fetchone()
                if product is None:
                    raise LookupError(f"Produkti i demonstrimit '{sku}' mungon.")
                price = Decimal(str(product["price"]))
                total += price * quantity
                sale_items.append((product["id"], quantity, product["price"]))

            cursor = connection.execute(
                "INSERT INTO sales (created_at, total_amount) VALUES (?, ?)",
                (created_at, float(total)),
            )
            connection.executemany(
                """
                INSERT INTO sale_items (sale_id, product_id, quantity, unit_price)
                VALUES (?, ?, ?, ?)
                """,
                (
                    (cursor.lastrowid, product_id, quantity, unit_price)
                    for product_id, quantity, unit_price in sale_items
                ),
            )


def main() -> None:
    init_db()
    seed_demo_data()
    from forecast import seed_synthetic_sales
    count = seed_synthetic_sales(90)
    print(f"Baza u inicializua. U ngarkuan {count} rreshta kërkese historike.")


if __name__ == "__main__":
    main()
