"""Validated business operations for products, sales, and reporting."""

import math
import sqlite3
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Dict, Iterable, List, Optional, Tuple

from db import DatabasePath, get_connection, transaction


class InsufficientStockError(ValueError):
    """Raised when a requested sale exceeds available inventory."""


MAX_SQLITE_INTEGER = 2**63 - 1


def _normalize_sku(sku: str) -> str:
    if not isinstance(sku, str) or not sku.strip():
        raise ValueError("SKU nuk mund të jetë bosh.")
    return sku.strip().upper()


def _validate_quantity(quantity: int, field: str = "Sasia") -> int:
    if (
        isinstance(quantity, bool)
        or not isinstance(quantity, int)
        or quantity <= 0
        or quantity > MAX_SQLITE_INTEGER
    ):
        raise ValueError(f"{field} duhet të jetë numër i plotë më i madh se zero.")
    return quantity


def _validate_stock_level(quantity: int, field: str) -> int:
    if (
        isinstance(quantity, bool)
        or not isinstance(quantity, int)
        or quantity < 0
        or quantity > MAX_SQLITE_INTEGER
    ):
        raise ValueError(f"{field} duhet të jetë numër i plotë zero ose më i madh.")
    return quantity


def _money(value: Any) -> Decimal:
    try:
        amount = Decimal(str(value))
        if not amount.is_finite() or amount < 0:
            raise ValueError
        amount = amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        if not math.isfinite(float(amount)):
            raise ValueError
        return amount
    except (InvalidOperation, ValueError, OverflowError):
        raise ValueError("Çmimi duhet të jetë numër i vlefshëm zero ose më i madh.") from None


def _product_by_sku(connection: sqlite3.Connection, sku: str) -> sqlite3.Row:
    product = connection.execute(
        "SELECT id, sku, name, price, stock_qty, min_stock FROM products WHERE sku = ?",
        (sku,),
    ).fetchone()
    if product is None:
        raise LookupError(f"Nuk u gjet produkti me SKU '{sku}'.")
    return product


def add_product(
    sku: str,
    name: str,
    price: Any,
    stock_qty: int,
    min_stock: int = 0,
    database_path: Optional[DatabasePath] = None,
) -> int:
    """Add a product and return its database ID."""
    normalized_sku = _normalize_sku(sku)
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Emri i produktit nuk mund të jetë bosh.")
    amount = _money(price)
    stock = _validate_stock_level(stock_qty, "Stoku")
    minimum = _validate_stock_level(min_stock, "Stoku minimal")
    with transaction(database_path, immediate=True) as connection:
        try:
            cursor = connection.execute(
                """
                INSERT INTO products (sku, name, price, stock_qty, min_stock)
                VALUES (?, ?, ?, ?, ?)
                """,
                (normalized_sku, name.strip(), float(amount), stock, minimum),
            )
        except sqlite3.IntegrityError as error:
            if "products.sku" in str(error):
                raise ValueError(f"SKU '{normalized_sku}' ekziston tashmë.") from error
            raise
        return int(cursor.lastrowid)


def restock_product(
    sku: str, quantity: int, database_path: Optional[DatabasePath] = None
) -> int:
    """Increase a product's stock and return the new stock quantity."""
    normalized_sku = _normalize_sku(sku)
    amount = _validate_quantity(quantity, "Sasia e furnizimit")
    with transaction(database_path, immediate=True) as connection:
        product = _product_by_sku(connection, normalized_sku)
        if product["stock_qty"] > MAX_SQLITE_INTEGER - amount:
            raise ValueError("Sasia e furnizimit e kalon kufirin e lejuar.")
        new_stock = product["stock_qty"] + amount
        connection.execute(
            "UPDATE products SET stock_qty = ? WHERE id = ?",
            (new_stock, product["id"]),
        )
        connection.execute(
            """
            INSERT INTO stock_movements
                (product_id, quantity_change, movement_type, note)
            VALUES (?, ?, 'restock', 'Restock i regjistruar nga CLI/aplikacioni')
            """,
            (product["id"], amount),
        )
        return new_stock


def update_product(
    sku: str,
    price: Any = None,
    min_stock: Optional[int] = None,
    database_path: Optional[DatabasePath] = None,
) -> None:
    """Update a product's price, minimum stock level, or both."""
    normalized_sku = _normalize_sku(sku)
    if price is None and min_stock is None:
        raise ValueError("Jepni çmimin e ri ose stokun minimal të ri.")
    amount = None if price is None else float(_money(price))
    minimum = (
        None
        if min_stock is None
        else _validate_stock_level(min_stock, "Stoku minimal")
    )
    with transaction(database_path, immediate=True) as connection:
        product = _product_by_sku(connection, normalized_sku)
        connection.execute(
            """
            UPDATE products
            SET price = COALESCE(?, price), min_stock = COALESCE(?, min_stock)
            WHERE id = ?
            """,
            (amount, minimum, product["id"]),
        )


def list_products(database_path: Optional[DatabasePath] = None) -> List[sqlite3.Row]:
    """Return all products in SKU order."""
    connection = get_connection(database_path)
    try:
        return connection.execute(
            """
            SELECT id, sku, name, price, stock_qty, min_stock
            FROM products ORDER BY name COLLATE NOCASE, sku
            """
        ).fetchall()
    finally:
        connection.close()


def low_stock_products(database_path: Optional[DatabasePath] = None) -> List[sqlite3.Row]:
    """Return products at or below their configured minimum stock."""
    connection = get_connection(database_path)
    try:
        return connection.execute(
            """
            SELECT id, sku, name, price, stock_qty, min_stock
            FROM products
            WHERE stock_qty <= min_stock
            ORDER BY stock_qty, name COLLATE NOCASE
            """
        ).fetchall()
    finally:
        connection.close()


def record_sale(
    items: Iterable[Tuple[str, int]], database_path: Optional[DatabasePath] = None
) -> Tuple[int, Decimal]:
    """Record a multi-product sale atomically and return its ID and total."""
    quantities: Dict[str, int] = {}
    for sku, quantity in items:
        normalized_sku = _normalize_sku(sku)
        amount = _validate_quantity(quantity, "Sasia e shitjes")
        quantities[normalized_sku] = quantities.get(normalized_sku, 0) + amount
        if quantities[normalized_sku] > MAX_SQLITE_INTEGER:
            raise ValueError("Sasia totale për një produkt e kalon kufirin e lejuar.")
    if not quantities:
        raise ValueError("Shitja duhet të përmbajë të paktën një produkt.")

    with transaction(database_path, immediate=True) as connection:
        products = {}
        for sku, quantity in quantities.items():
            product = _product_by_sku(connection, sku)
            if product["stock_qty"] < quantity:
                raise InsufficientStockError(
                    f"Stok i pamjaftueshëm për '{product['name']}' "
                    f"(SKU {sku}): kërkohen {quantity}, gjenden {product['stock_qty']}."
                )
            products[sku] = product

        total = sum(
            (
                Decimal(str(products[sku]["price"])) * quantity
                for sku, quantity in quantities.items()
            ),
            Decimal("0.00"),
        ).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        if not math.isfinite(float(total)):
            raise ValueError("Totali i shitjes e kalon kufirin e lejuar.")
        cursor = connection.execute(
            "INSERT INTO sales (total_amount) VALUES (?)", (float(total),)
        )
        sale_id = int(cursor.lastrowid)

        for sku, quantity in quantities.items():
            product = products[sku]
            connection.execute(
                """
                INSERT INTO sale_items (sale_id, product_id, quantity, unit_price)
                VALUES (?, ?, ?, ?)
                """,
                (sale_id, product["id"], quantity, product["price"]),
            )
            connection.execute(
                "UPDATE products SET stock_qty = stock_qty - ? WHERE id = ?",
                (quantity, product["id"]),
            )
            connection.execute(
                """
                INSERT INTO stock_movements
                    (product_id, quantity_change, movement_type, note)
                VALUES (?, ?, 'sale', 'Shitje e regjistruar')
                """,
                (product["id"], -quantity),
            )
        return sale_id, total


def sales_summary(
    database_path: Optional[DatabasePath] = None, top_limit: int = 5
) -> Dict[str, Any]:
    """Return revenue, sale count, best sellers, and current stock alerts."""
    if isinstance(top_limit, bool) or not isinstance(top_limit, int) or top_limit <= 0:
        raise ValueError("Numri i produkteve kryesore duhet të jetë pozitiv.")
    connection = get_connection(database_path)
    try:
        totals = connection.execute(
            """
            SELECT COALESCE(SUM(total_amount), 0) AS total_revenue, COUNT(*) AS sale_count
            FROM sales
            """
        ).fetchone()
        top_sellers = connection.execute(
            """
            SELECT p.sku, p.name, SUM(si.quantity) AS quantity_sold,
                   SUM(si.quantity * si.unit_price) AS revenue
            FROM sale_items AS si
            JOIN products AS p ON p.id = si.product_id
            GROUP BY p.id, p.sku, p.name
            ORDER BY quantity_sold DESC, p.name COLLATE NOCASE
            LIMIT ?
            """,
            (top_limit,),
        ).fetchall()
        alerts = connection.execute(
            """
            SELECT id, sku, name, price, stock_qty, min_stock
            FROM products
            WHERE stock_qty <= min_stock
            ORDER BY stock_qty, name COLLATE NOCASE
            """
        ).fetchall()
        return {
            "total_revenue": Decimal(str(totals["total_revenue"])).quantize(
                Decimal("0.01")
            ),
            "number_of_sales": totals["sale_count"],
            "top_selling_products": top_sellers,
            "low_stock_alerts": alerts,
        }
    finally:
        connection.close()
