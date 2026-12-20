"""SQLite database setup for the small-business sales application."""

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional, Union


DATABASE_PATH = Path(__file__).resolve().with_name("sales.db")
DatabasePath = Union[str, Path]


def get_connection(database_path: Optional[DatabasePath] = None) -> sqlite3.Connection:
    """Open a configured SQLite connection."""
    path = DATABASE_PATH if database_path is None else Path(database_path)
    connection = sqlite3.connect(str(path))
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


@contextmanager
def transaction(
    database_path: Optional[DatabasePath] = None, immediate: bool = False
) -> Iterator[sqlite3.Connection]:
    """Run a group of database changes atomically and always close its connection."""
    connection = get_connection(database_path)
    try:
        connection.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def init_db(database_path: Optional[DatabasePath] = None) -> None:
    """Create the application tables if they do not already exist."""
    connection = get_connection(database_path)
    try:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS products (
                id INTEGER PRIMARY KEY,
                sku TEXT NOT NULL UNIQUE CHECK (length(trim(sku)) > 0),
                name TEXT NOT NULL CHECK (length(trim(name)) > 0),
                price REAL NOT NULL CHECK (price >= 0),
                stock_qty INTEGER NOT NULL CHECK (stock_qty >= 0),
                min_stock INTEGER NOT NULL CHECK (min_stock >= 0)
            );

            CREATE TABLE IF NOT EXISTS sales (
                id INTEGER PRIMARY KEY,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                total_amount REAL NOT NULL CHECK (total_amount >= 0)
            );

            CREATE TABLE IF NOT EXISTS sale_items (
                id INTEGER PRIMARY KEY,
                sale_id INTEGER NOT NULL,
                product_id INTEGER NOT NULL,
                quantity INTEGER NOT NULL CHECK (quantity > 0),
                unit_price REAL NOT NULL CHECK (unit_price >= 0),
                FOREIGN KEY (sale_id) REFERENCES sales(id) ON DELETE CASCADE,
                FOREIGN KEY (product_id) REFERENCES products(id) ON DELETE RESTRICT
            );

            CREATE TABLE IF NOT EXISTS daily_sales (
                id INTEGER PRIMARY KEY,
                product_id INTEGER NOT NULL,
                sale_date TEXT NOT NULL,
                quantity INTEGER NOT NULL CHECK (quantity >= 0),
                FOREIGN KEY (product_id) REFERENCES products(id) ON DELETE CASCADE,
                UNIQUE(product_id, sale_date)
            );

            CREATE TABLE IF NOT EXISTS stock_movements (
                id INTEGER PRIMARY KEY,
                product_id INTEGER NOT NULL,
                quantity_change INTEGER NOT NULL,
                movement_type TEXT NOT NULL,
                note TEXT,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                FOREIGN KEY (product_id) REFERENCES products(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS forecasts (
                id INTEGER PRIMARY KEY,
                product_id INTEGER NOT NULL,
                forecast_date TEXT NOT NULL,
                quantity REAL NOT NULL,
                model TEXT NOT NULL,
                mae REAL,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                FOREIGN KEY (product_id) REFERENCES products(id) ON DELETE CASCADE,
                UNIQUE(product_id, forecast_date, model)
            );
            """
        )
        connection.commit()
    finally:
        connection.close()
