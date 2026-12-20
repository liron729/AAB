"""Demand forecasting and inventory reorder calculations."""

import math
import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

from db import get_connection, init_db, transaction


def seed_synthetic_sales(days: int = 90, database_path=None) -> int:
    """Create deterministic synthetic daily demand for the demo products."""
    init_db(database_path)
    random.seed(8)
    end = date.today()
    start = end - timedelta(days=days - 1)
    inserted = 0
    with transaction(database_path, immediate=True) as connection:
        products = connection.execute(
            "SELECT id, sku, stock_qty FROM products ORDER BY id"
        ).fetchall()
        if not products:
            raise RuntimeError("Nuk ka produkte. Ekzekutoni: py -3.14 seed.py")

        for index, product in enumerate(products):
            base = 3 + (index % 4) * 2
            trend = 0.015 * index
            for offset in range(days):
                day = start + timedelta(days=offset)
                weekday = day.weekday()
                weekly = 1.25 if weekday in (4, 5) else 0.95
                season = 1 + 0.18 * math.sin(offset / 9 + index)
                demand = max(0, round((base + trend * offset) * weekly * season + random.uniform(-1.2, 1.2)))
                cursor = connection.execute(
                    """
                    INSERT INTO daily_sales (product_id, sale_date, quantity)
                    VALUES (?, ?, ?)
                    ON CONFLICT(product_id, sale_date) DO UPDATE SET quantity = excluded.quantity
                    """,
                    (product["id"], day.isoformat(), demand),
                )
                inserted += cursor.rowcount
    return inserted


def _rows(connection: sqlite3.Connection, product_id: int) -> List[sqlite3.Row]:
    return connection.execute(
        """
        SELECT sale_date, quantity
        FROM daily_sales
        WHERE product_id = ?
        ORDER BY sale_date
        """,
        (product_id,),
    ).fetchall()


def moving_average_forecast(rows: Iterable[sqlite3.Row], horizon: int = 7, window: int = 7) -> Tuple[List[float], float]:
    values = [float(row["quantity"]) for row in rows]
    if len(values) < window + 1:
        raise ValueError("Të dhënat nuk janë të mjaftueshme për parashikim.")
    holdout = values[-14:]
    hold_ma = [sum(values[i - window:i]) / window for i in range(len(values) - len(holdout), len(values))]
    mae = float(mean_absolute_error(holdout, hold_ma))
    forecast = []
    work = values.copy()
    for _ in range(horizon):
        next_value = sum(work[-window:]) / window
        forecast.append(max(0.0, next_value))
        work.append(next_value)
    return forecast, mae


def regression_forecast(rows: Iterable[sqlite3.Row], horizon: int = 7) -> Tuple[List[float], float]:
    rows = list(rows)
    quantities = np.array([row["quantity"] for row in rows], dtype=float)
    if len(quantities) < 21:
        raise ValueError("Të dhënat nuk janë të mjaftueshme për regresion.")
    x = np.arange(len(quantities)).reshape(-1, 1)
    split = len(quantities) - 14
    model = LinearRegression().fit(x[:split], quantities[:split])
    predictions = model.predict(x[split:])
    mae = float(mean_absolute_error(quantities[split:], predictions))
    future_x = np.arange(len(quantities), len(quantities) + horizon).reshape(-1, 1)
    forecast = np.maximum(model.predict(future_x), 0)
    return forecast.tolist(), mae


def run_forecasts(horizon: int = 7, database_path=None) -> Dict[str, Dict[str, object]]:
    init_db(database_path)
    results: Dict[str, Dict[str, object]] = {}
    with transaction(database_path, immediate=True) as connection:
        connection.execute("DELETE FROM forecasts")
        products = connection.execute(
            "SELECT id, sku, name, stock_qty FROM products ORDER BY name"
        ).fetchall()
        for product in products:
            rows = _rows(connection, product["id"])
            if len(rows) < 21:
                continue
            ma_values, ma_mae = moving_average_forecast(rows, horizon)
            reg_values, reg_mae = regression_forecast(rows, horizon)
            start = date.today() + timedelta(days=1)
            for offset, value in enumerate(reg_values):
                connection.execute(
                    """
                    INSERT INTO forecasts
                        (product_id, forecast_date, quantity, model, mae)
                    VALUES (?, ?, ?, 'regression', ?)
                    """,
                    (product["id"], (start + timedelta(days=offset)).isoformat(), value, reg_mae),
                )
            for offset, value in enumerate(ma_values):
                connection.execute(
                    """
                    INSERT INTO forecasts
                        (product_id, forecast_date, quantity, model, mae)
                    VALUES (?, ?, ?, 'moving_average', ?)
                    """,
                    (product["id"], (start + timedelta(days=offset)).isoformat(), value, ma_mae),
                )
            period_demand = sum(reg_values)
            reorder_qty = max(0, math.ceil(period_demand - product["stock_qty"]))
            results[product["sku"]] = {
                "sku": product["sku"],
                "name": product["name"],
                "stock": product["stock_qty"],
                "forecast": [round(v, 1) for v in reg_values],
                "total_7d": round(period_demand, 1),
                "reorder_qty": reorder_qty,
                "mae": round(reg_mae, 2),
                "ma_mae": round(ma_mae, 2),
            }
    return results


def get_reorder_queue(database_path=None) -> List[Dict[str, object]]:
    init_db(database_path)
    with get_connection(database_path) as connection:
        rows = connection.execute(
            """
            SELECT p.sku, p.name, p.stock_qty,
                   COALESCE(SUM(CASE WHEN f.model = 'regression' THEN f.quantity ELSE 0 END), 0) AS demand_7d
            FROM products p
            LEFT JOIN forecasts f ON f.product_id = p.id
            WHERE f.model = 'regression' OR f.model IS NULL
            GROUP BY p.id, p.sku, p.name, p.stock_qty
            ORDER BY (p.stock_qty - demand_7d), p.name
            """
        ).fetchall()
    queue = []
    for row in rows:
        reorder = max(0, math.ceil(row["demand_7d"] - row["stock_qty"]))
        if reorder > 0:
            queue.append({
                "sku": row["sku"],
                "name": row["name"],
                "stock_qty": row["stock_qty"],
                "forecast_7d": round(row["demand_7d"], 1),
                "reorder_qty": reorder,
            })
    return queue


def get_ai_recommendations(database_path=None) -> List[Dict[str, object]]:
    """Create plain, explainable restock recommendations from forecast and stock."""
    init_db(database_path)
    recommendations: List[Dict[str, object]] = []
    with get_connection(database_path) as connection:
        rows = connection.execute(
            """
            SELECT p.sku, p.name, p.stock_qty, p.min_stock,
                   COALESCE(SUM(CASE WHEN f.model = 'regression' THEN f.quantity ELSE 0 END), 0) AS forecast_7d,
                   COALESCE(MAX(CASE WHEN f.model = 'regression' THEN f.mae END), 0) AS mae
            FROM products p
            LEFT JOIN forecasts f ON f.product_id = p.id
            WHERE f.model = 'regression' OR f.model IS NULL
            GROUP BY p.id, p.sku, p.name, p.stock_qty, p.min_stock
            ORDER BY p.stock_qty, p.name
            """
        ).fetchall()

    for row in rows:
        forecast_7d = float(row["forecast_7d"])
        mae = float(row["mae"])
        safety_buffer = int(math.ceil(float(row["min_stock"]) + mae))
        target_stock = int(math.ceil(forecast_7d + safety_buffer))
        reorder_qty = max(0, target_stock - int(row["stock_qty"]))

        if reorder_qty == 0:
            priority = "OK"
            reason = "Stoku mbulon kërkesën e parashikuar dhe rezervën minimale."
        elif int(row["stock_qty"]) <= int(row["min_stock"]):
            priority = "URGJENTE"
            reason = "Stoku aktual është në ose nën rezervën minimale."
        elif mae >= 2:
            priority = "E LARTË"
            reason = "Parashikimi është i lartë dhe gabimi i modelit sugjeron rezervë shtesë."
        else:
            priority = "MESATARE"
            reason = "Kërkesja e parashikuar do të kalojë stokun aktual."

        recommendations.append({
            "sku": row["sku"],
            "name": row["name"],
            "stock_qty": int(row["stock_qty"]),
            "min_stock": int(row["min_stock"]),
            "forecast_7d": round(forecast_7d, 1),
            "mae": round(mae, 2),
            "target_stock": target_stock,
            "reorder_qty": reorder_qty,
            "priority": priority,
            "reason": reason,
        })
    return recommendations


def get_dashboard(database_path=None) -> Dict[str, object]:
    init_db(database_path)
    with get_connection(database_path) as connection:
        product_count = connection.execute("SELECT COUNT(*) AS n FROM products").fetchone()["n"]
        stock_units = connection.execute("SELECT COALESCE(SUM(stock_qty), 0) AS n FROM products").fetchone()["n"]
        forecast_units = connection.execute(
            "SELECT COALESCE(SUM(quantity), 0) AS n FROM forecasts WHERE model = 'regression'"
        ).fetchone()["n"]
        history = connection.execute(
            """
            SELECT sale_date, SUM(quantity) AS quantity
            FROM daily_sales GROUP BY sale_date ORDER BY sale_date
            """
        ).fetchall()
        predicted = connection.execute(
            """
            SELECT forecast_date, SUM(quantity) AS quantity
            FROM forecasts WHERE model = 'regression'
            GROUP BY forecast_date ORDER BY forecast_date
            """
        ).fetchall()
    return {
        "products": product_count,
        "stock_units": stock_units,
        "forecast_units": round(forecast_units, 1),
        "reorder_count": len(get_reorder_queue(database_path)),
        "history": [{"date": r["sale_date"], "quantity": r["quantity"]} for r in history],
        "predicted": [{"date": r["forecast_date"], "quantity": round(r["quantity"], 1)} for r in predicted],
    }


def export_chart(output_path: str = "forecast.png", database_path=None) -> str:
    init_db(database_path)
    dashboard = get_dashboard(database_path)
    history = dashboard["history"][-30:]
    predicted = dashboard["predicted"]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot([row["date"] for row in history], [row["quantity"] for row in history], label="Historik (30 ditë)", color="#23395d")
    ax.plot([row["date"] for row in predicted], [row["quantity"] for row in predicted], label="Parashikimi 7 ditë", color="#2ca58d", linewidth=2)
    ax.set_title("Kërkesja e historike dhe parashikuar")
    ax.set_xlabel("Data")
    ax.set_ylabel("Njësi")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    path = Path(output_path).resolve()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Parashikimi i kërkesës dhe menaxhimi i stokut")
    parser.add_argument("--seed", action="store_true", help="Fillo 90 ditë kërkesë sintetike")
    parser.add_argument("--chart", default="forecast.png", help="Emri i grafikut PNG")
    parser.add_argument("--restock-sku", default="", help="SKU për furnizim")
    parser.add_argument("--restock-qty", type=int, default=0, help="Sasia për furnizim")
    args = parser.parse_args()

    if args.seed:
        seed_synthetic_sales(90)
        print("Të dhënat sintetike u ngarkuan.")

    if args.restock_sku:
        if args.restock_qty <= 0:
            raise SystemExit("Gabim: --restock-qty duhet të jetë pozitiv.")
        from service import restock_product
        new_stock = restock_product(args.restock_sku, args.restock_qty)
        print(
            f"Restock u regjistrua: SKU={args.restock_sku.upper()} "
            f"sasia=+{args.restock_qty} stoku_i_ri={new_stock}"
        )

    init_db()
    results = run_forecasts(7)
    print("\n=== MAE e modeleve (ditët e verifikimit) ===")
    for item in results.values():
        print(
            f"{item['sku']:<12} Regresion MAE: {item['mae']:>5.2f}  "
            f"Mesatare lëvizëse MAE: {item['ma_mae']:>5.2f}"
        )
    print("\n=== Alarmet e ri-furnizimit ===")
    queue = get_reorder_queue()
    if not queue:
        print("Nuk ka nevojë për furnizim.")
    else:
        for item in queue:
            print(
                f"{item['sku']} | {item['name']} | stoku {item['stock_qty']} | "
                f"kërkesa 7d {item['forecast_7d']} | porosit {item['reorder_qty']}"
            )
    chart = export_chart(args.chart)
    print(f"\nGrafiku u eksportua në: {chart}")


if __name__ == "__main__":
    main()
