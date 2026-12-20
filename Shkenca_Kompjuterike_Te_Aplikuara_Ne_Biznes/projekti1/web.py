"""Streamlit dashboard for the shared SQLite demand and inventory database."""

import csv
import io

import streamlit as st

from db import get_connection, init_db
from forecast import get_ai_recommendations, get_dashboard, get_reorder_queue, run_forecasts
from service import InsufficientStockError, list_products, record_sale, restock_product


st.set_page_config(
    page_title="AAB Demand & Inventory",
    page_icon="AAB",
    layout="wide",
)

init_db()


def stock_csv() -> str:
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(["SKU", "Product", "Stock", "Minimum"])
    for product in list_products():
        writer.writerow([
            product["sku"],
            product["name"],
            product["stock_qty"],
            product["min_stock"],
        ])
    return stream.getvalue()


def reorder_csv() -> str:
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(["SKU", "Product", "Stock", "Forecast_7d", "Reorder_qty"])
    for row in get_reorder_queue():
        writer.writerow([
            row["sku"],
            row["name"],
            row["stock_qty"],
            row["forecast_7d"],
            row["reorder_qty"],
        ])
    return stream.getvalue()


def forecast_csv() -> str:
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(["SKU", "Product", "Forecast_date", "Quantity", "Model", "MAE"])
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT p.sku, p.name, f.forecast_date, f.quantity, f.model, f.mae
            FROM forecasts f
            JOIN products p ON p.id = f.product_id
            ORDER BY f.forecast_date, p.sku, f.model
            """
        ).fetchall()
    for row in rows:
        writer.writerow([
            row["sku"],
            row["name"],
            row["forecast_date"],
            row["quantity"],
            row["model"],
            row["mae"],
        ])
    return stream.getvalue()


st.title("Demand & Inventory Dashboard")
st.caption("AI për parashikimin e kërkesës dhe menaxhimin e stokut")

dashboard = get_dashboard()

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Produkte", dashboard["products"])
kpi2.metric("Stoku aktual", dashboard["stock_units"])
kpi3.metric("Kërkesë 7 ditë", dashboard["forecast_units"])
kpi4.metric("Ne ri-furnizim", dashboard["reorder_count"])

chart_rows = []
for row in dashboard["history"]:
    chart_rows.append({
        "data": row["date"],
        "Historik": row["quantity"],
        "Parashikim": None,
    })
for row in dashboard["predicted"]:
    chart_rows.append({
        "data": row["date"],
        "Historik": None,
        "Parashikim": row["quantity"],
    })

st.subheader("Kërkesa historike dhe parashikuar")
if chart_rows:
    st.line_chart(chart_rows, x="data", y=["Historik", "Parashikim"])
else:
    st.info("Nuk ka të dhëna. Ekzekutoni seed.py dhe forecast.py.")

left, right = st.columns([1, 1])

products = list_products()
product_options = [
    f"{product['sku']} - {product['name']} (stok: {product['stock_qty']})"
    for product in products
]
sku_by_option = {
    f"{product['sku']} - {product['name']} (stok: {product['stock_qty']})": product["sku"]
    for product in products
}

with left:
    st.subheader("Ri-furnizim")
    with st.form("restock_form"):
        restock_option = st.selectbox(
            "Zgjidh produktin",
            product_options,
            help="Shkruani emrin ose SKU-në për të kërkuar.",
        )
        quantity = st.number_input("Sasia", min_value=1, step=1, value=10)
        submitted = st.form_submit_button("Regjistro restock")
    if submitted:
        try:
            sku = sku_by_option[restock_option]
            new_stock = restock_product(sku.strip(), int(quantity))
            st.success(f"Restock u regjistrua. Stoku i ri: {new_stock}")
            st.rerun()
        except (LookupError, ValueError) as error:
            st.error(str(error))

with right:
    st.subheader("Shitje")
    with st.form("sale_form"):
        sale_option = st.selectbox(
            "Zgjidh produktin për shitje",
            product_options,
            help="Shkruani emrin ose SKU-në për të kërkuar.",
            key="sale_product",
        )
        sale_quantity = st.number_input(
            "Sasia e shitur",
            min_value=1,
            step=1,
            value=1,
            key="sale_quantity",
        )
        sale_submitted = st.form_submit_button("Regjistro shitjen")
    if sale_submitted:
        try:
            sale_sku = sku_by_option[sale_option]
            sale_id, total = record_sale([(sale_sku.strip(), int(sale_quantity))])
            st.success(
                f"Shitja #{sale_id} u regjistrua. Totali: {total:.2f} lekë."
            )
            st.rerun()
        except (LookupError, InsufficientStockError, ValueError) as error:
            st.error(str(error))

    st.subheader("Parashikimi")
    if st.button("Ri-parashiko 7 ditë", type="primary"):
        with st.spinner("Duke llogaritur parashikimin..."):
            results = run_forecasts(7)
        st.success(f"Parashikimi u rifreskua për {len(results)} produkte.")

st.subheader("Rradha e ri-furnizimit")
search = st.text_input("Kërko SKU ose produkt")
queue = get_reorder_queue()
if search:
    term = search.strip().lower()
    queue = [
        row
        for row in queue
        if term in row["sku"].lower() or term in row["name"].lower()
    ]
st.dataframe(queue, use_container_width=True, hide_index=True)

st.subheader("Rekomandimet e AI")
recommendations = get_ai_recommendations()
recommendation_search = st.text_input(
    "Kërko rekomandim",
    key="ai_recommendation_search",
)
if recommendation_search:
    term = recommendation_search.strip().lower()
    recommendations = [
        item
        for item in recommendations
        if term in item["sku"].lower() or term in item["name"].lower()
    ]

urgent = sum(1 for item in recommendations if item["priority"] == "URGJENTE")
high = sum(1 for item in recommendations if item["priority"] == "E LARTË")
ai1, ai2, ai3 = st.columns(3)
ai1.metric("Urgjente", urgent)
ai2.metric("Prioritet i lartë", high)
ai3.metric("Produkte OK", sum(1 for item in recommendations if item["priority"] == "OK"))

st.dataframe(
    recommendations,
    use_container_width=True,
    hide_index=True,
    column_order=[
        "priority",
        "sku",
        "name",
        "stock_qty",
        "forecast_7d",
        "target_stock",
        "reorder_qty",
        "reason",
    ],
)

needs_restock = [item for item in recommendations if item["reorder_qty"] > 0]
if needs_restock:
    ai_option = st.selectbox(
        "Zgjidh një rekomandim për furnizim",
        [
            f"{item['priority']} - {item['sku']} - {item['name']} | porosit {item['reorder_qty']}"
            for item in needs_restock
        ],
        key="ai_restock_option",
    )
    if st.button("Aplikoni furnizimin e rekomanduar"):
        selected = next(
            item
            for item in needs_restock
            if ai_option.startswith(f"{item['priority']} - {item['sku']} -")
        )
        new_stock = restock_product(selected["sku"], int(selected["reorder_qty"]))
        st.success(
            f"{selected['sku']} u furnizua me {selected['reorder_qty']} njësi. "
            f"Stoku i ri: {new_stock}"
        )
        st.rerun()

download1, download2, download3 = st.columns(3)
download1.download_button(
    "Shkarko CSV - Stoku",
    stock_csv(),
    file_name="aab-stock.csv",
    mime="text/csv",
)
download2.download_button(
    "Shkarko CSV - Porositë",
    reorder_csv(),
    file_name="aab-reorder-queue.csv",
    mime="text/csv",
)
download3.download_button(
    "Shkarko CSV - Parashikimi",
    forecast_csv(),
    file_name="aab-forecasts.csv",
    mime="text/csv",
)

st.subheader("Historiku i lëvizjeve të stokut")
with get_connection() as connection:
    movements = connection.execute(
        """
        SELECT sm.created_at, p.sku, p.name,
               sm.quantity_change, sm.movement_type
        FROM stock_movements sm
        JOIN products p ON p.id = sm.product_id
        ORDER BY sm.created_at DESC, sm.id DESC
        LIMIT 50
        """
    ).fetchall()

movement_rows = [
    {
        "Data": row["created_at"],
        "SKU": row["sku"],
        "Produkt": row["name"],
        "Lëvizja": row["quantity_change"],
        "Tipi": row["movement_type"],
    }
    for row in movements
]
st.dataframe(movement_rows, use_container_width=True, hide_index=True)
