"""Mobile-sized Tkinter warehouse client."""

import tkinter as tk
import csv
from tkinter import ttk, filedialog, messagebox

from db import init_db
from forecast import get_ai_recommendations, run_forecasts
from service import InsufficientStockError, list_products, record_sale, restock_product


class WarehouseApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("AAB Warehouse")
        self.geometry("920x520")
        init_db()
        ttk.Label(self, text="Menaxhimi i stokut", font=("Segoe UI", 18, "bold")).pack(pady=12)

        columns = ("sku", "name", "stock", "minimum")
        self.table = ttk.Treeview(self, columns=columns, show="headings", height=12)
        for column, label, width in (
            ("sku", "SKU", 100),
            ("name", "Produkti", 260),
            ("stock", "Stoku", 90),
            ("minimum", "Minimumi", 90),
        ):
            self.table.heading(column, text=label)
            self.table.column(column, width=width)
        self.table.pack(fill="both", expand=True, padx=20)

        controls = ttk.Frame(self)
        controls.pack(fill="x", padx=20, pady=12)
        ttk.Label(controls, text="Produkt:").grid(row=0, column=0, padx=5)
        self.sku_entry = ttk.Combobox(
            controls,
            width=38,
            state="normal",
        )
        self.sku_entry.grid(row=0, column=1)
        ttk.Label(controls, text="Sasi:").grid(row=0, column=2, padx=5)
        self.quantity_entry = ttk.Entry(controls, width=10)
        self.quantity_entry.grid(row=0, column=3)
        ttk.Button(controls, text="Furnizo / rregullo", command=self.restock).grid(row=0, column=4, padx=8)
        ttk.Button(controls, text="Regjistro shitje", command=self.sell).grid(row=0, column=5, padx=8)
        ttk.Button(controls, text="Ri-parashiko", command=self.reforecast).grid(row=0, column=6)
        ttk.Button(controls, text="Eksporto CSV", command=self.export_csv).grid(row=0, column=7, padx=8)

        self.status = ttk.Label(self, text="")
        self.status.pack(pady=4)
        ttk.Separator(self, orient="horizontal").pack(fill="x", padx=20, pady=8)
        ttk.Label(
            self,
            text="Rekomandimet e AI",
            font=("Segoe UI", 12, "bold"),
        ).pack(anchor="w", padx=20)
        self.recommendations_text = tk.Text(self, height=6, width=105)
        self.recommendations_text.pack(fill="x", padx=20, pady=(4, 8))
        ttk.Button(
            self,
            text="Furnizo rekomandimin e përzgjedhur",
            command=self.apply_ai_recommendation,
        ).pack(padx=20, pady=(0, 8), anchor="w")
        self.refresh()

    def apply_ai_recommendation(self):
        try:
            selection = self.sku_from_selection(self.sku_entry.get())
            recommendation = next(
                item
                for item in get_ai_recommendations()
                if item["sku"] == selection
            )
            if recommendation["reorder_qty"] <= 0:
                messagebox.showinfo(
                    "AI Recommendation",
                    f"{recommendation['name']}: nuk ka nevojë për furnizim.",
                )
                return
            restock_product(selection, recommendation["reorder_qty"])
            self.status.config(
                text=(
                    f"AI rekomandoi furnizimin e {recommendation['reorder_qty']} "
                    f"njësive për {selection}."
                )
            )
            self.refresh()
        except (LookupError, StopIteration, ValueError) as error:
            messagebox.showerror("Gabim", str(error))

    def product_options(self):
        return [
            f"{product['sku']} - {product['name']} (stok: {product['stock_qty']})"
            for product in list_products()
        ]

    @staticmethod
    def sku_from_selection(selection: str) -> str:
        return selection.split(" - ", 1)[0].strip()

    def refresh(self):
        for row in self.table.get_children():
            self.table.delete(row)
        products = list_products()
        for product in products:
            self.table.insert(
                "",
                "end",
                values=(product["sku"], product["name"], product["stock_qty"], product["min_stock"]),
            )
        self.sku_entry["values"] = self.product_options()
        if self.sku_entry["values"] and not self.sku_entry.get():
            self.sku_entry.current(0)
        recommendations = get_ai_recommendations()
        self.recommendations_text.delete("1.0", "end")
        if not recommendations:
            self.recommendations_text.insert("end", "Ekzekutoni një parashikim për rekomandime.")
            return
        for item in recommendations:
            if item["reorder_qty"] > 0:
                line = (
                    f"[{item['priority']}] {item['sku']} - {item['name']}: "
                    f"porosit {item['reorder_qty']} njësi "
                    f"(stok {item['stock_qty']}, parashikim 7d {item['forecast_7d']}). "
                    f"{item['reason']}\n"
                )
            else:
                line = (
                    f"[OK] {item['sku']} - {item['name']}: "
                    f"s’ka nevojë për furnizim. {item['reason']}\n"
                )
            self.recommendations_text.insert("end", line)

    def restock(self):
        try:
            sku = self.sku_from_selection(self.sku_entry.get())
            quantity = int(self.quantity_entry.get())
            if quantity <= 0:
                raise ValueError("Sasia duhet të jetë pozitivë.")
            restock_product(sku, quantity)
            self.status.config(text=f"Stoku u përditësua për {sku}.")
            self.refresh()
        except Exception as error:
            messagebox.showerror("Gabim", str(error))

    def reforecast(self):
        try:
            run_forecasts(7)
            self.status.config(text="Parashikimi 7-ditor u rifreskua.")
        except Exception as error:
            messagebox.showerror("Gabim", str(error))

    def sell(self):
        try:
            sku = self.sku_from_selection(self.sku_entry.get())
            quantity = int(self.quantity_entry.get())
            if quantity <= 0:
                raise ValueError("Sasia duhet të jetë pozitivë.")
            sale_id, total = record_sale([(sku, quantity)])
            self.status.config(
                text=f"Shitja #{sale_id} u regjistrua. Totali: {total:.2f} lekë."
            )
            self.refresh()
        except (InsufficientStockError, LookupError, ValueError) as error:
            messagebox.showerror("Gabim", str(error))

    def export_csv(self):
        path = filedialog.asksaveasfilename(
            title="Eksporto stokun",
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv")],
            initialfile="aab-stock.csv",
        )
        if not path:
            return
        try:
            with open(path, "w", newline="", encoding="utf-8") as output:
                writer = csv.writer(output)
                writer.writerow(["SKU", "Product", "Stock", "Minimum"])
                for product in list_products():
                    writer.writerow([
                        product["sku"],
                        product["name"],
                        product["stock_qty"],
                        product["min_stock"],
                    ])
            self.status.config(text=f"CSV u eksportua: {path}")
        except OSError as error:
            messagebox.showerror("Gabim", str(error))


if __name__ == "__main__":
    WarehouseApp().mainloop()
