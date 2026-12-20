"""Menu-driven Albanian CLI for the small-business sales application."""

from decimal import Decimal, InvalidOperation
import sqlite3
from typing import Any, Iterable

from db import init_db
from service import (
    InsufficientStockError,
    add_product,
    list_products,
    low_stock_products,
    record_sale,
    restock_product,
    sales_summary,
    update_product,
)


def _read_integer(prompt: str, minimum: int = 0) -> int:
    try:
        value = int(input(prompt).strip())
    except ValueError:
        raise ValueError("Shkruani një numër të plotë.") from None
    if value < minimum:
        raise ValueError(f"Vlera duhet të jetë të paktën {minimum}.")
    return value


def _read_price(prompt: str) -> Decimal:
    try:
        value = Decimal(input(prompt).strip().replace(",", "."))
    except InvalidOperation:
        raise ValueError("Shkruani një çmim numerik, p.sh. 125.50.") from None
    if not value.is_finite() or value < 0:
        raise ValueError("Çmimi duhet të jetë numër zero ose më i madh.")
    return value


def _print_products(products: Iterable[Any]) -> None:
    rows = list(products)
    if not rows:
        print("Nuk ka produkte për t'u shfaqur.")
        return
    print(f"\n{'SKU':<14} {'Produkti':<28} {'Çmimi':>10} {'Stoku':>8} {'Min.':>6}")
    print("-" * 72)
    for product in rows:
        print(
            f"{product['sku']:<14} {product['name']:<28} "
            f"{product['price']:>10.2f} {product['stock_qty']:>8} "
            f"{product['min_stock']:>6}"
        )


def _add_product() -> None:
    sku = input("SKU: ")
    name = input("Emri i produktit: ")
    price = _read_price("Çmimi (lekë): ")
    stock = _read_integer("Sasia fillestare në stok: ")
    minimum = _read_integer("Stoku minimal për alarm: ")
    product_id = add_product(sku, name, price, stock, minimum)
    print(f"Produkti u shtua (ID {product_id}).")


def _restock_product() -> None:
    sku = input("SKU i produktit: ")
    quantity = _read_integer("Sasia për furnizim: ", minimum=1)
    new_stock = restock_product(sku, quantity)
    print(f"Stoku u përditësua. Gjithsej: {new_stock}.")


def _update_product() -> None:
    sku = input("SKU i produktit: ")
    price_input = input("Çmimi i ri (Enter për ta lënë pa ndryshuar): ").strip()
    minimum_input = input(
        "Stoku minimal i ri (Enter për ta lënë pa ndryshuar): "
    ).strip()
    price = None if not price_input else _parse_price_text(price_input)
    minimum = None if not minimum_input else _parse_integer_text(minimum_input)
    update_product(sku, price=price, min_stock=minimum)
    print("Të dhënat e produktit u përditësuan.")


def _parse_price_text(value: str) -> Decimal:
    try:
        amount = Decimal(value.replace(",", "."))
    except InvalidOperation:
        raise ValueError("Shkruani një çmim numerik, p.sh. 125.50.") from None
    if not amount.is_finite() or amount < 0:
        raise ValueError("Çmimi duhet të jetë numër zero ose më i madh.")
    return amount


def _parse_integer_text(value: str) -> int:
    try:
        amount = int(value)
    except ValueError:
        raise ValueError("Shkruani një numër të plotë.") from None
    if amount < 0:
        raise ValueError("Vlera nuk mund të jetë negative.")
    return amount


def _record_sale() -> None:
    items = []
    print("Shkruani rreshtat e shitjes. Lëreni SKU bosh për ta përfunduar.")
    while True:
        sku = input("SKU: ").strip()
        if not sku:
            break
        quantity = _read_integer("Sasia: ", minimum=1)
        items.append((sku, quantity))
    sale_id, total = record_sale(items)
    print(f"Shitja #{sale_id} u regjistrua. Totali: {total:.2f} lekë.")


def _show_report() -> None:
    summary = sales_summary()
    print("\n--- Raporti i shitjeve ---")
    print(f"Të ardhurat gjithsej: {summary['total_revenue']:.2f} lekë")
    print(f"Numri i shitjeve: {summary['number_of_sales']}")
    print("Produktet më të shitura:")
    if summary["top_selling_products"]:
        for product in summary["top_selling_products"]:
            print(
                f"  {product['name']} ({product['sku']}): "
                f"{product['quantity_sold']} copë, "
                f"{product['revenue']:.2f} lekë"
            )
    else:
        print("  Ende nuk ka shitje.")
    print("Alarmet e stokut të ulët:")
    _print_products(summary["low_stock_alerts"])


def _show_menu() -> None:
    print(
        """
=== Menaxhimi i shitjeve dhe produkteve ===
1. Shto produkt
2. Furnizo stokun
3. Përditëso çmimin ose stokun minimal
4. Shfaq të gjitha produktet
5. Shfaq produktet me stok të ulët
6. Regjistro shitje
7. Raporti i shitjeve
0. Dil
"""
    )


def main() -> None:
    init_db()
    actions = {
        "1": _add_product,
        "2": _restock_product,
        "3": _update_product,
        "4": lambda: _print_products(list_products()),
        "5": lambda: _print_products(low_stock_products()),
        "6": _record_sale,
        "7": _show_report,
    }

    while True:
        _show_menu()
        try:
            choice = input("Zgjedhja juaj: ").strip()
            if choice == "0":
                print("Faleminderit! Programi u mbyll.")
                return
            action = actions.get(choice)
            if action is None:
                print("Zgjedhje e pavlefshme. Provoni përsëri.")
                continue
            action()
        except InsufficientStockError as error:
            print(f"Gabim: {error}")
        except (ValueError, LookupError, sqlite3.IntegrityError) as error:
            print(f"Gabim: {error}")
        except EOFError:
            print("\nHyrja u mbyll. Programi po përfundon.")
            return
        except KeyboardInterrupt:
            print("\nProgrami u ndërpre.")
            return


if __name__ == "__main__":
    main()
