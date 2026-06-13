import pandas as pd
import numpy as np

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 120)

# ── Carga de archivos ──────────────────────────────────────────
print("Cargando archivos...\n")

orders    = pd.read_csv("data/sushi_orders.csv")
items     = pd.read_csv("data/sushi_order_items.csv")
pnl       = pd.read_csv("data/sushi_daily_pnl.csv")
customers = pd.read_csv("data/sushi_customers.csv")
reviews   = pd.read_csv("data/sushi_reviews.csv")
staff     = pd.read_csv("data/sushi_staff.csv")

archivos = {
    "sushi_orders":      orders,
    "sushi_order_items": items,
    "sushi_daily_pnl":   pnl,
    "sushi_customers":   customers,
    "sushi_reviews":     reviews,
    "sushi_staff":       staff,
}

# ── Resumen general ───────────────────────────────────────────
print("=" * 60)
print("RESUMEN GENERAL")
print("=" * 60)
for nombre, df in archivos.items():
    print(f"\n{nombre}: {df.shape[0]:,} filas × {df.shape[1]} columnas")
    print(f"  Columnas: {list(df.columns)}")

# ── Nulos por archivo ─────────────────────────────────────────
print("\n" + "=" * 60)
print("VALORES NULOS POR ARCHIVO")
print("=" * 60)
for nombre, df in archivos.items():
    nulos = df.isnull().sum()
    nulos = nulos[nulos > 0]
    if len(nulos) > 0:
        print(f"\n{nombre}:")
        for col, n in nulos.items():
            pct = n / len(df) * 100
            print(f"  {col}: {n:,} nulos ({pct:.1f}%)")
    else:
        print(f"\n{nombre}:  Sin nulos")

# ── Tipos de datos ────────────────────────────────────────────
print("\n" + "=" * 60)
print("TIPOS DE DATOS — ORDERS")
print("=" * 60)
print(orders.dtypes)

# ── Validaciones cruzadas ─────────────────────────────────────
print("\n" + "=" * 60)
print("INTEGRIDAD REFERENCIAL")
print("=" * 60)

# ¿Todos los order_id de items existen en orders?
ids_orders = set(orders['order_id'])
ids_items  = set(items['order_id'])
huerfanos  = ids_items - ids_orders
print(f"\nOrder IDs en items pero no en orders: {len(huerfanos)}")

# ¿Todos los customer_id de orders existen en customers?
ids_customers = set(customers['customer_id'])
ids_orders_cust = set(orders['customer_id'])
huerfanos_cust = ids_orders_cust - ids_customers
print(f"Customer IDs en orders pero no en customers: {len(huerfanos_cust)}")

# ¿Todos los order_id de reviews existen en orders?
ids_reviews = set(reviews['order_id'])
huerfanos_rev = ids_reviews - ids_orders
print(f"Order IDs en reviews pero no en orders: {len(huerfanos_rev)}")

# ── Validaciones numéricas en orders ─────────────────────────
print("\n" + "=" * 60)
print("VALIDACIONES NUMÉRICAS — ORDERS")
print("=" * 60)

# gross_profit debería ser revenue - cogs
orders['gross_profit_calc'] = orders['revenue'] - orders['cogs']
discrepancia = (orders['gross_profit'] - orders['gross_profit_calc']).abs()
print(f"\ngross_profit = revenue - cogs: "
      f"max diferencia = {discrepancia.max():.4f} "
      f"({' OK' if discrepancia.max() < 0.01 else ' REVISAR'})")

# total_collected = revenue - discount + tip + delivery_fee
orders_check = orders.copy()
for col in ['discount', 'tip', 'delivery_fee']:
    orders_check[col] = orders_check[col].fillna(0)

orders_check['total_calc'] = (
    orders_check['revenue']
    - orders_check['discount']
    + orders_check['tip']
    + orders_check['delivery_fee']
)
discrepancia2 = (orders_check['total_collected'] - orders_check['total_calc']).abs()
print(f"total_collected = revenue - discount + tip + delivery_fee: "
      f"max diferencia = {discrepancia2.max():.4f} "
      f"({' OK' if discrepancia2.max() < 0.01 else ' REVISAR'})")

# Valores negativos donde no deberían existir
for col in ['revenue', 'cogs', 'gross_profit']:
    n_neg = (orders[col] < 0).sum()
    print(f"Valores negativos en {col}: {n_neg} {'' if n_neg == 0 else ''}")

# ── Ratings ──────────────────────────────────────────────────
print("\n" + "=" * 60)
print("RATINGS")
print("=" * 60)
print(f"\nDistribución de ratings en orders:\n{orders['rating'].value_counts(dropna=False).sort_index()}")
print(f"\nDistribución de ratings en reviews:\n{reviews['rating'].value_counts().sort_index()}")

# ── Canal vs. propinas y delivery fee ────────────────────────
print("\n" + "=" * 60)
print("CANALES — COHERENCIA DE TIP Y DELIVERY FEE")
print("=" * 60)
for canal in ['dine_in', 'takeaway', 'delivery']:
    sub = orders[orders['channel'] == canal]
    tip_nulos = sub['tip'].isnull().sum()
    fee_nulos = sub['delivery_fee'].isnull().sum()
    print(f"\n{canal} ({len(sub):,} pedidos):")
    print(f"  tip nulos: {tip_nulos:,} ({tip_nulos/len(sub)*100:.1f}%)")
    print(f"  delivery_fee nulos: {fee_nulos:,} ({fee_nulos/len(sub)*100:.1f}%)")

# ── Rango temporal ────────────────────────────────────────────
print("\n" + "=" * 60)
print("RANGO TEMPORAL")
print("=" * 60)
print(f"\nOrders:   {orders['date'].min()} → {orders['date'].max()}")
print(f"Items:    {items['date'].min()} → {items['date'].max()}")
print(f"PnL:      {pnl['date'].min()} → {pnl['date'].max()}")
print(f"Reviews:  {reviews['date'].min()} → {reviews['date'].max()}")

# ── Staff ─────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STAFF")
print("=" * 60)
print(staff.to_string(index=False))

print("\n\n Exploración completa. Revisa los  antes de limpiar.\n")