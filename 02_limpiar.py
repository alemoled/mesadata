import pandas as pd
import numpy as np

print("Cargando datos originales...\n")

orders    = pd.read_csv("data/sushi_orders.csv")
items     = pd.read_csv("data/sushi_order_items.csv")
pnl       = pd.read_csv("data/sushi_daily_pnl.csv")
customers = pd.read_csv("data/sushi_customers.csv")
reviews   = pd.read_csv("data/sushi_reviews.csv")
staff     = pd.read_csv("data/sushi_staff.csv")

# ── 1. FECHAS ─────────────────────────────────────────────────
print("1. Convirtiendo fechas...")
for df in [orders, items, pnl, reviews]:
    df['date'] = pd.to_datetime(df['date'])

customers['joined_date'] = pd.to_datetime(customers['joined_date'])
staff['hire_date']        = pd.to_datetime(staff['hire_date'])
staff['termination_date'] = pd.to_datetime(staff['termination_date'], errors='coerce')

# ── 2. BOOLEANOS ──────────────────────────────────────────────
print("2. Normalizando booleanos...")
bool_cols = [
    (orders,    ['is_weekend', 'is_holiday', 'is_local']),
    (pnl,       ['is_weekend', 'is_holiday']),
    (customers, ['drinks_alcohol', 'is_local']),
]
for df, cols in bool_cols:
    for col in cols:
        if df[col].dtype != bool:
            df[col] = df[col].astype(bool)

# ── 3. NULOS ESPERADOS — no son errores ───────────────────────
print("3. Tratando nulos esperados...")

# tip: solo dine_in tiene propina → rellenar 0 para takeaway/delivery
orders['tip'] = orders.apply(
    lambda r: r['tip'] if r['channel'] == 'dine_in' else 0.0, axis=1
)

# delivery_fee: solo delivery → rellenar 0 para el resto
orders['delivery_fee'] = orders.apply(
    lambda r: r['delivery_fee'] if r['channel'] == 'delivery' else 0.0, axis=1
)

# rating: NaN = sin reseña → lo dejamos como NaN (es información válida)
# No tocamos orders['rating'] ni reviews['rating']

# termination_date en staff: NaN = sigue empleado → lo dejamos como NaT

# ── 4. DUPLICADOS ─────────────────────────────────────────────
print("4. Comprobando duplicados...")
for nombre, df, clave in [
    ("orders",    orders,    "order_id"),
    ("items",     items,     None),
    ("customers", customers, "customer_id"),
    ("reviews",   reviews,   "order_id"),
]:
    n_dup = df.duplicated(subset=clave).sum() if clave else df.duplicated().sum()
    if n_dup > 0:
        print(f"   {nombre}: {n_dup} duplicados → eliminando")
        if clave:
            df.drop_duplicates(subset=clave, keep='first', inplace=True)
        else:
            df.drop_duplicates(inplace=True)
    else:
        print(f"   {nombre}: sin duplicados")

# ── 5. COLUMNA AUXILIAR ELIMINADA ─────────────────────────────
# Quitamos la columna temporal de validación si existe
if 'gross_profit_calc' in orders.columns:
    orders.drop(columns=['gross_profit_calc'], inplace=True)

# ── 6. CATEGORÍAS — asegurar valores válidos ──────────────────
print("5. Validando categorías...")

canales_validos   = {'dine_in', 'takeaway', 'delivery'}
segmentos_validos = {'regular', 'occasional', 'one_time'}
categorias_validas = {'nigiri', 'roll', 'sashimi', 'omakase', 'side', 'drink', 'dessert'}

err_canal    = ~orders['channel'].isin(canales_validos)
err_segmento = ~orders['customer_segment'].isin(segmentos_validos)
err_cat      = ~items['category'].isin(categorias_validas)

print(f"  Canales inválidos en orders: {err_canal.sum()} {'' if err_canal.sum() == 0 else ''}")
print(f"  Segmentos inválidos en orders: {err_segmento.sum()} {'' if err_segmento.sum() == 0 else ''}")
print(f"  Categorías inválidas en items: {err_cat.sum()} {'' if err_cat.sum() == 0 else ''}")

# ── 7. RATINGS FUERA DE RANGO ─────────────────────────────────
print("6. Validando ratings (1-5)...")
for nombre, df in [("orders", orders), ("reviews", reviews)]:
    fuera_rango = df['rating'].dropna()
    fuera_rango = fuera_rango[(fuera_rango < 1) | (fuera_rango > 5)]
    print(f"  {nombre}: {len(fuera_rango)} ratings fuera de rango (1-5) {'' if len(fuera_rango) == 0 else ''}")

# ── 8. GUARDAR DATOS LIMPIOS ──────────────────────────────────
print("\nGuardando datos limpios en data/clean/...")
import os
os.makedirs("data/clean", exist_ok=True)

orders.to_csv("data/clean/orders.csv",       index=False)
items.to_csv("data/clean/items.csv",          index=False)
pnl.to_csv("data/clean/pnl.csv",             index=False)
customers.to_csv("data/clean/customers.csv", index=False)
reviews.to_csv("data/clean/reviews.csv",     index=False)
staff.to_csv("data/clean/staff.csv",         index=False)

# ── 9. RESUMEN FINAL ──────────────────────────────────────────
print("\n" + "=" * 60)
print("RESUMEN DATOS LIMPIOS")
print("=" * 60)
archivos_limpios = {
    "orders": orders, "items": items, "pnl": pnl,
    "customers": customers, "reviews": reviews, "staff": staff
}
for nombre, df in archivos_limpios.items():
    print(f"  {nombre}: {len(df):,} filas — {df.isnull().sum().sum()} nulos restantes")

print("\n Datos limpios guardados en data/clean/")
print("   Puedes continuar con el Día 3: cálculo de métricas.\n")