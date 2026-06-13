import pandas as pd
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# ── Carga de datos limpios ─────────────────────────────────────
orders    = pd.read_csv("data/clean/orders.csv",    parse_dates=["date"])
items     = pd.read_csv("data/clean/items.csv",     parse_dates=["date"])
pnl       = pd.read_csv("data/clean/pnl.csv",       parse_dates=["date"])
customers = pd.read_csv("data/clean/customers.csv", parse_dates=["joined_date"])
reviews   = pd.read_csv("data/clean/reviews.csv",   parse_dates=["date"])

print("=" * 60)
print("KPIs GENERALES DEL NEGOCIO")
print("=" * 60)

total_revenue        = orders["revenue"].sum()
total_collected      = orders["total_collected"].sum()
total_gross_profit   = orders["gross_profit"].sum()
total_orders         = len(orders)
avg_ticket           = orders["revenue"].mean()
gp_margin            = total_gross_profit / total_revenue * 100
total_op_profit      = pnl["operating_profit"].sum()
op_margin            = total_op_profit / pnl["gross_revenue"].sum() * 100
avg_rating           = reviews["rating"].mean()
pct_con_rating       = len(reviews) / total_orders * 100
anos_operando        = (orders["date"].max() - orders["date"].min()).days / 365

print(f"\n  Periodo analizado:        {orders['date'].min().date()} → {orders['date'].max().date()} ({anos_operando:.1f} años)")
print(f"  Total pedidos:            {total_orders:,}")
print(f"  Ingresos totales:         ${total_revenue:,.0f}")
print(f"  Total cobrado (neto):     ${total_collected:,.0f}")
print(f"  Beneficio bruto:          ${total_gross_profit:,.0f}  ({gp_margin:.1f}% margen)")
print(f"  Beneficio operativo:      ${total_op_profit:,.0f}  ({op_margin:.1f}% margen)")
print(f"  Ticket medio:             ${avg_ticket:.2f}")
print(f"  Rating medio:             {avg_rating:.2f} / 5 ({pct_con_rating:.0f}% pedidos con reseña)")

# ── KPIs por canal ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("KPIs POR CANAL")
print("=" * 60)

canal = orders.groupby("channel").agg(
    pedidos       = ("order_id",    "count"),
    ingresos      = ("revenue",     "sum"),
    ticket_medio  = ("revenue",     "mean"),
    margen_medio  = ("gross_profit","mean"),
    rating_medio  = ("rating",      "mean"),
).round(2)
canal["% pedidos"] = (canal["pedidos"] / total_orders * 100).round(1)
canal["% ingresos"] = (canal["ingresos"] / total_revenue * 100).round(1)
print(canal.to_string())

# ── KPIs por segmento de cliente ───────────────────────────────
print("\n" + "=" * 60)
print("KPIs POR SEGMENTO DE CLIENTE")
print("=" * 60)

segmento = orders.groupby("customer_segment").agg(
    pedidos      = ("order_id", "count"),
    ingresos     = ("revenue",  "sum"),
    ticket_medio = ("revenue",  "mean"),
    propina_media= ("tip",      "mean"),
).round(2)
segmento["% ingresos"] = (segmento["ingresos"] / total_revenue * 100).round(1)
print(segmento.to_string())

# ── Top 10 items por ingresos ──────────────────────────────────
print("\n" + "=" * 60)
print("TOP 10 ITEMS POR INGRESOS")
print("=" * 60)

top_ingresos = (
    items.groupby("item")
    .agg(
        unidades      = ("item",         "count"),
        ingresos      = ("unit_price",   "sum"),
        coste_total   = ("cogs",         "sum"),
        beneficio     = ("gross_profit", "sum"),
    )
    .assign(margen_pct=lambda x: (x["beneficio"] / x["ingresos"] * 100).round(1))
    .sort_values("ingresos", ascending=False)
    .head(10)
    .round(2)
)
print(top_ingresos.to_string())

# ── Top 10 items por volumen ───────────────────────────────────
print("\n" + "=" * 60)
print("TOP 10 ITEMS POR UNIDADES VENDIDAS")
print("=" * 60)

top_volumen = (
    items.groupby("item")
    .agg(
        unidades  = ("item",         "count"),
        ingresos  = ("unit_price",   "sum"),
        beneficio = ("gross_profit", "sum"),
    )
    .assign(margen_pct=lambda x: (x["beneficio"] / x["ingresos"] * 100).round(1))
    .sort_values("unidades", ascending=False)
    .head(10)
    .round(2)
)
print(top_volumen.to_string())

# ── Evolución anual ────────────────────────────────────────────
print("\n" + "=" * 60)
print("EVOLUCIÓN ANUAL DE INGRESOS Y MARGEN")
print("=" * 60)

anual = pnl.groupby("year").agg(
    ingresos          = ("gross_revenue",    "sum"),
    beneficio_bruto   = ("gross_profit",     "sum"),
    beneficio_operativo = ("operating_profit","sum"),
    clientes_totales  = ("covers",           "sum"),
).round(0)
anual["margen_bruto_%"]  = (anual["beneficio_bruto"]     / anual["ingresos"] * 100).round(1)
anual["margen_op_%"]     = (anual["beneficio_operativo"] / anual["ingresos"] * 100).round(1)
print(anual.to_string())

# ── Horas pico ─────────────────────────────────────────────────
print("\n" + "=" * 60)
print("HORAS PICO (pedidos por hora del día)")
print("=" * 60)

orders["hora"] = pd.to_datetime(
    orders["date"].astype(str) + " 12:00"
).dt.hour  

horas_pico = (
    orders.groupby("hour")["order_id"].count()
    if "hour" in orders.columns
    else orders.groupby("day_of_week")["order_id"].count()
)
print("\nPedidos por día de la semana:")
print(orders.groupby("day_of_week")["order_id"].count().to_string())

# ── Días festivos vs normales ──────────────────────────────────
print("\n" + "=" * 60)
print("FESTIVOS VS DÍAS NORMALES")
print("=" * 60)

festivos = orders.groupby("is_holiday").agg(
    pedidos      = ("order_id", "count"),
    ticket_medio = ("revenue",  "mean"),
    ingresos     = ("revenue",  "sum"),
).round(2)
festivos.index = ["Día normal", "Festivo"]
print(festivos.to_string())

print("\n\n Métricas calculadas correctamente.")