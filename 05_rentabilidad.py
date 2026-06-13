import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

items  = pd.read_csv("data/clean/items.csv",  parse_dates=["date"])
orders = pd.read_csv("data/clean/orders.csv", parse_dates=["date"])

COLOR_PRIMARY   = "#E85D24"
COLOR_SECONDARY = "#1D9E75"
COLOR_NEUTRAL   = "#888780"
COLOR_WARNING   = "#BA7517"

# ── Métricas por item ──────────────────────────────────────────
item_stats = (
    items.groupby(["item", "category"]).agg(
        unidades  = ("item",         "count"),
        ingresos  = ("unit_price",   "sum"),
        coste     = ("cogs",         "sum"),
        beneficio = ("gross_profit", "sum"),
    )
    .assign(
        margen_pct       = lambda x: (x["beneficio"] / x["ingresos"] * 100).round(1),
        ingreso_por_unit = lambda x: (x["ingresos"]  / x["unidades"]).round(2),
        coste_por_unit   = lambda x: (x["coste"]     / x["unidades"]).round(2),
        benef_por_unit   = lambda x: (x["beneficio"] / x["unidades"]).round(2),
    )
    .reset_index()
)

med_unidades = item_stats["unidades"].median()
med_margen   = item_stats["margen_pct"].median()

def cuadrante(row):
    alta_venta  = row["unidades"]  >= med_unidades
    alto_margen = row["margen_pct"] >= med_margen
    if alta_venta  and alto_margen: return "Estrella"
    if alta_venta  and not alto_margen: return "Vaca"
    if not alta_venta and alto_margen:  return "Interrogante"
    return "Perro"

item_stats["cuadrante"] = item_stats.apply(cuadrante, axis=1)

colores_cuad = {
    "Estrella":     COLOR_SECONDARY,
    "Vaca":         COLOR_PRIMARY,
    "Interrogante": COLOR_WARNING,
    "Perro":        COLOR_NEUTRAL,
}
descrip_cuad = {
    "Estrella":     "Alto volumen + alto margen → potenciar",
    "Vaca":         "Alto volumen + bajo margen → revisar precio o coste",
    "Interrogante": "Bajo volumen + alto margen → promocionar",
    "Perro":        "Bajo volumen + bajo margen → considerar retirar",
}

# ─────────────────────────────────────────────────────────────
# GRÁFICO 1: Scatter cuadrante con tamaño = beneficio total
# ─────────────────────────────────────────────────────────────
fig1 = px.scatter(
    item_stats,
    x="unidades", y="margen_pct",
    color="cuadrante",
    color_discrete_map=colores_cuad,
    size="beneficio",
    size_max=50,
    text="item",
    hover_data={
        "category":       True,
        "ingresos":       ":,.0f",
        "beneficio":      ":,.0f",
        "margen_pct":     ":.1f",
        "benef_por_unit": ":.2f",
        "unidades":       True,
        "cuadrante":      True,
    },
    title="Rentabilidad vs volumen — cuadrante estratégico",
    labels={
        "unidades":   "Unidades vendidas (10 años)",
        "margen_pct": "Margen bruto (%)",
        "cuadrante":  "Cuadrante",
    }
)
fig1.add_hline(
    y=med_margen, line_dash="dash",
    line_color=COLOR_NEUTRAL, opacity=0.4,
    annotation_text=f"Mediana margen: {med_margen:.0f}%",
    annotation_position="bottom right", annotation_font_size=10
)
fig1.add_vline(
    x=med_unidades, line_dash="dash",
    line_color=COLOR_NEUTRAL, opacity=0.4,
    annotation_text=f"Mediana volumen: {med_unidades:,.0f} uds",
    annotation_position="top left", annotation_font_size=10
)
fig1.update_traces(textposition="top center", textfont_size=9)
fig1.update_layout(
    template="plotly_white", height=560,
    legend=dict(orientation="h", y=-0.15)
)
fig1.write_html("output/r1_cuadrante_estrategico.html")
print(" r1_cuadrante_estrategico.html")

# ─────────────────────────────────────────────────────────────
# GRÁFICO 2: Barras — beneficio por unidad vs ingreso por unidad
# ─────────────────────────────────────────────────────────────
item_sorted = item_stats.sort_values("benef_por_unit", ascending=True)

fig2 = go.Figure()
fig2.add_trace(go.Bar(
    y=item_sorted["item"],
    x=item_sorted["ingreso_por_unit"],
    name="Ingreso por unidad",
    orientation="h",
    marker_color=COLOR_NEUTRAL,
    opacity=0.5,
))
fig2.add_trace(go.Bar(
    y=item_sorted["item"],
    x=item_sorted["benef_por_unit"],
    name="Beneficio por unidad",
    orientation="h",
    marker_color=COLOR_SECONDARY,
))
fig2.update_layout(
    barmode="overlay",
    title="Ingreso vs beneficio por unidad vendida",
    xaxis_title="USD por unidad",
    template="plotly_white",
    height=480,
    legend=dict(orientation="h", y=-0.12)
)
fig2.write_html("output/r2_beneficio_por_unidad.html")
print(" r2_beneficio_por_unidad.html")

# ─────────────────────────────────────────────────────────────
# GRÁFICO 3: Rentabilidad por categoría
# ─────────────────────────────────────────────────────────────
cat_stats = (
    items.groupby("category").agg(
        unidades  = ("item",         "count"),
        ingresos  = ("unit_price",   "sum"),
        beneficio = ("gross_profit", "sum"),
    )
    .assign(margen_pct=lambda x: (x["beneficio"] / x["ingresos"] * 100).round(1))
    .sort_values("margen_pct", ascending=False)
    .reset_index()
)

fig3 = make_subplots(
    rows=1, cols=2,
    subplot_titles=("Margen bruto por categoría (%)", "Ingresos totales por categoría")
)
fig3.add_trace(go.Bar(
    x=cat_stats["category"],
    y=cat_stats["margen_pct"],
    marker_color=COLOR_SECONDARY,
    text=cat_stats["margen_pct"].apply(lambda x: f"{x}%"),
    textposition="outside",
    showlegend=False,
), row=1, col=1)
fig3.add_trace(go.Bar(
    x=cat_stats["category"],
    y=cat_stats["ingresos"],
    marker_color=COLOR_PRIMARY,
    text=cat_stats["ingresos"].apply(lambda x: f"${x/1e3:.0f}K"),
    textposition="outside",
    showlegend=False,
), row=1, col=2)
fig3.update_layout(
    title="Análisis por categoría de producto",
    template="plotly_white",
    height=420,
)
fig3.write_html("output/r3_categorias.html")
print(" r3_categorias.html")

# ─────────────────────────────────────────────────────────────
# GRÁFICO 4: Evolución del margen por categoría (anual)
# ─────────────────────────────────────────────────────────────
items["year"] = items["date"].dt.year
margen_anual = (
    items.groupby(["year", "category"]).agg(
        ingresos  = ("unit_price",   "sum"),
        beneficio = ("gross_profit", "sum"),
    )
    .assign(margen_pct=lambda x: (x["beneficio"] / x["ingresos"] * 100).round(1))
    .reset_index()
)

fig4 = px.line(
    margen_anual,
    x="year", y="margen_pct",
    color="category",
    markers=True,
    title="Evolución del margen bruto por categoría (2015-2024)",
    labels={"margen_pct": "Margen bruto (%)", "year": "Año", "category": "Categoría"},
)
fig4.update_layout(
    template="plotly_white",
    hovermode="x unified",
    legend=dict(orientation="h", y=-0.2)
)
fig4.write_html("output/r4_margen_evolucion.html")
print(" r4_margen_evolucion.html")

# ─────────────────────────────────────────────────────────────
# RESUMEN EN CONSOLA
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("RESUMEN DE CUADRANTES")
print("=" * 60)
for cuad, desc in descrip_cuad.items():
    items_cuad = item_stats[item_stats["cuadrante"] == cuad]["item"].tolist()
    print(f"\n{cuad} — {desc}")
    for i in items_cuad:
        row = item_stats[item_stats["item"] == i].iloc[0]
        print(f"  · {i:<30} margen: {row['margen_pct']}%   beneficio/ud: ${row['benef_por_unit']}")

print("\n" + "=" * 60)
print("ALERTAS AUTOMÁTICAS")
print("=" * 60)
vacas = item_stats[item_stats["cuadrante"] == "Vaca"]
if len(vacas) > 0:
    print(f"\n  Platos con alto volumen pero bajo margen (revisar precio):")
    for _, r in vacas.iterrows():
        print(f"   · {r['item']:<30} {r['unidades']:,} uds · {r['margen_pct']}% margen")

perros = item_stats[item_stats["cuadrante"] == "Perro"]
if len(perros) > 0:
    print(f"\n  Platos con bajo volumen y bajo margen:")
    for _, r in perros.iterrows():
        print(f"   · {r['item']:<30} {r['unidades']:,} uds · {r['margen_pct']}% margen")

print("\n Análisis de rentabilidad completado. 4 gráficos en output/\n")