import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

orders = pd.read_csv("data/clean/orders.csv", parse_dates=["date"])
items  = pd.read_csv("data/clean/items.csv",  parse_dates=["date"])
pnl    = pd.read_csv("data/clean/pnl.csv",    parse_dates=["date"])

# ── Paleta coherente ───────────────────────────────────────────
COLOR_PRIMARY   = "#E85D24"
COLOR_SECONDARY = "#1D9E75"
COLOR_NEUTRAL   = "#888780"
COLOR_WARNING   = "#BA7517"

# ─────────────────────────────────────────────────────────────
# GRÁFICO 1: Evolución mensual de ingresos
# ─────────────────────────────────────────────────────────────
pnl["month"] = pnl["date"].dt.to_period("M").dt.to_timestamp()

mensual = pnl.groupby("month").agg(
    ingresos           = ("gross_revenue",    "sum"),
    beneficio_bruto    = ("gross_profit",     "sum"),
    beneficio_operativo= ("operating_profit", "sum"),
).reset_index()

fig1 = go.Figure()
fig1.add_trace(go.Scatter(
    x=mensual["month"], y=mensual["ingresos"],
    name="Ingresos", line=dict(color=COLOR_PRIMARY, width=2), fill="tozeroy",
    fillcolor="rgba(232,93,36,0.08)"
))
fig1.add_trace(go.Scatter(
    x=mensual["month"], y=mensual["beneficio_operativo"],
    name="Beneficio operativo", line=dict(color=COLOR_SECONDARY, width=2)
))
fig1.add_vrect(
    x0="2020-03-01", x1="2021-06-01",
    fillcolor="rgba(186,117,23,0.12)", line_width=0,
    annotation_text="COVID-19", annotation_position="top left",
    annotation_font_size=11, annotation_font_color=COLOR_WARNING
)
fig1.update_layout(
    title="Evolución mensual de ingresos y beneficio operativo (2015-2024)",
    xaxis_title="Fecha", yaxis_title="USD",
    hovermode="x unified", template="plotly_white",
    legend=dict(orientation="h", y=-0.15)
)
fig1.write_html("output/g1_evolucion_mensual.html")
print(" g1_evolucion_mensual.html")

# ─────────────────────────────────────────────────────────────
# GRÁFICO 2: Heatmap pedidos por día de la semana y mes
# ─────────────────────────────────────────────────────────────
orden_dias = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
nombres_dias = {"Mon":"Lunes","Tue":"Martes","Wed":"Miércoles",
                "Thu":"Jueves","Fri":"Viernes","Sat":"Sábado","Sun":"Domingo"}

orders["mes"] = orders["date"].dt.month
orders["dia"] = pd.Categorical(orders["day_of_week"], categories=orden_dias, ordered=True)

heatmap_data = (
    orders.groupby(["dia", "mes"])["order_id"]
    .count()
    .reset_index()
    .rename(columns={"order_id": "pedidos"})
)
heatmap_pivot = heatmap_data.pivot(index="dia", columns="mes", values="pedidos").fillna(0)
heatmap_pivot.index = [nombres_dias[d] for d in heatmap_pivot.index]

meses = ["Ene","Feb","Mar","Abr","May","Jun","Jul","Ago","Sep","Oct","Nov","Dic"]

fig2 = go.Figure(go.Heatmap(
    z=heatmap_pivot.values,
    x=meses,
    y=heatmap_pivot.index.tolist(),
    colorscale=[[0,"#f9f5f2"],[1,COLOR_PRIMARY]],
    hoverongaps=False,
    hovertemplate="<b>%{y}</b> en %{x}<br>Pedidos: %{z}<extra></extra>"
))
fig2.update_layout(
    title="Mapa de calor: pedidos por día y mes",
    template="plotly_white",
    yaxis=dict(autorange="reversed")
)
fig2.write_html("output/g2_heatmap_dias.html")
print(" g2_heatmap_dias.html")

# ─────────────────────────────────────────────────────────────
# GRÁFICO 3: Ingresos y pedidos por canal
# ─────────────────────────────────────────────────────────────
canal = orders.groupby("channel").agg(
    pedidos  = ("order_id", "count"),
    ingresos = ("revenue",  "sum"),
    rating   = ("rating",   "mean"),
).reset_index()

nombres_canal = {"dine_in":"Sala","takeaway":"Para llevar","delivery":"Delivery"}
canal["canal_label"] = canal["channel"].map(nombres_canal)

fig3 = make_subplots(
    rows=1, cols=2,
    subplot_titles=("Pedidos por canal", "Ingresos por canal")
)
colores_canal = [COLOR_PRIMARY, COLOR_SECONDARY, COLOR_NEUTRAL]

fig3.add_trace(go.Bar(
    x=canal["canal_label"], y=canal["pedidos"],
    marker_color=colores_canal, showlegend=False,
    text=canal["pedidos"].apply(lambda x: f"{x:,}"),
    textposition="outside"
), row=1, col=1)

fig3.add_trace(go.Bar(
    x=canal["canal_label"], y=canal["ingresos"],
    marker_color=colores_canal, showlegend=False,
    text=canal["ingresos"].apply(lambda x: f"${x/1e6:.2f}M"),
    textposition="outside"
), row=1, col=2)

fig3.update_layout(
    title="Distribución de pedidos e ingresos por canal",
    template="plotly_white"
)
fig3.write_html("output/g3_canales.html")
print(" g3_canales.html")

# ─────────────────────────────────────────────────────────────
# GRÁFICO 4: Top items por ingresos con margen destacado
# ─────────────────────────────────────────────────────────────
top_items = (
    items.groupby("item").agg(
        unidades  = ("item",         "count"),
        ingresos  = ("unit_price",   "sum"),
        beneficio = ("gross_profit", "sum"),
    )
    .assign(margen_pct=lambda x: (x["beneficio"] / x["ingresos"] * 100).round(1))
    .sort_values("ingresos", ascending=False)
    .head(10)
    .reset_index()
)

fig4 = go.Figure()
fig4.add_trace(go.Bar(
    y=top_items["item"],
    x=top_items["ingresos"],
    orientation="h",
    marker=dict(
        color=top_items["margen_pct"],
        colorscale=[[0, "#f0997b"], [1, COLOR_SECONDARY]],
        colorbar=dict(title="Margen %", x=1.02)
    ),
    text=top_items.apply(lambda r: f"${r['ingresos']:,.0f} · {r['margen_pct']}%", axis=1),
    textposition="outside",
    hovertemplate="<b>%{y}</b><br>Ingresos: $%{x:,.0f}<br>Margen: %{marker.color:.1f}%<extra></extra>"
))
fig4.update_layout(
    title="Top 10 platos por ingresos (color = margen bruto)",
    xaxis_title="Ingresos USD",
    template="plotly_white",
    height=420,
    yaxis=dict(autorange="reversed")
)
fig4.write_html("output/g4_top_items.html")
print(" g4_top_items.html")

# ─────────────────────────────────────────────────────────────
# GRÁFICO 5: Evolución anual por segmento de cliente
# ─────────────────────────────────────────────────────────────
anual_seg = (
    orders.assign(year=orders["date"].dt.year)
    .groupby(["year","customer_segment"])["revenue"]
    .sum()
    .reset_index()
)
colores_seg = {"regular": COLOR_PRIMARY, "occasional": COLOR_SECONDARY, "one_time": COLOR_NEUTRAL}
nombres_seg = {"regular":"Regulares","occasional":"Ocasionales","one_time":"Primera vez"}

fig5 = px.line(
    anual_seg,
    x="year", y="revenue",
    color="customer_segment",
    color_discrete_map=colores_seg,
    labels={"revenue":"Ingresos USD","year":"Año","customer_segment":"Segmento"},
    title="Evolución anual de ingresos por segmento de cliente",
    markers=True
)
fig5.for_each_trace(lambda t: t.update(name=nombres_seg.get(t.name, t.name)))
fig5.add_vrect(
    x0=2019.9, x1=2021.1,
    fillcolor="rgba(186,117,23,0.12)", line_width=0,
    annotation_text="COVID-19", annotation_position="top left",
    annotation_font_size=11
)
fig5.update_layout(template="plotly_white", hovermode="x unified")
fig5.write_html("output/g5_segmentos_anual.html")
print(" g5_segmentos_anual.html")

# ─────────────────────────────────────────────────────────────
# GRÁFICO 6: Scatter volumen vs margen por item (cuadrante)
# ─────────────────────────────────────────────────────────────
todos_items = (
    items.groupby("item").agg(
        unidades  = ("item",         "count"),
        ingresos  = ("unit_price",   "sum"),
        beneficio = ("gross_profit", "sum"),
    )
    .assign(margen_pct=lambda x: (x["beneficio"] / x["ingresos"] * 100).round(1))
    .reset_index()
)

med_unidades = todos_items["unidades"].median()
med_margen   = todos_items["margen_pct"].median()

def cuadrante(row):
    if row["unidades"] >= med_unidades and row["margen_pct"] >= med_margen:
        return "Estrella"
    elif row["unidades"] >= med_unidades and row["margen_pct"] < med_margen:
        return "Vaca"
    elif row["unidades"] < med_unidades and row["margen_pct"] >= med_margen:
        return "Interrogante"
    else:
        return "Perro"

todos_items["cuadrante"] = todos_items.apply(cuadrante, axis=1)

colores_cuad = {
    "Estrella":     COLOR_SECONDARY,
    "Vaca":         COLOR_PRIMARY,
    "Interrogante": COLOR_WARNING,
    "Perro":        COLOR_NEUTRAL
}

fig6 = px.scatter(
    todos_items,
    x="unidades", y="margen_pct",
    color="cuadrante",
    color_discrete_map=colores_cuad,
    text="item",
    size="ingresos",
    size_max=40,
    title="Rentabilidad vs volumen por plato",
    labels={"unidades":"Unidades vendidas","margen_pct":"Margen bruto (%)","cuadrante":"Cuadrante"}
)
fig6.add_hline(y=med_margen,   line_dash="dash", line_color=COLOR_NEUTRAL, opacity=0.5)
fig6.add_vline(x=med_unidades, line_dash="dash", line_color=COLOR_NEUTRAL, opacity=0.5)
fig6.update_traces(textposition="top center", textfont_size=10)
fig6.update_layout(template="plotly_white", height=520)
fig6.write_html("output/g6_cuadrante.html")
print(" g6_cuadrante.html")

print("\n 6 gráficos generados en la carpeta output/")