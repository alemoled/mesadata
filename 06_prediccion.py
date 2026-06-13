import pandas as pd
import numpy as np
from prophet import Prophet
import plotly.graph_objects as go
import os
import warnings
warnings.filterwarnings("ignore")

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# ══════════════════════════════════════════════════════════════
# CONFIGURACIÓN — cambiar estas fechas para predecir otro periodo
# ══════════════════════════════════════════════════════════════
FECHA_INICIO = "2025-02-01"
FECHA_FIN    = "2025-02-28"

# ── Carga de datos ─────────────────────────────────────────────
print("Cargando datos...")
items       = pd.read_csv("data/clean/items.csv",    parse_dates=["date"])
ingredients = pd.read_csv("data/clean/sushi_ingredients.csv")

# ── Paso 1: unidades vendidas por item y día ───────────────────
# Contamos cuántas veces aparece cada item en cada fecha
daily = (
    items.groupby(["date", "item"])
    .size()
    .reset_index(name="units")
)

items_unicos = sorted(daily["item"].unique())
print(f"Items a predecir: {len(items_unicos)}")
print(f"Periodo objetivo: {FECHA_INICIO} → {FECHA_FIN}\n")

# ── Paso 2: entrenar Prophet por item y predecir ───────────────
predicciones = {}

for item_name in items_unicos:
    # Filtrar datos de este item
    df_item = daily[daily["item"] == item_name][["date", "units"]].copy()
    df_item.columns = ["ds", "y"]

    # Rellenar días sin ventas con 0
    # (si un martes no se vendió ningún California Roll, es 0)
    rango_completo = pd.date_range(df_item["ds"].min(), df_item["ds"].max(), freq="D")
    df_item = (
        df_item.set_index("ds")
        .reindex(rango_completo, fill_value=0)
        .reset_index()
        .rename(columns={"index": "ds"})
    )

    # Entrenar modelo Prophet
    modelo = Prophet(
        yearly_seasonality  = True,   # captura patrones anuales (verano vs invierno)
        weekly_seasonality  = True,   # captura patrones semanales (lunes vs sábado)
        daily_seasonality   = False,  # no tenemos datos por hora, no aplica
        changepoint_prior_scale = 0.05,  # controla cuánto puede cambiar la tendencia
        seasonality_prior_scale = 10,    # cuánto peso damos a la estacionalidad
        interval_width      = 0.80,  # intervalo de confianza del 80%
    )
    modelo.fit(df_item)

    # Crear fechas futuras a predecir
    futuro = pd.DataFrame({
        "ds": pd.date_range(FECHA_INICIO, FECHA_FIN, freq="D")
    })

    # Generar predicción
    forecast = modelo.predict(futuro)

    # yhat puede ser negativo en días de muy baja demanda → clipeamos a 0
    forecast["yhat"]       = forecast["yhat"].clip(lower=0).round(0).astype(int)
    forecast["yhat_lower"] = forecast["yhat_lower"].clip(lower=0).round(0).astype(int)
    forecast["yhat_upper"] = forecast["yhat_upper"].clip(lower=0).round(0).astype(int)

    predicciones[item_name] = forecast[["ds","yhat","yhat_lower","yhat_upper"]].copy()

print("Modelos entrenados correctamente.\n")

# ── Paso 3: unidades totales previstas por item en el periodo ──
unidades_totales = {
    item: int(pred["yhat"].sum())
    for item, pred in predicciones.items()
}

print("=" * 55)
print("UNIDADES PREVISTAS POR ITEM EN EL PERIODO")
print("=" * 55)
for item, units in sorted(unidades_totales.items(), key=lambda x: -x[1]):
    print(f"  {item:<35} {units:>6} uds")

# ── Paso 4: convertir ingredientes a formato largo ─────────────
MAX_ING = 5

# Limpiar nombres de columna por si tienen espacios
ingredients.columns = ingredients.columns.str.strip()

registros_ing = []
for _, fila in ingredients.iterrows():
    for i in range(1, MAX_ING + 1):
        ing_col = f"ingredient_{i}"
        qty_col = f"ingredient_qty_{i}"

        if ing_col not in fila.index or qty_col not in fila.index:
            continue

        ing = fila[ing_col]
        qty = fila[qty_col]

        # Descartar nulos, cadenas vacías y el texto "nan"
        ing_valido = pd.notna(ing) and str(ing).strip() not in ("", "nan")
        qty_valido = pd.notna(qty) and str(qty).strip() not in ("", "nan")

        if ing_valido and qty_valido:
            try:
                registros_ing.append({
                    "item":             str(fila["item"]).strip(),
                    "ingredient":       str(ing).strip(),
                    "gramos_por_unidad": float(qty)
                })
            except ValueError:
                print(f"   Cantidad no numérica ignorada: item={fila['item']} ing={ing} qty={qty}")

# Verificar que se cargaron ingredientes
if not registros_ing:
    print(" No se encontraron ingredientes en el CSV. Verifica data/clean/sushi_ingredients.csv")
    print(f"  Columnas detectadas: {list(ingredients.columns)}")
    print(f"  Primera fila:\n{ingredients.head(1).to_string()}")
    exit()

ing_largo = pd.DataFrame(registros_ing)
print(f"Ingredientes cargados: {len(ing_largo)} combinaciones item-ingrediente")
print(f"Items con ingredientes: {ing_largo['item'].nunique()}")

# ── Paso 5: cruzar predicción con ingredientes ─────────────────
resultados = []
for item_name, unidades in unidades_totales.items():
    ing_item = ing_largo[ing_largo["item"] == item_name]
    if ing_item.empty:
        continue
    for _, ing_fila in ing_item.iterrows():
        resultados.append({
            "item":             item_name,
            "ingrediente":      ing_fila["ingredient"],
            "unidades_previstas": unidades,
            "gramos_por_unidad":  ing_fila["gramos_por_unidad"],
            "gramos_totales":     round(unidades * ing_fila["gramos_por_unidad"], 0)
        })

resultados_df = pd.DataFrame(resultados)

# ── Paso 6: lista de pedido agregada por ingrediente ──────────
pedido = (
    resultados_df.groupby("ingrediente")
    .agg(
        gramos_totales = ("gramos_totales", "sum"),
        usado_en       = ("item", lambda x: ", ".join(sorted(x.unique())))
    )
    .assign(kg_totales=lambda x: (x["gramos_totales"] / 1000).round(2))
    .sort_values("gramos_totales", ascending=False)
    .reset_index()
)

print("\n" + "=" * 55)
print(f"LISTA DE PEDIDO DE INGREDIENTES")
print(f"Periodo: {FECHA_INICIO} → {FECHA_FIN}")
print("=" * 55)
for _, r in pedido.iterrows():
    print(f"  {r['ingrediente']:<25} {r['kg_totales']:>7.2f} kg   ({r['gramos_totales']:,.0f} g)")
    print(f"    → usado en: {r['usado_en']}")

# ── Paso 7: guardar resultados ─────────────────────────────────
os.makedirs("output", exist_ok=True)

pedido.to_csv("output/pedido_ingredientes.csv", index=False)
resultados_df.to_csv("output/detalle_prediccion.csv", index=False)

# ── Paso 8: gráfico de predicción para los 3 items más vendidos
print("\nGenerando gráficos de predicción...")

top3 = sorted(unidades_totales.items(), key=lambda x: -x[1])[:3]

for item_name, _ in top3:
    hist = daily[daily["item"] == item_name].copy()
    hist.columns = ["ds", "item", "y"]
    pred = predicciones[item_name]

    fig = go.Figure()

    # Histórico — últimos 90 días para no saturar el gráfico
    hist_reciente = hist[hist["ds"] >= hist["ds"].max() - pd.Timedelta(days=90)]
    fig.add_trace(go.Scatter(
        x=hist_reciente["ds"], y=hist_reciente["y"],
        mode="lines", name="Histórico",
        line=dict(color="#888780", width=1.5)
    ))

    # Predicción
    fig.add_trace(go.Scatter(
        x=pred["ds"], y=pred["yhat"],
        mode="lines+markers", name="Predicción",
        line=dict(color="#E85D24", width=2.5)
    ))

    # Intervalo de confianza
    fig.add_trace(go.Scatter(
        x=pd.concat([pred["ds"], pred["ds"][::-1]]),
        y=pd.concat([pred["yhat_upper"], pred["yhat_lower"][::-1]]),
        fill="toself",
        fillcolor="rgba(232,93,36,0.12)",
        line=dict(color="rgba(0,0,0,0)"),
        name="Intervalo 80%",
        showlegend=True
    ))

    fig.update_layout(
        title=f"Predicción de demanda — {item_name}",
        xaxis_title="Fecha",
        yaxis_title="Unidades por día",
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", y=-0.15)
    )

    nombre_archivo = item_name.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "")
    fig.write_html(f"output/pred_{nombre_archivo}.html")
    print(f"   pred_{nombre_archivo}.html")

print("\n Predicción completada.")
print(f"   Revisa output/pedido_ingredientes.csv para ver la lista de pedido completa.\n")