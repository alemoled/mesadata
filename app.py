import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from prophet import Prophet
import warnings, os
import pickle
warnings.filterwarnings("ignore")

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# ══════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="MesaData · Sushi Analytics",
    page_icon="🍣", layout="wide",
    initial_sidebar_state="expanded"
)
C1 = "#E85D24"; C2 = "#1D9E75"; C3 = "#888780"; C4 = "#BA7517"
CROLES = [C1, C2, C4, C3, "#7F77DD", "#D4537E"]

st.markdown("""
<style>
[data-testid="stMetricValue"]{font-size:1.6rem;font-weight:600}
[data-testid="stMetricLabel"]{font-size:.8rem;color:#888}
.block-container{padding-top:1.5rem}
</style>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════
@st.cache_data
def load_data():
    orders  = pd.read_csv("data/clean/orders.csv",  parse_dates=["date"])
    items   = pd.read_csv("data/clean/items.csv",   parse_dates=["date"])
    pnl     = pd.read_csv("data/clean/pnl.csv",     parse_dates=["date"])
    reviews = pd.read_csv("data/clean/reviews.csv", parse_dates=["date"])
    ing     = pd.read_csv("data/clean/sushi_ingredients.csv")
    ing.columns = ing.columns.str.strip()
    staff   = pd.read_csv("data/clean/staff.csv",
                          parse_dates=["hire_date","termination_date"])
    # Join items with order-level attributes for cross-filtering
    items_full = items.merge(
        orders[["order_id","channel","customer_segment","is_local","is_holiday"]],
        on="order_id", how="left"
    )
    return orders, items, items_full, pnl, reviews, ing, staff

orders, items, items_full, pnl, reviews, ingredients, staff = load_data()

RUTA_MODELOS = "models/all_models.pkl"

@st.cache_resource(
    show_spinner="Entrenando modelos de predicción... (solo ocurre la primera vez)"
)

@st.cache_resource
def cargar_modelos():
    """Carga los modelos pre-entrenados desde disco. Instantáneo."""
    if not os.path.exists(RUTA_MODELOS):
        return None
    with open(RUTA_MODELOS, "rb") as f:
        return pickle.load(f)

modelos_prophet = cargar_modelos()

if modelos_prophet is None:
    st.error(
        "No se encontraron modelos entrenados. "
        "Ejecuta `py entrenar_modelos.py` antes de lanzar la app."
    )
    st.stop()

def reentrenar_modelos():
    """
    Reentrena todos los modelos con los datos actuales y los guarda en disco.
    Se llama automáticamente cuando se suben datos nuevos.
    """
    import time

    items_raw = pd.read_csv("data/clean/items.csv", parse_dates=["date"])
    pnl_raw   = pd.read_csv("data/clean/pnl.csv",   parse_dates=["date"])

    def fit(ds, y):
        df  = pd.DataFrame({"ds": pd.Series(ds), "y": pd.Series(y)})
        rng = pd.date_range(df["ds"].min(), df["ds"].max(), freq="D")
        df  = (df.set_index("ds")
                 .reindex(rng, fill_value=0)
                 .reset_index()
                 .rename(columns={"index": "ds"}))
        m = Prophet(
            yearly_seasonality=True, weekly_seasonality=True,
            daily_seasonality=False, changepoint_prior_scale=0.05,
            interval_width=0.80
        )
        m.fit(df)
        return m

    daily_items  = items_raw.groupby(["date","item"]).size().reset_index(name="units")
    items_unicos = sorted(daily_items["item"].unique())
    total        = len(items_unicos) + 2

    modelos = {
        "__revenue__": fit(pnl_raw["date"], pnl_raw["gross_revenue"]),
        "__covers__":  fit(pnl_raw["date"], pnl_raw["covers"]),
    }
    for idx, item_name in enumerate(items_unicos):
        df_it = daily_items[daily_items["item"]==item_name][["date","units"]].copy()
        df_it.columns = ["ds","y"]
        modelos[item_name] = fit(df_it["ds"], df_it["y"])

    with open(RUTA_MODELOS, "wb") as f:
        pickle.dump(modelos, f)

    cargar_modelos.clear()
    return len(modelos)

# ══════════════════════════════════════════════════════════════
# SESSION STATE
# ══════════════════════════════════════════════════════════════
if "plan_data" not in st.session_state:
    st.session_state["plan_data"] = None

# ══════════════════════════════════════════════════════════════
# FUNCIONES DE VALIDACIÓN Y CARGA DE DATOS DIARIOS
# ══════════════════════════════════════════════════════════════

ESQUEMAS = {
    "orders": {
        "obligatorias": ["order_id","date","customer_id","channel",
                         "revenue","cogs","gross_profit","total_collected"],
        "fechas":       ["date"],
        "booleanos":    ["is_weekend","is_holiday","is_local"],
        "clave_dup":    "order_id",
    },
    "items": {
        "obligatorias": ["order_id","date","item","category",
                         "unit_price","cogs","gross_profit"],
        "fechas":       ["date"],
        "booleanos":    [],
        "clave_dup":    None,
    },
    "pnl": {
        "obligatorias": ["date","covers","gross_revenue","cogs",
                         "gross_profit","labour_cost","fixed_ops_cost","operating_profit"],
        "fechas":       ["date"],
        "booleanos":    ["is_weekend","is_holiday"],
        "clave_dup":    "date",
    },
    "reviews": {
        "obligatorias": ["order_id","date","rating","channel"],
        "fechas":       ["date"],
        "booleanos":    [],
        "clave_dup":    "order_id",
    },
}

def procesar_csv(archivo, tipo):
    """
    Valida, limpia y añade el CSV subido al archivo clean correspondiente.
    Devuelve (ok, mensaje, filas_añadidas).
    """
    esquema    = ESQUEMAS[tipo]
    ruta_clean = f"data/clean/{tipo}.csv"

    # 1 — Leer el archivo subido
    try:
        df_nuevo = pd.read_csv(archivo)
    except Exception as e:
        return False, f"No se pudo leer el archivo: {e}", 0

    # 2 — Verificar columnas obligatorias
    faltantes = [c for c in esquema["obligatorias"] if c not in df_nuevo.columns]
    if faltantes:
        return False, f"Columnas obligatorias que faltan: {', '.join(faltantes)}", 0

    # 3 — Convertir fechas
    for col in esquema["fechas"]:
        if col in df_nuevo.columns:
            df_nuevo[col] = pd.to_datetime(df_nuevo[col], errors="coerce")
            nulos_fecha = df_nuevo[col].isna().sum()
            if nulos_fecha > 0:
                return False, f"Hay {nulos_fecha} fechas inválidas en la columna '{col}'", 0

    # 4 — Convertir booleanos
    for col in esquema["booleanos"]:
        if col in df_nuevo.columns:
            df_nuevo[col] = df_nuevo[col].astype(bool)

    # 5 — Validaciones de valores para orders
    if tipo == "orders":
        neg_rev = (df_nuevo["revenue"] < 0).sum()
        if neg_rev > 0:
            return False, f"Hay {neg_rev} filas con revenue negativo", 0
        if "rating" in df_nuevo.columns:
            ratings_mal = df_nuevo["rating"].dropna()
            ratings_mal = ratings_mal[(ratings_mal < 1) | (ratings_mal > 5)]
            if len(ratings_mal) > 0:
                return False, f"Hay {len(ratings_mal)} ratings fuera del rango 1-5", 0

    # 6 — Cargar datos existentes y eliminar duplicados
    try:
        df_existente = pd.read_csv(ruta_clean, parse_dates=esquema["fechas"])
    except FileNotFoundError:
        df_existente = pd.DataFrame(columns=df_nuevo.columns)

    if esquema["clave_dup"]:
        ids_existentes = set(df_existente[esquema["clave_dup"]].astype(str))
        ids_nuevos     = df_nuevo[esquema["clave_dup"]].astype(str)
        duplicados     = ids_nuevos.isin(ids_existentes).sum()
        df_nuevo       = df_nuevo[~ids_nuevos.isin(ids_existentes)]
        if len(df_nuevo) == 0:
            return False, f"Todos los registros ya existen en la base de datos ({duplicados} duplicados detectados)", 0
    else:
        duplicados = 0

    # 7 — Añadir al archivo clean y guardar
    df_final = pd.concat([df_existente, df_nuevo], ignore_index=True)
    df_final.to_csv(ruta_clean, index=False)

    msg = f"{len(df_nuevo):,} registros añadidos correctamente"
    if duplicados > 0:
        msg += f" ({duplicados} duplicados ignorados)"
    return True, msg, len(df_nuevo)

# ══════════════════════════════════════════════════════════════
# SIDEBAR — NAVEGACIÓN + FILTROS CONTEXTUALES
# ══════════════════════════════════════════════════════════════
CANAL_LBL = {"dine_in":"Sala","takeaway":"Para llevar","delivery":"Delivery"}
SEG_LBL   = {"regular":"Regular","occasional":"Ocasional","one_time":"Primera vez"}
canales_disp = sorted(orders["channel"].unique())
seg_disp     = sorted(orders["customer_segment"].unique())
platos_disp  = sorted(items["item"].unique())
cats_disp    = sorted(items["category"].unique())
fecha_min    = orders["date"].min().date()
fecha_max    = orders["date"].max().date()

with st.sidebar:
    st.image("https://i0.wp.com/sushicallusa.com/wp-content/uploads/2018/02/Sushi_Call_Logo_square.png", width=200)
    #st.image("https://img.icons8.com/emoji/48/sushi.png", width=40)
    st.title("MesaData")
    st.caption("Analitica NOMBRE RESTAURANTE")
    st.divider()

    seccion = st.radio("Navegación", [
    "📈 Resumen general",
    "🍱 Análisis de platos",
    "🗓️ Planificación futura",
    "📂 Actualización de datos"      
], label_visibility="collapsed")

    # ── Filtros que aparecen en Resumen y Platos ───────────────
    if seccion in ["📈 Resumen general", "🍱 Análisis de platos"]:
        st.subheader("Filtros")

        fecha_rango = st.date_input(
            "Periodo de análisis",
            value=(fecha_min, fecha_max),
            min_value=fecha_min, max_value=fecha_max
        )
        f_ini = pd.Timestamp(fecha_rango[0] if len(fecha_rango)==2 else fecha_min)
        f_fin = pd.Timestamp(fecha_rango[1] if len(fecha_rango)==2 else fecha_max)

        canales_sel = st.multiselect(
            "Canal", canales_disp, default=canales_disp,
            format_func=lambda x: CANAL_LBL.get(x,x)
        ) or canales_disp

        seg_sel = st.multiselect(
            "Segmento de cliente", seg_disp, default=seg_disp,
            format_func=lambda x: SEG_LBL.get(x,x)
        ) or seg_disp

        local_sel   = st.selectbox("Tipo de cliente", ["Todos","Local","No local"])
        festivo_sel = st.selectbox("Días festivos",   ["Todos","Solo festivos","Excluir festivos"])

        # ── Filtro de platos — solo en Análisis de platos ─────
        if seccion == "🍱 Análisis de platos":
            st.divider()
            st.subheader("Filtro de platos")
            modo_item = st.radio(
                "Mostrar", ["Todos los platos","Por categoría","Platos específicos"]
            )
            cats_sel_platos, platos_sel = cats_disp, platos_disp
            if modo_item == "Por categoría":
                cats_sel_platos = st.multiselect("Categorías", cats_disp, default=cats_disp) or cats_disp
            elif modo_item == "Platos específicos":
                platos_sel = st.multiselect("Platos", platos_disp, default=platos_disp) or platos_disp

    else:
        # Planificación — sin filtros globales
        f_ini = pd.Timestamp(fecha_min); f_fin = pd.Timestamp(fecha_max)
        canales_sel = canales_disp; seg_sel = seg_disp
        local_sel = "Todos"; festivo_sel = "Todos"
        st.info("Los filtros de planificación se configuran en el panel principal.")

    st.divider()
    st.caption(f"Datos: {fecha_min} → {fecha_max}")
    st.caption(f"{len(orders):,} pedidos totales")

# ══════════════════════════════════════════════════════════════
# APLICAR FILTROS GLOBALES
# ══════════════════════════════════════════════════════════════
def build_mask(df, col_date="date"):
    m = (df[col_date] >= f_ini) & (df[col_date] <= f_fin)
    if "channel" in df.columns:          m &= df["channel"].isin(canales_sel)
    if "customer_segment" in df.columns: m &= df["customer_segment"].isin(seg_sel)
    if "is_local" in df.columns:
        if local_sel   == "Local":    m &= df["is_local"] == True
        elif local_sel == "No local": m &= df["is_local"] == False
    if "is_holiday" in df.columns:
        if festivo_sel == "Solo festivos":    m &= df["is_holiday"] == True
        elif festivo_sel == "Excluir festivos": m &= df["is_holiday"] == False
    return m

orders_f  = orders[build_mask(orders)].copy()
items_f   = items_full[build_mask(items_full)].copy()
pnl_f     = pnl[build_mask(pnl)].copy()

# Filtro adicional de platos en la sección correspondiente
if seccion == "🍱 Análisis de platos":
    if modo_item == "Por categoría":
        items_f = items_f[items_f["category"].isin(cats_sel_platos)]
    elif modo_item == "Platos específicos":
        items_f = items_f[items_f["item"].isin(platos_sel)]

# ══════════════════════════════════════════════════════════════
# CABECERA
# ══════════════════════════════════════════════════════════════
st.title("🍣 MesaData — Panel de control")

if seccion != "🗓️ Planificación futura":
    st.caption(f"Periodo: **{f_ini.date()} → {f_fin.date()}** · {len(orders_f):,} pedidos")
    if len(orders_f) == 0:
        st.warning("Sin pedidos para los filtros seleccionados. Ajusta los filtros del panel lateral.")
        st.stop()

# ══════════════════════════════════════════════════════════════
# SECCIÓN: RESUMEN GENERAL
# ══════════════════════════════════════════════════════════════
if seccion == "📈 Resumen general":

    # ── Periodo anterior (mismo rango, año previo) ─────────────
    delta_dias = (f_fin - f_ini).days
    f_ini_prev = f_ini - pd.DateOffset(years=1)
    f_fin_prev = f_fin - pd.DateOffset(years=1)

    orders_prev = orders[
        (orders["date"] >= f_ini_prev) & (orders["date"] <= f_fin_prev) &
        (orders["channel"].isin(canales_sel)) &
        (orders["customer_segment"].isin(seg_sel))
    ]
    pnl_prev = pnl[
        (pnl["date"] >= f_ini_prev) & (pnl["date"] <= f_fin_prev)
    ]

    def delta_pct(actual, anterior):
        if anterior and anterior != 0:
            return f"{((actual - anterior) / abs(anterior) * 100):+.1f}% vs año anterior"
        return None

    total_rev   = orders_f["revenue"].sum()
    op_profit   = pnl_f["operating_profit"].sum()
    op_margin   = op_profit / pnl_f["gross_revenue"].sum() * 100 if pnl_f["gross_revenue"].sum() > 0 else 0
    gp_margin   = orders_f["gross_profit"].sum() / total_rev * 100 if total_rev > 0 else 0
    avg_ticket  = orders_f["revenue"].mean()
    avg_rating  = reviews[reviews["order_id"].isin(orders_f["order_id"])]["rating"].mean()

    total_rev_p  = orders_prev["revenue"].sum() if len(orders_prev) > 0 else None
    op_profit_p  = pnl_prev["operating_profit"].sum() if len(pnl_prev) > 0 else None
    avg_ticket_p = orders_prev["revenue"].mean() if len(orders_prev) > 0 else None
    avg_rating_p = reviews[reviews["order_id"].isin(orders_prev["order_id"])]["rating"].mean() \
                   if len(orders_prev) > 0 else None

    # ══ PANEL DE ALERTAS ══════════════════════════════════════
    fecha_max_data = orders["date"].max()
    alertas = []

    # 1 — Caída de ingresos > 20% vs semana anterior
    ult_semana = orders[orders["date"] >= fecha_max_data - pd.Timedelta(days=7)]
    sem_anterior = orders[
        (orders["date"] >= fecha_max_data - pd.Timedelta(days=14)) &
        (orders["date"] <  fecha_max_data - pd.Timedelta(days=7))
    ]
    if len(sem_anterior) > 0 and sem_anterior["revenue"].sum() > 0:
        rev_ult = ult_semana["revenue"].sum()
        rev_ant = sem_anterior["revenue"].sum()
        caida   = (rev_ult - rev_ant) / rev_ant * 100
        if caida < -20:
            alertas.append(("danger",
                f"Ingresos de la última semana caídos un {abs(caida):.0f}% "
                f"respecto a la semana anterior "
                f"(${rev_ult:,.0f} vs ${rev_ant:,.0f})"))

    # 2 — Rating medio < 3.5 en los últimos 30 días
    rev_30d = reviews[reviews["date"] >= fecha_max_data - pd.Timedelta(days=30)]
    if len(rev_30d) > 0:
        rating_30d = rev_30d["rating"].mean()
        if rating_30d < 3.5:
            alertas.append(("warning",
                f"Rating medio últimos 30 días: {rating_30d:.2f} / 5 — "
                f"por debajo del umbral mínimo de 3.5"))

    # 3 — Platos sin ventas los últimos 7 días
    items_ultimos_7d = set(
        items[items["date"] >= fecha_max_data - pd.Timedelta(days=7)]["item"].unique()
    )
    todos_los_items = set(items["item"].unique())
    sin_ventas = todos_los_items - items_ultimos_7d
    if sin_ventas:
        alertas.append(("warning",
            f"Sin ventas en los últimos 7 días: "
            f"{', '.join(sorted(sin_ventas))}"))

    # 4 — Margen operativo negativo en el periodo seleccionado
    if op_profit < 0:
        alertas.append(("danger",
            f"Beneficio operativo negativo en el periodo seleccionado: "
            f"${op_profit:,.0f}"))

    # 5 — Ticket medio cayendo respecto al año anterior
    if avg_ticket_p and avg_ticket < avg_ticket_p * 0.90:
        alertas.append(("warning",
            f"Ticket medio un {((avg_ticket - avg_ticket_p)/avg_ticket_p*100):+.1f}% "
            f"respecto al mismo periodo del año anterior "
            f"(${avg_ticket:.2f} vs ${avg_ticket_p:.2f})"))

    if alertas:
        st.markdown("#### Alertas del sistema")
        for tipo, mensaje in alertas:
            if tipo == "danger":
                st.error(f"🔴 {mensaje}")
            else:
                st.warning(f"🟡 {mensaje}")
        st.divider()
    else:
        st.success(" Sin alertas activas — todos los indicadores dentro de rango normal")
        st.divider()

    # ══ KPIs CON DELTA ════════════════════════════════════════
    k1,k2,k3,k4,k5 = st.columns(5)
    k1.metric("Ingresos totales",
              f"${total_rev:,.0f}",
              delta_pct(total_rev, total_rev_p))
    k2.metric("Beneficio operativo",
              f"${op_profit:,.0f}",
              delta_pct(op_profit, op_profit_p) or f"{op_margin:.1f}% margen")
    k3.metric("Margen bruto",
              f"{gp_margin:.1f}%")
    k4.metric("Ticket medio",
              f"${avg_ticket:.2f}",
              delta_pct(avg_ticket, avg_ticket_p))
    k5.metric("Rating medio",
              f"{avg_rating:.2f} / 5" if not np.isnan(avg_rating) else "Sin datos",
              delta_pct(avg_rating, avg_rating_p) if not np.isnan(avg_rating) else None)
    st.divider()

    # ══ EVOLUCIÓN MENSUAL ═════════════════════════════════════
    dias_analisis = (f_fin - f_ini).days

    if dias_analisis <= 31:
        pnl_f["periodo_ev"] = pnl_f["date"]
        titulo_ev = "Evolución diaria — ingresos y beneficio operativo"
    elif dias_analisis <= 366:
        pnl_f["periodo_ev"] = pnl_f["date"].dt.to_period("M").dt.to_timestamp()
        titulo_ev = "Evolución mensual — ingresos y beneficio operativo"
    else:
        pnl_f["periodo_ev"] = pnl_f["date"].dt.year
        titulo_ev = "Evolución anual — ingresos y beneficio operativo"

    mensual = pnl_f.groupby("periodo_ev").agg(
        ingresos=("gross_revenue","sum"), bop=("operating_profit","sum")
    ).reset_index()
    
    fig_ev = go.Figure()
    fig_ev.add_trace(go.Scatter(x=mensual["periodo_ev"], y=mensual["ingresos"],
        name="Ingresos", line=dict(color=C1, width=2),
        fill="tozeroy", fillcolor="rgba(232,93,36,0.08)"))
    fig_ev.add_trace(go.Scatter(x=mensual["periodo_ev"], y=mensual["bop"],
        name="Beneficio operativo", line=dict(color=C2, width=2)))
    fig_ev.update_layout(title="Evolución periodo — ingresos y beneficio operativo",
        template="plotly_white", hovermode="x unified",
        legend=dict(orientation="h", y=-0.2), height=340)
    st.plotly_chart(fig_ev, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        orden_dias   = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
        nombres_dias = {"Mon":"Lunes","Tue":"Martes","Wed":"Miércoles","Thu":"Jueves",
                        "Fri":"Viernes","Sat":"Sábado","Sun":"Domingo"}
        orders_f["mes"] = orders_f["date"].dt.month
        orders_f["dia"] = pd.Categorical(
            orders_f["day_of_week"], categories=orden_dias, ordered=True)
        hm = orders_f.groupby(["dia","mes"])["order_id"].count().reset_index(name="pedidos")
        hm_pivot = hm.pivot(index="dia", columns="mes", values="pedidos").fillna(0)
        hm_pivot.index = [nombres_dias[d] for d in hm_pivot.index]
        meses_lbl = ["Ene","Feb","Mar","Abr","May","Jun",
                     "Jul","Ago","Sep","Oct","Nov","Dic"]
        fig_hm = go.Figure(go.Heatmap(
            z=hm_pivot.values,
            x=[meses_lbl[c-1] for c in hm_pivot.columns],
            y=hm_pivot.index.tolist(),
            colorscale=[[0,"#f9f5f2"],[1,C1]],
            hovertemplate="<b>%{y}</b> · %{x}<br>Pedidos: %{z}<extra></extra>"
        ))
        fig_hm.update_layout(title="Pedidos por día y mes", template="plotly_white",
                             yaxis=dict(autorange="reversed"), height=300)
        st.plotly_chart(fig_hm, use_container_width=True)

    with col2:
        canal_df = orders_f.groupby("channel").agg(
            pedidos=("order_id","count"), ingresos=("revenue","sum")
        ).reset_index()
        canal_df["label"] = canal_df["channel"].map(CANAL_LBL)
        fig_cn = px.bar(canal_df, x="label", y="ingresos", color="label",
            text=canal_df["ingresos"].apply(lambda x: f"${x/1e3:.0f}K"),
            color_discrete_sequence=[C1, C2, C3],
            title="Ingresos por canal",
            labels={"label":"Canal","ingresos":"USD"})
        fig_cn.update_traces(textposition="outside")
        fig_cn.update_layout(template="plotly_white", showlegend=False, height=300)
        st.plotly_chart(fig_cn, use_container_width=True)

    # Evolución segmentos — agrupación adaptativa
    # dias_analisis = (f_fin - f_ini).days
    if dias_analisis <= 31:
        seg_data = orders_f.copy()
        seg_data["periodo"] = seg_data["date"]
        xtitle = "Día"
    elif dias_analisis <= 366:
        seg_data = orders_f.copy()
        seg_data["periodo"] = seg_data["date"].dt.to_period("M").dt.to_timestamp()
        xtitle = "Mes"
    else:
        seg_data = orders_f.copy()
        seg_data["periodo"] = seg_data["date"].dt.year
        xtitle = "Año"

    seg_agr = seg_data.groupby(["periodo","customer_segment"])["revenue"].sum().reset_index()
    seg_agr["segmento"] = seg_agr["customer_segment"].map(SEG_LBL)
    fig_seg = px.line(seg_agr, x="periodo", y="revenue", color="segmento", markers=True,
        color_discrete_sequence=[C1, C2, C3],
        title=f"Ingresos por segmento — vista {xtitle.lower()}",
        labels={"revenue":"Ingresos USD","periodo":xtitle,"segmento":"Segmento"})
    fig_seg.update_layout(template="plotly_white", hovermode="x unified",
        legend=dict(orientation="h", y=-0.2), height=320)
    st.plotly_chart(fig_seg, use_container_width=True)

    # ══ RETENCIÓN DE CLIENTES ═════════════════════════════════
    st.divider()
    st.subheader("Retención de clientes")

    orders["year"] = orders["date"].dt.year

    # Primera orden por cliente (histórico completo)
    primera_orden = (
        orders.groupby("customer_id")["date"].min()
        .reset_index().rename(columns={"date":"primera_compra"})
    )
    n_ordenes = (
        orders.groupby("customer_id")["order_id"].count()
        .reset_index().rename(columns={"order_id":"n_ordenes"})
    )
    retencion_df = primera_orden.merge(n_ordenes, on="customer_id")
    retencion_df = retencion_df.merge(
        orders[["customer_id","customer_segment"]]
        .drop_duplicates("customer_id"), on="customer_id", how="left"
    )

    # Clasificar clientes del periodo como nuevos o recurrentes
    orders_f["es_nuevo"] = orders_f["customer_id"].map(
        primera_orden.set_index("customer_id")["primera_compra"]
    ).between(f_ini, f_fin)

    total_clientes   = len(retencion_df)
    clientes_vuelven = (retencion_df["n_ordenes"] > 1).sum()
    ret_ever         = clientes_vuelven / total_clientes * 100

    orders_ranked = orders.sort_values(["customer_id","date"]).copy()
    orders_ranked["orden_num"] = (
        orders_ranked.groupby("customer_id").cumcount() + 1
    )
    segunda_orden = (
        orders_ranked[orders_ranked["orden_num"] == 2]
        [["customer_id","date"]]
        .rename(columns={"date":"segunda_compra"})
        .reset_index(drop=True)
    )
    retencion_df = retencion_df.merge(segunda_orden, on="customer_id", how="left")
    retencion_df["dias_hasta_volver"] = (
        pd.to_datetime(retencion_df["segunda_compra"]) -
        pd.to_datetime(retencion_df["primera_compra"])
    ).dt.days

    ret_30d = (retencion_df["dias_hasta_volver"] <= 30).sum() / total_clientes * 100
    ret_90d = (retencion_df["dias_hasta_volver"] <= 90).sum() / total_clientes * 100

    clientes_periodo    = orders_f["customer_id"].nunique()

    nuevos_periodo      = orders_f[
        orders_f["customer_id"].map(
            primera_orden.set_index("customer_id")["primera_compra"]
        ).between(f_ini, f_fin)
    ]["customer_id"].nunique()

    recurrentes_periodo = clientes_periodo - nuevos_periodo

    visitas_en_periodo  = orders_f.groupby("customer_id")["order_id"].count()
    repiten_en_periodo  = (visitas_en_periodo > 1).sum()
    tasa_repiten        = repiten_en_periodo / clientes_periodo * 100 if clientes_periodo > 0 else 0

    kr1, kr2, kr3, kr4 = st.columns(4)
    kr1.metric("Clientes en el periodo",
               f"{clientes_periodo:,}")
    kr2.metric("Clientes nuevos",
               f"{nuevos_periodo:,}",
               f"{nuevos_periodo/clientes_periodo*100:.1f}% del total" if clientes_periodo > 0 else None)
    kr3.metric("Clientes recurrentes",
               f"{recurrentes_periodo:,}",
               f"{recurrentes_periodo/clientes_periodo*100:.1f}% del total" if clientes_periodo > 0 else None)
    kr4.metric("Repiten dentro del periodo",
               f"{repiten_en_periodo:,}",
               f"{tasa_repiten:.1f}%")

    # ── Vista adaptativa según el periodo seleccionado ─────────
    if dias_analisis <= 31:
        # Vista diaria: nuevos vs recurrentes por día
        daily_ret = (
            orders_f.groupby(["date","es_nuevo"])["customer_id"]
            .nunique().reset_index()
        )
        daily_ret["tipo"] = daily_ret["es_nuevo"].map(
            {True:"Nuevo",False:"Recurrente"})
        fig_ret = px.bar(
            daily_ret, x="date", y="customer_id", color="tipo",
            color_discrete_map={"Nuevo":C1,"Recurrente":C2},
            title="Clientes nuevos vs recurrentes — vista diaria",
            labels={"date":"Día","customer_id":"Clientes","tipo":"Tipo"}
        )
        fig_ret.update_layout(template="plotly_white", height=320,
                              legend=dict(orientation="h",y=-0.2))
        st.plotly_chart(fig_ret, use_container_width=True)

    elif dias_analisis <= 366:
        # Vista mensual: nuevos vs recurrentes por mes
        orders_f["mes_ret"] = orders_f["date"].dt.to_period("M").dt.to_timestamp()
        monthly_ret = (
            orders_f.groupby(["mes_ret","es_nuevo"])["customer_id"]
            .nunique().reset_index()
        )
        monthly_ret["tipo"] = monthly_ret["es_nuevo"].map(
            {True:"Nuevo",False:"Recurrente"})
        fig_ret = px.bar(
            monthly_ret, x="mes_ret", y="customer_id", color="tipo",
            color_discrete_map={"Nuevo":C1,"Recurrente":C2},
            title="Clientes nuevos vs recurrentes — vista mensual",
            labels={"mes_ret":"Mes","customer_id":"Clientes","tipo":"Tipo"}
        )
        fig_ret.update_layout(template="plotly_white", height=320,
                              barmode="stack",
                              legend=dict(orientation="h",y=-0.2))
        st.plotly_chart(fig_ret, use_container_width=True)

    else:
        # Vista anual: retención año a año
        col_r1, col_r2 = st.columns(2)
        with col_r1:
            rangos   = [0,1,5,10,20,50,float("inf")]
            etiquetas= ["1","2-5","6-10","11-20","21-50","50+"]
            retencion_df["rango"] = pd.cut(
                retencion_df["n_ordenes"], bins=rangos, labels=etiquetas)
            freq_df = (
                retencion_df.groupby("rango", observed=True)
                .agg(clientes=("customer_id","count")).reset_index()
            )
            fig_freq = px.bar(freq_df, x="rango", y="clientes",
                color="clientes",
                color_continuous_scale=[[0,"#f9f5f2"],[1,C1]],
                text="clientes",
                title="Distribución de frecuencia de visitas",
                labels={"rango":"Número de visitas","clientes":"Clientes"})
            fig_freq.update_traces(textposition="outside")
            fig_freq.update_layout(template="plotly_white",
                                   coloraxis_showscale=False, height=320)
            st.plotly_chart(fig_freq, use_container_width=True)

        with col_r2:
            avg_seg = retencion_df.groupby("customer_segment")["n_ordenes"].mean().reset_index()
            avg_seg.columns = ["segmento","media_visitas"]
            avg_seg["label"] = avg_seg["segmento"].map(SEG_LBL)
            avg_seg["media_visitas"] = avg_seg["media_visitas"].round(1)
            fig_avg = px.bar(
                avg_seg.sort_values("media_visitas", ascending=True),
                x="media_visitas", y="label", orientation="h",
                color="media_visitas",
                color_continuous_scale=[[0,"#f9f5f2"],[1,C2]],
                text="media_visitas",
                title="Visitas medias por segmento",
                labels={"media_visitas":"Media de visitas","label":"Segmento"})
            fig_avg.update_traces(textposition="outside")
            fig_avg.update_layout(template="plotly_white",
                                  coloraxis_showscale=False, height=320)
            st.plotly_chart(fig_avg, use_container_width=True)

        years_disp = sorted(orders["year"].unique())
        yoy = []
        for yr in years_disp[:-1]:
            cids_yr   = set(orders[orders["year"]==yr]["customer_id"])
            cids_next = set(orders[orders["year"]==yr+1]["customer_id"])
            repiten   = len(cids_yr & cids_next)
            yoy.append({"periodo":f"{yr}→{yr+1}",
                        "clientes":len(cids_yr),
                        "repiten":repiten,
                        "tasa":round(repiten/len(cids_yr)*100,1)})
        yoy_df = pd.DataFrame(yoy)
        media_ret = yoy_df["tasa"].mean()

        fig_yoy = go.Figure()
        fig_yoy.add_trace(go.Bar(
            x=yoy_df["periodo"], y=yoy_df["tasa"],
            marker_color=C2,
            text=yoy_df["tasa"].apply(lambda x: f"{x:.0f}%"),
            textposition="outside"
        ))
        fig_yoy.add_hline(y=media_ret, line_dash="dash",
            line_color=C3, opacity=0.6,
            annotation_text=f"Media: {media_ret:.0f}%",
            annotation_position="right")
        fig_yoy.update_layout(
            title="Retención año a año",
            xaxis_title="Periodo", yaxis_title="% que repite",
            yaxis=dict(range=[0,110]),
            template="plotly_white", height=320)
        st.plotly_chart(fig_yoy, use_container_width=True)

    st.caption(
        "Nuevos: primera visita dentro del periodo seleccionado. "
        "Recurrentes: ya habían visitado el restaurante antes."
    )
# ══════════════════════════════════════════════════════════════
# SECCIÓN: ANÁLISIS DE PLATOS
# ══════════════════════════════════════════════════════════════
elif seccion == "🍱 Análisis de platos":

    if len(items_f) == 0:
        st.warning("Sin datos de platos para los filtros seleccionados.")
        st.stop()

    item_stats = (
        items_f.groupby(["item","category"]).agg(
            unidades=("item","count"), ingresos=("unit_price","sum"),
            beneficio=("gross_profit","sum")
        )
        .assign(
            margen_pct      =lambda x: (x["beneficio"]/x["ingresos"]*100).round(1),
            benef_por_unidad=lambda x: (x["beneficio"]/x["unidades"]).round(2),
        )
        .reset_index()
    )

    med_u = item_stats["unidades"].median()
    med_m = item_stats["margen_pct"].median()

    def cuadrante(r):
        av = r["unidades"]   >= med_u
        am = r["margen_pct"] >= med_m
        if av and am:       return "Estrella"
        if av and not am:   return "Vaca"
        if not av and am:   return "Interrogante"
        return "Perro"

    item_stats["cuadrante"] = item_stats.apply(cuadrante, axis=1)
    colores_cuad = {"Estrella":C2,"Vaca":C1,"Interrogante":C4,"Perro":C3}
    descrip_cuad = {
        "Estrella":     "Alto volumen · alto margen → potenciar",
        "Vaca":         "Alto volumen · bajo margen → revisar precio",
        "Interrogante": "Bajo volumen · alto margen → promocionar",
        "Perro":        "Bajo volumen · bajo margen → evaluar",
    }

    col1, col2 = st.columns([3,2])
    with col1:
        fig_cuad = px.scatter(item_stats, x="unidades", y="margen_pct",
            color="cuadrante", color_discrete_map=colores_cuad,
            size="beneficio", size_max=50, text="item",
            title="Cuadrante estratégico: volumen vs margen",
            labels={"unidades":"Unidades vendidas","margen_pct":"Margen bruto (%)","cuadrante":""},
            hover_data={"ingresos":":.0f","beneficio":":.0f","benef_por_unidad":":.2f"})
        fig_cuad.add_hline(y=med_m, line_dash="dash", line_color=C3, opacity=0.4)
        fig_cuad.add_vline(x=med_u, line_dash="dash", line_color=C3, opacity=0.4)
        fig_cuad.update_traces(textposition="top center", textfont_size=9)
        fig_cuad.update_layout(template="plotly_white", height=480,
                               legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig_cuad, use_container_width=True)

    with col2:
        st.markdown("#### Resumen por cuadrante")
        for cuad, color in colores_cuad.items():
            grupo = item_stats[item_stats["cuadrante"] == cuad]
            with st.expander(f"**{cuad}** — {len(grupo)} platos"):
                st.caption(descrip_cuad[cuad])
                for _, r in grupo.iterrows():
                    st.write(f"· {r['item']} — {r['margen_pct']}% margen")

    st.divider()
    col3, col4 = st.columns(2)
    with col3:
        top10 = item_stats.sort_values("ingresos", ascending=True).tail(10)
        fig_top = go.Figure(go.Bar(y=top10["item"], x=top10["ingresos"], orientation="h",
            marker=dict(color=top10["margen_pct"],
                colorscale=[[0,"#f0997b"],[1,C2]],
                colorbar=dict(title="Margen %")),
            text=top10["margen_pct"].apply(lambda x: f"{x}%"), textposition="outside"))
        fig_top.update_layout(title="Top 10 platos por ingresos (color = margen)",
            template="plotly_white", height=380, xaxis_title="USD")
        st.plotly_chart(fig_top, use_container_width=True)

    with col4:
        cat_df = (items_f.groupby("category")
            .agg(ingresos=("unit_price","sum"), beneficio=("gross_profit","sum"))
            .assign(margen_pct=lambda x: (x["beneficio"]/x["ingresos"]*100).round(1))
            .sort_values("margen_pct", ascending=True).reset_index())
        fig_cat = px.bar(cat_df, x="margen_pct", y="category", orientation="h",
            text=cat_df["margen_pct"].apply(lambda x: f"{x}%"),
            color="margen_pct", color_continuous_scale=[[0,"#f0997b"],[1,C2]],
            title="Margen bruto por categoría",
            labels={"margen_pct":"Margen (%)","category":"Categoría"})
        fig_cat.update_traces(textposition="outside")
        fig_cat.update_layout(template="plotly_white", height=380, coloraxis_showscale=False)
        st.plotly_chart(fig_cat, use_container_width=True)

# ══════════════════════════════════════════════════════════════
# SECCIÓN: PLANIFICACIÓN FUTURA
# ══════════════════════════════════════════════════════════════
elif seccion == "🗓️ Planificación futura":
    st.markdown("### Planificación futura")
    st.caption("Define el periodo y el sistema calculará ventas proyectadas, personal necesario e ingredientes a pedir.")

    col1, col2, col3 = st.columns([2,2,2])
    with col1: plan_ini = st.date_input("Desde", value=pd.Timestamp("2025-02-01"), key="plan_ini")
    with col2: plan_fin = st.date_input("Hasta", value=pd.Timestamp("2025-02-28"), key="plan_fin")
    with col3: agrupacion = st.radio("Vista de personal", ["Día a día","Semana a semana"], horizontal=True)

    if pd.Timestamp(plan_fin) <= pd.Timestamp(plan_ini):
        st.warning("La fecha de fin debe ser posterior a la de inicio.")
        st.stop()

    dias_periodo = (pd.Timestamp(plan_fin) - pd.Timestamp(plan_ini)).days + 1

    # ── Botón de generación ────────────────────────────────────
    if st.button("Generar planificación completa", type="primary", use_container_width=True):
        futuro_rango = pd.date_range(plan_ini, plan_fin, freq="D")

        def predecir(modelo, futuro):
            fc = modelo.predict(pd.DataFrame({"ds": futuro}))
            for col in ["yhat","yhat_lower","yhat_upper"]:
                fc[col] = fc[col].clip(lower=0).round(0)
            return fc[["ds","yhat","yhat_lower","yhat_upper"]]

        progress = st.progress(0, text="Calculando predicciones...")

        fc_revenue = predecir(modelos_prophet["__revenue__"], futuro_rango)
        progress.progress(10, text="Ingresos calculados...")

        fc_covers = predecir(modelos_prophet["__covers__"], futuro_rango)
        progress.progress(20, text="Clientes calculados...")

        items_unicos  = sorted(k for k in modelos_prophet if not k.startswith("__"))
        unidades_pred = {}
        for idx, item_name in enumerate(items_unicos):
            fc_it = predecir(modelos_prophet[item_name], futuro_rango)
            unidades_pred[item_name] = max(0, int(fc_it["yhat"].sum()))
            progress.progress(
                20 + int(65 * (idx+1) / len(items_unicos)),
                text=f"Calculando: {item_name}"
            )

        progress.progress(88, text="Calculando personal e ingredientes...")

        # ── Cálculo de personal ──────────────────────────────────
        pred_year = pd.Timestamp(plan_ini).year
        ratio_lc  = pnl["labour_cost"].sum() / pnl["covers"].sum()

        staff["coste_dia"] = staff.apply(
            lambda r: r["base_hourly_rate_2015"] * (1.025**(pred_year-2015)) * 8, axis=1
        )
        avg_cost_pp = staff["coste_dia"].mean()

        staff_activo = staff[
            (staff["hire_date"] <= pd.Timestamp(plan_ini)) &
            (staff["termination_date"].isna() |
             (staff["termination_date"] >= pd.Timestamp(plan_ini)))
        ].copy()
        roles_pct   = staff_activo["role"].value_counts(normalize=True)
        roles_lista = list(roles_pct.index)

        MINIMOS_FIJOS    = {"Delivery Driver":1, "Server":1, "Sushi Chef":1}
        GRUPO_LIDERAZGO  = {"Manager","Head Chef","Sous Chef"}
        DIAS_ALTA_DEMANDA = {4, 5, 6}

        covers_fds  = pnl[pnl["day_of_week"].isin(["Fri","Sat","Sun"])]["covers"]
        covers_ref  = covers_fds.quantile(0.90) if len(covers_fds) > 0 else 150
        roles_sin_del = [r for r in roles_lista if r != "Delivery Driver"]

        rows_staff = []
        for _, row in fc_covers.iterrows():
            covers_dia = int(row["yhat"])
            lc_pred    = covers_dia * ratio_lc
            fecha_dt   = pd.to_datetime(row["ds"])
            es_fds     = fecha_dt.weekday() in DIAS_ALTA_DEMANDA

            entry = {"Fecha": row["ds"].strftime("%Y-%m-%d"),
                     "Clientes previstos": covers_dia}

            if not es_fds:
                n_delivery = 1
            else:
                ratio_cov  = min(covers_dia / max(covers_ref, 1), 1.0)
                n_delivery = max(1, round(1 + ratio_cov * 2))
            entry["Delivery Driver"] = n_delivery

            for rol in roles_sin_del:
                entry[rol] = MINIMOS_FIJOS.get(rol, 0)

            liderazgo_disp = [r for r in GRUPO_LIDERAZGO if r in roles_lista]
            if liderazgo_disp and not any(entry.get(r,0) > 0 for r in liderazgo_disp):
                rol_principal = max(liderazgo_disp, key=lambda r: roles_pct.get(r, 0))
                entry[rol_principal] = 1

            staff_minimo       = sum(entry.get(r, 0) for r in roles_lista)
            total_sin_delivery = max(
                sum(entry.get(r,0) for r in roles_sin_del),
                round(lc_pred / avg_cost_pp) - n_delivery
            )
            staff_base_sin_del = sum(entry.get(r,0) for r in roles_sin_del)
            staff_extra        = max(0, total_sin_delivery - staff_base_sin_del)

            if staff_extra > 0:
                pct_sin = roles_pct[roles_sin_del]
                pct_norm = pct_sin / pct_sin.sum() if pct_sin.sum() > 0 else pct_sin
                extras = 0
                for i, rol in enumerate(roles_sin_del):
                    if i < len(roles_sin_del) - 1:
                        n = round(staff_extra * pct_norm.get(rol, 0))
                        entry[rol] += n; extras += n
                    else:
                        entry[rol] += max(0, staff_extra - extras)

            entry["Total personal"] = sum(entry.get(r, 0) for r in roles_lista)
            rows_staff.append(entry)

        staff_df   = pd.DataFrame(rows_staff)
        roles_cols = [c for c in staff_df.columns
                      if c not in ["Fecha","Clientes previstos","Total personal"]]

        # ── Cálculo de ingredientes ──────────────────────────────
        MAX_ING  = 5
        ing_rows = []
        for _, fila in ingredients.iterrows():
            for i in range(1, MAX_ING+1):
                iv = fila.get(f"ingredient_{i}","")
                qv = fila.get(f"ingredient_qty_{i}","")
                if (pd.notna(iv) and str(iv).strip() not in ("","nan") and
                        pd.notna(qv) and str(qv).strip() not in ("","nan")):
                    try:
                        ing_rows.append({
                            "item": str(fila["item"]).strip(),
                            "ingrediente": str(iv).strip(),
                            "g_ud": float(qv)
                        })
                    except ValueError: pass

        ing_largo = pd.DataFrame(ing_rows)
        res_rows  = []
        for iname, uds in unidades_pred.items():
            for _, r in ing_largo[ing_largo["item"]==iname].iterrows():
                res_rows.append({"item":iname, "ingrediente":r["ingrediente"],
                                 "gramos": round(uds * r["g_ud"])})

        pedido_df = (
            pd.DataFrame(res_rows)
            .groupby("ingrediente")
            .agg(gramos=("gramos","sum"),
                 usado_en=("item", lambda x: ", ".join(sorted(x.unique()))))
            .assign(kg=lambda x: (x["gramos"]/1000).round(2))
            .sort_values("gramos", ascending=False).reset_index()
        )

        st.session_state["plan_data"] = {
            "fc_revenue":    fc_revenue,
            "fc_covers":     fc_covers,
            "unidades_pred": unidades_pred,
            "staff_df":      staff_df,
            "roles_cols":    roles_cols,
            "avg_cost_pp":   avg_cost_pp,
            "pedido_df":     pedido_df,
            "total_rev":     float(fc_revenue["yhat"].sum()),
            "total_cov":     float(fc_covers["yhat"].sum()),
            "plan_ini":      str(plan_ini),
            "plan_fin":      str(plan_fin),
        }

        progress.progress(100, text="¡Listo!")
        progress.empty()
        st.rerun()

    # ── Mostrar resultados si están calculados ─────────────────
    if st.session_state["plan_data"]:
        D = st.session_state["plan_data"]

        avg_ticket_pred = D["total_rev"] / D["total_cov"] if D["total_cov"] > 0 else 0

        # ══ A · VENTAS PROYECTADAS ══════════════════════════
        st.divider()
        st.subheader("A · Ventas proyectadas")

        ka1,ka2,ka3,ka4 = st.columns(4)
        ka1.metric("Ingresos previstos",    f"${D['total_rev']:,.0f}")
        ka2.metric("Clientes previstos",    f"{int(D['total_cov']):,}")
        ka3.metric("Ticket medio previsto", f"${avg_ticket_pred:.2f}")
        ka4.metric("Días del periodo",      str(dias_periodo))

        fc_rev = D["fc_revenue"]
        fig_rv = go.Figure()
        fig_rv.add_trace(go.Scatter(x=fc_rev["ds"], y=fc_rev["yhat"],
            mode="lines+markers", name="Ingresos previstos",
            line=dict(color=C1, width=2.5)))
        fig_rv.add_trace(go.Scatter(
            x=pd.concat([fc_rev["ds"], fc_rev["ds"][::-1]]),
            y=pd.concat([fc_rev["yhat_upper"], fc_rev["yhat_lower"][::-1]]),
            fill="toself", fillcolor="rgba(232,93,36,0.10)",
            line=dict(color="rgba(0,0,0,0)"), name="Intervalo 80%"))
        fig_rv.update_layout(title="Ingresos diarios previstos",
            xaxis_title="Fecha", yaxis_title="USD",
            template="plotly_white", hovermode="x unified",
            legend=dict(orientation="h", y=-0.2), height=320)
        st.plotly_chart(fig_rv, use_container_width=True)

        top5 = sorted(D["unidades_pred"].items(), key=lambda x: -x[1])[:5]
        ct1, ct2 = st.columns([2,3])
        with ct1:
            st.markdown("**Top 5 platos previstos**")
            for n,u in top5: st.write(f"· **{n}** — {u:,} uds")
        with ct2:
            fig_t5 = px.bar(x=[u for _,u in top5], y=[n for n,_ in top5],
                orientation="h", color=[u for _,u in top5],
                color_continuous_scale=[[0,"#f0997b"],[1,C1]],
                labels={"x":"Unidades","y":""})
            fig_t5.update_layout(template="plotly_white", height=200,
                                coloraxis_showscale=False, margin=dict(t=10))
            st.plotly_chart(fig_t5, use_container_width=True)

        # ══ B · PERSONAL NECESARIO ══════════════════════════
        st.divider()
        st.subheader("B · Personal necesario")
        st.info("Puedes ajustar el número de personas por rol directamente en la tabla. El gráfico y el coste se actualizan en tiempo real.")

        staff_edited = st.data_editor(
            D["staff_df"],
            column_config={
                "Fecha":              st.column_config.TextColumn(disabled=True),
                "Clientes previstos": st.column_config.NumberColumn("Clientes", disabled=True),
                "Total personal":     st.column_config.NumberColumn("Total", disabled=True),
                **{rol: st.column_config.NumberColumn(rol, min_value=0, step=1)
                   for rol in D["roles_cols"]}
            },
            use_container_width=True, hide_index=True, height=260,
            key="staff_editor"
        )

        # Recalcular total desde roles editados
        staff_edited["Total personal"] = staff_edited[D["roles_cols"]].sum(axis=1)
        labour_total = (staff_edited["Total personal"] * D["avg_cost_pp"]).sum()

        kb1,kb2,kb3 = st.columns(3)
        kb1.metric("Personal medio/día",     f"{staff_edited['Total personal'].mean():.1f} personas")
        kb2.metric("Coste laboral previsto",  f"${labour_total:,.0f}")
        kb3.metric("Coste medio diario",      f"${labour_total/dias_periodo:,.0f} / día")

        # Gráfico desde tabla editada
        staff_edited["semana"] = pd.to_datetime(staff_edited["Fecha"]).dt.to_period("W").dt.start_time
        if agrupacion == "Semana a semana":
            vista = staff_edited.groupby("semana")[D["roles_cols"]].sum().reset_index()
            vista["periodo"] = vista["semana"].astype(str)
        else:
            vista = staff_edited.copy(); vista["periodo"] = vista["Fecha"]

        fig_stf = go.Figure()
        for i, rol in enumerate(D["roles_cols"]):
            fig_stf.add_trace(go.Bar(x=vista["periodo"], y=vista[rol],
                name=rol, marker_color=CROLES[i % len(CROLES)]))
        fig_stf.update_layout(barmode="stack",
            title=f"Personal por rol — {agrupacion.lower()}",
            xaxis_title="Periodo", yaxis_title="Personas",
            template="plotly_white", legend=dict(orientation="h", y=-0.25),
            height=360, xaxis_tickangle=-35)

        st.plotly_chart(fig_stf, use_container_width=True, key="fig_staff_plan")

        def generar_html_personal(df, roles, plan_ini, plan_fin):
            max_personas = int(df[roles].max().max())
            columnas_nombre = "".join(
                f"<th>Nombre {i+1}</th>" for i in range(max_personas)
            )
            filas = ""
            for _, r in df.iterrows():
                for rol in roles:
                    n = int(r[rol])
                    if n == 0:
                        continue
                    campos = "".join(
                        f'<td><input type="text" placeholder="————————" '
                        f'style="border:none;border-bottom:1px solid #ccc;'
                        f'width:130px;font-size:13px;"></td>'
                        for _ in range(n)
                    ) + "".join("<td></td>" for _ in range(max_personas - n))
                    filas += (
                        f"<tr>"
                        f"<td>{r['Fecha']}</td>"
                        f"<td><b>{rol}</b></td>"
                        f"<td style='text-align:center'>{n}</td>"
                        f"{campos}"
                        f"</tr>"
                    )
            return f"""<!DOCTYPE html><html lang="es"><head>
            <meta charset="UTF-8">
            <title>Planificación de Personal</title>
            <style>
                body{{font-family:Arial,sans-serif;margin:30px;color:#222}}
                h1{{color:#E85D24;margin-bottom:4px}}
                p{{color:#666;margin-top:0}}
                table{{border-collapse:collapse;width:100%;margin-top:20px}}
                th{{background:#E85D24;color:white;padding:10px 12px;
                    text-align:left;font-size:13px}}
                td{{padding:9px 12px;border-bottom:1px solid #eee;font-size:13px}}
                tr:hover{{background:#fdf6f3}}
                @media print{{
                    body{{margin:15px}}
                    input{{border-bottom:1px solid #999!important}}
                }}
            </style></head><body>
            <h1>🍣 Planificación de Personal</h1>
            <p>Periodo: <b>{plan_ini}</b> → <b>{plan_fin}</b> &nbsp;·&nbsp;
               Generado con MesaData</p>
            <table>
                <thead>
                    <tr>
                        <th>Fecha</th><th>Rol</th><th>Personas</th>
                        {columnas_nombre}
                    </tr>
                </thead>
                <tbody>{filas}</tbody>
            </table>
            <p style="margin-top:30px;color:#aaa;font-size:11px">
                Imprime esta página o ábrela en el navegador para rellenar los nombres.
            </p>
            </body></html>"""

        html_personal = generar_html_personal(
            staff_edited, D["roles_cols"], D["plan_ini"], D["plan_fin"]
        )
        st.download_button(
            "⬇ Descargar horario de personal (.html)",
            data=html_personal.encode("utf-8"),
            file_name=f"personal_{D['plan_ini']}_{D['plan_fin']}.html",
            mime="text/html"
        )
        st.caption(
            "Abre el archivo en el navegador — "
            "puedes escribir los nombres directamente y usar Ctrl+P para imprimir."
        )

        # ══ C · PEDIDO DE INGREDIENTES ══════════════════════════
        st.divider()
        st.subheader("C · Pedido de ingredientes")

        ped = D["pedido_df"]
        kc1, kc2, kc3 = st.columns(3)
        kc1.metric("Ingredientes distintos", len(ped))
        kc2.metric("Kg totales estimados",   f"{ped['kg'].sum():,.1f} kg")
        kc3.metric("Platos cubiertos",       len(D["unidades_pred"]))

        top_ing = ped.head(10)
        fig_ing = px.bar(
            top_ing, x="kg", y="ingrediente", orientation="h",
            color="kg",
            color_continuous_scale=[[0,"#f9f5f2"],[1,C2]],
            text=top_ing["kg"].apply(lambda x: f"{x:.1f} kg"),
            title="Top 10 ingredientes por cantidad",
            labels={"kg":"Kilogramos","ingrediente":"Ingrediente"}
        )
        fig_ing.update_traces(textposition="outside")
        fig_ing.update_layout(
            template="plotly_white", height=340,
            coloraxis_showscale=False,
            yaxis=dict(autorange="reversed")
        )
        st.plotly_chart(fig_ing, use_container_width=True, key="fig_ing_plan")

        st.dataframe(
            ped[["ingrediente","kg","usado_en"]].rename(columns={
                "ingrediente": "Ingrediente",
                "kg":          "Total (kg)",
                "usado_en":    "Usado en"
            }),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Total (kg)": st.column_config.NumberColumn(format="%.2f kg")
            }
        )

        def generar_html_compra(df, plan_ini, plan_fin):
            df_print = df[
                ~df["ingrediente"].str.lower().str.contains("water|agua")
            ].copy()
            filas = "".join(
                f"""<tr>
                    <td style="text-align:center">
                        <input type="checkbox" style="width:18px;height:18px">
                    </td>
                    <td>{r['ingrediente']}</td>
                    <td style="font-weight:bold;color:#E85D24">{r['kg']:.2f} kg</td>
                </tr>"""
                for _, r in df_print.iterrows()
            )
            return f"""<!DOCTYPE html><html lang="es"><head>
            <meta charset="UTF-8">
            <title>Lista de la Compra</title>
            <style>
                body{{font-family:Arial,sans-serif;margin:30px;color:#222}}
                h1{{color:#E85D24;margin-bottom:4px}}
                p{{color:#666;margin-top:0;margin-bottom:20px}}
                table{{border-collapse:collapse;width:50%;
                       min-width:350px;margin-top:10px}}
                th{{background:#E85D24;color:white;padding:10px 14px;
                    text-align:left;font-size:14px}}
                td{{padding:10px 14px;border-bottom:1px solid #eee;font-size:14px}}
                tr:hover{{background:#fdf6f3}}
                @media print{{body{{margin:15px}}}}
            </style></head><body>
            <h1>🛒 Lista de la Compra</h1>
            <p>Periodo: <b>{plan_ini}</b> → <b>{plan_fin}</b> &nbsp;·&nbsp;
               Generado con MesaData</p>
            <table>
                <thead>
                    <tr>
                        <th style="width:50px"></th>
                        <th>Ingrediente</th>
                        <th>Cantidad</th>
                    </tr>
                </thead>
                <tbody>{filas}</tbody>
            </table>
            </body></html>"""

        st.download_button(
            "⬇ Descargar lista de la compra (.html)",
            data=generar_html_compra(ped, D["plan_ini"], D["plan_fin"]).encode("utf-8"),
            file_name=f"compra_{D['plan_ini']}_{D['plan_fin']}.html",
            mime="text/html"
        )
        st.caption(
            "Abre el archivo en el navegador para imprimir — "
            "incluye checkboxes físicos para marcar lo que ya has comprado. "
            "El agua no aparece en la lista."
        )
        
elif seccion == "📂 Actualización de datos":
    st.markdown("### Gestión de datos")

    tab_diaria, tab_producto = st.tabs([
        "📅 Actualización diaria",
        "🍱 Nuevo producto en carta"
    ])

    # ══════════════════════════════════════════════════════
    # TAB: ACTUALIZACIÓN DIARIA
    # ══════════════════════════════════════════════════════
    with tab_diaria:
        st.caption(
            "Sube los CSVs exportados por el TPV al cierre del día. "
            "El nombre del archivo debe coincidir exactamente con el nombre original."
        )

        # Mapeo: nombre de archivo → destino clean + esquema
        MAPEO = {
            "sushi_orders.csv": {
                "clean":      "data/clean/orders.csv",
                "obligatorias": ["order_id","date","customer_id","channel",
                                 "revenue","cogs","gross_profit","total_collected"],
                "fechas":     ["date"],
                "booleanos":  ["is_weekend","is_holiday","is_local"],
                "clave_dup":  "order_id",
                "label":      "Pedidos del día",
            },
            "sushi_order_items.csv": {
                "clean":      "data/clean/items.csv",
                "obligatorias": ["order_id","date","item","category",
                                 "unit_price","cogs","gross_profit"],
                "fechas":     ["date"],
                "booleanos":  [],
                "clave_dup":  None,
                "label":      "Líneas de pedido",
            },
            "sushi_daily_pnl.csv": {
                "clean":      "data/clean/pnl.csv",
                "obligatorias": ["date","covers","gross_revenue","cogs",
                                 "gross_profit","labour_cost","fixed_ops_cost","operating_profit"],
                "fechas":     ["date"],
                "booleanos":  ["is_weekend","is_holiday"],
                "clave_dup":  "date",
                "label":      "P&L diario",
            },
            "sushi_customers.csv": {
                "clean":      "data/clean/customers.csv",
                "obligatorias": ["customer_id","segment","is_local","joined_date"],
                "fechas":     ["joined_date"],
                "booleanos":  ["drinks_alcohol","is_local"],
                "clave_dup":  "customer_id",
                "label":      "Clientes",
            },
            "sushi_reviews.csv": {
                "clean":      "data/clean/reviews.csv",
                "obligatorias": ["order_id","date","rating","channel"],
                "fechas":     ["date"],
                "booleanos":  [],
                "clave_dup":  "order_id",
                "label":      "Reseñas",
            },
            "sushi_staff.csv": {
                "clean":      "data/clean/staff.csv",
                "obligatorias": ["role","base_hourly_rate_2015","hire_date"],
                "fechas":     ["hire_date","termination_date"],
                "booleanos":  [],
                "clave_dup":  None,
                "label":      "Personal",
            },
        }

        def procesar_csv(archivo_subido, esquema):
            nombre   = archivo_subido.name
            ruta_clean = esquema["clean"]

            # 1 — Leer
            try:
                df_nuevo = pd.read_csv(archivo_subido)
            except Exception as e:
                return False, f"No se pudo leer el archivo: {e}", 0

            # 2 — Verificar columnas obligatorias
            faltantes = [c for c in esquema["obligatorias"]
                         if c not in df_nuevo.columns]
            if faltantes:
                return False, f"Columnas que faltan: {', '.join(faltantes)}", 0

            # 3 — Convertir fechas
            for col in esquema["fechas"]:
                if col in df_nuevo.columns:
                    df_nuevo[col] = pd.to_datetime(df_nuevo[col], errors="coerce")
                    nulos = df_nuevo[col].isna().sum()
                    if nulos > 0:
                        return False, f"{nulos} fechas inválidas en '{col}'", 0

            # 4 — Convertir booleanos
            for col in esquema["booleanos"]:
                if col in df_nuevo.columns:
                    try:
                        df_nuevo[col] = df_nuevo[col].astype(bool)
                    except Exception:
                        return False, f"La columna '{col}' debe ser booleana (True/False)", 0

            # 5 — Validaciones específicas de orders
            if nombre == "sushi_orders.csv":
                if (df_nuevo["revenue"] < 0).any():
                    return False, "Hay filas con revenue negativo", 0
                if "rating" in df_nuevo.columns:
                    r = df_nuevo["rating"].dropna()
                    if ((r < 1) | (r > 5)).any():
                        return False, "Ratings fuera del rango 1-5", 0

            # 6 — Cargar existente y detectar duplicados
            try:
                df_exist = pd.read_csv(ruta_clean)
            except FileNotFoundError:
                df_exist = pd.DataFrame(columns=df_nuevo.columns)

            clave = esquema["clave_dup"]
            duplicados = 0
            if clave:
                ids_exist  = set(df_exist[clave].astype(str))
                mask_nueva = ~df_nuevo[clave].astype(str).isin(ids_exist)
                duplicados = (~mask_nueva).sum()
                df_nuevo   = df_nuevo[mask_nueva]
                if len(df_nuevo) == 0:
                    return False, (
                        f"Todos los registros ya existen "
                        f"({duplicados} duplicados detectados)"
                    ), 0

            # 7 — Concatenar y guardar
            df_final = pd.concat([df_exist, df_nuevo], ignore_index=True)
            df_final.to_csv(ruta_clean, index=False)

            msg = f"{len(df_nuevo):,} registros añadidos"
            if duplicados:
                msg += f" ({duplicados} duplicados ignorados)"
            return True, msg, len(df_nuevo)

        # ── Uploader multi-archivo ─────────────────────────────
        st.markdown("#### Sube los archivos del día")
        st.caption("Puedes subir varios a la vez. El sistema detecta el tipo por el nombre del archivo.")

        archivos_subidos = st.file_uploader(
            "Arrastra aquí los CSVs exportados por el TPV",
            type="csv",
            accept_multiple_files=True,
            key="uploader_diario"
        )

        resultados = []
        if archivos_subidos:
            for archivo in archivos_subidos:
                nombre = archivo.name
                if nombre not in MAPEO:
                    resultados.append((nombre, False,
                        f"Nombre de archivo no reconocido. "
                        f"Nombres válidos: {', '.join(MAPEO.keys())}", 0))
                    continue
                ok, msg, filas = procesar_csv(archivo, MAPEO[nombre])
                resultados.append((nombre, ok, msg, filas))

            st.divider()
            filas_totales = 0
            for nombre, ok, msg, filas in resultados:
                etiqueta = MAPEO.get(nombre, {}).get("label", nombre)
                if ok:
                    st.success(f"**{etiqueta}** ({nombre}) — {msg}")
                    filas_totales += filas
                else:
                    st.error(f"**{etiqueta}** ({nombre}) — {msg}")

            if filas_totales > 0:
                st.info(f"Se añadieron **{filas_totales:,} registros** en total.")
                if st.button("Actualizar dashboard con los nuevos datos", type="primary"):
                    with st.spinner(f"Reentrenando modelos con los nuevos datos... (2-3 minutos)"):
                        n = reentrenar_modelos()
                    st.cache_data.clear()
                    st.session_state["plan_data"] = None
                    st.success(f"Dashboard actualizado. {n} modelos reentrenados con los nuevos datos.")
                    st.rerun()

        # ── Estado actual ──────────────────────────────────────
        st.divider()
        st.markdown("#### Estado actual de la base de datos")
        info_archivos = [
            ("Pedidos",        "data/clean/orders.csv"),
            ("Líneas pedido",  "data/clean/items.csv"),
            ("Días P&L",       "data/clean/pnl.csv"),
            ("Clientes",       "data/clean/customers.csv"),
            ("Reseñas",        "data/clean/reviews.csv"),
            ("Staff",          "data/clean/staff.csv"),
            ("Ingredientes",   "data/clean/sushi_ingredients.csv"),
        ]
        cols = st.columns(len(info_archivos))
        for col, (label, ruta) in zip(cols, info_archivos):
            try:
                n = len(pd.read_csv(ruta))
                col.metric(label, f"{n:,}")
            except FileNotFoundError:
                col.metric(label, "—")

    # ══════════════════════════════════════════════════════
    # TAB: NUEVO PRODUCTO EN CARTA
    # ══════════════════════════════════════════════════════
    with tab_producto:
        st.caption(
            "Añade un nuevo plato a la carta. Se actualizará automáticamente "
            "en la calculadora de ingredientes y en el análisis de rentabilidad "
            "en cuanto lleguen los primeros pedidos."
        )

        # Leer ingredientes actuales
        ruta_ing = "data/clean/sushi_ingredients.csv"
        try:
            df_ing = pd.read_csv(ruta_ing)
            df_ing.columns = df_ing.columns.str.strip()
            platos_existentes = set(df_ing["item"].str.strip().str.lower())
        except FileNotFoundError:
            df_ing = pd.DataFrame()
            platos_existentes = set()

        CATS = ["nigiri","roll","sashimi","omakase","side","drink","dessert"]
        MAX_ING = 5

        with st.form("form_nuevo_producto", clear_on_submit=True):
            st.markdown("#### Datos del plato")
            col1, col2 = st.columns(2)
            with col1:
                nombre_plato = st.text_input("Nombre del plato *")
            with col2:
                categoria_plato = st.selectbox("Categoría *", CATS)

            st.markdown("#### Ingredientes")
            st.caption("Mínimo 1 ingrediente. Las cantidades van en gramos (números enteros).")

            ingredientes = []
            for i in range(1, MAX_ING + 1):
                c1, c2 = st.columns([3, 1])
                with c1:
                    ing_nombre = st.text_input(
                        f"Ingrediente {i}" + (" *" if i == 1 else " (opcional)"),
                        key=f"ing_nombre_{i}"
                    )
                with c2:
                    ing_qty = st.number_input(
                        "Gramos",
                        min_value=0, step=1, key=f"ing_qty_{i}"
                    )
                ingredientes.append((ing_nombre, ing_qty))

            submitted = st.form_submit_button(
                "Añadir producto a la carta", type="primary", use_container_width=True
            )

        if submitted:
            # Validaciones
            errores = []
            nombre_limpio = nombre_plato.strip()

            if not nombre_limpio:
                errores.append("El nombre del plato no puede estar vacío.")
            elif nombre_limpio.lower() in platos_existentes:
                errores.append(f"El plato '{nombre_limpio}' ya existe en la carta.")

            ing1_nombre, ing1_qty = ingredientes[0]
            if not ing1_nombre.strip():
                errores.append("El primer ingrediente es obligatorio.")
            elif ing1_qty <= 0:
                errores.append("La cantidad del primer ingrediente debe ser mayor que 0.")

            if errores:
                for e in errores:
                    st.error(e)
            else:
                # Construir nueva fila para sushi_ingredients.csv
                nueva_fila = {"item": nombre_limpio}
                for i, (ing_n, ing_q) in enumerate(ingredientes, start=1):
                    ing_n = ing_n.strip()
                    if ing_n and ing_q > 0:
                        nueva_fila[f"ingredient_{i}"]     = ing_n
                        nueva_fila[f"ingredient_qty_{i}"] = int(ing_q)
                    else:
                        nueva_fila[f"ingredient_{i}"]     = ""
                        nueva_fila[f"ingredient_qty_{i}"] = ""

                # Añadir al CSV y guardar
                df_nuevo_ing = pd.DataFrame([nueva_fila])
                if df_ing.empty:
                    df_ing = df_nuevo_ing
                else:
                    df_ing = pd.concat([df_ing, df_nuevo_ing], ignore_index=True)
                df_ing.to_csv(ruta_ing, index=False)

                # Limpiar caché
                st.cache_data.clear()
                st.session_state["plan_data"] = None

                st.success(f"**{nombre_limpio}** añadido correctamente a la carta.")

                # Informar qué se actualiza automáticamente y qué no
                st.info(
                    "**¿Qué se actualiza automáticamente?**\n\n"
                    "- La calculadora de ingredientes ya incluye este plato\n"
                    "- El análisis de rentabilidad lo mostrará en cuanto haya pedidos\n"
                    "- El cuadrante estratégico lo incorporará con datos reales\n\n"
                    "**¿Qué no se puede hacer todavía?**\n\n"
                    "- La predicción de demanda necesita al menos varias semanas "
                    "de histórico antes de poder predecir este plato con fiabilidad"
                )

                # Mostrar carta actualizada
                st.divider()
                st.markdown("#### Carta actual de ingredientes")
                st.dataframe(
                    pd.read_csv(ruta_ing)[["item"] +
                        [f"ingredient_{i}" for i in range(1, MAX_ING+1)]],
                    use_container_width=True, hide_index=True
                )