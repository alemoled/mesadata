"""
Ejecutar una vez antes de lanzar la app, y cada vez que entren datos nuevos:
    python entrenar_modelos.py
Guarda todos los modelos Prophet entrenados en models/all_models.pkl
"""
import pandas as pd
import pickle
import os
import time
from prophet import Prophet
import warnings
warnings.filterwarnings("ignore")

os.chdir(os.path.dirname(os.path.abspath(__file__)))

RUTA_MODELOS = "models/all_models.pkl"

def fit(ds, y):
    df  = pd.DataFrame({"ds": pd.Series(ds), "y": pd.Series(y)})
    rng = pd.date_range(df["ds"].min(), df["ds"].max(), freq="D")
    df  = (df.set_index("ds")
             .reindex(rng, fill_value=0)
             .reset_index()
             .rename(columns={"index": "ds"}))
    m = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        changepoint_prior_scale=0.05,
        interval_width=0.80
    )
    m.fit(df)
    return m

print("Cargando datos...")
items_raw = pd.read_csv("data/clean/items.csv", parse_dates=["date"])
pnl_raw   = pd.read_csv("data/clean/pnl.csv",   parse_dates=["date"])

daily_items = (
    items_raw.groupby(["date","item"])
    .size().reset_index(name="units")
)
items_unicos = sorted(daily_items["item"].unique())
total = len(items_unicos) + 2  # +2 por revenue y covers

modelos = {}
inicio  = time.time()

print(f"\nEntrenando {total} modelos...\n")

# Ingresos
print(f"[1/{total}] Ingresos (revenue)...")
modelos["__revenue__"] = fit(pnl_raw["date"], pnl_raw["gross_revenue"])

# Clientes
print(f"[2/{total}] Clientes (covers)...")
modelos["__covers__"] = fit(pnl_raw["date"], pnl_raw["covers"])

# Un modelo por plato
for idx, item_name in enumerate(items_unicos, start=3):
    print(f"[{idx}/{total}] {item_name}...")
    df_it = daily_items[daily_items["item"]==item_name][["date","units"]].copy()
    df_it.columns = ["ds","y"]
    modelos[item_name] = fit(df_it["ds"], df_it["y"])

# Guardar en disco
os.makedirs("models", exist_ok=True)
with open(RUTA_MODELOS, "wb") as f:
    pickle.dump(modelos, f)

duracion = time.time() - inicio
print(f"\n {total} modelos guardados en {RUTA_MODELOS}")
print(f"   Tiempo total: {duracion/60:.1f} minutos")
print(f"   Tamaño del archivo: {os.path.getsize(RUTA_MODELOS)/1e6:.1f} MB")
print("\nYa puedes lanzar la app con: streamlit run app.py")