import pandas as pd
import os

# ── Carga ──────────────────────────────────────────────────────
os.chdir(os.path.dirname(os.path.abspath(__file__)))

items = pd.read_csv("data/clean/items.csv")

# ── Items únicos ordenados alfabéticamente ────────────────────
items_unicos = sorted(items['item'].dropna().unique())
print(f"Items únicos encontrados: {len(items_unicos)}")

# ── Estructura del CSV de ingredientes ───────────────────────
# 5 ingredientes máximo por item
# ingredient_1 e ingredient_qty_1 nunca pueden ser nulos (lo rellena cliente)
# Los demás pueden quedar vacíos

MAX_INGREDIENTES = 5

columnas = ['item']
for i in range(1, MAX_INGREDIENTES + 1):
    columnas.append(f'ingredient_{i}')
    columnas.append(f'ingredient_qty_{i}')

# ── Crear DataFrame vacío con todos los items ─────────────────
filas = []
for item in items_unicos:
    fila = {'item': item}
    for i in range(1, MAX_INGREDIENTES + 1):
        fila[f'ingredient_{i}']     = ''
        fila[f'ingredient_qty_{i}'] = ''
    filas.append(fila)

df_ingredientes = pd.DataFrame(filas, columns=columnas)

# ── Guardar ────────────────────────────────────────────────────
output_path = "data/sushi_ingredients.csv"
df_ingredientes.to_csv(output_path, index=False)

print(f"\n CSV generado en: {output_path}")
print(f"   Filas: {len(df_ingredientes)}")
print(f"   Columnas: {list(df_ingredientes.columns)}")
print(f"\nPrimeras filas:")
print(df_ingredientes.head(10).to_string(index=False))

print("\n️  Recuerda al rellenar:")
print("   - ingredient_1 e ingredient_qty_1 NUNCA pueden quedar vacíos")
print("   - ingredient_qty debe ser un número entero (gramos)")
print("   - Los ingredientes 2-5 pueden quedar vacíos si el item tiene menos")