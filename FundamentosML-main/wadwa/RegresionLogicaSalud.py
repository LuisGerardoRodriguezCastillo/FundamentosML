import pandas as pd
from sklearn.linear_model import LogisticRegression

# ---------------------------------------------------------------
# Carga de datos
# ---------------------------------------------------------------
df = pd.read_csv("SaludEntrenamiento.csv", encoding="utf-8-sig")
prueba = pd.read_csv("SaludPrueba.csv", encoding="utf-8-sig")

# Lista de columnas predictoras (atributos) y variable objetivo
atributos = ["edad", "genero", "ejercicio_min_semana", "frecuencia_cardiaca_reposo"]
columna_clase = "riesgo_alto"

# ---------------------------------------------------------------
# Limpieza y codificación
# ---------------------------------------------------------------
mapeo_genero = {"M": 0, "MASCULINO": 0, "F": 1, "FEMENINO": 1}
for datos in (df, prueba):
    datos["genero"] = (datos["genero"].astype(str).str.strip().str.upper()
                       .map(mapeo_genero))
    # Convierte a número las demás columnas (lo que no sea numérico pasa a NaN)
    for col in ["edad", "ejercicio_min_semana", "frecuencia_cardiaca_reposo"]:
        datos[col] = pd.to_numeric(datos[col], errors="coerce")

# Diagnóstico: cuántos valores faltantes hay por columna
print("NaN en entrenamiento:\n", df[atributos + [columna_clase]].isna().sum())
print("NaN en prueba:\n", prueba[atributos].isna().sum())
print()

# Elimina filas con datos faltantes
df = df.dropna(subset=atributos + [columna_clase]).reset_index(drop=True)
prueba = prueba.dropna(subset=atributos).reset_index(drop=True)

# ---------------------------------------------------------------
# Entrenamiento: un modelo "clase vs. resto" por cada clase
# ---------------------------------------------------------------
clases_unicas = df[columna_clase].astype(str).str.strip().unique()
sub_dataframes, modelos = {}, {}

for clase in clases_unicas:
    sub_df = df.copy()
    sub_df[columna_clase] = sub_df[columna_clase].apply(
        lambda x: "si" if str(x).strip() == str(clase) else "no")
    sub_dataframes[clase] = sub_df

    X = sub_df[atributos].values
    y = (sub_df[columna_clase] == "si").astype(int).values  # si=1, no=0

    modelo = LogisticRegression(max_iter=1000)
    modelo.fit(X, y)
    modelos[clase] = modelo

# ---------------------------------------------------------------
# Casos de prueba
# ---------------------------------------------------------------
nuevos = prueba[atributos].copy()
clase_real = prueba[columna_clase].astype(str).str.strip()

# Predicción: gana el modelo con mayor probabilidad de "si"
probabilidades = pd.DataFrame(
    {c: m.predict_proba(nuevos[atributos].values)[:, 1] for c, m in modelos.items()})
nuevos["Riesgo_predicho"] = probabilidades.idxmax(axis=1)
nuevos["Riesgo_real"] = clase_real
nuevos["Acerto"] = nuevos["Riesgo_predicho"] == nuevos["Riesgo_real"]

# ---------------------------------------------------------------
# Resultados por modelo
# ---------------------------------------------------------------
for clase, modelo in modelos.items():
    proba = modelo.predict_proba(nuevos[atributos].values)  # [P(no), P(si)]

    print("=" * 50)
    print(f"SUB-DATAFRAME: {clase} vs. resto")
    print("=" * 50)
    print("Intercepto:", modelo.intercept_[0])

    print("Coeficientes:")
    for nombre, coef in zip(atributos, modelo.coef_[0]):
        print(f"  {nombre}: {coef:.4f}")

    print("Probabilidades por caso nuevo:")
    for i, (p_no, p_si) in enumerate(proba):
        print(f"  Caso {i}: P(no) = {p_no:.4f} | P(si) = {p_si:.4f}")
    print()

print("=" * 50)
print("PREDICCIÓN FINAL")
print("=" * 50)
print(nuevos.to_string())
print(f"\nAciertos: {nuevos['Acerto'].sum()} de {len(nuevos)}")
print(f"Precisión: {nuevos['Acerto'].mean():.2%}")