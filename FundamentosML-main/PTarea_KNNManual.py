import statistics
import pandas as pd

df = pd.read_csv(
    "datos_ventas.csv",
    sep=None,
    engine="python",
    header=None,
    names=["Ventas", "Ganancias", "Caso"],
)

print(df.head(3))
pd.set_option("display.max_rows", None)

nuevo_caso = {"Ventas": -4, "Ganancias": 10}

df["Distancia"] = (
    (df["Ventas"] - nuevo_caso["Ventas"]) ** 2
    + (df["Ganancias"] - nuevo_caso["Ganancias"]) ** 2
) ** 0.5

print("RESULTADOS DE LA DISTANCIA EUCLIDIANA EN TODOS LOS REGISTROS")
print(df)

df_ordenado = df.sort_values(by="Distancia")
print("\nREGISTROS ORDENADOS DE MENOR A MAYOR DISTANCIA")
print(df_ordenado)

N = len(df)
K = int(N**0.5)

k_vecinos = df_ordenado.head(K)
clase_predicha = statistics.mode(k_vecinos["Caso"])

print("\nRESULTADO FINAL")
print(f"Total de registros N: {N}")
print(f"Valor de K: {K}")
print(f"Clase predicha por la Moda: {clase_predicha}")