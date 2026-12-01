import pandas as pd
import numpy as np

# Cargar el dataframe
archivo = pd.read_csv("Salud.csv")

print(archivo)

# Devuelve el nombre de las columnas del dataframe
columns = archivo.columns
print("Columnas del dataframe:")
print(columns)

print("\nDatos de la columna ejercicio_min_semana:")
df_ejercicio = archivo["ejercicio_min_semana"]
print(df_ejercicio)

print("\nMenor número de minutos de ejercicio:")
print(min(df_ejercicio))

print("\nMayor número de minutos de ejercicio:")
print(max(df_ejercicio))

print("\nPromedio de minutos de ejercicio:")
print(np.mean(df_ejercicio))

print("\nDesviación estándar de los minutos de ejercicio:")
print(np.std(df_ejercicio))