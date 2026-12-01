import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

archivo = pd.read_csv("Salud.csv")
print(archivo)

#devuelve el nombre de las columnas del dataframe
#columns = archivo.columns
#prints(columns)

columns = ["edad", "ejercicio_min_semana"]

print("Metricas estadísticas: ")
for col in columns:
    print("Columna analizada: " + col)
    min = archivo[col].min()
    max = archivo[col].max()
    promedio = np.mean(archivo[col])
    desvstd = np.std(archivo[col])
    print("Min: " + str(min))
    print("Max: " + str(max))
    print("Promedio: " + str(promedio))
    print("Desvstd: " + str(desvstd))
    print()

    archivo.boxplot(column=col)
    plt.show()