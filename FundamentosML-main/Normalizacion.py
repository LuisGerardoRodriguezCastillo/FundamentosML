import pandas as pd

df = pd.read_csv("Salud.csv")

# Normalización Min-Max (0 a 1) para las variables numéricas
if df["edad"].max() != df["edad"].min():
    df["edad_norm"] = (df["edad"] - df["edad"].min()) / (
        df["edad"].max() - df["edad"].min()
    )

if df["ejercicio_min_semana"].max() != df["ejercicio_min_semana"].min():
    df["ejercicio_norm"] = (df["ejercicio_min_semana"] - df["ejercicio_min_semana"].min()) / (
        df["ejercicio_min_semana"].max() - df["ejercicio_min_semana"].min()
    )

if df["frecuencia_cardiaca_reposo"].max() != df["frecuencia_cardiaca_reposo"].min():
    df["frecuencia_norm"] = (df["frecuencia_cardiaca_reposo"] - df["frecuencia_cardiaca_reposo"].min()) / (
        df["frecuencia_cardiaca_reposo"].max() - df["frecuencia_cardiaca_reposo"].min()
    )

# Normalización de texto para la columna categórica ('genero')
df["genero_norm"] = (
    df["genero"]
    .astype(str)
    .str.lower()
    .str.strip()
    .str.replace("[áàäâ]", "a", regex=True)
    .str.replace("[éèëê]", "e", regex=True)
    .str.replace("[íìïî]", "i", regex=True)
    .str.replace("[óòöô]", "o", regex=True)
    .str.replace("[úùüû]", "u", regex=True)
    .str.replace("[^a-z0-9 ]", "", regex=True)
)

# Estandarización (Z-score: media 0, desviación estándar 1)
df["edad_estandarizada"] = (
    df["edad"] - df["edad"].mean()
) / df["edad"].std()

df["ejercicio_estandarizado"] = (
    df["ejercicio_min_semana"] - df["ejercicio_min_semana"].mean()
) / df["ejercicio_min_semana"].std()

df["frecuencia_estandarizada"] = (
    df["frecuencia_cardiaca_reposo"] - df["frecuencia_cardiaca_reposo"].mean()
) / df["frecuencia_cardiaca_reposo"].std()

df.to_csv("salud_normalizados.csv", index=False)

