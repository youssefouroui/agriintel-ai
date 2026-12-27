import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

# 1. Charger les données

folder = Path("data/silver/historical_weather")

files = sorted(folder.glob("weather_*.parquet"))

all_data = []

for file in files:

    df = pd.read_parquet(file)

    all_data.append(df)

weather = pd.concat(all_data, ignore_index=True)


# 2. Sélectionner les variables

columns = [
    "temperature",
    "humidity",
    "precipitation"
]

data = weather[columns]


# 3. Calculer la matrice de corrélation

correlation = data.corr(method="pearson")

print("\n===== CORRELATION MATRIX =====")

print(correlation)


# 4. Visualiser la matrice

plt.figure(figsize=(8, 6))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".3f",
    vmin=-1,
    vmax=1,
    center=0,
    linewidths=1
)

plt.title("Matrice de corrélation climatique (2015-2025)")

plt.tight_layout()

plt.savefig("correlation_matrix.png", dpi=200)

plt.close()

print("Correlation matrix saved successfully")
plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=weather,
    x="temperature",
    y="humidity",
    alpha=0.15,
    s=10
)

plt.title("Relation entre température et humidité")

plt.xlabel("Température (°C)")
plt.ylabel("Humidité (%)")

plt.tight_layout()

plt.savefig("temperature_humidity.png", dpi=200)

plt.close()
