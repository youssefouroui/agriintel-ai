import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

folder = Path("data/silver/historical_weather")

files = sorted(folder.glob("*.parquet"))

if len(files) != 11:
    raise ValueError("Expected 11 Parquet files")

all_data = []

for file in files:

    df = pd.read_parquet(file)

    all_data.append(df)

weather = pd.concat(all_data, ignore_index=True)

print(weather.head())

print(weather.shape)

print(weather.describe())

weather.info()
# Température moyenne par ville
print(
    weather.groupby("city")["temperature"]
    .mean()
    .sort_values(ascending=False)
)
temperature = weather.groupby("city")["temperature"].mean()

temperature = temperature.sort_values(ascending=False)

plt.figure(figsize=(12, 6))

temperature.plot(kind="bar", color="seagreen")

plt.title("Température moyenne par ville (2015-2025)")
plt.xlabel("Ville")
plt.ylabel("Température (°C)")
plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig("temperature_by_city.png", dpi=150)

plt.show()
