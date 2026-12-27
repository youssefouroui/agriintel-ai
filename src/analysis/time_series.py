import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

folder = Path("data/silver/historical_weather")

files = sorted(folder.glob("weather_*.parquet"))

all_data = []

for file in files:

    df = pd.read_parquet(file)

    all_data.append(df)

weather = pd.concat(all_data, ignore_index=True)

print(weather.shape)
weather["year"] = weather["date"].dt.year

weather["month"] = weather["date"].dt.month

print(weather.head())
annual_weather = weather.groupby(
    ["city", "year"]
).agg(
    avg_temperature=("temperature", "mean"),
    min_temperature=("temperature", "min"),
    max_temperature=("temperature", "max"),
    avg_humidity=("humidity", "mean"),
    total_precipitation=("precipitation", "sum")
).reset_index()

print(annual_weather.head(15))

print(annual_weather.shape)
plt.figure(figsize=(14, 7))

sns.lineplot(
    data=annual_weather,
    x="year",
    y="avg_temperature",
    hue="city",
    marker="o"
)

plt.title("Évolution des températures moyennes (2015-2025)")

plt.xlabel("Année")
plt.ylabel("Température moyenne (°C)")

plt.xticks(range(2015, 2026))

plt.grid(alpha=0.3)

plt.legend(
    title="Ville",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

plt.tight_layout()

plt.savefig("temperature_evolution.png", dpi=200)

plt.close()
beni_mellal = annual_weather[
    annual_weather["city"] == "beni_mellal"
]

print("\n===== BENI MELLAL =====")

print(beni_mellal.to_string(index=False))
plt.figure(figsize=(12, 6))

plt.bar(
    beni_mellal["year"],
    beni_mellal["total_precipitation"],
    color="steelblue"
)

plt.title("Précipitations annuelles à Béni Mellal")

plt.xlabel("Année")
plt.ylabel("Précipitations cumulées (mm)")

plt.xticks(range(2015, 2026))

plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig("beni_mellal_rainfall.png", dpi=200)

plt.close()

hottest_year = beni_mellal.loc[
    beni_mellal["avg_temperature"].idxmax()
]

driest_year = beni_mellal.loc[
    beni_mellal["total_precipitation"].idxmin()
]

wettest_year = beni_mellal.loc[
    beni_mellal["total_precipitation"].idxmax()
]

print("\n===== HOTTEST YEAR =====")
print(hottest_year)

print("\n===== DRIEST YEAR =====")
print(driest_year)

print("\n===== WETTEST YEAR =====")
print(wettest_year)
