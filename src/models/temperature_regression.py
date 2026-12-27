import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import r2_score


# ==========================================
# 1. CONFIGURATION
# ==========================================

SILVER_PATH = Path("data/silver/historical_weather")

CITY = "beni_mellal"

OUTPUT_PATH = Path("results/regression")

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. CHARGEMENT DES DONNEES
# ==========================================

files = sorted(SILVER_PATH.glob("weather_*.parquet"))

if len(files) != 11:
    raise ValueError("Expected 11 Parquet files")

all_data = []

for file in files:

    df = pd.read_parquet(file)

    all_data.append(df)

weather = pd.concat(all_data, ignore_index=True)

print("\n===== DATASET INFORMATION =====")

print("Shape:", weather.shape)

print("Cities:", weather["city"].nunique())

print("Missing values:")

print(weather.isnull().sum())


# ==========================================
# 3. SELECTION DE LA VILLE
# ==========================================

city_data = weather[
    weather["city"] == CITY
].copy()

if city_data.empty:
    raise ValueError(f"City not found: {CITY}")

city_data["date"] = pd.to_datetime(city_data["date"])

city_data["year"] = city_data["date"].dt.year


# ==========================================
# 4. CALCUL DES MOYENNES ANNUELLES
# ==========================================

annual = city_data.groupby("year")[
    "temperature"
].mean().reset_index()

annual = annual.sort_values("year")

if annual["temperature"].isnull().any():
    raise ValueError("Missing annual temperature")

if annual["year"].tolist() != list(range(2015, 2026)):
    raise ValueError("Incomplete years")

print("\n===== ANNUAL TEMPERATURE =====")

print(annual.to_string(index=False))


# ==========================================
# 5. DEFINITION DE X ET Y
# ==========================================

X = annual["year"].to_numpy()

Y = annual["temperature"].to_numpy()

n = len(X)

print("\n===== VARIABLES =====")

print("X =", X)

print("Y =", Y)

print("Number of observations:", n)


# ==========================================
# 6. CALCUL MANUEL DE LA REGRESSION
# ==========================================

# Calcul des moyennes

x_mean = np.mean(X)

y_mean = np.mean(Y)

print("\n===== MEANS =====")

print("X mean:", x_mean)

print("Y mean:", y_mean)


# Calcul de Beta 1

numerator = np.sum(
    (X - x_mean) * (Y - y_mean)
)

denominator = np.sum(
    (X - x_mean) ** 2
)

b1 = numerator / denominator


# Calcul de Beta 0

b0 = y_mean - b1 * x_mean


print("\n===== MANUAL REGRESSION =====")

print("Numerator:", numerator)

print("Denominator:", denominator)

print("Beta 0:", b0)

print("Beta 1:", b1)

print(f"Equation: Y_hat = {b0:.6f} + ({b1:.6f}) * X")


# ==========================================
# 7. CALCUL DES VALEURS ESTIMEES
# ==========================================

Y_hat = b0 + b1 * X

print("\n===== ESTIMATED VALUES =====")

print(Y_hat)


# ==========================================
# 8. CALCUL DES RESIDUS
# ==========================================

residuals = Y - Y_hat

print("\n===== RESIDUALS =====")

print(residuals)


# ==========================================
# 9. TABLEAU DE CALCUL MATHEMATIQUE
# ==========================================

calculation_table = pd.DataFrame({

    "X": X,

    "Y": Y,

    "X-Xmean": X - x_mean,

    "Y-Ymean": Y - y_mean,

    "Product": (X - x_mean) * (Y - y_mean),

    "X_squared": (X - x_mean) ** 2,

    "Y_hat": Y_hat,

    "Residual": residuals,

    "Residual_squared": residuals ** 2

})

print("\n===== CALCULATION TABLE =====")

print(calculation_table.round(4).to_string(index=False))


# ==========================================
# 10. CALCUL DE LA CORRELATION
# ==========================================

r = np.corrcoef(X, Y)[0, 1]

print("\n===== CORRELATION =====")

print("Pearson correlation:", r)

print("R squared:", r ** 2)


# ==========================================
# 11. MACHINE LEARNING AVEC SCIKIT-LEARN
# ==========================================

X_model = X.reshape(-1, 1)

model = LinearRegression()

model.fit(X_model, Y)

predictions = model.predict(X_model)

print("\n===== SCIKIT-LEARN MODEL =====")

print("Beta 0:", model.intercept_)

print("Beta 1:", model.coef_[0])

print("Predictions:", predictions)


# ==========================================
# 12. COMPARAISON DES DEUX METHODES
# ==========================================

print("\n===== MODEL COMPARISON =====")

print(
    "Same Beta 0:",
    np.isclose(b0, model.intercept_)
)

print(
    "Same Beta 1:",
    np.isclose(b1, model.coef_[0])
)

print(
    "Same predictions:",
    np.allclose(Y_hat, predictions)
)


# ==========================================
# 13. EVALUATION DU MODELE
# ==========================================

mae = mean_absolute_error(Y, predictions)

mse = mean_squared_error(Y, predictions)

rmse = np.sqrt(mse)

r2 = r2_score(Y, predictions)

print("\n===== MODEL METRICS =====")

print(f"MAE  : {mae:.6f}")

print(f"MSE  : {mse:.6f}")

print(f"RMSE : {rmse:.6f}")

print(f"R²   : {r2:.6f}")


# ==========================================
# 14. INTERPRETATION AUTOMATIQUE
# ==========================================

print("\n===== TEMPERATURE TREND =====")

if b1 > 0:

    print("Increasing temperature trend")

elif b1 < 0:

    print("Decreasing temperature trend")

else:

    print("No linear trend")

print(f"Estimated annual variation: {b1:.4f} °C/year")

print(f"Estimated variation per decade: {b1 * 10:.4f} °C")


# ==========================================
# 15. EXTRAPOLATION EXPERIMENTALE
# ==========================================

future_years = np.array([
    2026,
    2027,
    2028,
    2029,
    2030
]).reshape(-1, 1)

future_predictions = model.predict(future_years)

future_results = pd.DataFrame({

    "Year": future_years.flatten(),

    "Estimated_temperature": future_predictions

})

print("\n===== EXPERIMENTAL EXTRAPOLATION =====")

print(future_results.round(3).to_string(index=False))

print("Warning: These estimates are not validated forecasts.")


# ==========================================
# 16. GRAPHIQUE DE REGRESSION LINEAIRE
# ==========================================

plt.figure(figsize=(12, 6))

plt.scatter(
    X,
    Y,
    color="blue",
    s=80,
    label="Observed temperature"
)

plt.plot(
    X,
    predictions,
    color="red",
    linewidth=2,
    label="Regression line"
)

plt.title(
    f"Linear Regression - {CITY}\n"
    f"R² = {r2:.4f} | Slope = {b1:.4f}"
)

plt.xlabel("Year")

plt.ylabel("Temperature (°C)")

plt.xticks(X)

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "temperature_regression.png",
    dpi=200
)

plt.close()


# ==========================================
# 17. GRAPHIQUE DES RESIDUS
# ==========================================

plt.figure(figsize=(12, 6))

plt.scatter(
    X,
    residuals,
    color="purple",
    s=80
)

plt.axhline(
    y=0,
    color="red",
    linestyle="--"
)

plt.title("Regression Residuals")

plt.xlabel("Year")

plt.ylabel("Residual (°C)")

plt.xticks(X)

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "residuals.png",
    dpi=200
)

plt.close()


# ==========================================
# 18. GRAPHIQUE DES ESTIMATIONS FUTURES
# ==========================================

plt.figure(figsize=(12, 6))

plt.scatter(
    X,
    Y,
    color="blue",
    label="Observed temperature"
)

plt.plot(
    X,
    predictions,
    color="red",
    label="Regression line"
)

plt.plot(
    future_years.flatten(),
    future_predictions,
    color="green",
    linestyle="--",
    marker="o",
    label="Experimental extrapolation"
)

plt.title("Temperature Trend and Extrapolation")

plt.xlabel("Year")

plt.ylabel("Temperature (°C)")

plt.xticks(range(2015, 2031), rotation=45)

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "future_temperature.png",
    dpi=200
)

plt.close()


# ==========================================
# 19. EXPORTER LES RESULTATS CSV
# ==========================================

calculation_table.to_csv(
    OUTPUT_PATH / "regression_calculations.csv",
    index=False,
    sep=";",
    encoding="utf-8-sig"
)

future_results.to_csv(
    OUTPUT_PATH / "future_predictions.csv",
    index=False,
    sep=";",
    encoding="utf-8-sig"
)


# ==========================================
# 20. RAPPORT FINAL
# ==========================================

print("\n====================================")
print("        AGRIINTEL AI REPORT")
print("====================================")

print("City:", CITY)

print("Daily observations:", len(city_data))

print("Annual observations:", n)

print("Beta 0:", round(b0, 6))

print("Beta 1:", round(b1, 6))

print("Correlation:", round(r, 6))

print("MAE:", round(mae, 6))

print("MSE:", round(mse, 6))

print("RMSE:", round(rmse, 6))

print("R²:", round(r2, 6))

print("Results saved in:", OUTPUT_PATH)

print("====================================")
