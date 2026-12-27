import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score


# ==========================================
# 1. CONFIGURATION
# ==========================================

CITY = "beni_mellal"

SILVER_PATH = Path("data/silver/historical_weather")

OUTPUT_PATH = Path("results/train_test")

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

print("Dataset shape:", weather.shape)


# ==========================================
# 3. SELECTION DE LA VILLE
# ==========================================

city_data = weather[
    weather["city"] == CITY
].copy()

city_data["date"] = pd.to_datetime(city_data["date"])

city_data["year"] = city_data["date"].dt.year

if city_data.empty:
    raise ValueError("City not found")


# ==========================================
# 4. AGRÉGATION ANNUELLE
# ==========================================

annual = city_data.groupby("year")[
    "temperature"
].mean().reset_index()

annual = annual.sort_values("year")

if annual["year"].tolist() != list(range(2015, 2026)):
    raise ValueError("Incomplete years")

if annual["temperature"].isnull().any():
    raise ValueError("Missing annual temperature")

print("\n===== ANNUAL DATA =====")

print(annual.to_string(index=False))


# ==========================================
# 5. TRAIN / TEST SPLIT
# ==========================================

train = annual[
    annual["year"] <= 2022
].copy()

test = annual[
    annual["year"] >= 2023
].copy()

X_train = train[["year"]]

Y_train = train["temperature"]

X_test = test[["year"]]

Y_test = test["temperature"]


print("\n===== TRAINING DATA =====")

print(train.to_string(index=False))

print("\n===== TESTING DATA =====")

print(test.to_string(index=False))

print("\n===== SHAPES =====")

print("X_train:", X_train.shape)
print("Y_train:", Y_train.shape)

print("X_test:", X_test.shape)
print("Y_test:", Y_test.shape)


# ==========================================
# 6. CREATION DU MODELE
# ==========================================

model = LinearRegression()


# ==========================================
# 7. ENTRAINEMENT
# ==========================================

model.fit(X_train, Y_train)

b0 = model.intercept_

b1 = model.coef_[0]

print("\n===== MODEL PARAMETERS =====")

print("Beta 0:", b0)

print("Beta 1:", b1)

print(f"Equation: Y = {b0:.6f} + ({b1:.6f}) * X")


# ==========================================
# 8. PREDICTIONS
# ==========================================

Y_train_pred = model.predict(X_train)

Y_test_pred = model.predict(X_test)


# ==========================================
# 9. RESULTATS DES PREDICTIONS
# ==========================================

results = pd.DataFrame({

    "Year": X_test["year"].to_numpy(),

    "Actual": Y_test.to_numpy(),

    "Predicted": Y_test_pred,

    "Error": Y_test.to_numpy() - Y_test_pred,

    "Absolute_error": np.abs(
        Y_test.to_numpy() - Y_test_pred
    )

})

print("\n===== PREDICTION RESULTS =====")

print(results.round(4).to_string(index=False))


# ==========================================
# 10. FONCTION D'EVALUATION
# ==========================================

def evaluate_model(y_true, y_pred):

    mae = mean_absolute_error(y_true, y_pred)

    mse = mean_squared_error(y_true, y_pred)

    rmse = np.sqrt(mse)

    r2 = r2_score(y_true, y_pred)

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    }


# ==========================================
# 11. EVALUATION TRAIN ET TEST
# ==========================================

train_metrics = evaluate_model(
    Y_train,
    Y_train_pred
)

test_metrics = evaluate_model(
    Y_test,
    Y_test_pred
)


# ==========================================
# 12. MODELE DE REFERENCE - BASELINE
# ==========================================

baseline_predictions = np.full(
    len(Y_test),
    Y_train.mean()
)

baseline_metrics = evaluate_model(
    Y_test,
    baseline_predictions
)


# ==========================================
# 13. COMPARAISON DES RESULTATS
# ==========================================

comparison = pd.DataFrame({

    "Train": train_metrics,

    "Test": test_metrics,

    "Baseline_Test": baseline_metrics

})

print("\n===== MODEL COMPARISON =====")

print(comparison.round(5))


# ==========================================
# 14. INTERPRETATION AUTOMATIQUE
# ==========================================

print("\n===== MODEL ANALYSIS =====")

if test_metrics["RMSE"] < baseline_metrics["RMSE"]:

    print("Regression performs better than baseline")

else:

    print("Regression does not outperform baseline")

if test_metrics["R2"] < 0:

    print("Warning: Negative test R2")

if b1 > 0:

    print("Increasing temperature trend in training data")

elif b1 < 0:

    print("Decreasing temperature trend in training data")

else:

    print("No linear trend")


# ==========================================
# 15. VISUALISATION TRAIN / TEST
# ==========================================

plt.figure(figsize=(13, 7))

plt.scatter(
    X_train["year"],
    Y_train,
    color="blue",
    s=90,
    label="Training data"
)

plt.scatter(
    X_test["year"],
    Y_test,
    color="green",
    s=90,
    label="Actual test data"
)

plt.plot(
    X_train["year"],
    Y_train_pred,
    color="red",
    linewidth=2,
    label="Training regression"
)

plt.plot(
    X_test["year"],
    Y_test_pred,
    color="orange",
    linestyle="--",
    marker="o",
    linewidth=2,
    label="Test predictions"
)

plt.axvline(
    x=2022.5,
    color="black",
    linestyle=":",
    label="Train/Test separation"
)

plt.title("Train vs Test - Beni Mellal")

plt.xlabel("Year")

plt.ylabel("Temperature (°C)")

plt.xticks(range(2015, 2026))

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "train_test_regression.png",
    dpi=200
)

plt.close()


# ==========================================
# 16. COMPARAISON REEL ET PREDICTION
# ==========================================

results.plot(
    x="Year",
    y=["Actual", "Predicted"],
    kind="bar",
    figsize=(10, 6),
    color=["green", "orange"]
)

plt.title("Actual vs Predicted Temperature")

plt.xlabel("Year")

plt.ylabel("Temperature (°C)")

plt.xticks(rotation=0)

plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "actual_vs_predicted.png",
    dpi=200
)

plt.close()


# ==========================================
# 17. EXPORT DES RESULTATS
# ==========================================

results.to_csv(
    OUTPUT_PATH / "predictions.csv",
    index=False,
    sep=";",
    encoding="utf-8-sig"
)

comparison.to_csv(
    OUTPUT_PATH / "metrics.csv",
    sep=";",
    encoding="utf-8-sig"
)


# ==========================================
# 18. RAPPORT FINAL
# ==========================================

print("\n===================================")
print("       AGRIINTEL AI REPORT")
print("===================================")

print("City:", CITY)

print("Training observations:", len(train))

print("Testing observations:", len(test))

print("Beta 0:", round(b0, 6))

print("Beta 1:", round(b1, 6))

print("Train RMSE:", round(train_metrics["RMSE"], 6))

print("Test RMSE:", round(test_metrics["RMSE"], 6))

print("Train R2:", round(train_metrics["R2"], 6))

print("Test R2:", round(test_metrics["R2"], 6))

print("Test MAE:", round(test_metrics["MAE"], 6))

print("Baseline RMSE:", round(baseline_metrics["RMSE"], 6))

print("Results saved successfully")

print("===================================")
