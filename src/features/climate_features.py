import pandas as pd
import numpy as np
import logging

from pathlib import Path


# ==========================================
# 1. CONFIGURATION
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

SILVER_PATH = Path("data/silver/historical_weather")

GOLD_PATH = Path("data/gold/climate")

GOLD_PATH.mkdir(parents=True, exist_ok=True)

START_YEAR = 2015
END_YEAR = 2025

# Seuils exploratoires
RAIN_THRESHOLD = 1.0
HOT_THRESHOLD = 30.0
COLD_THRESHOLD = 10.0


# ==========================================
# 2. CHARGEMENT DES DONNEES
# ==========================================

def load_data():

    files = [
        SILVER_PATH / f"weather_{year}.parquet"
        for year in range(START_YEAR, END_YEAR + 1)
    ]

    all_data = []

    for file in files:

        logging.info(f"Loading {file.name}")

        df = pd.read_parquet(file)

        all_data.append(df)

    weather = pd.concat(
        all_data,
        ignore_index=True
    )

    weather["date"] = pd.to_datetime(
        weather["date"]
    )

    weather = weather.sort_values(
        ["city", "date"]
    ).reset_index(drop=True)

    return weather


# ==========================================
# 3. VALIDATION DES DONNEES
# ==========================================

def validate_data(df):

    required_columns = [
        "date",
        "city",
        "temperature",
        "humidity",
        "precipitation",
        "latitude",
        "longitude"
    ]

    if df[required_columns].isnull().any().any():
        raise ValueError("Missing values detected")

    if df.duplicated(["city", "date"]).any():
        raise ValueError("Duplicate observations detected")

    if df["city"].nunique() != 10:
        raise ValueError("Expected 10 cities")

    expected_dates = pd.date_range(
        "2015-01-01",
        "2025-12-31"
    )

    for city, group in df.groupby("city"):

        if set(group["date"]) != set(expected_dates):
            raise ValueError(f"Incomplete dates for {city}")

    if not df["humidity"].between(0, 100).all():
        raise ValueError("Invalid humidity")

    if (df["precipitation"] < 0).any():
        raise ValueError("Invalid precipitation")

    # Examiner les précipitations extrêmes
    extreme_rain = df.nlargest(
        10, "precipitation"
    )

    print("\n===== EXTREME RAINFALL =====")

    print(
        extreme_rain[
            ["date", "city", "precipitation"]
        ].to_string(index=False)
    )

    extreme_rain.to_csv(
        GOLD_PATH / "rainfall_review.csv",
        index=False
    )

    logging.info("Data validation completed")


# ==========================================
# 4. VARIABLES TEMPORELLES
# ==========================================

def create_time_features(df):

    df = df.copy()

    df["year"] = df["date"].dt.year

    df["month"] = df["date"].dt.month

    df["day"] = df["date"].dt.day

    df["day_of_year"] = df["date"].dt.dayofyear

    df["quarter"] = df["date"].dt.quarter

    seasons = {
        12: "Winter",
        1: "Winter",
        2: "Winter",

        3: "Spring",
        4: "Spring",
        5: "Spring",

        6: "Summer",
        7: "Summer",
        8: "Summer",

        9: "Autumn",
        10: "Autumn",
        11: "Autumn"
    }

    df["season"] = df["month"].map(seasons)

    # Décembre appartient à l'hiver suivant
    df["season_year"] = (
        df["year"] +
        (df["month"] == 12).astype(int)
    )

    return df


# ==========================================
# 5. VARIABLES CLIMATIQUES
# ==========================================

def create_climate_features(df):

    df = df.copy()

    # Jour pluvieux
    df["rainy_day"] = (
        df["precipitation"] >= RAIN_THRESHOLD
    ).astype(int)

    # Jour sec
    df["dry_day"] = (
        df["precipitation"] < RAIN_THRESHOLD
    ).astype(int)

    # Jour chaud
    df["hot_day"] = (
        df["temperature"] >= HOT_THRESHOLD
    ).astype(int)

    # Jour froid
    df["cold_day"] = (
        df["temperature"] < COLD_THRESHOLD
    ).astype(int)

    return df


# ==========================================
# 6. CALCUL DES JOURS SECS CONSECUTIFS
# ==========================================

def max_dry_spell(series):

    maximum = 0

    current = 0

    for value in series:

        if value == 1:

            current += 1

            maximum = max(maximum, current)

        else:

            current = 0

    return maximum


# ==========================================
# 7. AGRÉGATION DES VARIABLES
# ==========================================

def aggregate_features(df, group_columns):

    features = df.groupby(
        group_columns
    ).agg(

        latitude=("latitude", "first"),

        longitude=("longitude", "first"),

        observations=("date", "size"),

        avg_temperature=("temperature", "mean"),

        min_temperature=("temperature", "min"),

        max_temperature=("temperature", "max"),

        temperature_std=("temperature", "std"),

        avg_humidity=("humidity", "mean"),

        humidity_std=("humidity", "std"),

        total_rainfall=("precipitation", "sum"),

        avg_rainfall=("precipitation", "mean"),

        max_rainfall=("precipitation", "max"),

        rainy_days=("rainy_day", "sum"),

        dry_days=("dry_day", "sum"),

        hot_days=("hot_day", "sum"),

        cold_days=("cold_day", "sum"),

        max_dry_spell=("dry_day", max_dry_spell)

    ).reset_index()

    # Amplitude thermique des moyennes journalières
    features["temperature_range"] = (
        features["max_temperature"] -
        features["min_temperature"]
    )

    # Pourcentage de jours secs
    features["dry_days_percentage"] = (
        features["dry_days"] /
        features["observations"] * 100
    )

    # Pourcentage de jours pluvieux
    features["rainy_days_percentage"] = (
        features["rainy_days"] /
        features["observations"] * 100
    )

    return features


# ==========================================
# 8. VARIABLES ANNUELLES
# ==========================================

def annual_features(df):

    return aggregate_features(
        df,
        ["city", "year"]
    )


# ==========================================
# 9. VARIABLES MENSUELLES
# ==========================================

def monthly_features(df):

    return aggregate_features(
        df,
        ["city", "year", "month"]
    )


# ==========================================
# 10. VARIABLES SAISONNIERES
# ==========================================

def seasonal_features(df):

    features = aggregate_features(
        df,
        ["city", "season_year", "season"]
    )

    # Exclure les deux hivers incomplets
    incomplete_winter = (
        (features["season"] == "Winter") &
        (features["season_year"].isin([2015, 2026]))
    )

    features = features[
        ~incomplete_winter
    ].reset_index(drop=True)

    return features


# ==========================================
# 11. SAUVEGARDE DES DONNEES
# ==========================================

def save_features(df, filename):

    parquet_path = GOLD_PATH / f"{filename}.parquet"

    csv_path = GOLD_PATH / f"{filename}.csv"

    df.to_parquet(
        parquet_path,
        index=False
    )

    df.to_csv(
        csv_path,
        index=False,
        sep=";",
        encoding="utf-8-sig"
    )

    logging.info(f"Saved {filename}")


# ==========================================
# 12. CONTROLE QUALITE
# ==========================================

def quality_report(df, name):

    print(f"\n===== {name} =====")

    print("Shape:", df.shape)

    print("Cities:", df["city"].nunique())

    print(
        "Missing values:",
        df.isnull().sum().sum()
    )

    print(
        "Duplicates:",
        df.duplicated().sum()
    )

    if not (
        df["dry_days"] + df["rainy_days"]
        == df["observations"]
    ).all():

        raise ValueError("Invalid day counts")

    if (
        df["max_dry_spell"] > df["dry_days"]
    ).any():

        raise ValueError("Invalid dry spell")

    print(df.head().round(2).to_string(index=False))


# ==========================================
# 13. PROGRAMME PRINCIPAL
# ==========================================

def main():

    logging.info("Starting Feature Engineering")

    # Charger les données
    weather = load_data()

    # Vérifier les données
    validate_data(weather)

    # Créer les variables temporelles
    weather = create_time_features(weather)

    # Créer les variables climatiques
    weather = create_climate_features(weather)

    # Construire les datasets
    annual = annual_features(weather)

    monthly = monthly_features(weather)

    seasonal = seasonal_features(weather)

    if len(annual) != 110:
        raise ValueError("Incorrect annual dataset size")

    if len(monthly) != 1320:
        raise ValueError("Incorrect monthly dataset size")

    if len(seasonal) != 430:
        raise ValueError("Incorrect seasonal dataset size")

    # Contrôle qualité
    quality_report(annual, "ANNUAL FEATURES")

    quality_report(monthly, "MONTHLY FEATURES")

    quality_report(seasonal, "SEASONAL FEATURES")

    # Sauvegarder
    save_features(annual, "annual_climate")

    save_features(monthly, "monthly_climate")

    save_features(seasonal, "seasonal_climate")

    # Exemple Beni Mellal
    beni_mellal = annual[
        annual["city"] == "beni_mellal"
    ]

    print("\n===== BENI MELLAL =====")

    print(
        beni_mellal[
            [
                "year",
                "avg_temperature",
                "avg_humidity",
                "total_rainfall",
                "dry_days",
                "rainy_days",
                "hot_days",
                "max_dry_spell"
            ]
        ].round(2).to_string(index=False)
    )

    # Rapport final
    print("\n===================================")
    print("     FEATURE ENGINEERING REPORT")
    print("===================================")

    print("Daily observations:", len(weather))

    print("Annual observations:", len(annual))

    print("Monthly observations:", len(monthly))

    print("Seasonal observations:", len(seasonal))

    print("Cities:", weather["city"].nunique())

    print("Output folder:", GOLD_PATH)

    print("Feature Engineering completed")

    print("===================================")


if __name__ == "__main__":
    main()
