import pandas as pd
import json
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

BRONZE_PATH = Path("data/bronze/nasa_power")
SILVER_PATH = Path("data/silver/historical_weather")

START_YEAR = 2015
END_YEAR = 2025


# 1. Lire un fichier JSON
def process_file(file_path):

    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    weather = data["properties"]["parameter"]

    df = pd.DataFrame(weather)

    df = df.reset_index()

    df = df.rename(columns={
        "index": "date",
        "T2M": "temperature",
        "RH2M": "humidity",
        "PRECTOTCORR": "precipitation"
    })

    df["date"] = pd.to_datetime(
        df["date"], format="%Y%m%d"
    )

    # Extraire le nom de la ville
    city = file_path.stem.rsplit("_", 1)[0]

    df["city"] = city

    # Coordonnées géographiques
    coordinates = data["geometry"]["coordinates"]

    df["longitude"] = coordinates[0]
    df["latitude"] = coordinates[1]

    # Remplacer les valeurs manquantes de NASA
    columns = ["temperature", "humidity", "precipitation"]

    fill_value = data["header"]["fill_value"]

    df[columns] = df[columns].replace(
        fill_value, float("nan")
    )

    return df


# 2. Nettoyer les données
def clean_data(df):

    df = df.drop_duplicates().copy()

    df.loc[
        ~df["humidity"].between(0, 100),
        "humidity"
    ] = float("nan")

    df.loc[
        df["precipitation"] < 0,
        "precipitation"
    ] = float("nan")

    df = df.sort_values(["city", "date"])

    df = df.reset_index(drop=True)

    return df


# 3. Vérifier la qualité
def validate_data(df, year):

    expected_dates = pd.date_range(
        start=f"{year}-01-01",
        end=f"{year}-12-31"
    )

    expected_rows = len(expected_dates) * 10

    if len(df) != expected_rows:
        raise ValueError(f"Incorrect row count for {year}")

    if df["city"].nunique() != 10:
        raise ValueError(f"Incorrect city count for {year}")

    if df.duplicated(["city", "date"]).any():
        raise ValueError(f"Duplicates detected for {year}")

    for city, group in df.groupby("city"):

        if set(group["date"]) != set(expected_dates):
            raise ValueError(f"Invalid dates: {city} - {year}")

    logging.info(f"Validation passed for {year}")


# 4. Traiter une année
def process_year(year):

    folder = BRONZE_PATH / str(year)

    files = sorted(folder.glob(f"*_{year}.json"))

    logging.info(f"Year {year}: {len(files)} files")

    if len(files) != 10:
        raise ValueError(f"Expected 10 files for {year}")

    all_data = []

    for file_path in files:

        df = process_file(file_path)

        all_data.append(df)

    # Fusion des 10 villes
    final_df = pd.concat(all_data, ignore_index=True)

    # Nettoyage
    final_df = clean_data(final_df)

    # Validation
    validate_data(final_df, year)

    # Sauvegarde
    output = SILVER_PATH / f"weather_{year}.parquet"

    final_df.to_parquet(output, index=False)

    logging.info(f"Saved {output}")

    return final_df


# 5. Programme principal
def main():

    SILVER_PATH.mkdir(parents=True, exist_ok=True)

    total_rows = 0
    total_missing = 0

    for year in range(START_YEAR, END_YEAR + 1):

        df = process_year(year)

        total_rows += len(df)

        total_missing += df.isnull().sum().sum()

        print(f"Year: {year} | Rows: {len(df)}")

    print("\n===== SILVER REPORT =====")

    print("Total years:", END_YEAR - START_YEAR + 1)
    print("Total rows:", total_rows)
    print("Missing values:", total_missing)


if __name__ == "__main__":
    main()

