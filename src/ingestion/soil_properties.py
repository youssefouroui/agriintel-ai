import json
import logging
import math
import time

import pandas as pd

from pathlib import Path

from soilgrids import get_soil_value


# ==========================================
# 1. CONFIGURATION
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

CITY = "beni_mellal_test"

LATITUDE = 32.40
LONGITUDE = -6.45

BRONZE_PATH = Path("data/bronze/soilgrids")

SILVER_PATH = Path("data/silver/soilgrids")

BRONZE_PATH.mkdir(parents=True, exist_ok=True)

SILVER_PATH.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. PROPRIETES DU SOL
# ==========================================

PROPERTIES = {

    "phh2o": {
        "name": "ph",
        "factor": 10,
        "unit": "pH"
    },

    "nitrogen": {
        "name": "nitrogen",
        "factor": 100,
        "unit": "g/kg"
    },

    "clay": {
        "name": "clay",
        "factor": 10,
        "unit": "%"
    },

    "sand": {
        "name": "sand",
        "factor": 10,
        "unit": "%"
    },

    "silt": {
        "name": "silt",
        "factor": 10,
        "unit": "%"
    },

    "soc": {
        "name": "organic_carbon",
        "factor": 10,
        "unit": "g/kg"
    }
}


# ==========================================
# 3. PROFONDEURS
# ==========================================

DEPTHS = [
    "0-5cm",
    "5-15cm",
    "15-30cm"
]


# ==========================================
# 4. COLLECTE DES DONNEES
# ==========================================

def collect_soil_data():

    records = []

    success = 0

    failed = []

    for depth in DEPTHS:

        logging.info(f"Processing depth: {depth}")

        for property_name, config in PROPERTIES.items():

            logging.info(
                f"Downloading {property_name} - {depth}"
            )

            record = {

                "city": CITY,

                "latitude": LATITUDE,

                "longitude": LONGITUDE,

                "depth": depth,

                "property": property_name,

                "raw_value": None,

                "status": "failed",

                "error": None

            }

            try:

                raw_value = get_soil_value(
                    property_name,
                    depth,
                    LATITUDE,
                    LONGITUDE
                )

                raw_value = float(raw_value)

                if not math.isfinite(raw_value):
                    raise ValueError("Invalid soil value")

                if raw_value < 0:
                    raise ValueError("Negative soil value")

                record["raw_value"] = raw_value

                record["status"] = "success"

                success += 1

                logging.info(
                    f"{property_name}: {raw_value}"
                )

            except Exception as error:

                record["error"] = str(error)

                failed.append((property_name, depth))

                logging.error(
                    f"{property_name} - {depth}: {error}"
                )

            records.append(record)

            time.sleep(1)

    print("\n===== INGESTION REPORT =====")

    print("Expected:", len(PROPERTIES) * len(DEPTHS))

    print("Success:", success)

    print("Failed:", len(failed))

    print("Failed properties:", failed)

    return records


# ==========================================
# 5. SAUVEGARDE BRONZE
# ==========================================

def save_raw_data(records):

    file_path = BRONZE_PATH / f"{CITY}_soil_raw.json"

    with open(file_path, "w", encoding="utf-8") as file:

        json.dump(
            records,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

    logging.info(f"Bronze saved: {file_path}")


# ==========================================
# 6. TRANSFORMATION DES DONNEES
# ==========================================

def transform_data(records):

    rows = []

    for depth in DEPTHS:

        row = {

            "city": CITY,

            "latitude": LATITUDE,

            "longitude": LONGITUDE,

            "depth": depth

        }

        for record in records:

            if record["depth"] != depth:

                continue

            property_name = record["property"]

            config = PROPERTIES[property_name]

            column_name = config["name"]

            factor = config["factor"]

            raw_value = record["raw_value"]

            if raw_value is not None:

                row[column_name] = raw_value / factor

            else:

                row[column_name] = None

        rows.append(row)

    df = pd.DataFrame(rows)

    return df


# ==========================================
# 7. CONTROLE QUALITE
# ==========================================

def validate_data(df):

    columns = [

        "ph",
        "nitrogen",
        "clay",
        "sand",
        "silt",
        "organic_carbon"

    ]

    df[columns] = df[columns].apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Vérification du pH

    df.loc[
        ~df["ph"].between(0, 14),
        "ph"
    ] = float("nan")

    # Vérification des pourcentages

    for column in ["clay", "sand", "silt"]:

        df.loc[
            ~df[column].between(0, 100),
            column
        ] = float("nan")

    # Vérification de la texture

    df["texture_total"] = (

        df["clay"] +
        df["sand"] +
        df["silt"]

    )

    print("\n===== DATA QUALITY REPORT =====")

    print("Shape:", df.shape)

    print("\nMissing values:")

    print(df.isnull().sum())

    print("\nTexture verification:")

    print(
        df[
            ["depth", "clay", "sand", "silt", "texture_total"]
        ].to_string(index=False)
    )

    invalid_texture = df[
        df["texture_total"].notna() &
        ~df["texture_total"].between(99, 101)
    ]

    if not invalid_texture.empty:

        logging.warning(
            "Texture percentages need verification"
        )

    return df


# ==========================================
# 8. SAUVEGARDE SILVER
# ==========================================

def save_silver_data(df):

    parquet_path = SILVER_PATH / f"{CITY}_soil.parquet"

    csv_path = SILVER_PATH / f"{CITY}_soil.csv"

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

    logging.info(f"Parquet saved: {parquet_path}")

    logging.info(f"CSV saved: {csv_path}")


# ==========================================
# 9. PROGRAMME PRINCIPAL
# ==========================================

def main():

    logging.info("Starting Soil Data Engineering")

    records = collect_soil_data()

    save_raw_data(records)

    df = transform_data(records)

    df = validate_data(df)

    save_silver_data(df)

    print("\n===== SOIL DATASET =====")

    print(df.round(3).to_string(index=False))

    print("\n===================================")

    print("       AGRIINTEL SOIL REPORT")

    print("===================================")

    print("City:", CITY)

    print("Latitude:", LATITUDE)

    print("Longitude:", LONGITUDE)

    print("Properties:", len(PROPERTIES))

    print("Depths:", len(DEPTHS))

    print("Total expected values:", len(records))

    print("Rows:", len(df))

    print("Columns:", len(df.columns))

    print("===================================")

    if df.isnull().any().any():

        logging.warning(
            "Incomplete dataset: review missing values"
        )

    else:

        logging.info(
            "All properties collected"
        )


if __name__ == "__main__":

    main()
