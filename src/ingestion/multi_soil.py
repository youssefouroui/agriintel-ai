import json
import logging
import math
import time

import pandas as pd

from pathlib import Path

from soilgrids import get_soil_value
from soil_properties import PROPERTIES, DEPTHS


# ==========================================
# 1. CONFIGURATION
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

CONFIG_PATH = Path("config/locations.json")

BRONZE_PATH = Path("data/bronze/soilgrids/multi")

SILVER_PATH = Path("data/silver/soilgrids/multi")

BRONZE_PATH.mkdir(parents=True, exist_ok=True)

SILVER_PATH.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. CHARGER LES LOCALISATIONS
# ==========================================

def load_locations():

    with open(
        CONFIG_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        locations = json.load(file)

    ids = [location["id"] for location in locations]

    if len(ids) != len(set(ids)):

        raise ValueError("Duplicate location IDs")

    return locations


# ==========================================
# 3. CHARGER LES DONNEES EXISTANTES
# ==========================================

def load_existing_data(file_path, location):

    if not file_path.exists():

        return {}

    try:

        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        if (
            data["latitude"] != location["latitude"]
            or
            data["longitude"] != location["longitude"]
        ):

            return {}

        return data["values"]

    except (OSError, ValueError, KeyError, TypeError):

        return {}


# ==========================================
# 4. VERIFIER UNE VALEUR BRUTE
# ==========================================

def is_valid_value(value, property_name):

    if type(value) not in (int, float):

        return False

    if not math.isfinite(value):

        return False

    if value < 0:

        return False

    factor = PROPERTIES[property_name]["factor"]

    converted = value / factor

    if property_name == "phh2o":

        return 0 <= converted <= 14

    if property_name in ["clay", "sand", "silt"]:

        return 0 <= converted <= 100

    return True


# ==========================================
# 5. SAUVEGARDER LES DONNEES BRUTES
# ==========================================

def save_raw_data(location, values, file_path):

    data = {

        "location_id": location["id"],

        "city": location["city"],

        "latitude": location["latitude"],

        "longitude": location["longitude"],

        "source": "ISRIC SoilGrids",

        "values": values

    }

    temp_path = file_path.with_suffix(".tmp")

    with open(
        temp_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

    temp_path.replace(file_path)


# ==========================================
# 6. COLLECTER UNE LOCALISATION
# ==========================================

def collect_location(location):

    city = location["city"]

    latitude = location["latitude"]

    longitude = location["longitude"]

    location_id = location["id"]

    file_path = BRONZE_PATH / f"location_{location_id}.json"

    values = load_existing_data(
        file_path,
        location
    )

    downloaded = 0
    skipped = 0
    failed = []

    for depth in DEPTHS:

        if depth not in values:

            values[depth] = {}

        for property_name in PROPERTIES:

            existing_value = values[depth].get(
                property_name
            )

            # Incremental Loading

            if is_valid_value(
                existing_value,
                property_name
            ):

                logging.info(
                    f"Skipping {city} - "
                    f"{property_name} - {depth}"
                )

                skipped += 1

                continue

            try:

                logging.info(
                    f"Downloading {city} - "
                    f"{property_name} - {depth}"
                )

                raw_value = get_soil_value(

                    property_name,

                    depth,

                    latitude,

                    longitude

                )

                raw_value = float(raw_value)

                if not is_valid_value(
                    raw_value,
                    property_name
                ):

                    raise ValueError(
                        "Invalid soil value"
                    )

                values[depth][property_name] = raw_value

                downloaded += 1

            except Exception as error:

                logging.error(
                    f"{city} - {property_name} "
                    f"- {depth}: {error}"
                )

                values[depth][property_name] = None

                failed.append({

                    "location_id": location_id,

                    "city": city,

                    "property": property_name,

                    "depth": depth,

                    "error": str(error)

                })

            # Sauvegarde après chaque extraction

            save_raw_data(
                location,
                values,
                file_path
            )

            time.sleep(1)

    return values, downloaded, skipped, failed


# ==========================================
# 7. TRANSFORMATION SILVER
# ==========================================

def transform_location(location, values):

    rows = []

    for depth in DEPTHS:

        row = {

            "location_id": location["id"],

            "city": location["city"],

            "latitude": location["latitude"],

            "longitude": location["longitude"],

            "depth": depth

        }

        for property_name, config in PROPERTIES.items():

            raw_value = values[depth].get(
                property_name
            )

            column = config["name"]

            factor = config["factor"]

            if raw_value is not None:

                row[column] = raw_value / factor

            else:

                row[column] = None

        rows.append(row)

    df = pd.DataFrame(rows)

    return df


# ==========================================
# 8. CONTROLE QUALITE
# ==========================================

def quality_report(df):

    soil_columns = [

        "ph",
        "nitrogen",
        "clay",
        "sand",
        "silt",
        "organic_carbon"

    ]

    df[soil_columns] = df[soil_columns].apply(
        pd.to_numeric,
        errors="coerce"
    )

    df["texture_total"] = (

        df["clay"] +

        df["sand"] +

        df["silt"]

    )

    df["complete"] = (

        df[soil_columns].notna().all(axis=1)

        &

        df["texture_total"].between(99, 101)

    )

    print("\n===== DATA QUALITY REPORT =====")

    print("Shape:", df.shape)

    print("Locations:", df["location_id"].nunique())

    print("\nMissing values:")

    print(df[soil_columns].isnull().sum())

    print("\nComplete depths per location:")

    print(

        df.groupby("city")["complete"].sum()

    )

    complete_locations = (

        df.groupby("location_id")["complete"].all()

    )

    print(
        "\nComplete locations:",
        complete_locations.sum()
    )

    print(
        "Incomplete locations:",
        (~complete_locations).sum()
    )

    return df


# ==========================================
# 9. PROGRAMME PRINCIPAL
# ==========================================

def main():

    locations = load_locations()

    all_data = []

    total_downloaded = 0

    total_skipped = 0

    all_failed = []

    for location in locations:

        print("\n================================")

        print("CITY:", location["city"])

        print("================================")

        values, downloaded, skipped, failed = (
            collect_location(location)
        )

        total_downloaded += downloaded

        total_skipped += skipped

        all_failed.extend(failed)

        df = transform_location(
            location,
            values
        )

        all_data.append(df)

    # Fusion de toutes les localisations

    final_df = pd.concat(
        all_data,
        ignore_index=True
    )

    final_df = quality_report(final_df)

    # Sauvegarde Parquet

    final_df.to_parquet(

        SILVER_PATH / "morocco_soil.parquet",

        index=False

    )

    # Sauvegarde CSV

    final_df.to_csv(

        SILVER_PATH / "morocco_soil.csv",

        index=False,

        sep=";",

        encoding="utf-8-sig"

    )

    # Sauvegarde des erreurs

    with open(

        SILVER_PATH / "failed_requests.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(
            all_failed,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n===================================")

    print("       AGRIINTEL SOIL REPORT")

    print("===================================")

    print("Locations:", len(locations))

    print("Properties:", len(PROPERTIES))

    print("Depths:", len(DEPTHS))

    print(
        "Expected values:",
        len(locations) * len(PROPERTIES) * len(DEPTHS)
    )

    print("Downloaded:", total_downloaded)

    print("Skipped:", total_skipped)

    print("Failed:", len(all_failed))

    print("Silver rows:", len(final_df))

    print("===================================")

    if all_failed:

        logging.warning(
            "Some soil values are unavailable"
        )


if __name__ == "__main__":

    main()
