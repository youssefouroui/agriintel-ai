import json
import logging
import time
import requests

from pathlib import Path
from datetime import date, timedelta
from nasa_power import fetch_weather_data


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


CITIES = {
    "beni_mellal": (32.34, -6.36),
    "agadir": (30.42, -9.60),
    "marrakech": (31.63, -8.00),
    "casablanca": (33.57, -7.59),
    "rabat": (34.02, -6.84),
    "fes": (34.03, -5.00),
    "meknes": (33.89, -5.55),
    "tanger": (35.76, -5.83),
    "oujda": (34.68, -1.91),
    "errachidia": (31.93, -4.42)
}

BRONZE_PATH = Path("data/bronze/nasa_power")

START_YEAR = 2015
END_YEAR = 2025


# Vérifier la présence de toutes les dates
def validate_data(data, year):

    parameters = data["properties"]["parameter"]

    first_day = date(year, 1, 1)
    last_day = date(year + 1, 1, 1)

    number_days = (last_day - first_day).days

    expected_dates = {
        (first_day + timedelta(days=i)).strftime("%Y%m%d")
        for i in range(number_days)
    }

    for column in ["T2M", "RH2M", "PRECTOTCORR"]:

        if set(parameters[column]) != expected_dates:
            return False

    return True


# Vérifier si le fichier existe et est exploitable
def check_file(file_path, year):

    if not file_path.exists():
        return False

    try:

        with open(file_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        return validate_data(data, year)

    except (ValueError, KeyError, OSError, TypeError):
        return False


# Collecter les données historiques
def main():

    success = 0
    skipped = 0
    failed = []

    for year in range(START_YEAR, END_YEAR + 1):

        logging.info(f"Processing year: {year}")

        start = f"{year}0101"
        end = f"{year}1231"

        folder = BRONZE_PATH / str(year)

        folder.mkdir(parents=True, exist_ok=True)

        for city, (latitude, longitude) in CITIES.items():

            filename = f"{city}_{year}.json"

            file_path = folder / filename

            # Incremental Loading
            if check_file(file_path, year):

                logging.info(f"Skipping {city} - {year}")

                skipped += 1

                continue

            try:

                logging.info(f"Downloading {city} - {year}")

                data = fetch_weather_data(
                    latitude,
                    longitude,
                    start,
                    end
                )

                if not validate_data(data, year):
                    raise ValueError("Incomplete dates")

                temp_path = file_path.with_suffix(".tmp")

                with open(temp_path, "w", encoding="utf-8") as file:
                    json.dump(data, file, indent=4)

                temp_path.replace(file_path)

                success += 1

                logging.info(f"Saved {filename}")

            except (
                requests.exceptions.RequestException,
                ValueError,
                KeyError,
                TypeError,
                OSError
            ) as error:

                logging.error(f"{city} - {year}: {error}")

                failed.append((city, year))

            time.sleep(2)

    print("\n===== INGESTION REPORT =====")

    print("Downloaded:", success)
    print("Skipped:", skipped)
    print("Failed:", len(failed))
    print("Failed files:", failed)

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
